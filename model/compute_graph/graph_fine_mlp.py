import torch
import torch.nn as nn

from utils.util import EasyDict as edict
from utils.loss import Loss
from model.shape.implicit import Implicit, DeformImplicit, FixedDeformImplicit, TextImplicit, TextFixedDeformImplicit
from model.shape.seen_coord_enc import CoordEncAtt, CoordEncRes, DeformEncRes
from model.shape.rgb_enc import RGBEncAtt, RGBEncRes
from model.depth.dpt_depth import DPTDepthModel
from utils.util import toggle_grad, interpolate_coordmap, get_child_state_dict
from utils.camera import unproj_depth, valid_norm_fac
from utils.layers import Bottleneck_Conv, Bottleneck_Res
from model.text.model import TextEmbed
from model.part.transformer import PartMLP
from model.part.gate_attention import PointPartGateAttention
from model.part.matching import Matcher
import os
import numpy as np
import mcubes
import open3d as o3d
from scipy.interpolate import griddata
import torch.nn.functional as F
from utils.eval_feat import cat2part, index_start, id2name

class Graph(nn.Module):

    def __init__(self, opt):
        super().__init__()
        # define the intrinsics head
        
        self.intr_feat_channels = 768
        self.num_queries = 10
        self.intr_head = nn.Sequential(
            Bottleneck_Conv(self.intr_feat_channels, kernel_size=3),
            Bottleneck_Conv(self.intr_feat_channels, kernel_size=3),
        )
        self.intr_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.intr_proj = nn.Linear(self.intr_feat_channels, 3)
        # init the last linear layer so it outputs zeros
        nn.init.zeros_(self.intr_proj.weight)
        nn.init.zeros_(self.intr_proj.bias)
            
        # define the depth pred model based on omnidata
        self.dpt_depth = DPTDepthModel(backbone='vitb_rn50_384')
        # load the pretrained depth model
        # when intrinsics need to be predicted we need to load that part as well
        self.load_pretrained_depth(opt)
        if opt.optim.fix_dpt:
            toggle_grad(self.dpt_depth, False)
            toggle_grad(self.intr_head, False)
            toggle_grad(self.intr_proj, False)

        # encoder that encode seen surface to impl conditioning vec
        if opt.arch.depth.encoder == 'resnet':
            opt.arch.depth.dsp = 1
            self.coord_encoder = CoordEncRes(opt)
        else:
            self.coord_encoder = CoordEncAtt(embed_dim=opt.arch.latent_dim, n_blocks=opt.arch.depth.n_blocks, 
                                        num_heads=opt.arch.num_heads, win_size=opt.arch.win_size//opt.arch.depth.dsp)
        """    
        # rgb branch (not used in final model, keep here for extension)
        """
        if opt.arch.rgb.encoder == 'resnet':
            self.rgb_encoder = RGBEncRes(opt)
        elif opt.arch.rgb.encoder == 'transformer':
            self.rgb_encoder = RGBEncAtt(img_size=opt.H, embed_dim=opt.arch.latent_dim, n_blocks=opt.arch.rgb.n_blocks, 
                                        num_heads=opt.arch.num_heads, win_size=opt.arch.win_size)
        else:
            self.rgb_encoder = None
        # implicit function
        feat_res = opt.H // opt.arch.win_size
        self.impl_network = TextFixedDeformImplicit(feat_res**2, latent_dim=opt.arch.latent_dim*2 if self.rgb_encoder else opt.arch.latent_dim, semantic=self.rgb_encoder is not None, n_channels=opt.arch.impl.n_channels, n_blocks_attn=opt.arch.impl.att_blocks, n_layers_mlp=opt.arch.impl.mlp_layers, num_heads=opt.arch.num_heads, posenc_3D=opt.arch.impl.posenc_3D, mlp_ratio=opt.arch.impl.mlp_ratio, skip_in=opt.arch.impl.skip_in, pos_perlayer=opt.arch.impl.posenc_perlayer)
        
        self.text_embed = TextEmbed()
        self.part_transformer = PartMLP(
            in_channels=256, hidden_dim=512,
            num_queries=self.num_queries, out_dim=256)
        self.fuse = PointPartGateAttention(point_dim=128, part_dim=128, hidden_dim=128, score_type="dot")
        # loss functions
        self.loss_fns = Loss(opt)
        self.matcher = Matcher(mask_weight=5.0, dice_weight=5.0, use_focal=False, use_ce=True)

        # Pre-load and process text embeddings: [296, 512] -> avg_pool -> [296, 128] -> L2-normalize
        # Stored as a non-trainable buffer so it moves to the right device automatically.
        part_name_np = self.get_part_name()                                   # [296, 512] float16
        part_name_t  = torch.tensor(part_name_np).float()                    # [296, 512]
        part_name_t  = F.avg_pool1d(part_name_t, kernel_size=4, stride=4)   # [296, 128]
        part_name_t  = F.normalize(part_name_t, dim=-1)                      # [296, 128]
        self.register_buffer('text_emb', part_name_t) 
        self.get_local_part_name()                       
        

    def load_pretrained_depth(self, opt):
        if opt.pretrain.depth:
            # loading from our pretrained depth and intr model
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.pretrain.depth))
            checkpoint = torch.load(opt.pretrain.depth, map_location="cuda:{}".format(opt.device))
            self.dpt_depth.load_state_dict(get_child_state_dict(checkpoint["graph"], "dpt_depth"))
            # load the intr head
            if opt.device == 0:
                print("loading pretrained intr from {}...".format(opt.pretrain.depth))
            self.intr_head.load_state_dict(get_child_state_dict(checkpoint["graph"], "intr_head"))
            self.intr_proj.load_state_dict(get_child_state_dict(checkpoint["graph"], "intr_proj"))
        elif opt.arch.depth.pretrained:
            # loading from omnidata weights
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.arch.depth.pretrained))
            checkpoint = torch.load(opt.arch.depth.pretrained, map_location="cuda:{}".format(opt.device))
            state_dict = checkpoint['model_state_dict']
            self.dpt_depth.load_state_dict(state_dict)
        
        
    def intr_param2mtx(self, opt, intr_params):
        '''
        Parameters:
            opt: config
            intr_params: [B, 3], [scale_f, delta_cx, delta_cy]
        Return:
            intr: [B, 3, 3]
        '''
        batch_size = len(intr_params)
        f = 1.3875
        intr = torch.zeros(3, 3).float().to(intr_params.device).unsqueeze(0).repeat(batch_size, 1, 1)
        intr[:, 2, 2] += 1
        # scale the focal length
        # range: [-1, 1], symmetric
        scale_f = torch.tanh(intr_params[:, 0])
        # range: [1/4, 4], symmetric
        scale_f = torch.pow(4. , scale_f)
        intr[:, 0, 0] += f * opt.W * scale_f
        intr[:, 1, 1] += f * opt.H * scale_f
        # shift the optic center, (at most to the image border)
        shift_cx = torch.tanh(intr_params[:, 1]) * opt.W / 2
        shift_cy = torch.tanh(intr_params[:, 2]) * opt.H / 2
        intr[:, 0, 2] += opt.W / 2 + shift_cx
        intr[:, 1, 2] += opt.H / 2 + shift_cy
        return intr


    def get_part_name(self):
        """
        Might modify this function later. 
        Input:
          This function contains the file that we need to read.
        Return:
          part_name: the text embedding for each part
        """
        part_name_file = "/work/hdd/bfrb/xruan3/OVP3R/part_embedding.npy"
        part_name = np.load(part_name_file)
        return part_name
        
        
    def get_local_part_name(self):
        # Per-category part dict loaded from part_dict.npy (built by build_part_dict.py).
        # Replaces the role of part_embedding.npy for the local contrastive loss:
        # stores only the K parts that actually appear in each category's GT data,
        # with correct global indices (handles non-consecutive PartNet indices).
        # text_embs: [K, 512] -> avg_pool -> [K, 128] -> L2-norm, stored per category.
        # global_to_local[cat] = {global_idx: local_idx (0..K-1)}
    
        part_dict_path = "/work/hdd/bfrb/xruan3/OVP3R/part_dict.npy"
        self.cat_part_dict   = {}   # category -> {'indices': list[int], 'text': Tensor[K,128]}
        self.global_to_local = {}   # category -> {global_idx: local_idx}
        raw = np.load(part_dict_path, allow_pickle=True).item()
        for cat, v in raw.items():
            g_idx = v["global_indices"]                              # sorted list of ints
            t_emb = torch.tensor(v["text_embs"]).float()            # [K, 512]
            t_emb = F.avg_pool1d(t_emb, kernel_size=4, stride=4)   # [K, 128]
            t_emb = F.normalize(t_emb, dim=-1)                      # [K, 128]
            self.cat_part_dict[cat]   = {"indices": g_idx, "text": t_emb}
            self.global_to_local[cat] = {g: l for l, g in enumerate(g_idx)}


    def gather_matched_pairs(self, mask_preds, masks_gt, part_feats, gt_labels, text_scores, indices):
        """
        Args:
          mask_preds:  [B, P, N]        predicted sigmoid masks
          masks_gt:    [B, P, T_max]    padded GT masks (zero columns = padding)
          part_feats:  [B, N, C]        part query features
          gt_labels:   [B, T_max]       padded GT labels (-1 = padding)
          text_scores: [B, N, 296]      per-query text classification logits
          indices:     list of (src_idx, tgt_idx) per batch item
        Returns:
          matched_pred_masks:   [M_total, P]
          matched_gt_masks:     [M_total, P]
          matched_part_feats:   [M_total, C]
          matched_gt_labels:    [M_total]
          matched_text_scores:  [M_total, 296]
        """
        matched_pred_masks    = []
        matched_gt_masks      = []
        matched_part_feats    = []
        matched_gt_labels_l   = []
        matched_text_scores_l = []

        B = mask_preds.shape[0]

        for b in range(B):
            src_idx, tgt_idx = indices[b]
            if len(src_idx) == 0:
                continue

            pred_query_masks = mask_preds[b].transpose(0, 1)   # [N, P]
            gt_query_masks   = masks_gt[b].transpose(0, 1)     # [T_max, P]

            # Filter out assignments where the GT mask column is all-zero (padding)
            gt_mask_valid = gt_query_masks[tgt_idx].sum(dim=-1) > 0  # [M_b]
            src_idx = src_idx[gt_mask_valid]
            tgt_idx = tgt_idx[gt_mask_valid]
            if len(src_idx) == 0:
                continue

            matched_pred_masks.append(pred_query_masks[src_idx])      # [M_b, P]
            matched_gt_masks.append(gt_query_masks[tgt_idx])          # [M_b, P]
            matched_part_feats.append(part_feats[b, src_idx])         # [M_b, C]
            matched_gt_labels_l.append(gt_labels[b, tgt_idx])         # [M_b]
            matched_text_scores_l.append(text_scores[b, src_idx])     # [M_b, 296]

        if len(matched_pred_masks) == 0:
            P   = mask_preds.shape[1]
            C   = part_feats.shape[-1]
            Nc  = text_scores.shape[-1]
            dev = mask_preds.device
            return (
                torch.zeros(0, P,  dtype=mask_preds.dtype,   device=dev),
                torch.zeros(0, P,  dtype=masks_gt.dtype,     device=dev),
                torch.zeros(0, C,  dtype=part_feats.dtype,   device=dev),
                torch.zeros(0,     dtype=torch.long,         device=dev),
                torch.zeros(0, Nc, dtype=text_scores.dtype,  device=dev),
            )

        matched_pred_masks   = torch.cat(matched_pred_masks,    dim=0)  # [M_total, P]
        matched_gt_masks     = torch.cat(matched_gt_masks,      dim=0)  # [M_total, P]
        matched_part_feats   = torch.cat(matched_part_feats,    dim=0)  # [M_total, C]
        matched_gt_labels    = torch.cat(matched_gt_labels_l,   dim=0)  # [M_total]
        matched_text_scores  = torch.cat(matched_text_scores_l, dim=0)  # [M_total, 296]

        return matched_pred_masks, matched_gt_masks, matched_part_feats, matched_gt_labels, matched_text_scores


    def forward(self, opt, var, training=False, get_loss=True):
        batch_size = len(var.idx)
        
        
        var.latent_semantic = self.rgb_encoder(var.rgb_input_map) if self.rgb_encoder else None
        var.depth_pred, intr_feat = self.dpt_depth(var.rgb_input_map, get_feat=True)
        depth_map = var.depth_pred
        intr_feat = self.intr_head(intr_feat)
        intr_feat = self.intr_pool(intr_feat).squeeze(-1).squeeze(-1)
        intr_params = self.intr_proj(intr_feat)
        # [B, 3, 3]
        var.intr_pred = self.intr_param2mtx(opt, intr_params)
        intr_forward = var.intr_pred
        # record the validity mask, [B, H*W]
        var.validity_mask = (var.mask_input_map>0.5).float().view(batch_size, -1)

        # project the depth to 3D points in view-centric frame
        # [B, H*W, 3], in camera coordinates
        seen_points_3D_pred = unproj_depth(opt, depth_map, intr_forward)
        # [B, H*W, 3], [B, 1, H, W] (boolean) -> [B, 3], [B]
        seen_points_mean_pred, seen_points_scale_pred = valid_norm_fac(seen_points_3D_pred, var.mask_input_map > 0.5)
        # normalize the seen surface, [B, H*W, 3]
        var.seen_points = (seen_points_3D_pred - seen_points_mean_pred.unsqueeze(1)) / seen_points_scale_pred.unsqueeze(-1).unsqueeze(-1)
        var.seen_points[(var.mask_input_map<=0.5).view(batch_size, -1)] = 0
        # [B, 3, H, W]
        seen_3D_map = var.seen_points.view(batch_size, opt.H, opt.W, 3).permute(0, 3, 1, 2).contiguous()
        seen_3D_dsp, mask_dsp = interpolate_coordmap(seen_3D_map, var.mask_input_map, (opt.H//opt.arch.depth.dsp, opt.W//opt.arch.depth.dsp))
        
        # encode the depth, [B, 1, H/k, W/k] -> [B, 1+H/(ws)*W/(ws), C]
        if opt.arch.depth.encoder == 'resnet':
            var.latent_depth = self.coord_encoder(seen_3D_dsp, mask_dsp)
        else:
            var.latent_depth = self.coord_encoder(seen_3D_dsp.permute(0, 2, 3, 1).contiguous(), mask_dsp.squeeze(1)>0.5)

        var.pose = var.pose_gt

        # forward for loss calculation (only during training)
        if 'gt_sample_points' in var and 'gt_sample_sdf' in var:
            with torch.no_grad():
                seen_points_3D_gt = unproj_depth(opt, var.depth_input_map, var.intr)
                seen_points_mean_gt, seen_points_scale_gt = valid_norm_fac(seen_points_3D_gt, var.mask_input_map > 0.5)
                var.seen_points_gt = (seen_points_3D_gt - seen_points_mean_gt.unsqueeze(1)) / seen_points_scale_gt.unsqueeze(-1).unsqueeze(-1)
                var.seen_points_gt[(var.mask_input_map<=0.5).view(batch_size, -1)] = 0
                R_gt = var.pose_gt[:, :, :3]
                # [B, 3, 1]
                T_gt = var.pose_gt[:, :, 3:]
                # [B, 3, N]
                gt_sample_points_transposed = var.gt_sample_points.permute(0, 2, 1).contiguous()
                # camera coordinates, [B, N, 3]
                gt_sample_points_cam = (R_gt @ gt_sample_points_transposed + T_gt).permute(0, 2, 1).contiguous()
                var.gt_points = gt_sample_points_cam

                # normalize with seen std and mean, [B, N, 3]
                var.gt_points_cam = (gt_sample_points_cam - seen_points_mean_gt.unsqueeze(1)) / seen_points_scale_gt.unsqueeze(-1).unsqueeze(-1)

                # get near-surface points for visualization
                # [B, 100, 3]
                close_surf_idx = torch.topk(var.gt_sample_sdf.abs(), k=100, dim=1, largest=False)[1].unsqueeze(-1).repeat(1, 1, 3)
                # [B, 100, 3]
                var.gt_surf_points = torch.gather(var.gt_points_cam, dim=1, index=close_surf_idx)
                var.gt_points = gt_sample_points_cam
            # [B, N], [B, N, 1+feat_res**2], inference the impl_network for 3D loss
            var.pred_sample, attn = self.impl_network(var.latent_depth, var.mask_input_map > 0.5, var.gt_points_cam, var.gt_points, opt=opt, intr=var.intr)
            var.pred_sample_occ, var.pred_sample_point = var.pred_sample[:,:,0].squeeze(-1), var.pred_sample[:,:,1:]

            # Part-mask/text/matcher machinery requires per-point GT part masks,
            # which only data/finetune.py (ShapeNetPart+PartNet) supplies -- not
            # data/synthetic.py (ShapeNet55+Objaverse). Skip entirely when absent
            # so shape-only (or shape+visual) runs on synthetic don't crash; every
            # loss that depends on these fields is already gated in compute_loss()
            # via `if opt.loss_weight.X is not None`.
            if 'gt_sample_mask' in var:
                # Part transformer: image features -> 10 part query features [B, 10, 256]
                var.part_feat = self.part_transformer(var.latent_depth)
                # Reduce feature dim 256 -> 128 to match point embedding dim
                var.part_feat = F.avg_pool1d(var.part_feat, kernel_size=2, stride=2)  # [B, 10, 128]

                # Gate-attention fuse: (point embeds [B,P,128], part feats [B,10,128]) -> mask scores [B,P,10]
                # pred_sample_point: [B, P, 128]
                var.pred_sample_mask = self.fuse(var.pred_sample_point, var.part_feat, normalize="softmax")  # [B, P, 10]

                # Text scores for ALL 10 queries: part_feat · text_emb^T -> [B, 10, 296]
                # text_emb is pre-normalized [296, 128]; normalize part_feat before dot product
                part_feat_norm = F.normalize(var.part_feat, dim=-1)                          # [B, 10, 128]
                # Clamp logit_scale to [0, log(100)] ~ CLIP practice, prevents
                # unbounded temperature growth and high-variance text loss spikes.
                logit_scale    = self.text_embed.logit_scale.clamp(max=np.log(100)).exp()
                var.text_scores = logit_scale * torch.matmul(part_feat_norm, self.text_emb.T)  # [B, 10, 296]

                # Hungarian matching between predicted masks and GT masks
                indices = self.matcher(var.pred_sample_mask, var.gt_sample_mask)
                var.match_indices = indices   # store for regularisation losses

                # Gather matched (pred mask, GT mask, part feat, GT label, text scores) across batch
                (var.matched_pred_mask,
                 var.matched_gt,
                 var.matched_part_feat,
                 var.matched_gt_label,
                 var.matched_text_scores) = self.gather_matched_pairs(
                    var.pred_sample_mask, var.gt_sample_mask,
                    var.part_feat, var.gt_sample_label,
                    var.text_scores, indices)

        # calculate the loss if needed
        if get_loss: 
            loss = self.compute_loss(opt, var, training)
            return var, loss
        
        return var

        
    def _mask_text_align_loss(self, var, logit_scale):
        """
        Per-image contrastive loss using ONLY the parts actually present in each object.
        Kept for ablation study (weight = 0 in fine.yaml by default).

        For each image b with T actually-present parts:
          text_emb_T = text_emb[present_global_indices]   [T, 128]
          logits     = feat[matched] @ text_emb_T.T        [M_b, T]
          target     = local position of global label in present_global
          loss       = cross_entropy(logits, target)
        """
        B     = var.part_feat.shape[0]
        total = var.part_feat.sum() * 0.0
        count = 0

        for b in range(B):
            gt_num = int(var.gt_num_masks[b].item())
            if gt_num < 2:
                continue
            present_global = var.gt_sample_label[b, :gt_num]
            valid_mask     = present_global >= 0
            present_global = present_global[valid_mask]
            T = len(present_global)
            if T < 2:
                continue
            text_emb_T = self.text_emb[present_global]

            src_idx, tgt_idx = var.match_indices[b]
            if len(src_idx) == 0:
                continue
            matched_global = var.gt_sample_label[b, tgt_idx]

            valid_pairs  = torch.zeros(len(src_idx), dtype=torch.bool,  device=src_idx.device)
            local_labels = torch.zeros(len(src_idx), dtype=torch.long,  device=src_idx.device)
            for i, g in enumerate(matched_global.tolist()):
                matches = (present_global == g).nonzero(as_tuple=True)[0]
                if len(matches) > 0:
                    valid_pairs[i]  = True
                    local_labels[i] = matches[0]

            src_valid   = src_idx[valid_pairs]
            local_valid = local_labels[valid_pairs]
            if len(src_valid) == 0:
                continue

            feat   = F.normalize(var.part_feat[b, src_valid], dim=-1)
            text   = F.normalize(text_emb_T, dim=-1)
            logits = logit_scale * (feat @ text.T)
            total  = total + F.cross_entropy(logits, local_valid)
            count += 1

        return total / count if count > 0 else total

    def _local_contrastive_loss(self, var, logit_scale):
        """
        Category-local contrastive loss using part_dict.npy (loaded at model init).

        For each image b with category C:
          - self.cat_part_dict[C]: K actual parts from GT data, text_emb [K, 128]
          - self.global_to_local[C]: {global_idx: local_idx 0..K-1}
          - For each Hungarian-matched pair: global_label → local label via g2l
          - InfoNCE: feat[matched] @ text_emb_K.T, cross_entropy(local_label)

        Handles non-consecutive indices (e.g. PartNet Bottle: [58,59,64,65]).
        """
        B     = var.part_feat.shape[0]
        total = var.part_feat.sum() * 0.0
        count = 0

        for b in range(B):
            # ── 1. Category part dict (model-level, from part_dict.npy) ───────
            cat = var.category[b]
            if cat not in self.cat_part_dict:
                continue
            g2l        = self.global_to_local[cat]
            K          = len(g2l)
            if K < 2:
                continue
            text_emb_K = self.cat_part_dict[cat]["text"].to(var.part_feat.device)  # [K, 128]

            # ── 2. Hungarian-matched pairs for this image ─────────────────────
            src_idx, tgt_idx = var.match_indices[b]
            if len(src_idx) == 0:
                continue

            matched_global = var.gt_sample_label[b, tgt_idx]   # [M_b] global labels

            valid_pairs  = torch.zeros(len(src_idx), dtype=torch.bool, device=src_idx.device)
            local_labels = torch.zeros(len(src_idx), dtype=torch.long, device=src_idx.device)
            for i, g in enumerate(matched_global.tolist()):
                if g in g2l:
                    valid_pairs[i]  = True
                    local_labels[i] = g2l[g]

            if valid_pairs.sum() == 0:
                continue

            src_valid   = src_idx[valid_pairs]
            local_valid = local_labels[valid_pairs]

            # ── 3. InfoNCE: matched query feat vs all K category-part texts ───
            feat   = F.normalize(var.part_feat[b, src_valid], dim=-1)  # [M_b, 128]
            text   = F.normalize(text_emb_K, dim=-1)                   # [K,   128]
            logits = logit_scale * (feat @ text.T)                      # [M_b, K]

            loss_b = F.cross_entropy(logits, local_valid)
            total  = total + loss_b
            count += 1
        return total / count if count > 0 else total

    def compute_loss(self, opt, var, training=False):
        loss = edict()
        if opt.loss_weight.depth is not None:
            loss.depth = self.loss_fns.depth_loss(var.depth_pred, var.depth_input_map, var.mask_input_map)
        if opt.loss_weight.intr is not None and training:
            loss.intr = self.loss_fns.intr_loss(var.seen_points, var.seen_points_gt, var.validity_mask)
        if opt.loss_weight.shape is not None and training:
            loss.shape = self.loss_fns.shape_loss(var.pred_sample_occ, var.gt_sample_sdf)
        if opt.loss_weight.text is not None and training:
            # matched_text_scores: [M_total, 296], matched_gt_label: [M_total]
            if var.matched_gt_label.numel() > 0:
                loss.text = self.loss_fns.text_loss(var.matched_text_scores, var.matched_gt_label)
            else:
                loss.text = torch.tensor(0.0, device=var.pred_sample_mask.device, requires_grad=True)
        if opt.loss_weight.hungarian is not None and training:
            if var.matched_pred_mask.numel() > 0:
                loss.hungarian = self.loss_fns.hungarian_loss(var.matched_pred_mask, var.matched_gt)
            else:
                loss.hungarian = torch.tensor(0.0, device=var.pred_sample_mask.device, requires_grad=True)
        # Unmatched query suppression: push unmatched queries toward uniform mask
        if getattr(opt.loss_weight, "suppress", None) is not None and training:
            if hasattr(var, "match_indices"):
                loss.suppress = self.loss_fns.unmatched_suppression_loss(
                    var.pred_sample_mask, var.match_indices)
            else:
                loss.suppress = torch.tensor(0.0, device=var.pred_sample_mask.device, requires_grad=True)
        # Query diversity: discourage queries from sharing the same text label
        if getattr(opt.loss_weight, "diversity", None) is not None and training:
            loss.diversity = self.loss_fns.query_diversity_loss(var.part_feat)
        # Ablation: present-parts-only InfoNCE (align loss, weight=0 by default)
        if getattr(opt.loss_weight, "align", None) is not None and training:
            if hasattr(var, "match_indices"):
                logit_scale = self.text_embed.logit_scale.clamp(max=np.log(100)).exp()
                loss.align = self._mask_text_align_loss(var, logit_scale)
            else:
                loss.align = torch.tensor(0.0, device=var.pred_sample_mask.device, requires_grad=True)
        # Category-local contrastive loss: separate part names within one category
        if getattr(opt.loss_weight, "local_contrast", None) is not None and training:
            if hasattr(var, "match_indices"):
                logit_scale = self.text_embed.logit_scale.clamp(max=np.log(100)).exp()
                loss.local_contrast = self._local_contrastive_loss(var, logit_scale)
            else:
                loss.local_contrast = torch.tensor(0.0, device=var.pred_sample_mask.device, requires_grad=True)
        return loss