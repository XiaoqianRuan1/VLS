import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from utils.util import EasyDict as edict
from utils.loss import Loss
from model.shape.implicit import TextFixedDeformImplicit
from model.shape.seen_coord_enc import CoordEncAtt, CoordEncRes
from model.shape.rgb_enc import RGBEncAtt, RGBEncRes
from model.depth.dpt_depth import DPTDepthModel
from utils.util import toggle_grad, interpolate_coordmap, get_child_state_dict
from utils.camera import unproj_depth, valid_norm_fac
from utils.layers import Bottleneck_Conv

PART_EMB_PATH = "/work/hdd/bfrb/xruan3/OVP3R/part_embedding.npy"
NUM_PARTS = 296


class Graph(nn.Module):

    def __init__(self, opt):
        super().__init__()

        self.intr_feat_channels = 768
        self.intr_head = nn.Sequential(
            Bottleneck_Conv(self.intr_feat_channels, kernel_size=3),
            Bottleneck_Conv(self.intr_feat_channels, kernel_size=3),
        )
        self.intr_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.intr_proj = nn.Linear(self.intr_feat_channels, 3)
        nn.init.zeros_(self.intr_proj.weight)
        nn.init.zeros_(self.intr_proj.bias)

        self.dpt_depth = DPTDepthModel(backbone='vitb_rn50_384')
        self.load_pretrained_depth(opt)
        if opt.optim.fix_dpt:
            toggle_grad(self.dpt_depth, False)
            toggle_grad(self.intr_head, False)
            toggle_grad(self.intr_proj, False)

        if opt.arch.depth.encoder == 'resnet':
            opt.arch.depth.dsp = 1
            self.coord_encoder = CoordEncRes(opt)
        else:
            self.coord_encoder = CoordEncAtt(
                embed_dim=opt.arch.latent_dim,
                n_blocks=opt.arch.depth.n_blocks,
                num_heads=opt.arch.num_heads,
                win_size=opt.arch.win_size // opt.arch.depth.dsp,
            )

        if opt.arch.rgb.encoder == 'resnet':
            self.rgb_encoder = RGBEncRes(opt)
        elif opt.arch.rgb.encoder == 'transformer':
            self.rgb_encoder = RGBEncAtt(
                img_size=opt.H, embed_dim=opt.arch.latent_dim,
                n_blocks=opt.arch.rgb.n_blocks,
                num_heads=opt.arch.num_heads,
                win_size=opt.arch.win_size,
            )
        else:
            self.rgb_encoder = None

        feat_res = opt.H // opt.arch.win_size
        self.impl_network = TextFixedDeformImplicit(
            feat_res ** 2,
            latent_dim=opt.arch.latent_dim * 2 if self.rgb_encoder else opt.arch.latent_dim,
            semantic=self.rgb_encoder is not None,
            n_channels=opt.arch.impl.n_channels,
            n_blocks_attn=opt.arch.impl.att_blocks,
            n_layers_mlp=opt.arch.impl.mlp_layers,
            num_heads=opt.arch.num_heads,
            posenc_3D=opt.arch.impl.posenc_3D,
            mlp_ratio=opt.arch.impl.mlp_ratio,
            skip_in=opt.arch.impl.skip_in,
            pos_perlayer=opt.arch.impl.posenc_perlayer,
        )

        # Frozen CLIP text embeddings: (296, 512) -> avg_pool -> (296, 128) -> L2-normalize.
        # Same processing as graph_fine.py so eval_pointwise.py checkpoints are compatible.
        text_emb = torch.from_numpy(
            np.load(PART_EMB_PATH, allow_pickle=True).astype(np.float32)
        )  # (296, 512)
        text_emb = F.avg_pool1d(text_emb, kernel_size=4, stride=4)  # (296, 128)
        text_emb = F.normalize(text_emb, dim=-1)                     # (296, 128)
        self.register_buffer("text_emb", text_emb)

        # Learnable temperature (initialised to CLIP default 1/0.07 ≈ 14.3)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07)))

        self.loss_fns = Loss(opt)

    def load_pretrained_depth(self, opt):
        if opt.pretrain.depth:
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.pretrain.depth))
            checkpoint = torch.load(opt.pretrain.depth, map_location="cuda:{}".format(opt.device))
            self.dpt_depth.load_state_dict(get_child_state_dict(checkpoint["graph"], "dpt_depth"))
            self.intr_head.load_state_dict(get_child_state_dict(checkpoint["graph"], "intr_head"))
            self.intr_proj.load_state_dict(get_child_state_dict(checkpoint["graph"], "intr_proj"))
        elif opt.arch.depth.pretrained:
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.arch.depth.pretrained))
            checkpoint = torch.load(opt.arch.depth.pretrained, map_location="cuda:{}".format(opt.device))
            self.dpt_depth.load_state_dict(checkpoint['model_state_dict'])

    def intr_param2mtx(self, opt, intr_params):
        batch_size = len(intr_params)
        f = 1.3875
        intr = torch.zeros(3, 3).float().to(intr_params.device).unsqueeze(0).repeat(batch_size, 1, 1)
        intr[:, 2, 2] += 1
        scale_f = torch.pow(4., torch.tanh(intr_params[:, 0]))
        intr[:, 0, 0] += f * opt.W * scale_f
        intr[:, 1, 1] += f * opt.H * scale_f
        intr[:, 0, 2] += opt.W / 2 + torch.tanh(intr_params[:, 1]) * opt.W / 2
        intr[:, 1, 2] += opt.H / 2 + torch.tanh(intr_params[:, 2]) * opt.H / 2
        return intr

    def forward(self, opt, var, training=False, get_loss=True):
        batch_size = len(var.idx)

        var.latent_semantic = self.rgb_encoder(var.rgb_input_map) if self.rgb_encoder else None

        var.depth_pred, intr_feat = self.dpt_depth(var.rgb_input_map, get_feat=True)
        intr_feat = self.intr_pool(self.intr_head(intr_feat)).squeeze(-1).squeeze(-1)
        var.intr_pred = self.intr_param2mtx(opt, self.intr_proj(intr_feat))
        var.validity_mask = (var.mask_input_map > 0.5).float().view(batch_size, -1)

        seen_points_3D_pred = unproj_depth(opt, var.depth_pred, var.intr_pred)
        seen_points_mean_pred, seen_points_scale_pred = valid_norm_fac(
            seen_points_3D_pred, var.mask_input_map > 0.5)
        var.seen_norm_mean  = seen_points_mean_pred
        var.seen_norm_scale = seen_points_scale_pred
        var.seen_points = (seen_points_3D_pred - seen_points_mean_pred.unsqueeze(1)) / \
                          seen_points_scale_pred.unsqueeze(-1).unsqueeze(-1)
        var.seen_points[(var.mask_input_map <= 0.5).view(batch_size, -1)] = 0

        seen_3D_map = var.seen_points.view(batch_size, opt.H, opt.W, 3).permute(0, 3, 1, 2).contiguous()
        seen_3D_dsp, mask_dsp = interpolate_coordmap(
            seen_3D_map, var.mask_input_map,
            (opt.H // opt.arch.depth.dsp, opt.W // opt.arch.depth.dsp))

        if opt.arch.depth.encoder == 'resnet':
            var.latent_depth = self.coord_encoder(seen_3D_dsp, mask_dsp)
        else:
            var.latent_depth = self.coord_encoder(
                seen_3D_dsp.permute(0, 2, 3, 1).contiguous(), mask_dsp.squeeze(1) > 0.5)

        var.pose = var.pose_gt

        if 'gt_sample_points' in var and 'gt_sample_sdf' in var:
            with torch.no_grad():
                seen_points_3D_gt = unproj_depth(opt, var.depth_input_map, var.intr)
                seen_points_mean_gt, seen_points_scale_gt = valid_norm_fac(
                    seen_points_3D_gt, var.mask_input_map > 0.5)
                var.seen_points_gt = (seen_points_3D_gt - seen_points_mean_gt.unsqueeze(1)) / \
                                     seen_points_scale_gt.unsqueeze(-1).unsqueeze(-1)
                var.seen_points_gt[(var.mask_input_map <= 0.5).view(batch_size, -1)] = 0

                R_gt, T_gt = var.pose_gt[:, :, :3], var.pose_gt[:, :, 3:]
                gt_sample_points_cam = (
                    R_gt @ var.gt_sample_points.permute(0, 2, 1) + T_gt
                ).permute(0, 2, 1)
                var.gt_points = gt_sample_points_cam
                var.gt_points_cam = (gt_sample_points_cam - seen_points_mean_gt.unsqueeze(1)) / \
                                    seen_points_scale_gt.unsqueeze(-1).unsqueeze(-1)

                close_surf_idx = (
                    torch.topk(var.gt_sample_sdf.abs(), k=100, dim=1, largest=False)[1]
                    .unsqueeze(-1).repeat(1, 1, 3)
                )
                var.gt_surf_points = torch.gather(var.gt_points_cam, dim=1, index=close_surf_idx)

            # impl_network: (B, N, 1+128) — SDF + 128-dim part feature
            var.pred_sample, _ = self.impl_network(
                var.latent_depth, var.mask_input_map > 0.5, var.gt_points_cam, var.gt_points,
                opt=opt, intr=var.intr)
            var.pred_sample_occ  = var.pred_sample[:, :, 0]    # (B, N)
            var.pred_sample_part = var.pred_sample[:, :, 1:]    # (B, N, 128)

            # per-point text logits: (B, N, 296)
            if opt.loss_weight.text is not None:
                part_norm = F.normalize(var.pred_sample_part, dim=-1)
                logit_scale = self.logit_scale.clamp(max=np.log(100)).exp()
                var.text_logits = logit_scale * (part_norm @ self.text_emb.T)

        if get_loss:
            return var, self.compute_loss(opt, var, training)
        return var

    def compute_loss(self, opt, var, training=False):
        loss = edict()
        if opt.loss_weight.depth is not None:
            loss.depth = self.loss_fns.depth_loss(
                var.depth_pred, var.depth_input_map, var.mask_input_map)
        if opt.loss_weight.intr is not None and training:
            loss.intr = self.loss_fns.intr_loss(
                var.seen_points, var.seen_points_gt, var.validity_mask)
        if opt.loss_weight.shape is not None and training:
            loss.shape = self.loss_fns.shape_loss(var.pred_sample_occ, var.gt_sample_sdf)
        if opt.loss_weight.text is not None and training and 'text_logits' in var:
            # gt_sample_part: (B, N) global part indices (0-295) from finetune dataset
            logits = var.text_logits.view(-1, NUM_PARTS)   # (B*N, 296)
            labels = var.gt_sample_part.view(-1)            # (B*N,)
            loss.text = self.loss_fns.text_loss(logits, labels)
        return loss
