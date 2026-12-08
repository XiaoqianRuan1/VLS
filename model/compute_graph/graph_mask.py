import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from utils.util import EasyDict as edict
from utils.loss import Loss
from model.shape.implicit import TextFixedDeformImplicit
from model.shape.seen_coord_enc import CoordEncAtt, CoordEncRes
from model.shape.rgb_enc import RGBEncAtt, RGBEncRes
from model.depth.dpt_depth import DPTDepthModel
from utils.util import toggle_grad, interpolate_coordmap, get_child_state_dict
from utils.camera import unproj_depth, valid_norm_fac
from utils.layers import Bottleneck_Conv, Bottleneck_Res
from model.part.transformer import DETR
from model.part.gate_attention import PointPartGateAttention


class Graph(nn.Module):
    """
    Mask-level partonomic reconstruction — unsupervised stage, trains from scratch.

    Architecture: DPT depth → coord encoder → TextFixedDeformImplicit impl_network
                  → DETR part transformer → PointPartGateAttention fuse.

    part_feature [B, N, C] = N part query embeddings predicted by DETR (h_n^part).
    Each of K sample points has a predicted mask probability o_{x,n} over N parts.
    Points strongly assigned to part n are supervised to have visual embeddings
    close to h_n^part:

        L_mask = Σ_x Σ_n  o_{x,n} * || l_x − h_n^part ||²

    where
      l_x       = gt_dict['visual_embeddings']  [B, K, C]  GT CLIP embeddings
      h_n^part  = part_feature[:, n, :]         [B, C]     part query embedding
      o_{x,n}   = softmax_n(h_n^part · h_point_x)  scalar  predicted mask probability (Σ_n=1)
    """

    def __init__(self, opt):
        super().__init__()

        self.intr_feat_channels = 768
        self.num_queries = getattr(opt.arch, "num_queries", 10)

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
                img_size=opt.H,
                embed_dim=opt.arch.latent_dim,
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

        self.part_transformer = DETR(self.num_queries)
        self.fuse = PointPartGateAttention(
            point_dim=128, part_dim=128, hidden_dim=128, score_type="dot"
        )
        self.loss_fns = Loss(opt)

    # ── weight loading ────────────────────────────────────────────────────────

    def load_pretrained_depth(self, opt):
        if opt.pretrain.depth:
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.pretrain.depth))
            checkpoint = torch.load(opt.pretrain.depth, map_location="cuda:{}".format(opt.device))
            self.dpt_depth.load_state_dict(get_child_state_dict(checkpoint["graph"], "dpt_depth"))
            if opt.device == 0:
                print("loading pretrained intr from {}...".format(opt.pretrain.depth))
            self.intr_head.load_state_dict(get_child_state_dict(checkpoint["graph"], "intr_head"))
            self.intr_proj.load_state_dict(get_child_state_dict(checkpoint["graph"], "intr_proj"))
        elif opt.arch.depth.pretrained:
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.arch.depth.pretrained))
            checkpoint = torch.load(opt.arch.depth.pretrained, map_location="cuda:{}".format(opt.device))
            self.dpt_depth.load_state_dict(checkpoint['model_state_dict'])

    # ── intrinsics ────────────────────────────────────────────────────────────

    def intr_param2mtx(self, opt, intr_params):
        batch_size = len(intr_params)
        f = 1.3875
        intr = torch.zeros(3, 3).float().to(intr_params.device).unsqueeze(0).repeat(batch_size, 1, 1)
        intr[:, 2, 2] += 1
        scale_f = torch.pow(4., torch.tanh(intr_params[:, 0]))
        intr[:, 0, 0] += f * opt.W * scale_f
        intr[:, 1, 1] += f * opt.H * scale_f
        shift_cx = torch.tanh(intr_params[:, 1]) * opt.W / 2
        shift_cy = torch.tanh(intr_params[:, 2]) * opt.H / 2
        intr[:, 0, 2] += opt.W / 2 + shift_cx
        intr[:, 1, 2] += opt.H / 2 + shift_cy
        return intr

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, opt, var, training=False, get_loss=True):
        batch_size = len(var.idx)

        var.latent_semantic = self.rgb_encoder(var.rgb_input_map) if self.rgb_encoder else None
        var.depth_pred, intr_feat = self.dpt_depth(var.rgb_input_map, get_feat=True)
        depth_map   = var.depth_pred
        intr_feat   = self.intr_head(intr_feat)
        intr_feat   = self.intr_pool(intr_feat).squeeze(-1).squeeze(-1)
        intr_params = self.intr_proj(intr_feat)
        var.intr_pred = self.intr_param2mtx(opt, intr_params)
        intr_forward  = var.intr_pred
        var.validity_mask = (var.mask_input_map > 0.5).float().view(batch_size, -1)

        seen_points_3D_pred = unproj_depth(opt, depth_map, intr_forward)
        seen_points_mean_pred, seen_points_scale_pred = valid_norm_fac(
            seen_points_3D_pred, var.mask_input_map > 0.5
        )
        var.seen_norm_mean  = seen_points_mean_pred
        var.seen_norm_scale = seen_points_scale_pred
        var.seen_points = (
            (seen_points_3D_pred - seen_points_mean_pred.unsqueeze(1))
            / seen_points_scale_pred.unsqueeze(-1).unsqueeze(-1)
        )
        var.seen_points[(var.mask_input_map <= 0.5).view(batch_size, -1)] = 0
        seen_3D_map = var.seen_points.view(batch_size, opt.H, opt.W, 3).permute(0, 3, 1, 2).contiguous()
        seen_3D_dsp, mask_dsp = interpolate_coordmap(
            seen_3D_map, var.mask_input_map,
            (opt.H // opt.arch.depth.dsp, opt.W // opt.arch.depth.dsp),
        )

        if opt.arch.depth.encoder == 'resnet':
            var.latent_depth = self.coord_encoder(seen_3D_dsp, mask_dsp)
        else:
            var.latent_depth = self.coord_encoder(
                seen_3D_dsp.permute(0, 2, 3, 1).contiguous(), mask_dsp.squeeze(1) > 0.5
            )

        var.pose = var.pose_gt

        if 'gt_sample_points' in var and 'gt_sample_sdf' in var:
            with torch.no_grad():
                seen_points_3D_gt = unproj_depth(opt, var.depth_input_map, var.intr)
                seen_points_mean_gt, seen_points_scale_gt = valid_norm_fac(
                    seen_points_3D_gt, var.mask_input_map > 0.5
                )
                var.seen_points_gt = (
                    (seen_points_3D_gt - seen_points_mean_gt.unsqueeze(1))
                    / seen_points_scale_gt.unsqueeze(-1).unsqueeze(-1)
                )
                var.seen_points_gt[(var.mask_input_map <= 0.5).view(batch_size, -1)] = 0

                R_gt = var.pose_gt[:, :, :3]
                T_gt = var.pose_gt[:, :, 3:]
                gt_sample_points_transposed = var.gt_sample_points.permute(0, 2, 1).contiguous()
                gt_sample_points_cam = (
                    R_gt @ gt_sample_points_transposed + T_gt
                ).permute(0, 2, 1).contiguous()
                var.gt_points = gt_sample_points_cam
                var.gt_points_cam = (
                    (gt_sample_points_cam - seen_points_mean_gt.unsqueeze(1))
                    / seen_points_scale_gt.unsqueeze(-1).unsqueeze(-1)
                )
                close_surf_idx = torch.topk(
                    var.gt_sample_sdf.abs(), k=100, dim=1, largest=False
                )[1].unsqueeze(-1).repeat(1, 1, 3)
                var.gt_surf_points = torch.gather(var.gt_points_cam, dim=1, index=close_surf_idx)

            # impl_network: [B, N, 1+128]
            var.pred_sample, attn = self.impl_network(
                var.latent_depth, var.mask_input_map > 0.5, var.gt_points_cam, var.gt_points
            )
            var.pred_sample_occ, var.pred_sample_point = (
                var.pred_sample[:, :, 0],   # [B, K]
                var.pred_sample[:, :, 1:],  # [B, K, 128]
            )

            # DETR: predict N centroids from depth features  [B, N, 128]
            var.part_feature = self.part_transformer(var.latent_depth)          # [B, N, 256]
            var.part_feature = F.avg_pool1d(var.part_feature, kernel_size=2, stride=2)  # [B, N, 128]

            # o_{x,n} = Softmax_n(h_n^part · h_point_x)  — each point assigned to exactly one part
            # [B, K, 128] x [B, N, 128] -> [B, K, N]
            var.pred_sample_mask = self.fuse(
                var.pred_sample_point, var.part_feature, normalize="softmax"
            )

            # Eikonal: subsample K→2048, compute ∂SDF/∂x, penalise ||∇||≠1
            # latent_depth detached so eikonal only regularises impl_network weights
            if training and getattr(opt.loss_weight, "eikonal", None) is not None:
                n_eik = min(2048, var.gt_points_cam.shape[1])
                eik_idx = torch.randperm(
                    var.gt_points_cam.shape[1], device=var.gt_points_cam.device
                )[:n_eik]
                gt_pts_eik = var.gt_points_cam[:, eik_idx].detach().requires_grad_(True)
                pred_eik, _ = self.impl_network(
                    var.latent_depth.detach(), var.mask_input_map > 0.5,
                    gt_pts_eik, var.gt_points[:, eik_idx],
                )
                var.sdf_grad = torch.autograd.grad(
                    pred_eik[:, :, 0], gt_pts_eik,
                    grad_outputs=torch.ones_like(pred_eik[:, :, 0]),
                    create_graph=True,
                )[0]  # [B, n_eik, 3]

        if get_loss:
            loss = self.compute_loss(opt, var, training)
            return var, loss

        return var

    # ── losses ────────────────────────────────────────────────────────────────

    def compute_loss(self, opt, var, training=False):
        loss = edict()
        if opt.loss_weight.depth is not None:
            loss.depth = self.loss_fns.depth_loss(
                var.depth_pred, var.depth_input_map, var.mask_input_map
            )
        if opt.loss_weight.intr is not None and training:
            loss.intr = self.loss_fns.intr_loss(
                var.seen_points, var.seen_points_gt, var.validity_mask
            )
        if opt.loss_weight.shape is not None and training:
            loss.shape = self.loss_fns.shape_loss(var.pred_sample_occ, var.gt_sample_sdf)
        if getattr(opt.loss_weight, "mask_embed", None) is not None and training:
            if 'gt_sample_visual' in var:
                loss.mask_embed = self.loss_fns.mask_embed_loss(
                    var.pred_sample_mask,
                    var.gt_sample_visual,
                    var.part_feature,
                )
            else:
                loss.mask_embed = torch.tensor(
                    0.0, device=var.depth_pred.device, requires_grad=True
                )
        if getattr(opt.loss_weight, "eikonal", None) is not None and training:
            if hasattr(var, 'sdf_grad'):
                loss.eikonal = self.loss_fns.eikonal_loss(var.sdf_grad)
            else:
                loss.eikonal = torch.tensor(
                    0.0, device=var.depth_pred.device, requires_grad=True
                )
        return loss
