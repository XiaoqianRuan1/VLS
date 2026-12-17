"""Grid evaluation helpers for VLS inference (subset of the original utils/eval_part.py, only the dense-grid helpers used by vls_pipeline.py)."""
import numpy as np
import torch
import torch.nn.functional as F


colors = [[1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
          [1, 0, 1],
          [0, 1, 1],
          [1, 1, 0]]


@torch.no_grad()
def get_dense_3D_grid(opt, var, N=None):
    batch_size = len(var.idx)
    N = N or opt.eval.vox_res
    range_min, range_max = opt.eval.range
    grid = torch.linspace(range_min, range_max, N+1, device=opt.device)
    points_3D = torch.stack(torch.meshgrid(grid, grid, grid, indexing='ij'), dim=-1) # [N, N, N, 3]
    # actually N+1 instead of N
    points_3D = points_3D.repeat(batch_size, 1, 1, 1, 1) # [B, N, N, N, 3]
    return points_3D


@torch.no_grad()
def compute_level_grid_visual(opt, impl_network, latent_depth, mask, points_3D, images, vis_attn=False, is_eval=False):
    latent_depth = latent_depth.to(torch.float32)
    batch_size = points_3D.shape[0]
    N = points_3D.shape[1]
    assert N == points_3D.shape[2] == points_3D.shape[3]
    assert points_3D.shape[4] == 3
    points_3D = points_3D.view(batch_size, N, N*N, 3)
    occ, attn, visual = [], [], []
    for i in range(N):
        points_slice = points_3D[:, i]
        pred_slice, attn_slice = impl_network(latent_depth, mask, points_slice, is_eval=False)
        occ_slice, visual_slice = pred_slice[:,:,0].squeeze(-1), pred_slice[:,:,1:] # shape for visual embedding is 512
        occ.append(occ_slice)
        attn.append(attn_slice.detach())
        visual.append(visual_slice)
    occ = torch.stack(occ, dim=1).view(batch_size, N, N, N)
    occ = torch.sigmoid(occ)
    visual = torch.stack(visual, dim=1).view(batch_size, N, N, N, 128)
    vis_attn = False
    if vis_attn:
        N_global = 1
        feat_res = opt.H // opt.arch.win_size
        attn = torch.stack(attn, dim=1).view(batch_size, N, N, N, N_global+feat_res**2)
        attn = torch.mean(attn, dim=3)
        attn_global = attn[:,:,:,:N_global].sum(dim=-1, keepdim=True)
        attn_local = attn[:,:,:,N_global:].view(batch_size, N, N, feat_res, feat_res)
        attn_vis = attn_global.unsqueeze(-1) + attn_local
        images_vis = []
        for b in range(batch_size):
            images_vis_sample = []
            for row in range(0, N, 8):
                if row % 16 == 0:
                    col_range = range(0, N//8*8+1, 8)
                else:
                    col_range = range(N//8*8, -1, -8)
                for col in col_range:
                    # [feat_res, feat_res], x is col
                    attn_curr = attn_vis[b, col, row]
                    attn_curr = torch.nn.functional.interpolate(
                        attn_curr.unsqueeze(0).unsqueeze(0), size=(opt.H, opt.W), 
                        mode='bilinear', align_corners=False
                    ).squeeze(0).squeeze(0).cpu().numpy()
                    attn_curr /= attn_curr.max()
                    # [feat_res, feat_res, 3]
                    image_curr = images[b].permute(1, 2, 0).cpu().numpy()
                    # merge the image and the attention
                    images_vis_sample.append(show_att_on_image(image_curr, attn_curr))
            images_vis.append(images_vis_sample)
    return occ, visual, images_vis if vis_attn else None
