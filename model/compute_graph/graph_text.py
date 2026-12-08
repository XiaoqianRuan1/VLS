import torch
import torch.nn as nn

from utils.util import EasyDict as edict
from utils.loss import Loss
from model.shape.implicit import Implicit, DeformImplicit, FixedDeformImplicit, TextImplicit
from model.shape.seen_coord_enc import CoordEncAtt, CoordEncRes
from model.shape.rgb_enc import RGBEncAtt, RGBEncRes
from model.depth.dpt_depth import DPTDepthModel
from utils.util import toggle_grad, interpolate_coordmap, get_child_state_dict
from utils.camera import unproj_depth, valid_norm_fac
from utils.layers import Bottleneck_Conv, Bottleneck_Res
from model.text.model import TextEmbed
import numpy as np
import mcubes
import open3d as o3d
from scipy.interpolate import griddata

import time


from model.depth.base_model import BaseModel
from model.depth.blocks import (
    FeatureFusionBlock,
    FeatureFusionBlock_custom,
    Interpolate,
    _make_encoder,
    forward_vit,
)

def _make_fusion_block(features, use_bn):
    return FeatureFusionBlock_custom(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
    )
    
    
class Depth(BaseModel):
    def __init__(self,
        opt, 
        features=256,
        backbone="vitb_rn50_384",
        readout="project",
        channels_last=False,
        use_bn=False,
    ):
    
        super().__init__()
        self.channels_last = channels_last
        hooks = {
            "vitb_rn50_384": [0, 1, 8, 11],
            "vitb16_384": [2, 5, 8, 11],
            "vitl16_384": [5, 11, 17, 23],
        }

        # Instantiate backbone and reassemble blocks
        self.pretrained, self.scratch = _make_encoder(
            backbone,
            features,
            True, # Set to true of you want to train from scratch, uses ImageNet weights
            groups=1,
            expand=False,
            exportable=False,
            hooks=hooks[backbone],
            use_readout=readout,
        )
        
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)
        
        self.global_encoder = nn.Sequential(
                nn.Conv2d(768, 1024, 1),
                Bottleneck_Conv(1024),
                Bottleneck_Conv(1024),
                nn.AdaptiveAvgPool2d((1,1))
                )
                
        self.fc = nn.Linear(1024, opt.arch.latent_dim)
            
        self.local_encoder = nn.Sequential(
                nn.Conv2d(256, 512, 1),
                Bottleneck_Conv(512),
                Bottleneck_Conv(512),
                nn.Conv2d(512, opt.arch.latent_dim, 1))

    def forward(self, x):
        if self.channels_last == True:
            x.contiguous(memory_format=torch.channels_last)
        
        batch_size = x.shape[0]
        layer_1, layer_2, layer_3, layer_4 = forward_vit(self.pretrained, x)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        path_4 = self.scratch.refinenet4(layer_4_rn)
        
        global_feat = self.global_encoder(layer_4)
        global_feat = self.fc(torch.flatten(global_feat, 1)).unsqueeze(1)
        local_feat = self.local_encoder(path_4).view(batch_size, global_feat.shape[-1], -1)
        local_feat = local_feat.permute(0, 2, 1).contiguous()
        seen_embedding = torch.cat([global_feat, local_feat], dim=1)
        return seen_embedding

class Graph(nn.Module):

    def __init__(self, opt):
        super().__init__()
            
        # define the depth pred model based on omnidata
        self.dpt_depth = Depth(opt, backbone='vitb_rn50_384')
        # load the pretrained depth model
        # when intrinsics need to be predicted we need to load that part as well
        self.load_pretrained_depth(opt)
        if opt.optim.fix_dpt:
            toggle_grad(self.dpt_depth, False)
        
        if opt.arch.rgb.encoder == 'resnet':
            self.rgb_encoder = RGBEncRes(opt)
        elif opt.arch.rgb.encoder == 'transformer':
            self.rgb_encoder = RGBEncAtt(img_size=opt.H, embed_dim=opt.arch.latent_dim, n_blocks=opt.arch.rgb.n_blocks, num_heads=opt.arch.num_heads, win_size=opt.arch.win_size)
        else:
            self.rgb_encoder = None  
        # implicit function
        feat_res = opt.H // opt.arch.win_size
        self.impl_network = TextImplicit(feat_res**2, latent_dim=opt.arch.latent_dim, semantic=self.rgb_encoder is not None, n_channels=opt.arch.impl.n_channels, n_blocks_attn=opt.arch.impl.att_blocks, n_layers_mlp=opt.arch.impl.mlp_layers, num_heads=opt.arch.num_heads, posenc_3D=opt.arch.impl.posenc_3D,mlp_ratio=opt.arch.impl.mlp_ratio, skip_in=opt.arch.impl.skip_in, pos_perlayer=opt.arch.impl.posenc_perlayer)
        self.text_embed = TextEmbed()
        # loss functions
        self.loss_fns = Loss(opt)
            
    def load_pretrained_depth(self, opt):
        if opt.pretrain.depth:
            # loading from our pretrained depth and intr model
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.pretrain.depth))
            checkpoint = torch.load(opt.pretrain.depth, map_location="cuda:{}".format(opt.device))
            self.dpt_depth.load_state_dict(get_child_state_dict(checkpoint["graph"], "dpt_depth"), strict=False)
            # load the intr head
            if opt.device == 0:
                print("loading pretrained intr from {}...".format(opt.pretrain.depth))
        elif opt.arch.depth.pretrained:
            # loading from omnidata weights
            if opt.device == 0:
                print("loading dpt depth from {}...".format(opt.arch.depth.pretrained))
            checkpoint = torch.load(opt.arch.depth.pretrained, map_location="cuda:{}".format(opt.device))
            state_dict = checkpoint['model_state_dict']
            self.dpt_depth.load_state_dict(state_dict)
            
    def get_part_name(self):
        """
        Might modify this function later. 
        Input:
          This function contains the file that we need to read.
        Return:
          part_name: the text embedding for each part
        """
        part_name_file = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/part_names/part_name_embedding.npy"
        part_name = np.load(part_name_file)
        # data = np.load(part_name_file, allow_pickle=True).item()
        # part_name = data["part_name"]
        return part_name

    def forward(self, opt, var, training=False, get_loss=True):
        batch_size = len(var.idx)
        
        # encode the rgb, [B, 3, H, W] -> [B, 1+H/(ws)*W/(ws), C], not used in our final model
        var.latent_semantic = self.rgb_encoder(var.rgb_input_map) if self.rgb_encoder else None

        # predict the depth map and intrinsics
        var.latent_depth = self.dpt_depth(var.rgb_input_map)

        var.pose = var.pose_gt
        var.part_name = self.get_part_name()
        # forward for loss calculation (only during training)
        if 'gt_sample_points' in var and 'gt_sample_sdf' in var:
            with torch.no_grad():
                # get the normalizing fac based on the GT seen surface
                # project the GT depth to 3D points in view-centric frame
                # [B, H*W, 3], in camera coordinates
                seen_points_3D_gt = unproj_depth(opt, var.depth_input_map, var.intr)
                # [B, H*W, 3], [B, 1, H, W] (boolean) -> [B, 3], [B]
                seen_points_mean_gt, seen_points_scale_gt = valid_norm_fac(seen_points_3D_gt, var.mask_input_map > 0.5)
                var.seen_points_gt = (seen_points_3D_gt - seen_points_mean_gt.unsqueeze(1)) / seen_points_scale_gt.unsqueeze(-1).unsqueeze(-1)
                var.seen_points_gt[(var.mask_input_map<=0.5).view(batch_size, -1)] = 0
                
                # transform the GT points accordingly
                # [B, 3, 3]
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
            # [B, N, 1+text_channels], [B, N, 1+feat_res**2], inference the impl_network for 3D loss
            var.pred_sample, attn = self.impl_network(var.latent_depth, var.latent_semantic, var.gt_points_cam)
            var.pred_sample_occ, var.pred_sample_text = var.pred_sample[:,:,0].squeeze(-1), var.pred_sample[:,:,1:]
            var.logits_with_text = self.text_embed.contrastive_text(var.pred_sample_text, var.part_name)
            # var.logits_with_text = self.text_embed(var.pred_sample_text, var.part_name)
        # calculate the loss if needed
        if get_loss: 
            loss = self.compute_loss(opt, var, training)
            return var, loss
        
        return var

    def visualize_pred_gt(self, var):
        points = var.gt_points_cam.squeeze(0).detach().cpu().numpy()
        sdf = var.pred_sample_occ.squeeze(0).detach().cpu().numpy()
        sdf_gt = var.gt_sample_sdf.squeeze(0).detach().cpu().numpy()
        
        mask = np.abs(sdf)<1
        surface_points = points[mask]
        
        mask_gt = np.abs(sdf_gt)<0.003
        surface_points_gt = points[mask_gt]
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(surface_points)
        
        # Optionally color them
        pcd.paint_uniform_color([1, 0, 0])
        
        pcd_gt = o3d.geometry.PointCloud()
        pcd_gt.points = o3d.utility.Vector3dVector(surface_points_gt)
        pcd_gt.paint_uniform_color([0, 1, 0])  
        
        o3d.visualization.draw_geometries([pcd, pcd_gt])

    def generate_mesh(self, var):
        points = var.gt_points_cam.squeeze(0).detach().cpu().numpy()
        sdf = var.pred_sample_occ.squeeze(0).detach().cpu().numpy()
        sdf_gt = var.gt_sample_sdf.squeeze(0).detach().cpu().numpy()
        nx, ny, nz = 128, 128, 128
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        z = np.linspace(-1, 1, nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        grid_coords = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        
        # Interpolate sdf onto grid
        sdf_grid = griddata(points, sdf, grid_coords, method="nearest")
        sdf_grid = sdf_grid.reshape(nx, ny, nz)
        
        # Run marching cubes at iso-surface 0
        verts, faces = mcubes.marching_cubes(sdf_grid, 0.5)
        
        # Interpolate sdf onto grid
        gt_grid = griddata(points, sdf_gt, grid_coords, method="nearest")
        gt_grid = gt_grid.reshape(nx, ny, nz)
        
        # Run marching cubes at iso-surface 0
        gt_verts, gt_faces = mcubes.marching_cubes(gt_grid, 0.0)
        
        # Build Open3D mesh
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.7, 0.7, 0.7])
        
        mesh_gt = o3d.geometry.TriangleMesh()
        mesh_gt.vertices = o3d.utility.Vector3dVector(gt_verts)
        mesh_gt.triangles = o3d.utility.Vector3iVector(gt_faces)
        mesh_gt.compute_vertex_normals()
        mesh_gt.paint_uniform_color([1, 0, 0])
        
        o3d.visualization.draw_geometries([mesh, mesh_gt])
        
    def compute_loss(self, opt, var, training=False):
        loss = edict()
        if opt.loss_weight.depth is not None:
            loss.depth = self.loss_fns.depth_loss(var.depth_pred, var.depth_input_map, var.mask_input_map)
        if opt.loss_weight.intr is not None and training:
            loss.intr = self.loss_fns.intr_loss(var.seen_points, var.seen_points_gt, var.validity_mask)
        if opt.loss_weight.shape is not None and training:
            loss.shape = self.loss_fns.shape_loss(var.pred_sample_occ, var.gt_sample_sdf)
        
        if opt.loss_weight.text is not None and training:
            loss.text = self.loss_fns.text_loss(var.logits_with_text, var.gt_sample_part)
        
        return loss