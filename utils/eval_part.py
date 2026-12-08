import numpy as np
import torch
import threading
import mcubes
import trimesh
from external.chamfer3D.dist_chamfer_3D import chamfer_3DDist
from utils.util_vis import show_att_on_image
from utils.camera import get_rotation_sphere
import matplotlib.pyplot as plt
import clip
import torch.nn.functional as F
from scipy.spatial import cKDTree
import open3d as o3d
import os

from model.segment.PointCLIP.extractor import Extractor 
from model.segment.PointCLIP.clip import clip
import torch.nn.functional as F

# Have a dictionary for {cate: [parts]}
cat2part = {'airplane': ['body','wing','tail','engine or frame'], 
            'bag': ['handle','body'], 
            'cap': ['panels or crown','visor or peak'], 
            'car': ['roof','hood','wheel or tire','body'],
            'chair': ['back','seat pad','leg','armrest'], 
            'earphone': ['earcup','headband','data wire'], 
            'guitar': ['head or tuners','neck','body'], 
            'knife': ['blade', 'handle'], 
            'lamp': ['leg or wire','lampshade'], 
            'laptop': ['keyboard','screen or monitor'], 
            'motorbike': ['gas tank','seat','wheel','handles or handlebars','light','engine or frame'], 
            'mug': ['handle', 'cup'], 
            'pistol': ['barrel', 'handle', 'trigger and guard'], 
            'rocket': ['body','fin','nose cone'], 
            'skateboard': ['wheel','deck','belt for foot'], 
            'table': ['desktop','leg or support','drawer']}

index_start = {
          'Airplane': 0,
          'Bag': 4,
          'Cap': 6,
          'Car': 8,
          'Chair': 12,
          'Earphone': 16,
          'Guitar': 19,
          'Knife': 22,
          'Lamp': 24,
          'Laptop': 28,
          'Motorbike': 30,
          'Mug': 36,
          'Pistol': 38,
          'Rocket': 41,
          'Skateboard': 44,
          'Table': 47}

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
    print(points_3D.shape)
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

@torch.no_grad()
def standardize_pc(pc):
    assert len(pc.shape) == 3
    pc_mean = pc.mean(dim=1, keepdim=True) 
    pc_zmean = pc - pc_mean
    origin_distance = (pc_zmean**2).sum(dim=2, keepdim=True).sqrt()
    scale = torch.sqrt(torch.sum(origin_distance**2, dim=1, keepdim=True) / pc.shape[1])
    pc_standardized = pc_zmean / (scale * 2)
    return pc_standardized

@torch.no_grad()
def normalize_pc(pc):
    """Match ZeroShape eval_3D.py: center by point mean, scale by max(X-range, Y-range)."""
    assert len(pc.shape) == 3
    pc_mean = pc.mean(dim=1, keepdim=True)
    pc_zmean = pc - pc_mean
    length_x = pc_zmean[:, :, 0].max(dim=-1)[0] - pc_zmean[:, :, 0].min(dim=-1)[0]
    length_y = pc_zmean[:, :, 1].max(dim=-1)[0] - pc_zmean[:, :, 1].min(dim=-1)[0]
    length_max = torch.stack([length_x, length_y], dim=-1).max(dim=-1)[0].unsqueeze(-1).unsqueeze(-1)
    pc_normalized = pc_zmean / (length_max + 1.e-7)
    return pc_normalized


@torch.no_grad()
def eval_metrics_default(opt, var, impl_network, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, level_text, attn_vis = compute_level_grid_visual(impl_network, var.latent_depth, var.mask_input_map>0.5, points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    # level_grids: a list of length B, each is [N, N, N]
    *level_grids, = level_vox.cpu().numpy()
    *level_grids_text, = level_text.cpu().numpy()
    meshes, pointclouds, pointclouds_labels = convert_to_explicit(opt, level_grids, level_grids_text, isoval=0.5, to_pointcloud=True)
    var.mesh_pred = meshes# colorize_mesh(opt, var.volumes, meshes) if vis_only else meshes
    var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)
    var.dpc_pred_labels = torch.tensor(pointclouds_labels, dtype=torch.float32, device=opt.device)

    # transform the gt to view-centered frame
    R_gt = var.pose_gt[..., :3]
    var.dpc.points = (R_gt @ var.dpc.points.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
    if opt.data.dataset_test == 'pix3d':
        var.dpc.points[:, :, :2] *= -1

    var.dpc_pred = normalize_pc(var.dpc_pred)
    var.dpc.points = normalize_pc(var.dpc.points)

    if vis_only: return
    if opt.eval.icp:
        var.dpc_pred = ICP(opt, var.dpc_pred, var.dpc.points)
    dist_acc, dist_comp, _, _ = chamfer_distance(opt, X1=var.dpc_pred, X2=var.dpc.points)
    var.f_score = compute_fscore(dist_acc, dist_comp, opt.eval.f_thresholds)   # [B, n_threshold]
    # dist_acc: [B, n_points_pred]
    # dist_comp: [B, n_points_gt]
    assert dist_acc.shape[1] == opt.eval.num_points
    var.cd_acc = dist_acc.mean(dim=1)
    var.cd_comp = dist_comp.mean(dim=1)
    return dist_acc.mean(), dist_comp.mean()


def brute_force_search_part(pc_pred, pc_gt, label_pred, label_gt, f_thresholds=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2], device="cuda"):
    """
    Advanced version for brute force search based on part labels. 
    """
    pc_pred = pc_pred.to(device).unsqueeze(0).float()
    pc_gt = pc_gt.to(device).unsqueeze(0).float().contiguous()
    pc_gt = normalize_pc(pc_gt)
    # brute force evaluation
    # get the best CD by iterating over the pose
    best_cd = np.inf
    rotations = get_rotation_sphere(azim_sample=24, elev_sample=24, roll_sample=12, scales=[1.0])
    batch_size = 24
    # process the pointcloud in batches
    for i in range(0, len(rotations), batch_size):
        rotation_batch = rotations[i:i+batch_size].to(device)
        pc_pred_rotated = (rotation_batch @ pc_pred.repeat(rotation_batch.shape[0], 1, 1).permute(0, 2, 1)).permute(0, 2, 1)
        pc_pred_rotated = normalize_pc(pc_pred_rotated).contiguous()
        acc, comp, _, _ = chamfer_distance(None, pc_pred_rotated, pc_gt.repeat(rotation_batch.shape[0], 1, 1).contiguous())
        # acc, comp = part_chamfer_distance(None, pc_pred_rotated, pc_gt.repeat(rotation_batch.shape[0], 1, 1).contiguous(), label_pred, label_gt)
        f_score = compute_fscore(acc, comp, f_thresholds)
        acc, comp = acc.mean(dim=1), comp.mean(dim=1)
        cd = (acc + comp) / 2
        # save the best cd
        for j in range(len(cd)):
            if cd[j] < best_cd:
                best_pc_pred = pc_pred_rotated[j].clone()
                best_acc = acc[j]
                best_comp = comp[j]
                best_cd = cd[j]
                best_fscore = f_score[j]
                best_rotation = rotation_batch[j].clone()
                best_pc_labels = label_pred[j].clone()
    return best_acc, best_comp, best_fscore, best_pc_pred, pc_gt, best_pc_labels, label_gt


def brute_force_search(pc_pred, pc_gt, f_thresholds=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2], device="cuda"):
    pc_pred = pc_pred.to(device).unsqueeze(0).float()
    pc_gt = pc_gt.to(device).unsqueeze(0).float().contiguous()
    pc_gt = normalize_pc(pc_gt)
    
    # brute force evaluation
    # get the best CD by iterating over the pose
    best_cd = np.inf
    rotations = get_rotation_sphere(azim_sample=24, elev_sample=24, roll_sample=12, scales=[1.0])
    batch_size = 24
    
    # process the pointcloud in batches
    for i in range(0, len(rotations), batch_size):
        rotation_batch = rotations[i:i+batch_size].to(device)
        pc_pred_rotated = (rotation_batch @ pc_pred.repeat(rotation_batch.shape[0], 1, 1).permute(0, 2, 1)).permute(0, 2, 1)
        pc_pred_rotated = normalize_pc(pc_pred_rotated).contiguous()
        acc, comp, _, _ = chamfer_distance(None, pc_pred_rotated, pc_gt.repeat(rotation_batch.shape[0], 1, 1).contiguous())
        f_score = compute_fscore(acc, comp, f_thresholds)
        acc, comp = acc.mean(dim=1), comp.mean(dim=1)
        cd = (acc + comp) / 2
        # save the best cd
        for j in range(len(cd)):
            if cd[j] < best_cd:
                best_pc_pred = pc_pred_rotated[j].clone()
                best_acc = acc[j]
                best_comp = comp[j]
                best_cd = cd[j]
                best_fscore = f_score[j]
                best_rotation = rotation_batch[j].clone()

    return best_acc, best_comp, best_fscore, best_pc_pred, pc_gt

def load_part_names(opt, category):
    """
    Avoid to modify the original code, we define the part file within the code. 
    """
    if opt.data.dataset_test == "partnet":
        part_file = "/work/hdd/bfrb/xruan3/OVP3R/part_dict.npy"
        part_names = np.load(part_file, allow_pickle=True).item()
        part_list = part_names[category[0]]
    else:
        print(category)
        part_names = cat2part[category[0]]
        part_list = []
        # part_list = part_names[category[0]]
        for part_name in part_names:
            part = part_name + " of " + category[0]
            part_list.append(part)
    return part_list

def eval_metrics_BF_part_by_category(opt, var, impl_network, vis_only=False):
    category = var.category
    assert len(category) == 1
    category = category[0]
    # part_name = cat2part[category]
    part_names = load_partnet_names(opt, category)
    part_list = []
    parts_list = []
    
    for part_name in part_names:
        part, cate = part_name.split(" of ")[0], part_name.split(" of ")[-1]
        parts_list.append(part)
        if not part == "other" or not part == "outlier":
            part_list.append(part_name)
    
    gt_labels = var.dpc.label[0].detach().cpu().numpy()
    test_part_names = np.array(part_names) 
    
    model, _ = clip.load("ViT-B/16")
    prompts = torch.cat([clip.tokenize(text) for text in part_list]).cuda() 
    with torch.no_grad():
        text_features = model.encode_text(prompts)
    text_features = F.avg_pool1d(text_features, kernel_size=4, stride=4)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    var.cd_acc, var.cd_comp, var.part_iou, var.part_cd = eval_metrics_BF_part(opt, var, impl_network, text_features, parts_list, vis_only=False)
    return var.cd_acc, var.cd_comp, var.part_iou, var.part_cd
    


def eval_metrics_BF_part(opt, var, impl_network, text_embeddings, parts_list, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, level_text, attn_vis = compute_level_grid_visual(opt, impl_network, var.latent_depth, var.mask_input_map>0.5, points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    # level_grids: a list of length B, each is [N, N, N]
    *level_grids, = level_vox.cpu().numpy()
    *level_grids_text, = level_text.cpu().numpy()
    meshes, pointclouds, pointclouds_labels = convert_to_explicit_visual(opt, level_grids, level_grids_text, text_embeddings, isoval=0.5, to_pointcloud=True)
    var.mesh_pred = meshes
    var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)
    var.dpc_pred_labels = torch.tensor(pointclouds_labels, dtype=torch.int32, device=opt.device)

    # transform the gt to view-centered frame
    R_gt = var.pose_gt[..., :3]
    var.dpc.points = (R_gt @ var.dpc.points.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
    if opt.data.dataset_test == 'pix3d':
        var.dpc.points[:, :, :2] *= -1
    
    if vis_only: return
    # perform per-sample alignment
    cd_acc, cd_comp, f_score = [], [], []
    part_iou, part_cd = [], []
    for i in range(batch_size):
        best_acc, best_comp, best_fscore, best_pred, best_gt, best_pred_label, best_gt_label = \
            brute_force_search_part(var.dpc_pred[i], var.dpc.points[i], var.dpc_pred_labels[i], var.dpc.label[i], opt.eval.f_thresholds, opt.device)
        # rotate the prediction
        var.dpc_pred[i] = best_pred.clone()
        var.dpc.points[i] = best_gt.clone()
        # var.dpc_pred_labels[i] = best_pred_label.clone()
        var.dpc.label[i] = best_gt_label.clone()
        parts_list = load_part_names(opt, var.category[i])
        _, mean_iou = part_shape_iou(best_pred, best_gt, var.dpc_pred_labels[i], best_gt_label, parts_list)
        cd = part_chamfer_distance(best_pred, best_gt, var.dpc_pred_labels[i], best_gt_label, parts_list)
        part_iou.append(torch.tensor(mean_iou))
        part_cd.append(cd)
        cd_acc.append(best_acc)
        cd_comp.append(best_comp)
        f_score.append(best_fscore)
    var.cd_acc = torch.stack(cd_acc, dim=0)
    var.cd_comp = torch.stack(cd_comp, dim=0)
    var.f_score = torch.stack(f_score, dim=0)
    var.part_iou = torch.stack(part_iou, dim=0)
    var.part_cd = torch.stack(part_cd, dim=0)
    return var.cd_acc.mean(), var.cd_comp.mean(), var.part_iou.mean(), var.part_cd.mean()

def eval_metrics(opt, var, impl_network, vis_only=False):
    if opt.eval.brute_force:
        return eval_metrics_BF_part_by_category(opt, var, impl_network, vis_only)
    else:
        # return eval_metrics_default_part(opt, var, impl_network, vis_only)
        return eval_metrics_default_visual_by_category(opt, var, impl_network, vis_only)

def compute_fscore(dist1, dist2, thresholds=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2]):
    """
    Calculates the F-score between two point clouds with the corresponding threshold value.
    :param dist1: Batch, N-Points
    :param dist2: Batch, N-Points
    :param th: float
    :return: fscores
    """
    fscores = []
    for threshold in thresholds:
        precision = torch.mean((dist1 < threshold).float(), dim=1)  # [B, ]
        recall = torch.mean((dist2 < threshold).float(), dim=1)
        fscore = 2 * precision * recall / (precision + recall)
        fscore[torch.isnan(fscore)] = 0
        fscores.append(fscore)
    fscores = torch.stack(fscores, dim=1)
    return fscores

def convert_to_explicit_part(opt, level_grids, level_grids_text, isoval=0., to_pointcloud=False):
    N = len(level_grids)
    meshes = [None]*N
    pointclouds = [None]*N if to_pointcloud else None
    pointclouds_labels = [None]*N if to_pointcloud else None
    threads = [threading.Thread(target=convert_to_explicit_worker_part,
                                args=(opt, i, level_grids[i], level_grids_text[i], isoval, meshes),
                                kwargs=dict(
                                    pointclouds=pointclouds,
                                    pointclouds_labels=pointclouds_labels),
                                daemon=False) for i in range(N)]
    for t in threads: t.start()
    for t in threads: t.join()
    if to_pointcloud:
        pointclouds = np.stack(pointclouds, axis=0)
        pointclouds_labels = np.stack(pointclouds_labels, axis=0)
        return meshes, pointclouds, pointclouds_labels
    else: return meshes

def part_id_to_rgb_plt(part_id):
    """
    deterministic color per part
    """
    if part_id < 0:
        return [0.0, 0.0, 0.0]
    cmap = plt.get_cmap("tab20")
    return cmap(int(part_id) % 20)[:3]  # already in [0, 1]

def part_id_to_rgb(part_id):
    return colors[part_id]


def convert_to_explicit_worker_part(opt, i, level_vox_i, level_text_i, isoval, meshes, pointclouds=None, pointclouds_labels=None):
    # use marching cubes to convert implicit surface to mesh
    vertices, faces = mcubes.marching_cubes(level_vox_i, isovalue=isoval)
    assert(level_vox_i.shape[0]==level_vox_i.shape[1]==level_vox_i.shape[2])
    S = level_vox_i.shape[0]
    range_min, range_max = opt.eval.range
    # marching cubes treat every cube as unit length
    vertices = vertices/S*(range_max-range_min)+range_min
    voxel_coords = (vertices - range_min) / (range_max - range_min) * S
    voxel_coords = np.clip(voxel_coords, 0, S-1).astype(np.int32)
    vertex_labels = level_text_i[
      voxel_coords[:, 0],
      voxel_coords[:, 1],
      voxel_coords[:, 2]]
    vertex_colors = np.array([part_id_to_rgb(pid) for pid in vertex_labels], dtype=np.float32) 
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.visual.vertex_colors = (vertex_colors * 255).astype(np.int8)
    meshes[i] = mesh
    if pointclouds is not None:
        # randomly sample on mesh to get uniform dense point cloud
        if len(mesh.triangles)!=0:
            # points = mesh.sample(opt.eval.num_points)
            points, point_labels = sample_with_labels(mesh, vertex_labels, opt)
            # if pointclouds_labels is not None:
            #     pointclouds_labels[i] = point_labels
        else: 
            points = np.zeros([opt.eval.num_points, 3])
            point_labels = np.zeros([opt.eval.num_points, 50])
        pointclouds[i] = points
        pointclouds_labels[i] = point_labels

def sample_with_labels(mesh, vertex_labels, opt):
    points, face_ids = mesh.sample(opt.eval.num_points, return_index=True)
    tri_vertices = mesh.faces[face_ids]
    point_labels = vertex_labels[tri_vertices[:,0]]
    return points, point_labels


def chamfer_distance(opt, X1, X2):
    assert(X1.shape[2]==3)
    Chamfer_3D = chamfer_3DDist().to(X1.device)
    dist_1, dist_2, idx_1, idx_2 = Chamfer_3D(X1, X2)
    return dist_1.sqrt(), dist_2.sqrt(), idx_1, idx_2


def eval_metrics_default_visual(opt, var, impl_network, vis_only=False):
    """
    Args:
      This pipeline is to do part evaluation based on the ShapeNetPart dataset.
      This code for all parts of all categories
    """
    part_name_file = "/work/hdd/bfrb/xruan3/OVP3R/ShapeNetPart/part_name/shapenet_part.npy"
    data = np.load(part_name_file, allow_pickle=True).item()
    part_idx = data["part_idx"]
    part_name = data["part_name"]
    model, _ = clip.load("ViT-B/16")
    prompts = torch.cat([clip.tokenize(text) for text in part_name]).cuda() 
    with torch.no_grad():
        text_features = model.encode_text(prompts)
    text_features = F.avg_pool1d(text_features, kernel_size=4, stride=4)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    iou_dict, mean_iou = eval_metrics_default_part_iou(opt, var, impl_network, text_features, vis_only=False)
    return iou_dict, mean_iou

def load_partnet_names(opt, category):
    if opt.data.dataset_test == "partnet":
        part_file = "/work/hdd/bfrb/xruan3/OVP3R/part_dict.npy"
        part_names = np.load(part_file, allow_pickle=True).item()
        part_list = part_names[category[0]]
    else:
        print(category)
        part_names = cat2part[category[0]]
        part_list = []
        # part_list = part_names[category[0]]
        for part_name in part_names:
            part = part_name + " of " + category[0]
            part_list.append(part)
    return part_list

def eval_metrics_default_visual_by_category(opt, var, impl_network, vis_only=False):
    """
    Args:
      This pipeline is to do part evaluation based on the ShapeNetPart dataset.
      This code is for parts across the defined category
    """
    category = var.category
    assert len(category) == 1
    category = category[0]
    # part_name = cat2part[category]
    part_names = load_partnet_names(opt, category)
    part_list = []
    parts_list = []
    
    for part_name in part_names:
        part, cate = part_name.split(" of ")[0], part_name.split(" of ")[-1]
        parts_list.append(part)
        if not part == "other" or not part == "outlier":
            part_list.append(part_name)
    
    model, _ = clip.load("ViT-B/16")
    prompts = torch.cat([clip.tokenize(text) for text in part_list]).cuda() 
    with torch.no_grad():
        text_features = model.encode_text(prompts)
    text_features = F.avg_pool1d(text_features, kernel_size=4, stride=4)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    iou_dict, mean_iou = eval_metrics_default_part(opt, var, impl_network, text_features, part_list, vis_only=False)
    return iou_dict, mean_iou
    

def eval_metrics_default_part_iou(opt, var, impl_network, text_embeddings, parts_list, vis_only=False):
    """
    Args: 
      Evaluation ShapeNetPart dataset. 
    Inputs:
      text_embeddings: This is generated by CLIP Text Encoder.
    """
    points_3D = get_dense_3D_grid(opt, var)
    batch_size = points_3D.shape[0]
    level_vox, level_visual, attn_vis = compute_level_grid_visual(opt, impl_network, var.latent_depth, var.mask_input_map>0.5, points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    *level_grids, = level_vox.cpu().numpy()
    *level_grids_visual, = level_visual.cpu().numpy()
    meshes, pointclouds, pointclouds_labels = convert_to_explicit_visual(opt, level_grids, level_grids_visual, text_embeddings, isoval=0.5, to_pointcloud=True)
    var.mesh_pred = meshes
    var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)
    var.dpc_pred_labels = torch.tensor(pointclouds_labels, dtype=torch.float32, device=opt.device)
    R_gt = var.pose_gt[..., :3]
    var.dpc.points = (R_gt @ var.dpc.points.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
    if opt.data.dataset_test == 'pix3d':
        var.dpc.points[:, :, :2] *= -1

    var.dpc_pred = normalize_pc(var.dpc_pred)
    var.dpc.points = normalize_pc(var.dpc.points)

    # compare_pred_gt(var)
    
    if vis_only: return
    if opt.eval.icp:
        var.dpc_pred = ICP(opt, var.dpc_pred, var.dpc.points)
    # Compute the 3D IoU based on parts
    iou_dict, mean_iou = part_shape_iou(pred_points=var.dpc_pred, gt_points=var.dpc.points, pred_labels=var.dpc_pred_labels, gt_labels=var.dpc.label, parts_list=parts_list, res=64)
    save_meshes(var, mean_iou)
    return iou_dict, mean_iou


def save_meshes(var, mean_iou):
    assert len(var.mesh_pred) == 1
    mesh_test = var.mesh_pred[0]
    if mean_iou > 0.85 and mean_iou < 1.0:
        folder = os.path.join("results", str(var.category[0]))
        if not os.path.exists(folder): os.makedirs(folder)
        fname = os.path.join(folder, str(var.obj[0])+"_"+str(var.id[0])+".ply")
        mesh_test.export(fname)
        print(fname)


def compare_pred_gt(var):
    colors = [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
          [1, 0, 1],
          [1, 1, 0],
          [0, 1, 1],
          ]

    preds = var.dpc_pred[0].detach().cpu().numpy()
    pred_labels = var.dpc_pred_labels[0].detach().cpu().numpy().astype(int).reshape(-1)
    gt = var.dpc.points[0].detach().cpu().numpy()
    gt_labels = var.dpc.label[0].detach().cpu().numpy().astype(int).reshape(-1)
    print(gt_labels)
    
    
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(preds)
    # pcd1.paint_uniform_color([1, 0, 0])
    colors = np.array(colors, dtype=np.float64)
    pred_colors = colors[pred_labels]
    pcd1.colors = o3d.utility.Vector3dVector(pred_colors)
    
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(gt)
    # pcd2.paint_uniform_color([0, 1, 0])
    gt_colors = colors[gt_labels]
    pcd2.colors = o3d.utility.Vector3dVector(gt_colors)
    
    o3d.visualization.draw_geometries([pcd1, pcd2])
    # o3d.visualization.draw_geometries([pcd1])


def convert_to_explicit_visual(opt, level_grids, level_grids_visual, text_embeddings, isoval=0., to_pointcloud=False):
    N = len(level_grids)
    meshes = [None]*N
    pointclouds = [None]*N if to_pointcloud else None
    pointclouds_labels = [None]*N if to_pointcloud else None
    threads = [threading.Thread(target=convert_to_explicit_worker_visual,
                                args=(opt, i, level_grids[i], level_grids_visual[i], text_embeddings, isoval, meshes),
                                kwargs=dict(
                                  pointclouds=pointclouds,
                                  pointclouds_labels=pointclouds_labels),
                                  daemon=False) for i in range(N)]
    for t in threads: t.start()
    for t in threads: t.join()
    if to_pointcloud:
        pointclouds = np.stack(pointclouds, axis=0)
        pointclouds_labels = np.stack(pointclouds_labels, axis=0)
        return meshes, pointclouds, pointclouds_labels
    else: return meshes


def convert_to_explicit_worker_visual(opt, i, level_vox_i, level_visual_i, text_embeddings, isoval, meshes, pointclouds=None, pointclouds_labels=None):
    """
    Args: 
      Based on the prediction, we would hava a visual embedding. Then we would make a dot product based on the provided visual embedding and our provided text embeddings to make their predictions. 
    Inputs:
      level_vox_i: the SDF prediction
      level_visual_i: the visual embedding
      text_embeddings: the text embeddings based on all part names
    Outputs:
      mesh
      pointcloud
      pointcloud_labels: the final predicted pointcloud with their part id ....
    """
    vertices, faces = mcubes.marching_cubes(level_vox_i, isovalue=isoval)
    assert(level_vox_i.shape[0]==level_vox_i.shape[1]==level_vox_i.shape[2])
    S = level_vox_i.shape[0]
    range_min, range_max = opt.eval.range
    vertices = vertices/S*(range_max-range_min)+range_min
    voxel_coords = (vertices - range_min) / (range_max - range_min) * S
    voxel_coords = np.clip(voxel_coords, 0, S-1).astype(np.int32)
    voxel_embeds = level_visual_i[
        voxel_coords[:,0],
        voxel_coords[:,1],
        voxel_coords[:,2]]
    logits = np.matmul(voxel_embeds, text_embeddings.T.cpu().numpy())
    vertex_labels = np.argmax(logits, axis=-1)
    print("Predicted vertex labels:", vertex_labels)
    vertex_colors = np.array([part_id_to_rgb(pid) for pid in vertex_labels], dtype=np.float32)
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.visual.vertex_colors = (vertex_colors * 255).astype(np.uint8)
    meshes[i] = mesh
    if pointclouds is not None:
        if len(mesh.triangles)!=0:
            points, point_labels = sample_with_labels(mesh, vertex_labels, opt)
        else:
            points = np.zeros([opt.eval.num_points, 3])
            point_labels = np.zeros([opt.eval.num_points, 50])  
        pointclouds[i] = points
        pointclouds_labels[i] = point_labels      


def part_shape_iou(pred_points, gt_points, pred_labels, gt_labels, parts_list):
    """
    Args:
      pred_points: [N, 3] numpy array of predicted points
      gt_points: [N, 3] numpy array of ground-truth points
      pred_labels: [N] numpy array of predicted part indices
      gt_labels: [N] numpy array of ground-truth part indices
      parts_list: the list of part names of each category
    Returns:
      iou_dict: dict of {part_id: IoU}, including only parts in GT or prediction
      mean_iou: average over present parts
    """
    pred_points = pred_points.squeeze(0).detach().cpu().numpy()
    gt_points = gt_points.squeeze(0).detach().cpu().numpy()
    gt_labels = gt_labels.squeeze(0).detach().cpu().numpy()
    pred_labels = pred_labels.squeeze(0).detach().cpu().numpy()
    ignore_names = ["other", "outlier"]
    ignore_parts = {i for i, name in enumerate(parts_list) if name.lower() in ignore_names}
    
    tree = cKDTree(pred_points)
    # Find the nearest predicted points for each GT points
    dists, nn_idx = tree.query(gt_points, k=1)
    print(pred_labels)
    assigned_pred_labels = pred_labels[nn_idx]
    
    # Mask out ignored GT points
    valid_mask = ~np.isin(gt_labels, list(ignore_parts))
    gt_labels = gt_labels[valid_mask]
    assigned_pred_labels = assigned_pred_labels[valid_mask]
    
    # compute IoU for each part in union of GT and pred
    part_ids = np.unique(gt_labels)
    iou_dict = {}
    for pid in part_ids:
        gt_mask = (gt_labels == pid)
        pred_mask = (assigned_pred_labels == pid)
        inter = np.logical_and(gt_mask, pred_mask).sum()
        union = np.logical_or(gt_mask, pred_mask).sum()
        iou = inter / union if union > 0 else 0.0
        iou_dict[int(pid)] = iou
    mean_iou = np.mean(list(iou_dict.values()))
    return iou_dict, mean_iou
    
    
def part_chamfer_distance(X1, X2, label1, label2, part_list):
    """
    The advanced version of chamfer distance by adding the comparision of part labels. 
    Input:
      X1: point cloud prediction
      X2: point cloud ground truth
      label1: part label prediction
      label2: part label ground truth
    Return:
      chamfer_part1, chamfer_part2
    """
    chamfer_distance_part1 = 0
    chamfer_distance_part2 = 0
    valid_number = 0
    chamfer_distance_per_part = {}
    ignore_names = ["other", "outlier"]
    ignore_parts = {i for i, name in enumerate(part_list) if name.lower() in ignore_names}
    valid_mask = ~np.isin(label2.detach().cpu().numpy(), list(ignore_parts))
    gt_labels = label2[valid_mask]
    label1 = label1[valid_mask]
    
    # compute IoU for each part in union of GT and pred
    unique_label2 = torch.unique(torch.tensor(gt_labels), dim=0)
    chamfer_dist1 = 0
    chamfer_dist2 = 0
    N = len(unique_label2)
    unique_label1 = torch.unique(label1, dim=0)
    # unique_label1 = torch.unique(label1[index].view(-1), dim=0)
    for i, label in enumerate(unique_label2):
        equal1 = (label1==label)
        equal2 = (label2==label)
        point1 = X1[equal1,:].view(-1,3).unsqueeze(0)
        point2 = X2[:, equal2,:].view(-1,3).unsqueeze(0)
        print(point1.shape)
        if point2.shape[1] > 0:
            valid_number += 1
        if point2.shape[1] > 0 and point1.shape[1] > 0:
            Chamfer_3D = chamfer_3DDist().to(point1.device)
            dist1, dist2, _, _ = Chamfer_3D(point1, point2)
            chamfer_dist1 += dist1.sqrt().mean()
            chamfer_dist2 += dist2.sqrt().mean()
            print(dist1.sqrt().mean())
            print(dist2.sqrt().mean())
    chamfer_distance_part1 += chamfer_dist1
    chamfer_distance_part2 += chamfer_dist2
    if valid_number == 0:
        return torch.Tensor(100), torch.Tensor(100)    
    chamfer_distance_part1 /= N
    chamfer_distance_part2 /= N
    chamfer_distance = (chamfer_distance_part1 + chamfer_distance_part2)/2.0
    return chamfer_distance
    
def extract_feature_maps(opt, var, part_list):
    model, _ = clip.load("ViT-B/16")
    model.to("cuda")
    segmentor = Extractor(model)
    segmentor = segmentor.to("cuda")
    segmentor.eval()
    
    with torch.no_grad():
        is_seen, point_loc_in_img, feat = segmentor(var.dpc_pred)
        feat = feat.reshape(-1, 10, 196, 512)
        mesh = part_inference(opt, model, feat, is_seen, point_loc_in_img, var.dpc_pred, var.mesh_pred, part_list)
    return mesh
        
    
def part_inference(opt, model, test_feat, test_ifseen, test_pointloc, pred_points, mesh, part_lists):
    print(part_lists)
    prompts = torch.cat([clip.tokenize(name) for name in part_lists]).cuda()
    text_feat = model.encode_text(prompts)
    text_feat = text_feat/text_feat.norm(dim=-1, keepdim=True)
    part_num = text_feat.shape[0]
    mesh = run_epoch(test_feat, test_ifseen, test_pointloc, text_feat, part_num, part_lists, pred_points, mesh)
    return mesh
    
def visualize_part_mesh(points, point_labels, meshes):
    for i in range(len(meshes)):
        # tree = cKDTree(points)
        tree = cKDTree(points.squeeze(0).cpu().numpy())
        point_labels = point_labels.squeeze(0).cpu().numpy()
        distances, nidx = tree.query(meshes[i].vertices, k=1)
        vertex_labels = point_labels[nidx]
        vertex_colors = np.array([part_id_to_rgb(pid) for pid in vertex_labels], dtype=np.float32)
        mesh = trimesh.Trimesh(meshes[i].vertices, meshes[i].faces)
        mesh.visual.vertex_colors = (vertex_colors * 255).astype(np.uint8)
        meshes[i] = mesh
    return meshes
    

    
def run_epoch(val_feat, val_ifseen, val_pointloc, text_feat, part_num, parts_list, pred_points, mesh):
    b, nv, hw, c = val_feat.size(0), val_feat.size(1), val_feat.size(2), val_feat.size(3)
    feat = val_feat.reshape(b*nv, hw, c)
    point_loc = val_pointloc.reshape(b*nv, -1, 2)
    is_seen = val_ifseen.reshape(b*nv, -1, 1)
    
    # calculating logits of each pixel on the feature map
    logits = 100. * feat.half() @ text_feat.half().t()
    output = logits.float().permute(0, 2, 1).reshape(-1, part_num, int(hw**0.5), int(hw**0.5))
    upsample = torch.nn.Upsample(size=224, mode="bilinear")
    avgpool = torch.nn.AvgPool2d(6, 1, 0)
    padding = torch.nn.ReplicationPad2d([2, 3, 3, 3])
    output = avgpool(padding(output))
    output = upsample(output)
    nbatch = torch.repeat_interleave(torch.arange(0, nv*b)[:,None], 100000).view(-1, ).cuda().long()
    yy = point_loc[:, :, 0].view(-1).long()
    xx = point_loc[:, :, 1].view(-1).long()
    point_logits = output[nbatch, :, yy, xx]
    point_logits = point_logits.view(b, nv, 100000, part_num)
    vweights = torch.Tensor([1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]).cuda()
    vweights = vweights.view(1, -1, 1, 1)
    is_seen = is_seen.reshape(b, nv, 100000, 1)
    # points logits is the weighted sum of pixel logits
    point_logits = torch.sum(point_logits * vweights * is_seen, dim=1)
    point_seg = torch.topk(point_logits, k=1, dim=-1)[1].squeeze()
    mesh = visualize_part_mesh(pred_points, point_seg, mesh)
    return mesh


# ══════════════════════════════════════════════════════════════════════════════
#  Hungarian-mask-based Part IoU  (new, MaskFormer-style)
# ══════════════════════════════════════════════════════════════════════════════

def compute_part_iou_sample_hungarian(pred_masks, gt_masks, threshold=0.5):
    """
    Compute mean part IoU for one sample using Hungarian matching on binary masks.

    Args:
        pred_masks : [N_q, P] float tensor  – sigmoid mask predictions
        gt_masks   : [T, P]   float tensor  – binary GT masks  (T valid, no padding)
        threshold  : binarisation threshold for pred_masks

    Returns:
        mean_iou     : float          – mean IoU over all T GT parts
        per_part_iou : ndarray [T]    – per-GT-part IoU (0 for unmatched GT parts)
    """
    from scipy.optimize import linear_sum_assignment as lsa
    T = gt_masks.shape[0]
    if T == 0:
        return 0.0, np.array([], dtype=np.float32)

    pred_bin = (pred_masks >= threshold).float()            # [N_q, P]

    # pairwise IoU [N_q, T]
    inter = torch.matmul(pred_bin, gt_masks.T)             # [N_q, T]
    union = (pred_bin.sum(-1, keepdim=True)
             + gt_masks.sum(-1, keepdim=True).T - inter)   # [N_q, T]
    iou_mat = inter / (union + 1e-6)                       # [N_q, T]

    # Hungarian: maximise IoU → minimise (1 - IoU)
    row_ind, col_ind = lsa((1.0 - iou_mat).cpu().numpy())

    per_part_iou = np.zeros(T, dtype=np.float32)
    for r, c in zip(row_ind, col_ind):
        per_part_iou[c] = iou_mat[r, c].item()

    return float(per_part_iou.mean()), per_part_iou


def compute_part_iou_batch_hungarian(var, threshold=0.5):
    """
    Compute mask-based part IoU over a whole batch.

    Args:
        var: EasyDict with:
            pred_sample_mask : [B, P, N_q]   sigmoid mask predictions
            gt_sample_mask   : [B, P, T_max]  padded GT masks
            gt_num_masks     : [B]            number of valid GT masks per sample

    Returns:
        mean_ious     : list[float]    – per-sample mean part IoU
        per_part_ious : list[ndarray]  – per-sample, per-part IoU arrays
    """
    if 'pred_sample_mask' not in var or 'gt_sample_mask' not in var:
        return [], []

    B = var.pred_sample_mask.shape[0]
    mean_ious, per_part_ious = [], []

    for b in range(B):
        T          = int(var.gt_num_masks[b].item())
        pred_masks = var.pred_sample_mask[b].transpose(0, 1)     # [N_q, P]
        gt_masks   = var.gt_sample_mask[b].transpose(0, 1)[:T]   # [T, P]

        miou, piou = compute_part_iou_sample_hungarian(
            pred_masks, gt_masks, threshold)
        mean_ious.append(miou)
        per_part_ious.append(piou)

    return mean_ious, per_part_ious


# ══════════════════════════════════════════════════════════════════════════════
#  Hungarian-mask-based Visualisation  (new, MaskFormer-style)
# ══════════════════════════════════════════════════════════════════════════════

# 10 visually distinct colours, RGB in [0, 1]
_PART_COLORS = np.array([
    [0.894, 0.102, 0.110],   # red
    [0.216, 0.494, 0.722],   # blue
    [0.302, 0.686, 0.290],   # green
    [0.596, 0.306, 0.639],   # purple
    [1.000, 0.498, 0.000],   # orange
    [1.000, 1.000, 0.200],   # yellow
    [0.651, 0.337, 0.157],   # brown
    [0.969, 0.506, 0.749],   # pink
    [0.600, 0.600, 0.600],   # grey
    [0.000, 0.749, 0.749],   # teal
], dtype=np.float32)


def _scatter3d(pts, colors, title, path):
    """Save a single 3-D scatter plot as a PNG."""
    fig = plt.figure(figsize=(8, 7))
    ax  = fig.add_subplot(111, projection='3d')
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c=colors, s=1.5, linewidths=0)
    ax.set_title(title, fontsize=12)
    ax.axis('off')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[vis] Saved: {path}")


@torch.no_grad()
def visualize_part_hungarian(opt, graph, var, save_dir, sample_idx=0, prefix="part"):
    """
    Visualise predicted vs GT part segmentation for one sample in a batch.

    Pipeline:
      1. Query implicit network on a dense voxel grid → surface points + 128-D embeddings
      2. Apply graph.fuse (gate-attention) with var.part_feat → mask scores [M, N_q]
      3. Argmax over queries → per-point part label
      4. Save PNGs:
           {prefix}_pred.png     – predicted part segmentation
           {prefix}_gt.png       – GT (using SDF-sampled cloud + point-wise labels)
           {prefix}_compare.png  – side-by-side comparison

    Args:
        opt        : training config
        graph      : unwrapped graph_fine.Graph  (in eval mode)
        var        : EasyDict from a forward pass
        save_dir   : output directory
        sample_idx : which sample in the batch to visualise
        prefix     : file-name prefix

    Returns:
        (pred_labels [M], surface_pts [M, 3]) or None if no surface found
    """
    os.makedirs(save_dir, exist_ok=True)
    device = opt.device
    b = sample_idx

    # ── 1. Dense 3-D grid → surface points + 128-D embeddings ──────────────
    # Import here to avoid circular imports; eval_feat has the right extraction
    # function that returns raw 128-D embeddings per surface vertex.
    from utils.eval_feat import convert_to_explicit_visualization

    points_3D = get_dense_3D_grid(opt, var)              # [B, N, N, N, 3]

    latent_i = var.latent_depth[[b]]                     # [1, ...]
    mask_i   = var.mask_input_map[[b]]                   # [1, 1, H, W]
    rgb_i    = var.rgb_input_map[[b]]                    # [1, 3, H, W]
    pts_3D_i = points_3D[[b]]                           # [1, N, N, N, 3]

    level_vox, level_text, _ = compute_level_grid_visual(
        opt, graph.impl_network,
        latent_i, mask_i, pts_3D_i, rgb_i,
        vis_attn=False, is_eval=True)

    *level_grids,      = level_vox.cpu().numpy()        # [(N,N,N)]
    *level_grids_text, = level_text.cpu().numpy()       # [(N,N,N,128)]

    # convert_to_explicit_visualization extracts surface pts + raw 128-D embeddings
    _, pts_list, embeds_list = convert_to_explicit_visualization(
        opt, level_grids, level_grids_text, isoval=0.5, to_pointcloud=True)

    if pts_list is None or pts_list[0].shape[0] == 0:
        print(f"[Part vis] No surface points for sample {b}; skipping.")
        return None

    pts    = pts_list[0]    # [M, 3]
    embeds = embeds_list[0] # [M, 128]

    # ── 2. Gate-attention → argmax part label ────────────────────────────────
    part_feat_i = var.part_feat[[b]]                                         # [1, N_q, 128]
    pt_t        = torch.tensor(embeds, dtype=torch.float32, device=device)   # [M, 128]
    scores      = graph.fuse(
        pt_t.unsqueeze(0), part_feat_i, normalize="sigmoid")                 # [1, M, N_q]
    pred_labels = scores[0].argmax(dim=-1).cpu().numpy()                     # [M]
    pred_colors = _PART_COLORS[pred_labels % len(_PART_COLORS)]             # [M, 3]

    # ── 3. Predicted part PNG ─────────────────────────────────────────────────
    _scatter3d(pts, pred_colors,
               title="Predicted Part Segmentation",
               path=os.path.join(save_dir, f"{prefix}_pred.png"))

    # ── 4. GT part PNG (SDF-sampled cloud, point-wise labels) ────────────────
    gt_available = 'gt_sample_part' in var and 'gt_points_cam' in var
    if gt_available:
        gt_pts  = var.gt_points_cam[b].cpu().numpy()    # [P, 3]
        gt_part = var.gt_sample_part[b].cpu().numpy()   # [P]

        # remap raw class indices → consecutive colour indices
        unique  = np.unique(gt_part)
        remap   = {int(l): i for i, l in enumerate(unique)}
        gt_colors = _PART_COLORS[
            np.array([remap[int(l)] for l in gt_part]) % len(_PART_COLORS)]

        _scatter3d(gt_pts, gt_colors,
                   title="GT Part Segmentation",
                   path=os.path.join(save_dir, f"{prefix}_gt.png"))

        # ── 5. Side-by-side comparison PNG ─────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                                 subplot_kw=dict(projection='3d'))
        for ax, p, c, t in [
            (axes[0], pts,    pred_colors, "Predicted"),
            (axes[1], gt_pts, gt_colors,   "Ground Truth"),
        ]:
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=c, s=1.5, linewidths=0)
            ax.set_title(t, fontsize=12)
            ax.axis('off')
        cmp_path = os.path.join(save_dir, f"{prefix}_compare.png")
        fig.savefig(cmp_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"[vis] Saved: {cmp_path}")

    return pred_labels, pts