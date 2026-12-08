import numpy as np
import torch
import threading
import mcubes
import trimesh
from external.chamfer3D.dist_chamfer_3D import chamfer_3DDist
from utils.util_vis import show_att_on_image
from utils.camera import get_rotation_sphere
from model.segment.PointCLIP.extractor import Extractor 
from model.segment.PointCLIP.clip import clip
from scipy.spatial import cKDTree
import open3d as o3d
import os

cat2part = {'Airplane': ['body','wing','tail','engine or frame'], 
            'Bag': ['handle','body'], 
            'Cap': ['panels or crown','visor or peak'], 
            'Car': ['roof','hood','wheel or tire','body'],
            'Chair': ['back','seat pad','leg','armrest'], 
            'Earphone': ['earcup','headband','data wire'], 
            'Guitar': ['head or tuners','neck','body'], 
            'Knife': ['blade', 'handle'], 
            'Lamp': ['leg or wire','lampshade'], 
            'Laptop': ['keyboard','screen or monitor'], 
            'Motorbike': ['gas tank','seat','wheel','handles or handlebars','light','engine or frame'], 
            'Mug': ['handle', 'cup'], 
            'Pistol': ['barrel', 'handle', 'trigger and guard'], 
            'Rocket': ['body','fin','nose cone'], 
            'Skateboard': ['wheel','deck','belt for foot'], 
            'Table': ['desktop','leg or support','drawer']}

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


@torch.no_grad()
def get_dense_3D_grid(opt, var, N=None):
    batch_size = len(var.idx)
    N = N or opt.eval.vox_res
    # -0.6, 0.6
    range_min, range_max = opt.eval.range
    grid = torch.linspace(range_min, range_max, N+1, device=opt.device)
    points_3D = torch.stack(torch.meshgrid(grid, grid, grid, indexing='ij'), dim=-1) # [N, N, N, 3]
    # actually N+1 instead of N
    points_3D = points_3D.repeat(batch_size, 1, 1, 1, 1) # [B, N, N, N, 3]
    return points_3D

@torch.no_grad()
def compute_level_grid(opt, impl_network, latent_depth, latent_semantic, points_3D, images, vis_attn=False):
    # needed for amp
    latent_depth = latent_depth.to(torch.float32) if latent_depth is not None else None
    latent_semantic = latent_semantic.to(torch.float32) if latent_semantic is not None else None
    
    # process points in sliced way
    batch_size = points_3D.shape[0]
    N = points_3D.shape[1]
    assert N == points_3D.shape[2] == points_3D.shape[3]
    assert points_3D.shape[4] == 3
    
    points_3D = points_3D.view(batch_size, N, N*N, 3)
    occ = []
    attn = []
    for i in range(N):
        # [B, N*N, 3]
        points_slice = points_3D[:, i]
        # [B, N*N, 3] -> [B, N*N], [B, N*N, 1+feat_res**2]
        occ_slice, attn_slice = impl_network(latent_depth, latent_semantic, points_slice)
        occ.append(occ_slice)
        attn.append(attn_slice.detach())
    # [B, N, N*N] -> [B, N, N, N]
    occ = torch.stack(occ, dim=1).view(batch_size, N, N, N)
    occ = torch.sigmoid(occ)
    if vis_attn:
        N_global = 1
        feat_res = opt.H // opt.arch.win_size
        attn = torch.stack(attn, dim=1).view(batch_size, N, N, N, N_global+feat_res**2)
        # average along Z, [B, N, N, N_global+feat_res**2]
        attn = torch.mean(attn, dim=3)
        # [B, N, N, N_global] -> [B, N, N, 1]
        attn_global = attn[:, :, :, :N_global].sum(dim=-1, keepdim=True)
        # [B, N, N, feat_res, feat_res]
        attn_local = attn[:, :, :, N_global:].view(batch_size, N, N, feat_res, feat_res)
        # [B, N, N, feat_res, feat_res]
        attn_vis = attn_global.unsqueeze(-1) + attn_local
        # list of frame lists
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
    return occ, images_vis if vis_attn else None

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
    level_vox, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.mask_input_map, 
                                             points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    # level_grids: a list of length B, each is [N, N, N]
    *level_grids, = level_vox.cpu().numpy()
    meshes,pointclouds = convert_to_explicit(opt,level_grids,isoval=0.5,to_pointcloud=True)
    var.mesh_pred = meshes# colorize_mesh(opt, var.volumes, meshes) if vis_only else meshes
    var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)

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
    """
    if opt.data.dataset_test=="shapenetpart":
        index = index_start[var.category[0]]
        var.dpc.label = var.dpc.label - index
        print(var.dpc.label)
    mean_iou, cd = extract_feature_maps(opt, var)
    var.part_iou = torch.tensor(mean_iou)
    var.part_cd = cd
    return dist_acc.mean(), dist_comp.mean(), var.part_iou.mean(), var.part_cd.mean()
    """
    return dist_acc.mean(), dist_comp.mean()


def extract_feature_maps(opt, var):
    model, _ = clip.load("ViT-B/16")
    model.to("cuda")
    segmentor = Extractor(model)
    segmentor = segmentor.to("cuda")
    segmentor.eval()
    
    with torch.no_grad():
        is_seen, point_loc_in_img, feat = segmentor(var.dpc_pred)
        feat = feat.reshape(-1, 10, 196, 512)
        iou, cd = part_evaluation(opt, var.category, model, feat, var.dpc.label, is_seen, point_loc_in_img, var.dpc_pred, var.dpc.points)
        # iou, cd = part_evaluation(opt, var.category, model, feat, var.dpc.label, is_seen, point_loc_in_img, var.dpc.points, var.dpc.points)
    return iou, cd
        
    
def part_evaluation(opt, category, model, test_feat, test_label, test_ifseen, test_pointloc, pred_points, gt_points):
    part_names = load_part_names(opt, category)
    part_list = []
    parts_list = []
    
    for part_name in part_names:
        part, cate = part_name.split(" of ")[0], part_name.split(" of ")[-1]
        parts_list.append(part)
        if not part == "other" or not part == "outlier":
            part_list.append(part_name)
    
    prompts = torch.cat([clip.tokenize(name) for name in parts_list]).cuda()
    text_feat = model.encode_text(prompts)
    text_feat = text_feat/text_feat.norm(dim=-1, keepdim=True)
    part_num = text_feat.shape[0]
    iou, cd = run_epoch(test_feat, test_label, test_ifseen, test_pointloc, text_feat, part_num, parts_list, pred_points, gt_points)
    return iou, cd


def run_epoch(val_feat, val_label, val_ifseen, val_pointloc, text_feat, part_num, parts_list, pred_points, gt_points):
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
    # class_id = torch.Tensor([cat2id[class_choice]] * point_seg.shape[0])
    _, mean_iou = part_shape_iou(pred_points, gt_points, point_seg, val_label, parts_list) 
    cd = part_chamfer_distance(pred_points, gt_points, point_seg, val_label, parts_list)   
    return mean_iou, cd

def calculate_shape_IoU(pred_np, seg_np, label, class_choice, eva=False):
    label = label.squeeze()
    shape_ious = []
    category = {}
    for shape_idx in range(seg_np.shape[0]):
        if not class_choice:
            start_index = index_start[int(label[shape_idx])]
            num = seg_num[label[shape_idx]]
            parts = range(start_index, start_index + num)
        else:
            parts = range(seg_num[int(label[0])])
        part_ious = []
        for part in parts:
            I = np.sum(np.logical_and(pred_np[shape_idx] == part, seg_np[shape_idx] == part))
            U = np.sum(np.logical_or(pred_np[shape_idx] == part, seg_np[shape_idx] == part))
            if U == 0:
                iou = 1  # If the union of groundtruth and prediction points is empty, then count part IoU as 1
            else:
                iou = I / float(U)
            part_ious.append(iou)
        shape_ious.append(np.mean(part_ious))
        if label[shape_idx] not in category:
            category[int(label[shape_idx])] = [shape_ious[-1]]
        else:
            category[label[shape_idx]].append(shape_ious[-1])
    if eva:
        return shape_ious, category
    else:
        return shape_ious


def part_shape_iou(pred_points, gt_points, pred_labels, gt_labels, parts_list):
    pred_seg = pred_seg.cpu().numpy() 
    label_seg = label_seg.cpu().numpy()
    class_label = class_label.cpu().numpy()
    shape_ious, category = calculate_shape_IoU(pred_seg, label_seg, class_label, class_choice, eva=True)
    shape_ious = np.mean(np.array(shape_ious))

    pred_points = pred_points.squeeze(0).detach().cpu().numpy()
    gt_points = gt_points.squeeze(0).detach().cpu().numpy()
    gt_labels = gt_labels.squeeze(0).detach().cpu().numpy()
    pred_labels = pred_labels.squeeze(0).detach().cpu().numpy()
    ignore_names = ["other", "outlier"]
    ignore_parts = {i for i, name in enumerate(parts_list) if name.lower() in ignore_names}
    
    tree = cKDTree(pred_points)
    # Find the nearest predicted points for each GT points
    dists, nn_idx = tree.query(gt_points, k=1)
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
    label2 = label2.squeeze(0)
    chamfer_distance_part1 = 0
    chamfer_distance_part2 = 0
    valid_number = 0
    chamfer_distance_per_part = {}
    ignore_names = ["other", "outlier"]
    ignore_parts = {i for i, name in enumerate(part_list) if name.lower() in ignore_names}
    valid_mask = ~np.isin(label2.detach().cpu().numpy(), list(ignore_parts))
    gt_labels = label2[valid_mask]
    label1 = label1[valid_mask]
    X1 = X1[:, valid_mask, :]
        
    # compute IoU for each part in union of GT and pred
    unique_label2 = torch.unique(gt_labels, dim=0)
    print(unique_label2)
    chamfer_dist1 = 0
    chamfer_dist2 = 0
    N = len(unique_label2)
    unique_label1 = torch.unique(label1, dim=0)
    # unique_label1 = torch.unique(label1[index].view(-1), dim=0)
    for i, label in enumerate(unique_label2):
        equal1 = (label1==label)
        equal2 = (label2==label)
        point1 = X1[:,equal1,:].view(-1,3).unsqueeze(0)
        point2 = X2[:,equal2,:].view(-1,3).unsqueeze(0)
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
        part_file = "/mnt/sde1/xiaoqianruan/ZeroShape1/data/home/ubuntu/data/processed_final_versions_synthetic/partnet_dict_names.npy"
        part_names = np.load(part_file, allow_pickle=True).item()
        part_list = part_names[category[0]]
    else:
        part_names = cat2part[category[0]]
        part_list = []
        # part_list = part_names[category[0]]
        for part_name in part_names:
            part = part_name + " of " + category[0]
            part_list.append(part)
    return part_list


def eval_metrics_BF(opt, var, impl_network, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.latent_semantic, 
                                             points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    # level_grids: a list of length B, each is [N, N, N]
    *level_grids, = level_vox.cpu().numpy()
    meshes, pointclouds = convert_to_explicit(opt, level_grids, isoval=0.5, to_pointcloud=True)
    var.mesh_pred = meshes
    var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)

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
        best_acc, best_comp, best_fscore, best_pred, best_gt = \
            brute_force_search(var.dpc_pred[i], var.dpc.points[i], opt.eval.f_thresholds, opt.device)
        # rotate the prediction
        var.dpc_pred[i] = best_pred.clone()
        var.dpc.points[i] = best_gt.clone()
        mean_iou, cd = extract_feature_maps(opt, var)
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
        return eval_metrics_BF(opt, var, impl_network, vis_only)
    else:
        return eval_metrics_default(opt, var, impl_network, vis_only)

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

def convert_to_explicit(opt, level_grids, isoval=0., to_pointcloud=False):
    N = len(level_grids)
    meshes = [None]*N
    pointclouds = [None]*N if to_pointcloud else None
    threads = [threading.Thread(target=convert_to_explicit_worker,
                                args=(opt, i, level_grids[i], isoval, meshes),
                                kwargs=dict(pointclouds=pointclouds),
                                daemon=False) for i in range(N)]
    for t in threads: t.start()
    for t in threads: t.join()
    if to_pointcloud:
        pointclouds = np.stack(pointclouds, axis=0)
        return meshes, pointclouds
    else: return meshes

def convert_to_explicit_worker(opt, i, level_vox_i, isoval, meshes, pointclouds=None):
    # use marching cubes to convert implicit surface to mesh
    vertices, faces = mcubes.marching_cubes(level_vox_i, isovalue=isoval)
    assert(level_vox_i.shape[0]==level_vox_i.shape[1]==level_vox_i.shape[2])
    S = level_vox_i.shape[0]
    range_min, range_max = opt.eval.range
    # marching cubes treat every cube as unit length
    vertices = vertices/S*(range_max-range_min)+range_min
    mesh = trimesh.Trimesh(vertices, faces)
    meshes[i] = mesh
    if pointclouds is not None:
        # randomly sample on mesh to get uniform dense point cloud
        if len(mesh.triangles)!=0:
            points = mesh.sample(opt.eval.num_points)
        else: points = np.zeros([opt.eval.num_points, 3])
        pointclouds[i] = points

def chamfer_distance(opt, X1, X2):
    assert(X1.shape[2]==3)
    Chamfer_3D = chamfer_3DDist().to(X1.device)
    dist_1, dist_2, idx_1, idx_2 = Chamfer_3D(X1, X2)
    return dist_1.sqrt(), dist_2.sqrt(), idx_1, idx_2

def ICP(opt, X1, X2, num_iter=50): # [B, N, 3]
    assert(len(X1)==len(X2))
    for it in range(num_iter):
        d1, d2, idx, _ = chamfer_distance(opt, X1, X2)
        X2_corresp = torch.zeros_like(X1)
        for i in range(len(X1)):
            X2_corresp[i] = X2[i][idx[i].long()]
        t1 = X1.mean(dim=-2, keepdim=True)
        t2 = X2_corresp.mean(dim=-2, keepdim=True)
        U, S, V = ((X1-t1).transpose(1, 2)@(X2_corresp-t2)).svd(some=True)
        R = V@U.transpose(1, 2)
        R[R.det()<0, 2] *= -1
        X1 = (X1-t1)@R.transpose(1, 2)+t2
    return X1
