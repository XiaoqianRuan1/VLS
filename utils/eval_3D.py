import numpy as np
import torch
import threading
import mcubes
import trimesh
from external.chamfer3D.dist_chamfer_3D import chamfer_3DDist
from utils.util_vis import show_att_on_image
from utils.camera import get_rotation_sphere
import os
from scipy.stats import mode
import open3d as o3d
from scipy.spatial import cKDTree
from tqdm import tqdm

"""
from model.partslip.src.mask2ins_refine import glip_infer, load_partslip, load_partslip_semantic, intersection, calc_sp_connectivity
from model.partslip.src.bbox2seg import bbox2seg
from model.partslip.src.render_pc import render_pc
from model.partslip.src.gen_superpoint import gen_superpoint
from model.partslip.src.glip_inference import load_model, glip_inference
from model.partslip.src.utils import save_colored_pc
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
"""
"""
from model.segment.PointCLIP.extractor import Extractor 
from model.segment.PointCLIP.clip import clip
import torch.nn.functional as F
"""

"""
from model.zerops.zerops_demo import point_feature_mapping_view, generate_groups_3d_starting, bfs_view_sequence, single_view_extension, knn_propagation_background, visualize_groups_3d, labeling, render_single_view, merging

from pytorch3d.structures import Pointclouds
from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.engine.predictor_glip import GLIPDemo
"""
import time

T_merge = 0.3
with_knn = False
with_labeling = True
min_points = 3
eps = 0.007


colors = [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
          [1, 1, 0],
          [0, 1, 1],
          [1, 0, 1],
          [1, 0, 0],
          [0, 1, 1],
          ]

def part_id_to_rgb(part_id):
    return colors[part_id]


cat2part = {'Airplane': ['body','wing','tail','engine or frame'], 
            'Bag': ['handle','body'], 
            'Cap': ['panels or crown','visor or peak'], 
            'Car': ['roof','hood','wheel or tire','body'],
            'Chair': ['back','seat pad','leg','armrest'], 
            'Earphone': ['earcup','headband','data wire'], 
            'Guitar': ['head or tuners','neck','body'], 
            'Knife': ['blade', 'handle'], 
            # 'Lamp': ['bottom support', 'shade and/or bulb', 'ceiling anchor', 'stem'], 
            'Lamp': ['bottom support', 'ceiling anchor', 'stem'], 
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

view_name = [
    "v0",
    "v0_1",
    "v1",
    "v1_2",
    "v2",
    "v2_3",
    "v3",
    "v0_3",
    "v0_5",
    "v1_6",
    "v2_7",
    "v3_4",
    "v5",
    "v5_6",
    "v6",
    "v6_7",
    "v7",
    "v4_7",
    "v4",
    "v4_5",
]

view_adjacency_table = {
    "v0": ["v0_1", "v0_3", "v0_5"],
    "v1": ["v0_1", "v1_2", "v1_6"],
    "v2": ["v1_2", "v2_3", "v2_7"],
    "v3": ["v0_3", "v2_3", "v3_4"],
    "v4": ["v3_4", "v4_5", "v4_7"],
    "v5": ["v0_5", "v4_5", "v5_6"],
    "v6": ["v1_6", "v5_6", "v6_7"],
    "v7": ["v2_7", "v4_7", "v6_7"],
    "v0_1": ["v0", "v1"],
    "v0_3": ["v0", "v3"],
    "v0_5": ["v0", "v5"],
    "v1_2": ["v1", "v2"],
    "v1_6": ["v1", "v6"],
    "v2_3": ["v2", "v3"],
    "v2_7": ["v2", "v7"],
    "v3_4": ["v3", "v4"],
    "v4_5": ["v4", "v5"],
    "v4_7": ["v4", "v7"],
    "v5_6": ["v5", "v6"],
    "v6_7": ["v6", "v7"],
}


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
def compute_level_grid(opt, impl_network, latent_depth, mask_input_map, points_3D, images, vis_attn=False):
    # needed for amp
    latent_depth = latent_depth.to(torch.float32) if latent_depth is not None else None
    # latent_semantic = latent_semantic.to(torch.float32) if latent_semantic is not None else None
    mask_input_map = mask_input_map.to(torch.float32) if mask_input_map is not None else None
    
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
        # occ_slice, attn_slice = impl_network(latent_depth, None, points_slice, is_eval=True)
        # occ_slice, attn_slice = impl_network(latent_depth, None, points_slice)
        # occ_slice, attn_slice = impl_network(latent_depth, mask_input_map, points_slice, is_eval=False)
        # occ_slice, attn_slice = impl_network(latent_depth, mask_input_map, points_slice)
        pred_slice, attn_slice = impl_network(latent_depth, mask_input_map, points_slice, is_eval=False)
        occ_slice = pred_slice[:,:,0].squeeze(-1)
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


def render_pc1(xyz, rgb, device, resolution=800):
    pc = Pointclouds(
        points=[torch.Tensor(xyz).to(device)], features=[torch.Tensor(rgb).to(device)]
    )

    v0_elev = v0_azim = 35
    views = [
        [v0_elev, -v0_azim],  # v0
        [v0_elev, -v0_azim + 45],  # v0_1
        [v0_elev, -v0_azim + 90],  # v1
        [v0_elev, -v0_azim + 135],  # v1_2
        [v0_elev, -v0_azim + 180],  # v2
        [v0_elev, -v0_azim + 225],  # v2_3
        [v0_elev, -v0_azim + 270],  # v3
        [v0_elev, -v0_azim + 315],  # v0_3
        [v0_elev - 45, -v0_azim],  # v0_5
        [v0_elev - 45, -v0_azim + 90],  # v1_6
        [v0_elev - 45, -v0_azim + 180],  # v2_7
        [v0_elev - 45, -v0_azim + 270],  # v3_4
        [v0_elev - 90, -v0_azim],  # v5
        [v0_elev - 90, -v0_azim + 45],  # v5_6
        [v0_elev - 90, -v0_azim + 90],  # v6
        [v0_elev - 90, -v0_azim + 135],  # v6_7
        [v0_elev - 90, -v0_azim + 180],  # v7
        [v0_elev - 90, -v0_azim + 225],  # v4_7
        [v0_elev - 90, -v0_azim + 270],  # v4
        [v0_elev - 90, -v0_azim + 315],  # v4_5
    ]

    pc_idx_list = []
    screen_coords_list = []
    for i, view in enumerate(views):
        img, pc_idx, screen_coords = render_single_view(
            pc, view, device, resolution=resolution
        )
        pc_idx_list.append(pc_idx)
        screen_coords_list.append(screen_coords)
    pc_idx = torch.cat(pc_idx_list, dim=0).squeeze()
    screen_coords = torch.cat(screen_coords_list, dim=0).reshape(len(views), -1, 3)[
        ..., :2
    ]
    return pc_idx.cpu().numpy(), screen_coords.cpu().numpy()


def zerops_predict(pred_points, category, part_names, gt_points, gt_labels, opt, obj, mesh):
    save_dir = f"/mnt/sde1/xiaoqianruan/ZeroShape2/model/partslip/models/{opt.data.dataset_test}/{category}/{obj}"
    sam = sam_model_registry["vit_h"](checkpoint="/mnt/sde1/xiaoqianruan/ZeroShape2/model/partslip/models//sam_vit_h_4b8939.pth").to(device=pred_points.device)
    sam.to(device=pred_points.device)
    
    cfg.local_rank = 0
    cfg.num_gpus = 1
    cfg.merge_from_file("/mnt/sde1/xiaoqianruan/ZeroShape2/model/zerops/GLIP/configs/pretrain/glip_Swin_L.yaml")
    cfg.merge_from_list(["MODEL.WEIGHT", "/mnt/sde1/xiaoqianruan/ZeroShape2/model/partslip/models/glip_large_model.pth"])
    cfg.merge_from_list(["MODEL.DEVICE", "cuda"])
    glip_demo = GLIPDemo(cfg, min_image_size=800, confidence_threshold=0.1, show_mask_heatmaps=False)
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    xyz, rgb = normalize_pc_partslip(pred_points)
    pc_idx, screen_coords = render_pc1(xyz, rgb, pred_points.device)
    render_data_file = f"{save_dir}/mapping.npz"
    np.savez_compressed(render_data_file, pc_idx=pc_idx, screen_coords=screen_coords)
    print("[predicting unlabeled seg...]")
    # pred load sam encoders' feat
    sam_encoders = {}
    for i in range(pc_idx.shape[0]):
        sam_encoders[i] = SamPredictor(sam)
        image = point_feature_mapping_view(pc_idx[i], feature=rgb)
        sam_encoders[i].set_image(image)
    groups_3d = {}
    starting_view_name_sequence = ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"]
    for starting_view_name in tqdm(
        starting_view_name_sequence, desc="getting part-level 2D groups"
    ):
        sam_predictor = sam_encoders[view_name.index(starting_view_name)]
        groups_3d_starting = generate_groups_3d_starting(
            starting_view_name,
            view_name,
            sam_predictor,
            xyz,
            rgb,
            pc_idx,
            screen_coords,
            pred_points.device,
            save_dir,
        )
        groups_3d[starting_view_name] = groups_3d_starting
        unlabel_seg = merging(groups_3d, T_merge, xyz)
    
    # The KNN is used to assign labels to the unclassified points, 
    # aiming to enhance the visual appeal of the results. 
    # Note that this operation is not included in the segmentation evaluation (False).
    print(unlabel_seg)
    if with_knn:
        unlabel_seg = knn_propagation_background(unlabel_seg, xyz)
    
    # vis unlabeled seg
    parts = []
    for i in np.unique(unlabel_seg):
        if i == -1:
            continue
        parts.append(np.where(unlabel_seg == i)[0])
    visualize_groups_3d(xyz, parts, save_dir, f"unlabel_seg.ply")

    # labeling for unlabeled part
    print(parts)
    if len(parts) == 0: return 0.0,1.5
    if with_labeling:
        print("labeling ...")
        sem_seg, ins_seg = labeling(
            save_dir,
            xyz,
            rgb,
            pc_idx,
            screen_coords,
            unlabel_seg,
            part_names,
            num_views=pc_idx.shape[0],
            save_pred_img=False,
        )
        # vis ins & sem seg
        os.makedirs(f'{save_dir}/sem_seg', exist_ok=True)
        os.makedirs(f'{save_dir}/ins_seg', exist_ok=True)
        for sem_id, p_name in enumerate(part_names):
            sem_idx = np.where(sem_seg == sem_id)[0]
            visualize_groups_3d(xyz,[sem_idx], f'{save_dir}/sem_seg', f"{p_name}.ply")
            ins_idxs = []
            for k in np.unique(ins_seg[sem_idx]):
                if k == -1:
                    continue
                ins_idx = np.where(ins_seg == k)[0]
                ins_idxs.append(ins_idx)
            visualize_groups_3d(xyz, ins_idxs, f'{save_dir}/ins_seg', f"{p_name}.ply")
    _, mean_iou, mesh = part_shape_iou(gt_points, gt_labels, part_names, save_dir, mesh)
    part_chamfer = part_chamfer_distance(gt_points, gt_labels, part_names, save_dir)
    return mean_iou, part_chamfer, mesh


def normalize_pc_partslip(pc):
    pc_normalized = pc.squeeze(0).cpu().numpy()
    rgb = np.ones_like(pc_normalized) * np.array([0.5, 0.5, 0.5])
    return pc_normalized, rgb
    
    
def generate_superpoints(pc, cate, obj, opt):
    xyz, rgb = normalize_pc_partslip(pc)
    # save_dir = f"/home/ubuntu/ZeroShape_deform/data/partslip/partnet/{cate}/{obj}"
    save_dir = f"/mnt/sde1/xiaoqianruan/ZeroShape2/model/partslip/{opt.data.dataset_test}/{cate}/{obj}"
    print(save_dir)
    pc_idx, screen_coords, num_views = render_pc(xyz, rgb, save_dir, pc.device)
    superpoint = gen_superpoint(xyz, rgb)
    return superpoint, pc_idx, screen_coords, num_views, xyz, rgb, save_dir

def get_union(f, x): # union-find
    if f[x] == x:
        return x
    f[x] = get_union(f, f[x])
    return f[x]
    
    
def partslip_infer(category, model, part_names, pred_points, gt_points, gt_labels, opt, meshes):
    config ="/mnt/sde1/xiaoqianruan/ZeroShape2/model/partslip/GLIP/configs/glip_Swin_L_pt.yaml"
    weight_path = "/mnt/sde1/xiaoqianruan/ZeroShape2/model/partslip/models/glip_large_model.pth"
    glip_demo = load_model(config, weight_path)
    superpoints, pc_idx, screen_coords, num_views, xyz, rgb, save_dir = generate_superpoints(pred_points, category, model, opt)
    
    SAM_ENCODER_VERSION = "vit_h"
    SAM_CHECKPOINT_PATH = "/mnt/sde1/xiaoqianruan/ZeroShape2/model/partslip/models/sam_vit_h_4b8939.pth"
    sam = sam_model_registry[SAM_ENCODER_VERSION](checkpoint=SAM_CHECKPOINT_PATH)
    sam.to(device=torch.device("cuda"))
    sam_predictor = SamPredictor(sam)
    masks = glip_inference(glip_demo, save_dir, part_names, sam_predictor, num_views=num_views)
    sem_seg, ins_seg = bbox2seg(xyz, superpoints, masks, screen_coords, pc_idx, part_names, save_dir, solve_instance_seg=True, num_view=num_views)
    
    regenerate_sam = True 
    device = torch.device("cuda") 
    
    num_superpoints = superpoints.shape[0]
    point2superpoint = np.zeros(xyz.shape[0])
    for i, sp in enumerate(superpoints):
        for p in sp:
            point2superpoint[p] = i
    superpoints_logits, pretrained_num_instance = load_partslip(category, model, part_names, xyz, 1, num_superpoints, superpoints)
    superpoints_logits = superpoints_logits[:, :1]
    superpoints_logits = torch.tensor(superpoints_logits, device=device).float()
    
    pixel_instance_id_all_views, mask_cat_ids = glip_infer(category, part_names, num_views, pc_idx, device, save_dir)
    masks, cat_ids, bboxs = mask_cat_ids
    instances = []
    superpoint_logits_np = superpoints_logits.detach().cpu().numpy()
    connectivity = calc_sp_connectivity(xyz, superpoints, 0.05)
    for k in range(1):
        ins_sp = np.where(np.argmax(superpoint_logits_np, -1) == k)[0]
        ins = []
        f = []
        for i in range((len(ins_sp))): # initialize union-find sets
            f.append(i)
        for i in range((len(ins_sp))):
            for j in range(i + 1, len(ins_sp)):
                if connectivity[ins_sp[i], ins_sp[j]]:
                    f[get_union(f, i)] = get_union(f, j)
        merged_sps = [[] for i in range(len(ins_sp))]
        for i in range(len(ins_sp)):
            merged_sps[get_union(f, i)].append(superpoints[ins_sp[i]])
        for i in range(len(ins_sp)):
            if len(merged_sps[i]) > 0:
                ins = np.concatenate(merged_sps[i])
                instances.append(ins)

    #filter out instances that have small iou with all bounding boxes
    masks, cat_ids, bboxs = mask_cat_ids
    sem_seg = load_partslip_semantic(category, model, part_names, xyz)
    sem_seg_instance = np.zeros([len(instances)])
    for i, ins in enumerate(instances):
        # sem_seg_instance[i] = mode(sem_seg[ins])[0][0]
        result = mode(sem_seg[ins], keepdims=True)
        sem_seg_instance[i] = result.mode[0]

    flags = [False for _ in range(len(instances))]
    for i in range(num_views):
        screen_coor = screen_coords[i] #2D projected location of each 3D point
        visible_pts = np.unique(pc_idx[i])[1:]
        for k, instance in enumerate(instances):
            if flags[k]:
                continue
            ins_visible_pts = intersection(instance, visible_pts)
            if len(ins_visible_pts) == 0:
                continue
            ins_coor = screen_coor[ins_visible_pts]
            bb1 = {'x1': ins_coor[:, 0].min(), 'y1': ins_coor[:, 1].min(), \
                    'x2': ins_coor[:, 0].max(), 'y2': ins_coor[:, 1].max()}
            for mask, cat_id, bbox in zip(masks[i][:-1], cat_ids[i][:-1], bboxs[i]):
                if cat_id != sem_seg_instance[k]:
                    continue
                x1, y1, x2, y2 = bbox
                bb2 = {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
                if get_iou(bb1, bb2) > 0.5:
                    flags[k] = True
                    break
    sem_seg_instance = [sem_seg_instance[k] for k in range(len(instances)) if flags[k]]
    instances = [instances[k] for k in range(len(instances)) if flags[k]]
    
    rgb_ins = np.zeros((xyz.shape[0], 3)) 
    
    # save instance segmentation results
    os.makedirs("%s/ins_seg" % save_dir, exist_ok=True)  
    for j in range(len(part_names)):
        rgb_ins = np.zeros((xyz.shape[0], 3)) 
        for i in range(len(instances)):
            if sem_seg_instance[i] == j:
                rgb_ins[instances[i]] = np.random.rand(3)
        save_colored_pc("%s/ins_seg/%s.ply" % (save_dir, part_names[j]), xyz, rgb_ins)
    _, mean_iou, meshes = part_shape_iou(gt_points, gt_labels, part_names, save_dir, meshes)
    part_chamfer = part_chamfer_distance(gt_points, gt_labels, part_names, save_dir)
    return mean_iou, part_chamfer, meshes

def load_part_names(opt, var):
    """
    Avoid to modify the original code, we define the part file within the code. 
    """
    category = var.category
    if opt.data.dataset_test == "partnet":
        part_file = "/mnt/sde1/xiaoqianruan/ZeroShape1/data/home/ubuntu/data/processed_final_versions_synthetic/partnet_dict_names.npy"
        print(var.category, var.object_name, var.sample_id)
        part_names = np.load(part_file, allow_pickle=True).item()
        parts = part_names[category[0]]
        part_list = []
        for part in parts:
            name = part.split(" of ")[0]
            if name == "other" or name == "outlier":
                continue
            part_list.append(name)
    elif opt.data.dataset_test == "objaverse":
        part_names = var.names
        part_list = []
        for part_name in part_names.values():
            part = part_name[0] + " of " + category[0]
            part_list.append(part)
    else:
        print(var.category, var.object_name, var.sample_id)
        part_names = cat2part[category[0]]
        part_list = []
        # part_list = part_names[category[0]]
        for part_name in part_names:
            part = part_name + " of " + category[0]
            part_list.append(part)
    print(part_list)
    return part_list


def extract_feature_maps(opt, var):
    model, _ = clip.load("ViT-B/16")
    model.to("cuda")
    segmentor = Extractor(model)
    segmentor = segmentor.to("cuda")
    segmentor.eval()
    
    with torch.no_grad():
        is_seen, point_loc_in_img, feat = segmentor(var.dpc_pred)
        feat = feat.reshape(-1, 10, 196, 512)
        iou, cd, mesh = part_evaluation(opt, var, model, feat, var.dpc.label, is_seen, point_loc_in_img, var.dpc_pred, var.dpc.points, var.mesh_pred)
        # iou, cd = part_evaluation(opt, var.category, model, feat, var.dpc.label, is_seen, point_loc_in_img, var.dpc.points, var.dpc.points)
    return iou, cd, mesh
        
    
def part_evaluation(opt, var, model, test_feat, test_label, test_ifseen, test_pointloc, pred_points, gt_points, mesh):
    part_names = load_part_names(opt, var)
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
    iou, cd, mesh = run_epoch(test_feat, test_label, test_ifseen, test_pointloc, text_feat, part_num, part_names, pred_points, gt_points, mesh)
    return iou, cd, mesh


def run_epoch(val_feat, val_label, val_ifseen, val_pointloc, text_feat, part_num, parts_list, pred_points, gt_points, mesh):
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
    label = val_label.reshape(b, 100000)
    # class_id = torch.Tensor([cat2id[class_choice]] * point_seg.shape[0])
    _, mean_iou = part_shape_iou_points(pred_points, gt_points, point_seg, label, parts_list) 
    # cd = part_chamfer_distance_points(pred_points, gt_points, point_seg, label, parts_list) 
    cd = 0.0
    mesh = visualize_part_mesh(pred_points, point_seg, mesh)  
    return mean_iou, cd, mesh


def part_shape_iou_points(pred_points, gt_points, pred_labels, gt_labels, parts_list):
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

def part_chamfer_distance_points(X1, X2, label1, label2, part_list):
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
    X2 = X2[:, valid_mask, :]
        
    # compute IoU for each part in union of GT and pred
    unique_label2 = torch.unique(gt_labels, dim=0)
    chamfer_dist1 = 0
    chamfer_dist2 = 0
    N = len(unique_label2)
    unique_label1 = torch.unique(label1, dim=0)
    # unique_label1 = torch.unique(label1[index].view(-1), dim=0)
    chamfer_dist = 0
    for i, label in enumerate(unique_label2):
        equal1 = (label1==label)
        equal2 = (label2==label)
        point1 = X1[:,equal1,:].view(-1,3).unsqueeze(0)
        point2 = X2[:,equal2,:].view(-1,3).unsqueeze(0)
        if point2.shape[1] > 0:
            valid_number += 1
        if point2.shape[1] > 0 and point1.shape[1] > 0:
            Chamfer_3D = chamfer_3DDist().to(point1.device)
            dist1, dist2, _, _ = Chamfer_3D(point1, point2)
            chamfer_dist1 += dist1.sqrt().mean(dim=1)
            chamfer_dist2 += dist2.sqrt().mean(dim=1)
            chamfer_dist = (chamfer_dist1 + chamfer_dist2)/2
            print(chamfer_dist)               
    print("!!!!!!!!!!!!!!!!!!!!!!!!!")
    return torch.tensor(chamfer_dist/N)

   
@torch.no_grad()
def eval_metrics_default_part(opt, var, impl_network, vis_only=False):
    if opt.data.dataset_test=="shapenetpart":
        index = index_start[var.category[0]]
        var.dpc.label = var.dpc.label - index
        print(var.dpc.label)
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.mask_input_map, points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    # level_grids: a list of length B, each is [N, N, N]
    *level_grids, = level_vox.cpu().numpy()
    meshes,pointclouds = convert_to_explicit(opt,level_grids,isoval=0.5,to_pointcloud=True)
    var.mesh_pred = meshes# colorize_mesh(opt, var.volumes, meshes) if vis_only else meshes
    var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)
    part_names = load_part_names(opt, var)
    # transform the gt to view-centered frame
    R_gt = var.pose_gt[..., :3]
    var.dpc.points = (R_gt @ var.dpc.points.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
    if opt.data.dataset_test == 'pix3d':
        var.dpc.points[:, :, :2] *= -1
    var.dpc_pred = normalize_pc(var.dpc_pred)
    var.dpc.points = normalize_pc(var.dpc.points)
    """
    for i in range(var.dpc_pred.shape[0]):
        pcd_pred = o3d.geometry.PointCloud()
        pcd_pred.points = o3d.utility.Vector3dVector(var.dpc_pred[i].detach().cpu().numpy())
        pcd_pred.paint_uniform_color([1.0, 0.0, 0.0])  
        pcd_ground = o3d.geometry.PointCloud()
        pcd_ground.points = o3d.utility.Vector3dVector(var.dpc.points[i].detach().cpu().numpy())
        pcd_ground.paint_uniform_color([0.0, 0.0, 1.0]) 
        o3d.visualization.draw_geometries([pcd_pred, pcd_ground])
    print(aa)
    """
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
    # t1 = time.time()
    # mean_iou, cd, mesh = partslip_infer(var.category[0], var.object[0], part_names, var.dpc_pred, var.dpc.points, var.dpc.label, opt, var.mesh_pred)
    
    # mean_iou, cd = partslip_infer(var.category[0], var.object[0], part_names, var.dpc.points, var.dpc.points, var.dpc.label, opt)
    mean_iou, cd, mesh = extract_feature_maps(opt, var)
    print(mean_iou)
    # mean_iou, cd, mesh = zerops_predict(var.dpc_pred, var.category[0], part_names, var.dpc.points, var.dpc.label, opt, var.object[0], var.mesh_pred)
    var.mesh_pred = mesh
    # mean_iou, cd = zerops_predict(var.dpc.points, var.category[0], part_names, var.dpc.points, var.dpc.label, opt, var.object[0])
    var.part_iou = torch.tensor(mean_iou)
    var.part_cd = torch.tensor(cd)
    # var.part_cd = cd
    return dist_acc.mean(), dist_comp.mean(), var.part_iou.mean(), var.part_cd.mean()  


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
    
def part_shape_iou(gt_points, gt_labels, parts_list, save_dir, meshes):
    gt_points = gt_points.squeeze(0).detach().cpu().numpy()
    gt_labels = gt_labels.squeeze(0).detach().cpu().numpy()

    ignore_names = ["other", "outlier"]
    ignore_parts = {i for i, name in enumerate(parts_list) if name.lower() in ignore_names}

    # --- Load predicted parts ---
    pred_points_all = []
    pred_labels_all = []
    for pid, part_name in enumerate(parts_list):
        part_file = os.path.join(save_dir, "sem_seg", f"{part_name}.ply")
        if not os.path.exists(part_file):
            continue
        pred_pcd = o3d.io.read_point_cloud(part_file)
        """
        o3d.visualization.draw_geometries(
              [pred_pcd],
              window_name="Predicted Point Cloud",
              width=800,
              height=600,
              point_show_normal=False
          )
        """
        pts = np.asarray(pred_pcd.points)
        
        if pts.size == 300000:
            pred_points_all.append(pts)
            pred_labels_all.append(np.full(len(pts), pid, dtype=int))
            break
        
        if pts.size == 0:
            continue
        pred_points_all.append(pts)
        pred_labels_all.append(np.full(len(pts), pid, dtype=int))

    if len(pred_points_all) == 0:
        # print(f"[Warning] No predicted parts found for {category}/{model}")
        return {}, 0.0

    pred_points = np.concatenate(pred_points_all, axis=0)
    pred_labels = np.concatenate(pred_labels_all, axis=0)

    # --- Assign predicted labels to GT points ---
    tree = cKDTree(pred_points)
    dists, nn_idx = tree.query(gt_points, k=1)
    assigned_pred_labels = pred_labels[nn_idx]

    # --- Mask out ignored GT parts AFTER assigning predicted labels ---
    valid_mask = ~np.isin(gt_labels, list(ignore_parts))
    gt_points = gt_points[valid_mask]
    gt_labels = gt_labels[valid_mask]
    assigned_pred_labels = assigned_pred_labels[valid_mask]

    meshes = visualize_part_mesh(pred_points, pred_labels, meshes)

    # --- Compute IoU per part ---
    iou_dict = {}
    part_ids = np.unique(gt_labels)
    for pid in part_ids:
        if pid in ignore_parts:
            continue
        gt_mask = (gt_labels == pid)
        pred_mask = (assigned_pred_labels == pid)
        inter = np.logical_and(gt_mask, pred_mask).sum()
        union = np.logical_or(gt_mask, pred_mask).sum()
        iou_dict[int(pid)] = inter / union if union > 0 else 0.0

    mean_iou = np.mean(list(iou_dict.values())) if len(iou_dict) > 0 else 0.0
    return iou_dict, mean_iou, meshes


def part_chamfer_distance(gt_points, gt_labels, part_list, save_dir):
    gt_points = gt_points.to("cuda")
    gt_labels = gt_labels.squeeze(0)
    Chamfer_3D = chamfer_3DDist().cuda()

    ignore_names = ["other", "outlier"]
    ignore_parts = {i for i, name in enumerate(part_list) if name.lower() in ignore_names}

    # Mask out ignored GT points
    valid_mask = ~np.isin(gt_labels.detach().cpu().numpy(), list(ignore_parts))
    gt_points = gt_points[:, valid_mask, :]
    gt_labels = gt_labels[valid_mask]

    chamfer_distance_per_part = {}
    chamfer_sum = 0.0
    valid_parts = 0

    unique_labels = torch.unique(gt_labels)

    for pid in unique_labels:
        pid = int(pid.item())
        if pid in ignore_parts:
            continue

        part_name = part_list[pid]
        part_file = os.path.join(save_dir, "sem_seg", f"{part_name}.ply")
        
        if not os.path.exists(part_file):
            print(f"[Skip] Missing {part_file}")
            continue

        pred_pcd = o3d.io.read_point_cloud(part_file)
        pred_points = np.asarray(pred_pcd.points)
        if pred_points.shape[0] == 0:
            continue

        # Convert prediction to torch on CUDA
        point1 = torch.tensor(pred_points, dtype=torch.float32, device="cuda").unsqueeze(0)
        print(point1.shape)

        # Select GT points with same label
        mask = (gt_labels == pid)
        point2 = gt_points[:, mask, :]
        if point2.shape[1] == 0:
            continue

        # Chamfer distance
        dist1, dist2, _, _ = Chamfer_3D(point1, point2)
        chamfer_val = 0.5 * (dist1.sqrt().mean() + dist2.sqrt().mean())
        chamfer_distance_per_part[part_name] = chamfer_val.item()

        chamfer_sum += chamfer_val.item()
        valid_parts += 1
        print(f"[Chamfer] {part_name}: {chamfer_val.item():.6f}")

    mean_chamfer = chamfer_sum / max(valid_parts, 1)
    return mean_chamfer
        

@torch.no_grad()
def eval_metrics_default(opt, var, impl_network, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.mask_input_map, points_3D, var.rgb_input_map, vis_only)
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
    
    # Test the ground truth and prediction
    """
    for i in range(var.dpc_pred.shape[0]):
        pcd_pred = o3d.geometry.PointCloud()
        pcd_pred.points = o3d.utility.Vector3dVector(var.dpc_pred[i].detach().cpu().numpy())
        pcd_pred.paint_uniform_color([1.0, 0.0, 0.0])  
        pcd_ground = o3d.geometry.PointCloud()
        pcd_ground.points = o3d.utility.Vector3dVector(var.dpc.points[i].detach().cpu().numpy())
        pcd_ground.paint_uniform_color([0.0, 0.0, 1.0]) 
        o3d.visualization.draw_geometries([pcd_pred, pcd_ground])
    """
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

def eval_metrics_BF(opt, var, impl_network, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.mask_input_map, points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    # level_grids: a list of length B, each is [N, N, N]
    *level_grids, = level_vox.cpu().numpy()
    meshes, pointclouds = convert_to_explicit(opt, level_grids, isoval=0.5, to_pointcloud=True)
    var.mesh_pred = meshes
    var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)
    
    R_gt = var.pose_gt[..., :3]
    var.dpc.points = (R_gt @ var.dpc.points.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
    if opt.data.dataset_test == 'pix3d':
        var.dpc.points[:, :, :2] *= -1
    
    if vis_only: return
    # perform per-sample alignment
    cd_acc, cd_comp, f_score = [], [], []
    for i in range(batch_size):
        best_acc, best_comp, best_fscore, best_pred, best_gt = \
            brute_force_search(var.dpc_pred[i], var.dpc.points[i], opt.eval.f_thresholds, opt.device)
        # rotate the prediction
        var.dpc_pred[i] = best_pred.clone()
        var.dpc.points[i] = best_gt.clone()
        cd_acc.append(best_acc)
        cd_comp.append(best_comp)
        f_score.append(best_fscore)
    var.cd_acc = torch.stack(cd_acc, dim=0)
    var.cd_comp = torch.stack(cd_comp, dim=0)
    var.f_score = torch.stack(f_score, dim=0)
    return var.cd_acc.mean(), var.cd_comp.mean()

def eval_metrics(opt, var, impl_network, vis_only=False):
    if opt.eval.brute_force:
        return eval_metrics_BF(opt, var, impl_network, vis_only)
    else:
        return eval_metrics_default(opt, var, impl_network, vis_only)
        # return eval_metrics_default_part(opt, var, impl_network, vis_only)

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
