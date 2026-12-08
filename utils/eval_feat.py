import numpy as np
import torch
import threading
import mcubes
import trimesh
import clip
from external.chamfer3D.dist_chamfer_3D import chamfer_3DDist
from utils.util_vis import show_att_on_image
from utils.camera import get_rotation_sphere
from scipy.spatial import cKDTree
import open3d as o3d
import os
import torch.nn.functional as F


id2name = {
    "02691156": "Airplane",
    "02773838": "Bag",
    "02954340": "Cap",
    "02958343": "Car",          # ? corrected
    "03001627": "Chair",
    "03261776": "Earphone",
    "03467517": "Guitar",
    "03624134": "Knife",
    "03642806": "Laptop",
    "03636649": "Lamp",
    "03790512": "Motorbike",
    "03797390": "Mug",
    "03948459": "Pistol",
    "04099429": "Rocket",
    "04225987": "Skateboard",
    "04379243": "Table"}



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
    range_min, range_max = opt.eval.range
    grid = torch.linspace(range_min, range_max, N+1, device=opt.device)
    points_3D = torch.stack(torch.meshgrid(grid, grid, grid, indexing='ij'), dim=-1) # [N, N, N, 3]
    # actually N+1 instead of N
    points_3D = points_3D.repeat(batch_size, 1, 1, 1, 1) # [B, N, N, N, 3]
    return points_3D
    
    
@torch.no_grad()
def compute_level_grid(opt, impl_network, latent_depth, mask, points_3D, images, vis_attn=False, is_eval=False):
    # needed for amp
    latent_depth = latent_depth.to(torch.float32)
    mask = mask.to(torch.float32) if mask is not None else None
    
    # process points in sliced way
    batch_size = points_3D.shape[0]
    N = points_3D.shape[1]
    assert N == points_3D.shape[2] == points_3D.shape[3]
    assert points_3D.shape[4] == 3
    
    points_3D = points_3D.view(batch_size, N, N*N, 3)
    # reference_points = reference_points.view(batch_size, N, N*N, 2)
    occ = []
    attn = []
    text = []
    for i in range(N):
        # [B, N*N, 3]
        points_slice = points_3D[:, i]
        # [B, N*N, 3] -> [B, N*N], [B, N*N, 1+feat_res**2]
        # pred_slice, attn_slice = impl_network(latent_depth, None, points_slice, is_eval=False)
        pred_slice, attn_slice = impl_network(latent_depth, mask, points_slice, is_eval=False)
        occ_slice, class_slice = pred_slice[:,:,0].squeeze(-1), pred_slice[:,:,1:]
        occ.append(occ_slice)
        attn.append(attn_slice.detach())
        text.append(class_slice)
    # [B, N, N*N] -> [B, N, N, N]
    occ = torch.stack(occ, dim=1).view(batch_size, N, N, N)
    occ = torch.sigmoid(occ)
    text = torch.stack(text, dim=1).view(batch_size, N, N, N, 128)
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
    return occ, text, images_vis if vis_attn else None



def convert_to_explicit_visualization(opt, level_grids, level_grids_visual, isoval=0., to_pointcloud=False):
    N = len(level_grids)
    meshes = [None]*N
    pointclouds = [None]*N if to_pointcloud else None
    pointclouds_labels = [None]*N if to_pointcloud else None
    threads = [threading.Thread(target=convert_to_explicit_worker_visualization,
                                args=(opt, i, level_grids[i], level_grids_visual[i], isoval, meshes),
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


def convert_to_explicit_worker_labels(opt, i, level_vox_i, label_grid_i, isoval, meshes, pointclouds=None, pointclouds_labels=None):
    """Like convert_to_explicit_worker_visual but takes pre-computed integer labels [N,N,N]."""
    vertices, faces = mcubes.marching_cubes(level_vox_i, isovalue=isoval)
    S = level_vox_i.shape[0]
    range_min, range_max = opt.eval.range
    vertices = vertices / S * (range_max - range_min) + range_min
    voxel_coords = (vertices - range_min) / (range_max - range_min) * S
    voxel_coords = np.clip(voxel_coords, 0, S - 1).astype(np.int32)
    vertex_labels = label_grid_i[voxel_coords[:, 0], voxel_coords[:, 1], voxel_coords[:, 2]]
    vertex_colors = np.array([part_id_to_rgb(int(l)) for l in vertex_labels], dtype=np.float32)
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.visual.vertex_colors = (vertex_colors * 255).astype(np.uint8)
    meshes[i] = mesh
    if pointclouds is not None:
        if len(mesh.triangles) != 0:
            points, point_labels = sample_with_labels(mesh, vertex_labels, opt)
        else:
            points = np.zeros([opt.eval.num_points, 3])
            point_labels = np.zeros([opt.eval.num_points])
        pointclouds[i] = points
        pointclouds_labels[i] = point_labels


def convert_to_explicit_direct_labels(opt, level_grids, label_grids, isoval=0., to_pointcloud=False):
    """Convert level grids to mesh/pointcloud using pre-computed integer label grids [B,N,N,N]."""
    N = len(level_grids)
    meshes = [None] * N
    pointclouds = [None] * N if to_pointcloud else None
    pointclouds_labels = [None] * N if to_pointcloud else None
    threads = [threading.Thread(
        target=convert_to_explicit_worker_labels,
        args=(opt, i, level_grids[i], label_grids[i], isoval, meshes),
        kwargs=dict(pointclouds=pointclouds, pointclouds_labels=pointclouds_labels),
        daemon=False) for i in range(N)]
    for t in threads: t.start()
    for t in threads: t.join()
    if to_pointcloud:
        pointclouds = np.stack(pointclouds, axis=0)
        pointclouds_labels = np.stack(pointclouds_labels, axis=0)
        return meshes, pointclouds, pointclouds_labels
    return meshes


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


colors = [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
          [1, 0, 1],
          [1, 1, 0],
          [0, 1, 1],
          [0.2, 0.3, 0.7],
          [1.0, 0.5, 1.0],
          [0.1, 0.9, 0.1],
          [0.2, 0.3, 0.7],
          [1.0, 0.5, 1.0],
          [0.1, 0.9, 0.1],
          [0.2, 0.3, 0.7],
          [1.0, 0.5, 1.0],
          [0.1, 0.9, 0.1],
          ]

def part_id_to_rgb(part_id):
    # `colors` only has 15 entries, but some categories have more canonical
    # parts (e.g. PartNet's Lamp has 16) -- this is purely cosmetic mesh
    # vertex coloring (not used in mIoU), so wrap around rather than crash.
    return colors[part_id % len(colors)]
    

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
    # mesh = trimesh.Trimesh(vertices, faces)
    # meshes[i] = mesh
    vertex_colors = np.array([part_id_to_rgb(pid) for pid in vertex_labels], dtype=np.float32)
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.visual.vertex_colors = (vertex_colors * 255).astype(np.uint8)
    meshes[i] = mesh
    if pointclouds is not None:
        if len(mesh.triangles)!=0:
            points, point_labels = sample_with_labels(mesh, vertex_labels, opt)
            # points = mesh.sample(opt.eval.num_points)
        else:
            points = np.zeros([opt.eval.num_points, 3])
            point_labels = np.zeros([opt.eval.num_points])  
        pointclouds[i] = points
        pointclouds_labels[i] = point_labels      


def convert_to_explicit_worker_visualization(opt, i, level_vox_i, level_visual_i, isoval, meshes, pointclouds=None, pointclouds_labels=None):
    """
    Args: 
      Based on the prediction, we would hava a visual embedding. Then we would make a dot product based on the provided visual embedding and our provided text embeddings to make their predictions. 
    Inputs:
      level_vox_i: the SDF prediction
      level_visual_i: the visual embedding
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
    mesh = trimesh.Trimesh(vertices, faces)
    meshes[i] = mesh
    if pointclouds is not None:
        if len(mesh.triangles)!=0:
            points, point_labels = sample_with_labels(mesh, voxel_embeds, opt)
            # points = mesh.sample(opt.eval.num_points)
        else:
            points = np.zeros([opt.eval.num_points, 3])
            point_labels = np.zeros([opt.eval.num_points])  
        pointclouds[i] = points
        pointclouds_labels[i] = point_labels  



def sample_with_labels(mesh, vertex_labels, opt):
    points, face_ids = mesh.sample(opt.eval.num_points, return_index=True)
    tri_vertices = mesh.faces[face_ids]
    point_labels = vertex_labels[tri_vertices[:,0]]
    return points, point_labels
    
    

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
    pc_max = pc.max(dim=1, keepdim=True).values
    pc_min = pc.min(dim=1, keepdim=True).values
    pc_mean = (pc_max + pc_min)/2.0
    pc_zmean = pc - pc_mean
    scale = torch.norm(pc_max - pc_min, dim=-1, keepdim=True)
    pc_normalized = pc_zmean / (scale + 1.e-7)
    return pc_normalized

@torch.no_grad()
def eval_metrics_default(opt, var, impl_network, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, _, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.mask_input_map, points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    # level_grids: a list of length B, each is [N, N, N]
    *level_grids, = level_vox.cpu().numpy()
    # Use shape-only reconstruction (no text embeddings needed)
    meshes, pointclouds = convert_to_explicit(opt, level_grids, isoval=0.5, to_pointcloud=True)
    var.mesh_pred = meshes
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
    assert dist_acc.shape[1] == opt.eval.num_points
    var.cd_acc = dist_acc.mean(dim=1)
    var.cd_comp = dist_comp.mean(dim=1)
    return dist_acc.mean(), dist_comp.mean()

@torch.no_grad()
def text_encoder(opt, part_names):
    part_list = []
    for part_name in part_names:
        part, cate = part_name.split(" of ")[0], part_name.split(" of ")[-1]
        if not part == "other" or not part == "outlier":
            part_list.append(part_name)
    model, _ = clip.load("ViT-B/16")
    prompts = torch.cat([clip.tokenize(text) for text in part_list]).cuda()
    with torch.no_grad():
        text_features = model.encode_text(prompts)
    # clip.load() puts the model (and its outputs) in fp16 on CUDA by default;
    # cast back to fp32 here so this matches part_feat/graph.text_emb dtype at
    # the call site (eval_metrics_default_part does part_feat_norm @ this.T).
    text_features = text_features.float()
    text_features = F.avg_pool1d(text_features, kernel_size=4, stride=4)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features


@torch.no_grad()
def eval_metrics_default_part(opt, var, impl_network, graph=None, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, level_text, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.mask_input_map, points_3D, var.rgb_input_map, vis_only)
    if attn_vis:
        var.attn_vis = attn_vis
    var.eval_vox = points_3D.view(batch_size, -1, 3)
    *level_grids, = level_vox.cpu().numpy()

    # data.synthetic (ShapeNet55/objaverse) GT has no discrete per-point part
    # labels -- only continuous visual_embeddings -- so Part-IoU is neither
    # computable nor meaningful there. Added 2026-07-24: this function used to
    # unconditionally call load_part_names()/part_shape_iou() below, which
    # crashed with KeyError on any category not in the ShapeNetPart-only
    # cat2part dict (e.g. ShapeNet55 synset IDs), and would have crashed again
    # on var.dpc.label (never set for this dataset) even if that were fixed.
    has_part_labels = hasattr(var.dpc, 'label')

    if not has_part_labels:
        meshes, pointclouds = convert_to_explicit(opt, level_grids, isoval=0.5, to_pointcloud=True)
    # ── Gate-attention path (same as training) ────────────────────────────────
    # level_text: [B, N, N, N, 128] — per-voxel point embeddings from impl_network
    # part_feat:  [B, 10, 128]      — DETR part queries (computed in graph.forward)
    # fuse:       gate attention → mask scores [B, N³, 10]
    # q2l:        part_feat · text_emb → query-to-label mapping [B, 10]
    elif graph is not None and hasattr(var, 'part_feat'):
        N_side      = level_text.shape[1]
        voxel_pts   = level_text.view(batch_size, -1, 128)              # [B, N³, 128]
        part_feat   = var.part_feat                                      # [B, 10, 128]

        # Gate attention: same fuse module used during training
        mask_scores = graph.fuse(voxel_pts, part_feat, normalize="softmax")  # [B, N³, 10]

        # Query → text label via part_feat · text_emb (same as training text_scores)
        part_feat_norm = F.normalize(part_feat, dim=-1)                  # [B, 10, 128]
        text_emb_norm  = F.normalize(graph.text_emb, dim=-1)            # [296, 128]
        text_logits    = part_feat_norm @ text_emb_norm.T                # [B, 10, 296]

        # Get category-local text embeddings for label mapping
        parts_list     = load_part_names(opt, var)
        text_embeddings = text_encoder(opt, parts_list)                  # [K, 128]
        K = text_embeddings.shape[0]
        text_emb_K_norm = F.normalize(text_embeddings, dim=-1)          # [K, 128]
        q2l_logits = part_feat_norm @ text_emb_K_norm.T                 # [B, 10, K]
        q2l = q2l_logits.argmax(dim=-1)                                  # [B, 10] query→local label

        # Per-voxel label: query with max mask score → its text label
        pt_query = mask_scores.argmax(dim=-1)                            # [B, N³]
        pt_label = torch.gather(q2l, 1, pt_query)                       # [B, N³]
        pt_label_np = pt_label.cpu().numpy().reshape(batch_size, N_side, N_side, N_side)

        meshes, pointclouds, pointclouds_labels = convert_to_explicit_direct_labels(
            opt, level_grids, pt_label_np, isoval=0.5, to_pointcloud=True)
    else:
        # Fallback: direct visual embedding → text similarity (old path)
        *level_grids_text, = level_text.cpu().numpy()
        parts_list      = load_part_names(opt, var)
        text_embeddings = text_encoder(opt, parts_list)
        meshes, pointclouds, pointclouds_labels = convert_to_explicit_visual(
            opt, level_grids, level_grids_text, text_embeddings, isoval=0.5, to_pointcloud=True)

    var.mesh_pred      = meshes
    var.dpc_pred       = torch.tensor(pointclouds,        dtype=torch.float32, device=opt.device)
    if has_part_labels:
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
    if has_part_labels:
        if opt.data.dataset_test=="shapenetpart":
            index = index_start[var.category[0]]
            var.dpc.label = var.dpc.label - index
        _, mean_iou = part_shape_iou(var.dpc_pred, var.dpc.points, var.dpc_pred_labels, var.dpc.label, parts_list)
        # cd = part_chamfer_distance(var.dpc_pred, var.dpc.points, var.dpc_pred_labels, var.dpc.label, parts_list)
        cd = torch.tensor(0).float()
        var.part_iou = torch.tensor(mean_iou)
        var.part_cd = cd
        print(mean_iou)
    else:
        # No discrete part labels available for this dataset (see has_part_labels
        # above) -- Part-IoU isn't computable, report 0 rather than crashing.
        var.part_iou = torch.tensor(0.0)
        var.part_cd = torch.tensor(0.0)
    return dist_acc.mean(), dist_comp.mean(), var.part_iou.mean(), var.part_cd.mean()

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

def load_part_names(opt, var):
    """
    Avoid to modify the original code, we define the part file within the code. 
    """
    category = var.category
    if opt.data.dataset_test == "partnet":
        import os as _os; part_file = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "assets", "part_dict.npy")
        part_names = np.load(part_file, allow_pickle=True).item()
        part_list = part_names[category[0]]
        # Bucket
        # part_list = ["the lid of Bucket is that covers the bucket opening and sits on the top rim, typically a round snap-on lid ", "the handle of Bucket is to used to carry the bucket, typically an arched loop attached on two sides near the rim", "the body of Bucket is that forms the main bucket container and side walls that hold the contents, typically a cylindrical or slightly tapered body"]
        #"the wing part used for flight or aerodynamic lift, typically a flat airfoil-like structure extending from a body of Bucket", "the headlight part used to emit forward light, typically a front-facing lamp housing on a vehicle of Bucket", "the keyboard part used for typing input, typically a panel of keys arranged in rows of Bucket"]
        
        # Dispenser
        # part_list = ['other of Dispenser', 'the pressing lid of Dispenser is on the top of the dispenser used to press and dispense, typically a push-down top cap', 'the body of Dispenser is that forms the main dispenser container holding the contents, typically a cylindrical or rectangular body of Dispenser', 'the handle of Bucket is used to carry or grip the dispenser, typically a side handle attached to the dispenser body', 'outlier of Dispenser']
        # "the wing part used for flight or aerodynamic lift, typically a flat airfoil-like structure extending from a body of Dispenser", "the headlight part used to emit forward light, typically a front-facing lamp housing on a vehicle of Dispenser", "the keyboard part used for typing input, typically a panel of keys arranged in rows of Dispenser"]
        
        # foldingChair
        # part_list = ['the seat part that you sit on, forming the main sitting surface of the folding chair, typically a flat padded or rigid seat of FoldingChair', 'the back legs part that supports the rear of the folding chair and contacts the ground, typically a pair of rear folding legs of FoldingChair', 'outlier of FoldingChair', 'the body part that forms the main folding chair frame connecting the seat and legs, typically the central folding frame structure of FoldingChair', "the wing part used for flight or aerodynamic lift, typically a flat airfoil-like structure extending from a body of FoldingChair", "the headlight part used to emit forward light, typically a front-facing lamp housing on a vehicle of FoldingChair", "the keyboard part used for typing input, typically a panel of keys arranged in rows of FoldingChair"]
        
        # KitchenPot
        # part_list = ['the body part that forms the main kitchen pot container and holds the contents, typically a deep round pot body with side walls of KitchenPot', 'outlier of KitchenPot', 'the button part on the kitchen pot used to press or control a function, typically a small push button on the handle or body of KitchenPot', 'the lid part that covers the kitchen pot opening and sits on the top rim, typically a round fitted lid with a knob on top of KitchenPot', "the wing part used for flight or aerodynamic lift, typically a flat airfoil-like structure extending from a body of KitchenPot", "the headlight part used to emit forward light, typically a front-facing lamp housing on a vehicle of KitchenPot", "the keyboard part used for typing input, typically a panel of keys arranged in rows of KitchenPot"]
        
        # Toilet
        # part_list = ['the seat of Toilet is that you sit on, forming the ring-shaped seating surface around the bowl opening ', 'the button part of Toilet is used to flush the toilet, typically a push button on the top of the tank lid', 'the lid part of Toilet is that covers the toilet seat and bowl opening, typically a flat hinged cover attached at the back', 'the base body of Toilet is that forms the main toilet structure including the bowl and bottom base, typically the large fixed porcelain body on the floor']
        # "the wing part used for flight or aerodynamic lift, typically a flat airfoil-like structure extending from a body of Toilet", "the headlight part used to emit forward light, typically a front-facing lamp housing on a vehicle of Toilet", "the keyboard part used for typing input, typically a panel of keys arranged in rows of Toilet"]
    elif opt.data.dataset_test == "objaverse":
        part_names = var.names
        part_list = []
        for part_name in part_names.values():
            part = part_name[0] + " of " + category[0]
            part_list.append(part)
    else:
        # category[0] may be a synset ID (e.g. '04099429') or a human-readable
        # name (e.g. 'Rocket') depending on the dataset.  id2name maps IDs → names.
        cat_human = id2name.get(category[0], category[0])
        part_names = cat2part[cat_human]
        part_list = []
        for part_name in part_names:
            part = part_name + " of " + cat_human
            part_list.append(part)
        # Bag
        # part_list = ['The handle is the short grip used to carry the bag by hand of Bag', 'The body is the main storage compartment that holds the bag contents of Bag']
        
        # Guitar
        # part_list = ['The head is the end section that holds the tuning pegs for adjusting string tension of Guitar', 'The neck is the long narrow part that connects the body to the head and supports the fretboard of Guitar', 'The body is the large main section that amplifies sound and supports the other guitar parts of Gituar']
        
        #Rocket
        parr_list = ["The body is the main central structure that contains the rocket internal components and payload of Rocket", "The nose is the pointed front part that helps the rocket move efficiently through the air of Rocket", "The fin is the flat stabilizing surface attached to the lower body to help control direction of Rocket"]
    # part_list = ['outlier of Window', 'translation of Window', 'rotation of Window', 'base_body of Window']
    # part_list = ["outlier of Window", "handle of Window", "glass of Window", "base_body of Window"]
    # part_list = ['top of Table', 'leg of Table', 'drawer of Table']
    print(part_list)
    return part_list

def eval_metrics_BF(opt, var, impl_network, vis_only=False):
    points_3D = get_dense_3D_grid(opt, var) # [B, N, N, N, 3]
    batch_size = points_3D.shape[0]
    level_vox, _, attn_vis = compute_level_grid(opt, impl_network, var.latent_depth, var.mask_input_map, points_3D, var.rgb_input_map, vis_only)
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
    part_iou, part_cd = [], []
    for i in range(batch_size):
        # best_acc, best_comp, best_fscore, best_pred, best_gt = \
        #         brute_force_search(var.dpc_pred[i], var.dpc.points[i], opt.eval.f_thresholds, opt.device)
        # rotate the prediction
        # var.dpc_pred[i] = best_pred.clone()
        # var.dpc.points[i] = best_gt.clone()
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
    

def extract_feature_maps(opt, var):
    model, _ = clip.load("ViT-B/16")
    model.to("cuda")
    segmentor = Extractor(model)
    segmentor = segmentor.to("cuda")
    segmentor.eval()
    
    with torch.no_grad():
        is_seen, point_loc_in_img, feat = segmentor(var.dpc_pred)
        feat = feat.reshape(-1, 10, 196, 512)
        iou, cd = part_evaluation(opt, var, model, feat, var.dpc.label, is_seen, point_loc_in_img, var.dpc_pred, var.dpc.points)
    return iou, cd
        
    
def part_evaluation(opt, var, model, test_feat, test_label, test_ifseen, test_pointloc, pred_points, gt_points):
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
    iou, cd = run_epoch(test_feat, test_label, test_ifseen, test_pointloc, text_feat, part_num, part_names, pred_points, gt_points)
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
    label = val_label.reshape(b, 100000)
    # class_id = torch.Tensor([cat2id[class_choice]] * point_seg.shape[0])
    _, mean_iou = part_shape_iou(pred_points, gt_points, point_seg, label, parts_list) 
    cd = part_chamfer_distance(pred_points, gt_points, point_seg, label, parts_list)   
    return mean_iou, cd


def part_shape_iou(pred_points, gt_points, pred_labels, gt_labels, parts_list):
    pred_points = pred_points.squeeze(0).detach().cpu().numpy()
    gt_points = gt_points.squeeze(0).detach().cpu().numpy()
    gt_labels = gt_labels.squeeze(0).detach().cpu().numpy()
    pred_labels = pred_labels.squeeze(0).detach().cpu().numpy()
    ignore_names = ["other", "outlier"]
    ignore_parts = {i for i, name in enumerate(parts_list) if name.lower() in ignore_names}
    
    if pred_points.ndim == 3:
        pred_points = pred_points[0]
        gt_points = gt_points[0]
        pred_labels = pred_labels[0]
        gt_labels = gt_labels[0]
        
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
    label1 = label1.squeeze(0)
    if label2.ndim == 3:
        label2 = label2[0]
    if label1.ndim == 3:
        label1 = label1[0]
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
    chamfer_dist = torch.tensor(0)
    # unique_label1 = torch.unique(label1[index].view(-1), dim=0)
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
    return chamfer_dist/N
    

def eval_metrics(opt, var, impl_network, graph=None, vis_only=False):
    if opt.eval.brute_force:
        return eval_metrics_BF(opt, var, impl_network, vis_only)
    else:
        return eval_metrics_default_part(opt, var, impl_network, graph=graph, vis_only=vis_only)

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
