import torch
import numpy as np
import open3d as o3d
from pytorch3d.renderer import (
    MeshRenderer, MeshRasterizer, SoftSilhouetteShader,
    RasterizationSettings, PerspectiveCameras
)
from pytorch3d.structures import Meshes
import glob
import os
from collections import defaultdict
from pytorch3d.io import load_objs_as_meshes
import matplotlib.pyplot as plt
import shutil



_R_col_adj = torch.Tensor([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
_R_row_adj = torch.Tensor([[0, 0, -1], [0, 1, 0], [1, 0, 0]])

def adjust_extrinsics(P):
    R, T = torch.split(P[:-1], [3, 1], dim=1)
    R = _R_row_adj @ R.T @ _R_col_adj
    return torch.cat([R, T], dim=1)

def visualize_cameras_and_mesh(mesh_file, extr_files, size=0.2):
    mesh = o3d.io.read_triangle_mesh(mesh_file)
    mesh.compute_vertex_normals()
    
    geometries = [mesh]

    for extr_file in extr_files:
        Rt = np.load(extr_file)

        Rt = np.linalg.inv(Rt)
        """
        pose = torch.Tensor(Rt)
        R, T = map(lambda t: t.squeeze(2), pose.unsqueeze(0).split([3,1],dim=2))
        R = R.contiguous().to("cuda")
        T = T.contiguous().to("cuda")
        
        # Create a camera frame
        cam_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
        
        # Transform it to the camera pose
        # cam_frame.rotate(R.T, center=(0,0,0))
        R = R.detach().cpu().numpy().reshape(3,3)
        T = T.detach().cpu().numpy().astype(np.float64).reshape(3)
        """
        R, T = Rt[:3, :3], Rt[:3, 3]
        # R_convert = np.array([[1, 0, 0],
        #               [0,-1, 0],
        #               [0, 0,-1]], dtype=np.float64)
        # R = R_convert @ R   # rotate into PyTorch3D convention
        cam_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
        cam_frame.rotate(R.T, center=np.zeros(3))
        cam_frame.translate(T)
        geometries.append(cam_frame)
    
    o3d.visualization.draw_geometries(geometries)

def rendering_depth(mesh_file, extr_camera_file, intr_camera_file, output_file):
    meshes = load_objs_as_meshes([mesh_file], load_textures=False)
    mesh = meshes[0]
    verts = mesh.verts_packed().contiguous().to("cuda")
    faces = mesh.faces_packed().contiguous().to("cuda")
    min_coord = verts.min(dim=0).values
    max_coord = verts.max(dim=0).values
    centroid = (min_coord + max_coord)/2.0
    m = (max_coord - min_coord).max() 
    norm_verts = (verts - centroid)/m
    mesh_p3d = Meshes(verts=[norm_verts], faces=[faces])
    
    W, H = 224, 224
    Rt = np.load(extr_camera_file) 
    Rt = np.linalg.inv(Rt)
    # K = np.load(intr_camera_file) 
    R = torch.tensor(Rt[:3, :3], dtype=torch.float32, device="cuda").unsqueeze(0) # [1,3,3] 
    T = torch.tensor(Rt[:3, 3], dtype=torch.float32, device="cuda").unsqueeze(0) # [1,3] 
    # R, T = Rt[:3, :3], Rt[:3, 3]
    """
    R_convert = torch.tensor([[1, 0, 0],
                      [0, -1, 0],
                      [0, 0, -1]], dtype=torch.float32, device="cuda")
    R = R_convert @ R   # rotate into PyTorch3D convention
    """
    # fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2] 
    fx, fy, cx, cy = 260.8117, 260.8117, 107.976, 106.635
    cameras = PerspectiveCameras(focal_length=((fx, fy),), 
                                principal_point=((cx, cy),), 
                                R=R, T=T, 
                                in_ndc=False, 
                                image_size=((H, W),),
                                device="cuda")
    
    raster_settings = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1)
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(mesh_p3d)
    depth_map = fragments.zbuf[0, ..., 0].cpu().numpy()
    plt.imshow(np.where(depth_map>0, depth_map, np.nan), cmap="plasma")
    plt.colorbar(); plt.show()
    np.save(output_file, depth_map)
    

def regenerate_depth(src_folder, dst_folder):
    src_files = glob.glob(os.path.join(src_folder, "*/*.npy"))
    for src_file in src_files:
        cate, name = src_file.split("/")[-2], src_file.split("/")[-1].split(".")[0]
        obj, index = name.split("_")[-2], name.split("_")[-1]
        index = int(index)
        if index < 18:
            index += 6
            string_index = str(index).zfill(4)
        else:
            index -= 18
            string_index = str(index).zfill(4)
        if not os.path.exists(os.path.join(dst_folder, cate)): os.makedirs(os.path.join(dst_folder, cate))
        dst_file = os.path.join(dst_folder, cate, str(cate)+"_"+str(obj)+"_"+string_index+".npy")
        print(src_file)
        print(dst_file)
        shutil.copy(src_file, dst_file)



if __name__ == "__main__":
    """
    image_files = glob.glob("/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/images_processed/*/*.png")
    mesh_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/dataset/whole_mesh/"
    extr_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/camera_data/extr"
    intr_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/camera_data/intr"
    output_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/depth"
    mesh_groups = defaultdict(list)
    for image_file in image_files:
        cate = image_file.split("/")[-2]
        name, index = image_file.split("/")[-1].split(".")[0].split("_")[-2], image_file.split("/")[-1].split(".")[0].split("_")[-1]
        print(cate, name, index)
        mesh_file = os.path.join(mesh_folder, name, "model.obj")
        extr_camera_file = os.path.join(extr_folder, index+".npy")
        intr_camera_file = os.path.join(intr_folder, index+".npy")
        if not os.path.exists(os.path.join(output_folder, cate)):
            os.makedirs(os.path.join(output_folder, cate))
        output_file = os.path.join(output_folder, cate, str(cate)+"_"+str(name)+"_"+str(index)+".npy")
        if os.path.exists(output_file): continue
        rendering_depth(mesh_file, extr_camera_file, intr_camera_file, output_file)
    
    
    
    extr_files = glob.glob("/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/camera_data/extr/*.npy")
    mesh_file = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/dataset/whole_mesh/100015/model.obj"
    visualize_cameras_and_mesh(mesh_file, extr_files)
    """
    src_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/depth/"
    dst_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/PartNet/depth_processed/"
    regenerate_depth(src_folder, dst_folder)
    
    