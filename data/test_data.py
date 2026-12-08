import os
import numpy as np
import torch
import glob
import pandas
import open3d as o3d
import trimesh

colors = [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
          [1, 0, 1],
          [1, 1, 0],
          [0, 1, 1],
          ]

def compare_three_points(path1, path2, path3):
    data1 = np.load(path1, allow_pickle=True).item()
    points1 = data1["points"]
    part1 = data1["part"]
    data2 = np.load(path2, allow_pickle=True).item()
    points2 = data2["data"]
    part2 = data2["seg"]
    points3 = np.load(path3)
    
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(points1)
    pcd1.paint_uniform_color([1, 0, 0])
    
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(points2)
    pcd2.paint_uniform_color([0, 0, 1])
    
    pcd3 = o3d.geometry.PointCloud()
    pcd3.points = o3d.utility.Vector3dVector(points3)
    pcd3.paint_uniform_color([0, 1, 0])
    
    o3d.visualization.draw_geometries([pcd1, pcd2, pcd3])
    
def compare_two_points(path1, path2):
    data1 = np.load(path1, allow_pickle=True).item()
    points1 = data1["points"]
    part1 = data1["part"]
    data2 = np.load(path2, allow_pickle=True).item()
    points2 = data2["points"]
    part2 = data2["part"]
    
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(points1)
    pcd1.paint_uniform_color([1, 0, 0])
    
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(points2)
    pcd2.paint_uniform_color([0, 0, 1])
    
    o3d.visualization.draw_geometries([pcd1, pcd2])    

def compare_two_files(path1, path2, cate):
    if cate not in ["03948459", "03624134"]:
        return
    data1 = np.load(path1, allow_pickle=True).item()
    points1 = data1["points"]
    part1 = data1["part"]
    points2, part2 = rotate_shapenetpart(path2, cate)
    
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(points1)
    pcd1.paint_uniform_color([1, 0, 0])
    
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(points2)
    pcd2.paint_uniform_color([0, 0, 1])
    
    o3d.visualization.draw_geometries([pcd1, pcd2])

    
def rotate_points(path, file, cate):
    data = np.load(path, allow_pickle=True).item()
    sample_points = data["points"]
    parts = data["part"]
    
    if cate in ["03948459", "04090263"]:
        R = trimesh.transformations.rotation_matrix(np.radians(90), [0, -1, 0])
        rotated_points = trimesh.transformations.transform_points(sample_points, R)
            
        R1 = trimesh.transformations.rotation_matrix(np.radians(90), [0, 0, -1])
        rotated_points = trimesh.transformations.transform_points(rotated_points, R1)
        
    elif cate in ["03624134"]:
        R = trimesh.transformations.rotation_matrix(np.radians(90), [0, -1, 0])
        rotated_points = trimesh.transformations.transform_points(sample_points, R)
        
    elif cate in ["02992529"]:
        R = trimesh.transformations.rotation_matrix(np.radians(180), [0, -1, 0])
        rotated_points = trimesh.transformations.transform_points(sample_points, R)
        
    elif cate in ["04401088", "04074963"]:
        rotated_points = sample_points
            
    else:
        R = trimesh.transformations.rotation_matrix(np.radians(180), [0, -1, 0])
        rotated_points = trimesh.transformations.transform_points(sample_points, R)
            
        R1 = trimesh.transformations.rotation_matrix(np.radians(90), [-1, 0, 0])
        rotated_points = trimesh.transformations.transform_points(rotated_points, R1)

    save_dict = {"points": rotated_points, "part": parts}
    np.save(file, save_dict)
    
    
def rotate_shapenetpart(path, cate):
    data = np.load(path, allow_pickle=True).item()
    points = data["points"]
    parts = data["part"]
    if cate in ["03948459"]:
        R = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        rotated_points = trimesh.transformations.transform_points(points, R)
        R1 = trimesh.transformations.rotation_matrix(np.radians(90), [0, 0, 1])
        rotated_points = trimesh.transformations.transform_points(rotated_points, R1)
    elif cate in ["03624134"]:
        R = trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0])
        rotated_points = trimesh.transformations.transform_points(points, R)
    else:
        R = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        rotated_points = trimesh.transformations.transform_points(points, R)
        R1 = trimesh.transformations.rotation_matrix(np.radians(180), [0, 1, 0])
        rotated_points = trimesh.transformations.transform_points(rotated_points, R1)
    return rotated_points, parts


def compare_two_sdf(path1, path2):
    data1 = np.load(path1, allow_pickle=True).item()
    points1 = data1["sample_pt"]
    sdf1 = data1["sample_sdf"]
    mask1 = np.abs(sdf1) < 0.003
    sample_points1 = points1[mask1]
    data2 = np.load(path2, allow_pickle=True).item()
    points2 = data2["sample_pt"]
    sdf2 = data2["sample_sdf"]
    mask2 = np.abs(sdf2) < 0.003
    sample_points2 = points2[mask2]
    
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(sample_points1)
    pcd1.paint_uniform_color([1, 0, 0])
    
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(sample_points2)
    pcd2.paint_uniform_color([0, 0, 1])
    
    o3d.visualization.draw_geometries([pcd1, pcd2])
    

if __name__ == "__main__":
    
    
    
    
    """
    paths1 = glob.glob("ShapeNetPart/part_SDF_processed/*/*.npy")
    folder = "/mnt/sde1/xiaoqianruan/ZeroShape1/data/home/ubuntu/data/processed_final_versions_synthetic/ShapeNet55/part_sdf_processed/"
    cates = []
    for path1 in paths1:
        cate, index = path1.split("/")[-2], path1.split("/")[-1].split(".")[0].split("_")[-1]
        print(cate, index)
        if cate in cates:
            continue
        # path2 = os.path.join("ShapeNetPart/part_points", str(cate), str(cate)+"_"+str(index)+".npy")
        # print(path2)
        path3 = os.path.join(folder, str(cate), str(cate)+"_"+str(index)+".npy")
        compare_two_sdf(path1, path3)
        # compare_two_points(path1, path2, path3)
        cates.append(cate)
    """
    
    """
    paths = glob.glob("/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/part_points_processed/*/*.npy")
    folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/new_part_points"
    for path in paths:
        cate, index = path.split("/")[-2], path.split("/")[-1].split(".")[0].split("_")[-1]
        print(cate, index)
        new_folder = os.path.join(folder, cate)
        if not os.path.exists(new_folder): os.makedirs(new_folder)
        file = os.path.join(new_folder, str(cate)+"_"+str(index)+".npy")
        # rotate_points(path, file, cate)
        rotated_points, parts = rotate_shapenetpart(path, cate)
        save_dict = {"points": rotated_points, "part": parts}
        np.save(file, save_dict)
    """
    """
    paths1 = glob.glob("ShapeNetPart/part_pointcloud/*/*.npy")
    cates = []
    for path1 in paths1:
        cate, index = path1.split("/")[-2], path1.split("/")[-1].split(".")[0].split("_")[-1]
        if cate in cates:
            continue
        print(cate, index)
        path2 = os.path.join("ShapeNetPart/new_part_points", str(cate), str(cate)+"_"+str(index)+".npy")
        compare_two_points(path1, path2)
        # compare_two_files(path1, path2, cate)
        cates.append(cate)
    """