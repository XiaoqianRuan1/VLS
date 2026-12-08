import pandas as pd
import open3d as o3d
import numpy as np
import json
import os
import glob
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import h5py
import clip
import torch
import torch.nn.functional as F

id2cat = ['airplane', 'bag', 'cap', 'car', 'chair', 'earphone', 'guitar', 'knife', 'lamp', 'laptop', 
        'motorbike', 'mug', 'pistol', 'rocket', 'skateboard', 'table']
index_start = [0, 4, 6, 8, 12, 16, 19, 22, 24, 28, 30, 36, 38, 41, 44, 47]
NUM_POINTS = 2048

def get_names():
    file_path = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/part_name/idx_to_cate.txt"
    idx2name = {}
    with open(file_path, "r") as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            part_element = line.split("\n")[0]
            idx, name = part_element.split(" ")[0], " ".join(part_element.split(" ")[1:])
            idx2name[idx] = name
    return idx2name  


def generate_part_ground_truth(folder):
    # This file contains three items: data[2048, 2048, 3]: which for different instances containing 2048 points, label[2048, 1]: 2048 instances representing their category, seg[2048,2048]: 2048 instances representing part label for each point
    # save them as .npy files
    file_paths = glob.glob(os.path.join(folder, "*.h5"))
    file_dict = {}
    for file_path in file_paths:
        file_name = file_path.split("/")[-1].split(".")[0]
        idx_file = os.path.join(folder, file_name+"_id2file.json")
        with h5py.File(file_path, "r") as f:
            data = f["data"][:]
            label = f["label"][:]
            seg = f["seg"][:]
        with open(idx_file, "r") as f:
            cate_files = json.load(f)
            for i, cate_file in enumerate(cate_files):
                cate, idx = cate_file.split("/")[0], cate_file.split("/")[-1].split(".")[0]
                if cate in file_dict.keys():
                    file_dict[cate].append({"idx": idx, "data": data[i], "label": label[i], "seg": seg[i]})
                else:
                    file_dict[cate] = [{"idx": idx, "data": data[i], "label": label[i], "seg": seg[i]}]
    return file_dict
    
def write_npy_file(output_folder, file_dict):
    for cate in file_dict.keys():
        if not os.path.exists(os.path.join(output_folder, cate)):
            os.makedirs(os.path.join(output_folder, cate))
        elements = file_dict[cate]
        for element in elements:
            idx = element["idx"]
            assert len(element["label"]) == 1
            cate_index = id2cat[element["label"][0]]
            idx2name = get_names()
            if cate_index == idx2name[cate]:
                output_file = os.path.join(output_folder, str(cate), str(cate)+"_"+str(idx)+".npy")
                save_dict = {"data": element["data"], "seg": element["seg"]}
                np.save(output_file, save_dict)
            else:
                print("This is wrong!")

def calculate_text_similarity(part_file, top_k=10):
    data = np.load(part_file, allow_pickle=True).item()
    part_index = data["part_idx"]
    part_name = data["part_name"]
    model, _ = clip.load("ViT-B/16")
    prompts = torch.cat([clip.tokenize(text) for text in part_name]).cuda()
    # Generate the text features and normalize them
    with torch.no_grad():
        text_features = model.encode_text(prompts)
    text_features = F.avg_pool1d(text_features, kernel_size=4, stride=4)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    similarity = text_features @ text_features.T
    similarity_np = similarity.cpu().numpy()
    np.fill_diagonal(similarity_np, -1.0)

    # Print top-k similar parts
    for i, name in enumerate(part_name):
        sims = similarity_np[i]
        top_indices = sims.argsort()[::-1][:top_k]
        print(f"\nTop {top_k} similar parts for \"{name}\":")
        for rank, j in enumerate(top_indices, 1):
            print(f"  {rank}. {part_name[j]} (similarity = {sims[j]:.4f})")
    """
    df = pd.DataFrame(similarity_np, index=part_name, columns=part_name)
    df.to_csv("similarity_matrix.csv", float_format="%.4f")
    print("Saved similarity matrix to similarity_matrix.csv")
    """
    
def calculate_category_similarity(cate_file):
    with open(cate_file, "r") as f:
        lines = f.readlines()
        part_name = []
        for line in lines:
            line = line.split("\n")[0].split(" ")[1]
            part_name.append(line)
    model, _ = clip.load("ViT-B/16")
    prompts = torch.cat([clip.tokenize(text) for text in part_name]).cuda()
    # Generate the text features and normalize them
    with torch.no_grad():
        text_features = model.encode_text(prompts)
    text_features = F.avg_pool1d(text_features, kernel_size=4, stride=4)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    similarity = text_features @ text_features.T                
    similarity_np = similarity.cpu().numpy()
    df = pd.DataFrame(similarity_np, index=part_name, columns=part_name)
    df.to_csv("similarity_matrix.csv", float_format="%.4f")
    print("Saved similarity matrix to similarity_matrix.csv")

def generate_structured_sdf_data_from_dict_npy(
    sdf_npy_path,
    output_npy_path
):
    """
    Args:
        sdf_npy_path (str): .npy file containing dict with keys 'points' and 'sdf'
        output_npy_path (str): path to save final .npy file
    """

    # === Find mesh
    
    for sdf_npy_path in sdf_npy_paths:
        cate, cate_and_index = sdf_npy_path.split("/")[-2], sdf_npy_path.split("/")[-1].split(".")[0]
        index = cate_and_index.split("_")[-1]
        # === Load SDF dict from .npy
        sdf_data = np.load(sdf_npy_path, allow_pickle=True).item()
        sampled_points = sdf_data['sample_pt']  # shape (N, 3)
        sampled_sdf = sdf_data['sample_sdf']        # shape (N,)
        # === Save output dict
        R_x_pos90 = np.array([
        [1, 0,  0],
        [0, 0, -1],
        [0, 1,  0]
        ])
        points_rotated = sampled_points @ R_x_pos90.T
        output_dict = {
            'sample_pt': points_rotated.astype(np.float32),       # (N, 3)
            'sample_sdf': sampled_sdf.astype(np.float32),             # (N,)
        }
        if not os.path.exists(os.path.join(output_npy_path, cate)): os.makedirs(os.path.join(output_npy_path, cate))
        output_npy_file = os.path.join(output_npy_path, cate, str(cate)+"_"+str(index)+".npy")
        np.save(output_npy_file, output_dict)
        print(f"? Saved to {output_npy_file} with fields: points, sdf")


        
if __name__ == "__main__":
    """
    sdf_npy_paths = glob.glob("objaverse/*/*.npy")
    output_npy_path = "Objaverse_LVIS"
    generate_structured_sdf_data_from_dict_npy(sdf_npy_paths, output_npy_path)
    """
    """
    folder = "/mnt/sde1/xiaoqianruan/PointCLIP_V2-main/zeroshot_seg/data/shapenet_part_seg_hdf5_data/"
    output_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/part_points"
    file_dict = generate_part_ground_truth(folder)
    write_npy_file(output_folder, file_dict)
    """
    part_file = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/part_name/shapenet_part.npy"
    calculate_text_similarity(part_file)
    # cate_file = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/part_name/idx_to_cate.txt"
    # calculate_category_similarity(cate_file)