import os
import numpy as np
import torch
import torchvision.transforms.functional as torchvision_F
import PIL
import utils.camera as camera
import torch.nn.functional as F
import random

from . import base

class Dataset(base.Dataset):

    def __init__(self, opt, split="train", load_3D=True):
        """
        Testing code, which only contains the shapenetpart.
        """
        if split == "test":
            split = "val"
        
        super().__init__(opt, split)
        self.path = "/mnt/sde1/xiaoqianruan/ZeroShape1/data/home/ubuntu/data/processed_final_versions_synthetic/PartNet/"
        self.opt = opt
        self.load_3D = load_3D
        self.cat_names = [name[:-5] for name in os.listdir(os.path.join(self.path, "unseen_list")) if name.endswith(".list")]
        # self.cat_names = ["Lamp"] 
        self.cat_names = [opt.category]
        
        
        # mapping from category name to label
        accum_idx = 0
        self.cat2label = {}
        for cat in self.cat_names:
            self.cat2label[cat] = accum_idx
            accum_idx += 1
            
        # mapping from label to category name
        self.label2cat = self.cat_names
        self.list = self.get_list(opt)
        
    def get_list(self, opt, k=1000, seed=0):
        data_list = []
        for cat in self.cat_names:
            list_fname = f"{self.path}/unseen_list/{cat}.list"
            if not os.path.exists(list_fname):
                continue
            lines = open(list_fname).read().splitlines()
            for i, img_fname in enumerate(lines):
                name = '.'.join(img_fname.split('.')[:-1])
                object_name = name.split('_')[-2]
                sample_id = name.split('_')[-1]
                data_list.append((cat, object_name, sample_id))
        # rng = random.Random(seed)
        # k = min(k, len(data_list))
        # return rng.sample(data_list, k)
        return data_list

    def id_filename_mapping(self, opt, outpath):
        outfile = open(outpath, 'w')
        for i in range(len(self.list)):
            category, object_name, sample_id = self.list[i]
            fname = f"{category}/{category}_{object_name}_{sample_id}"
            image_fname = f"{self.path}/images_processed/{fname}.png"
            mask_fname = f"{self.path}/masks/{fname}.png"
            pc_fname = f"{self.path}/part_points_processed/{fname}.npy"
            outfile.write("{} {} {} {}\n".format(i, image_fname, mask_fname, pc_fname))
        outfile.close()

    def get_camera(self, idx):
        category, object_name, sample_id = self.list[idx]
        # fname = f"{category}/{category}_{object_name}_{sample_id}"
        fname = f"Bottle/Bottle_3398_{sample_id}"
        extr_fname = "{}/camera_data/extr/{}.npy".format(self.path, fname)
        Rt = torch.tensor(np.load(extr_fname)).float()
        f = 1.3875
        K = torch.tensor([[f*self.opt.W, 0, self.opt.W/2],
                        [0, f*self.opt.H, self.opt.H/2],
                        [0, 0, 1]]).float()
        return K, Rt

    def get_1d_bounds(self, arr):
        nz = np.flatnonzero(arr)
        return nz[0], nz[-1]

    def get_bbox_from_mask(self, mask, thr=0.5):
        # bbox in xywh
        mask_np = np.array(mask)
        masks_for_box = (mask_np >= thr).astype(np.float32)
        if masks_for_box.sum() <= 10:
            return None
        x0, x1 = self.get_1d_bounds(masks_for_box.sum(axis=-2))
        y0, y1 = self.get_1d_bounds(masks_for_box.sum(axis=-1))
        return x0, y0, x1, y1

    def get_image(self, idx):
        category, object_name, sample_id = self.list[idx]
        fname = f"{category}/{category}_{object_name}_{sample_id}"
        image_fname = "{}/images_processed/{}.png".format(self.path, fname)
        image = PIL.Image.open(image_fname).convert("RGB")
        return image

    def get_depth(self, idx):
        category, object_name, sample_id = self.list[idx]
        fname = f"{category}/{category}_{object_name}_{sample_id}"
        depth_fname = "{}/depth/{}.npy".format(self.path, fname)
        depth = torch.tensor(np.load(depth_fname)).float().unsqueeze(0)
        assert depth.shape[1] == self.opt.H
        mask = 1 - (depth == 0).float()
        return depth, mask

    def preprocess_image(self, image, mask, bbox):
        opt = self.opt
        if image.size[0] != opt.W or image.size[1] != opt.H:
            image = image.resize((opt.W, opt.H))
        rgb = torchvision_F.to_tensor(image)
        if opt.data.bgcolor is not None:
            # replace background color using mask
            rgb = rgb * mask + opt.data.bgcolor * (1 - mask)
        return rgb

    def erode_mask(self, mask, iterations=5):
        # [H, W]
        mask_np = mask.squeeze(0).cpu().numpy().astype(np.uint8)
        mask_eroded = cv2.erode(mask_np, np.ones((3,3), np.uint8), iterations=iterations)
        mask_eroded = torch.tensor(mask_eroded).unsqueeze(0).float()
        if mask_eroded.sum() == 0:
            mask_eroded = self.erode_mask(mask, iterations=iterations-1)
        return mask_eroded

    def square_crop(self, opt, image, bbox=None, crop_ratio=1.):
        # crop to canonical image size
        x1, y1, x2, y2 = bbox
        h, w = y2-y1, x2-x1
        yc, xc = (y1+y2)/2, (x1+x2)/2
        S = max(h, w)*1.2
        # crop with random size (cropping out of boundary = padding)
        S2 = S*crop_ratio
        image = torchvision_F.crop(image, top=int(yc-S2/2), left=int(xc-S2/2), height=int(S2), width=int(S2))
        return image

    def get_pointcloud(self, idx):
        category, object_name, sample_id = self.list[idx]
        fname = f"{category}/{category}_{object_name}"
        pc_fname = "{}/part_points_processed/{}.npy".format(self.path, fname)
        pc = np.load(pc_fname, allow_pickle=True).item()
        points = torch.from_numpy(pc["points"]).float()
        labels = torch.from_numpy(pc["labels"]).long()
        dpc = {"points": points, "label": labels}
        return dpc

    def __getitem__(self, idx):
        category, object_name, sample_id = self.list[idx]
        sample = dict(
            category=category,
            idx=idx,
            category_label=self.cat2label[category],
            object_name=object_name,
            sample_id=sample_id,
        )
        # load camera
        K, Rt = self.get_camera(idx)
        R = np.zeros((3,4))
        R[:3,:3] = Rt[:3,:3]
        t = Rt[:3,3]
        t = camera.pose(t=t)
        pose = camera.pose.compose([R, t])
        sample.update(
            pose_gt=pose.float(),
            intr=K.float(),
        )
        
        # load images
        image = self.get_image(idx)
        depth, mask = self.get_depth(idx)
        bbox = self.get_bbox_from_mask(mask)
        rgb = self.preprocess_image(image, mask, bbox)
        sample.update(
            rgb_input_map=rgb,
            mask_input_map=mask,
            depth_input_map=depth,
        )
        
        if not self.load_3D:
            return sample
        
        # load point cloud
        dpc = self.get_pointcloud(idx)
        sample.update(dpc=dpc)

        return sample

    def __len__(self):
        return len(self.list)
    
    """
    # read the list file, return a list of (category, object_name, sample_id)
    def get_list(self, opt, split):
        data_list = []
        for cat in self.category_list:
            list_fname = f"{self.path}/unseen_list/{cat}.list"
            if not os.path.exists(list_fname):
                continue
            lines = open(list_fname).read().splitlines()
            lines = lines[:round(self.data_percentage*len(lines))]
            for i, img_fname in enumerate(lines):
                if i >= self.max_imgs: break
                name = '.'.join(img_fname.split('.')[:-1])
                object_name = name.split('_')[-2]
                sample_id = name.split('_')[-1]
                data_list.append((cat, object_name, sample_id))
        return data_list

    def id_filename_mapping(self, opt, outpath):
        outfile = open(outpath, 'w')
        for i in range(len(self.list)):
            category, object_name, sample_id = self.list[i]
            fname = f"{category}/{category}_{object_name}_{sample_id}"
            image_fname = f"{self.path}/images/{fname}.png"
            mask_fname = f"{self.path}/masks/{fname}.png"
            pc_name = f"{category}/{category}_{object_name}"
            pc_fname = f"{self.path}/part/{pc_name}.npy"
            outfile.write("{} {} {} {}\n".format(i, image_fname, mask_fname, pc_fname))
        outfile.close()

    def get_image(self, category, object_name, sample_id):
        fname = f"{category}/{category}_{object_name}_{sample_id}"
        image_fname = f"{self.path}/images_processed/{fname}.png"
        mask_fname = f"{self.path}/masks/{fname}.png"
        image = PIL.Image.open(image_fname).convert("RGB")
        mask = PIL.Image.open(mask_fname).convert("L")
        mask_np = np.array(mask)
        
        #binarize
        mask_np[mask_np <= 50] = 0
        mask_np[mask_np >= 50] = 1.0

        image = PIL.Image.merge("RGBA", (*image.split(), mask))
        bbox = self.get_bbox_from_mask(mask_np, 0.5)
        return image, bbox, mask
    
    def get_depth(self, category, object_name, sample_id):
        fname = f"{category}/{category}_{object_name}_{sample_id}"
        depth_fname = f"{self.path}/depth/{fname}.npy"
        depth = torch.tensor(np.load(depth_fname)).unsqueeze(0)
        assert depth.shape[1] == self.opt.H
        mask = 1 - (depth == 0).float()
        return depth, mask
    
    def get_camera(self, category, object_name, sample_id):
        fname = f"{category}/{category}_{object_name}_{sample_id}"
        intr_p = f"{self.path}/camera_data/intr/{fname}.npy"
        extr_p = f"{self.path}/camera_data/extr/{fname}.npy"
        Rt = np.load(extr_p)
        K = torch.from_numpy(np.load(intr_p))
        return K, Rt
        
    def get_pointcloud(self, category, object_name):
        fname = f"{category}/{category}_{object_name}"
        pc_fname = f"{self.path}/part_points_processed/{fname}.npy"
        pc = np.load(pc_fname)
        dpc = {"points":torch.from_numpy(pc).float()}
        return dpc
        
    def get_pointcloud_part(self, category, object_name):
        fname = f"{category}/{category}_{object_name}"
        pc_fname = f"{self.path}/part_points_processed/{fname}.npy"
        pc = np.load(pc_fname, allow_pickle=True).item()
        points = torch.from_numpy(pc["points"]).float()
        # labels = F.one_hot(torch.from_numpy(pc["part"]).long(), 50)
        labels = torch.from_numpy(pc["labels"]).long()
        # As for the ShapeNetPart, we evaluate the part iou category by category. Apply this new ground truth. 
        # If we evaluate them across all categories, we would use the original ground truth. 
        # labels_processed = self.convert_part_labels(category, labels)
        dpc = {"points": points, "part": labels}
        return dpc
        
    
    def get_pointcloud_part1(self, category, object_name):
        fname = f"{category}/{category}_{object_name}"
        pc_fname = f"{self.path}/part_points_processed/{fname}.npy"
        pc = np.load(pc_fname, allow_pickle=True).item()
        points = pc["data"]
        # labels = F.one_hot(torch.from_numpy(pc["part"]).long(), 50)
        labels = torch.from_numpy(pc["seg"]).long()
        # As for the ShapeNetPart, we evaluate the part iou category by category. Apply this new ground truth. 
        # If we evaluate them across all categories, we would use the original ground truth. 
        labels_processed = self.convert_part_labels(category, labels)
        dpc = {"points": torch.from_numpy(points).float(), "part": labels_processed}
        return dpc
    
    
    def get_gt_sdf(self, category, object_name):
        fname = f"{category}/{category}_{object_name}"
        gt_fname = f"{self.path}/gt_sdf/{fname}.npy"
        gt_dict = np.load(gt_fname, allow_pickle=True).item()
        gt_sample_points = torch.from_numpy(gt_dict['sample_pt']).float()
        gt_sample_sdf = torch.from_numpy(gt_dict['sample_sdf']).float() - 0.003
        return gt_sample_points, gt_sample_sdf
        
        
    def get_gt_sdf_part(self, category, object_name):
        fname = f"{category}/{category}_{object_name}"
        gt_fname = f"{self.path}/part_processed/{fname}.npy"
        gt_dict = np.load(gt_fname, allow_pickle=True).item()
        gt_sample_points = torch.from_numpy(gt_dict['sample_pt']).float()
        gt_sample_sdf = torch.from_numpy(gt_dict['sample_sdf']).float() - 0.003
        gt_sample_part = torch.tensor(gt_dict['index'], dtype=torch.long)
        # gt_sample_part = F.one_hot(torch.from_numpy(gt_dict['part_index']).long(), 50)
        return gt_sample_points, gt_sample_sdf, gt_sample_part

        
    def __getitem__(self, idx):
        opt = self.opt
        category, object_name, sample_id = self.list[idx]
        sample = dict(idx=idx)
        sample.update(
            category = category,
            obj = object_name,
            id = sample_id,
        )
        
        K, Rt = self.get_camera(category, object_name, sample_id)
        R = np.zeros((3,4))
        R[:3,:3] = Rt[:3,:3]
        t = Rt[:3,3]
        t = camera.pose(t=t)
        pose = camera.pose.compose([R, t])
        sample.update(
            pose_gt=pose.float(),
            intr=K.float(),
        )
        
        # load images
        image, bbox, mask = self.get_image(category, object_name, sample_id)
        depth, mask_input_map = self.get_depth(category, object_name, sample_id)
        rgb_input_map = self.preprocess_image(opt, image, bbox)
        sample.update(
            rgb_input_map=rgb_input_map,
            mask_input_map=mask_input_map,
            depth_input_map=depth,
        )
        
        if not self.load_3D:
            return sample

        # load point cloud
        # dpc = self.get_pointcloud(category, object_name)
        dpc = self.get_pointcloud_part(category, object_name)
        sample.update(dpc=dpc)
        
        # load gt sdf
        gt_sample_points, gt_sample_sdf, gt_sample_part = self.get_gt_sdf_part(category, object_name)
        
        # sample the sdf points if needed
        
        if opt.training.n_sdf_points:
            sample_idx = torch.randperm(gt_sample_points.shape[0])[:opt.training.n_sdf_points]
            gt_sample_points = gt_sample_points[sample_idx]
            gt_sample_sdf = gt_sample_sdf[sample_idx]
            gt_sample_part = gt_sample_part[sample_idx]
        sample.update(
            gt_sample_points=gt_sample_points,
            gt_sample_sdf=gt_sample_sdf,
            gt_sample_part=gt_sample_part,
        )

        return sample

    def get_1d_bounds(self, arr):
        nz = np.flatnonzero(arr)
        return nz[0], nz[-1]

    def get_bbox_from_mask(self, mask, thr):
        # bbox in xywh
        masks_for_box = (mask > thr).astype(np.float32)
        if masks_for_box.sum() <= 10:
            return None
        x0, x1 = self.get_1d_bounds(masks_for_box.sum(axis=-2))
        y0, y1 = self.get_1d_bounds(masks_for_box.sum(axis=-1))

        return x0, y0, x1, y1

    def preprocess_image(self, opt, image, bbox):
        if image.size[0] != opt.W or image.size[0] != opt.H:
            image = image.resize((opt.W, opt.H))
        image = torchvision_F.to_tensor(image)
        rgb = image[:3]
        return rgb
        
    def process_masks(self, opt, masks):
        if masks.size[0] != opt.W or masks.size[0] != opt.H:
            masks = masks.resize((1, opt.W, opt.H))
        masks = torchvision_F.to_tensor(masks)
        return masks

    def square_crop(self, image, bbox=None, crop_ratio=1.):
        x1, y1, x2, y2 = bbox
        h, w = y2-y1, x2-x1
        yc, xc = (y1+y2)/2, (x1+x2)/2
        S = max(h, w)*1.2
        # crop with random size (cropping out of boundary = padding)
        S2 = S*crop_ratio
        image = torchvision_F.crop(image, top=int(yc-S2/2), left=int(xc-S2/2), height=int(S2), width=int(S2))
        return image

    def __len__(self):
        return len(self.list)
    """