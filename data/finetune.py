import os as _os
OVP3R_DATA = _os.environ.get("OVP3R_DATA", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "datasets"))
import os
import errno
import numpy as np
import torch
import torchvision.transforms.functional as torchvision_F
import PIL
import utils.camera as camera

from . import base
from .synthetic import PARTNET_UNSEEN_CATEGORIES, SHAPENETPART_UNSEEN_CATEGORIES, SHAPENET55_UNSEEN_OVERLAP

# ShapeNetPart/lists/ folders are keyed by synset ID, not human name (confirmed
# 2026-07-25) -- SHAPENET55_UNSEEN_OVERLAP already has the correct synset ID for
# all 5 ShapeNetPart-unseen categories (Bag/Earphone/Guitar/Rocket/Table), so
# reuse it rather than hand-maintaining a second Table synset ID.
_SHAPENETPART_UNSEEN_SYNSETS = {SHAPENET55_UNSEEN_OVERLAP[c] for c in SHAPENETPART_UNSEEN_CATEGORIES}

# Per-category rotation corrections for ShapeNetPart point cloud GT (Euler angles XYZ, degrees)
# Verified against ShapeNet55 canonical orientation via exhaustive 90° grid search.
_SNP_ROTATIONS = {
    "03624134": (0,   90,   0),   # Knife
    "03948459": (0,   90,  90),   # Pistol
}
_SNP_DEFAULT_ROT = (90, 0, 180)


def _euler_to_rot(rx, ry, rz):
    """Euler angles (degrees, XYZ extrinsic order) → 3×3 rotation matrix."""
    rx, ry, rz = np.radians(rx), np.radians(ry), np.radians(rz)
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx),  np.cos(rx)]])
    Ry = np.array([[ np.cos(ry), 0, np.sin(ry)],
                   [0,           1, 0          ],
                   [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz),  np.cos(rz), 0],
                   [0,           0,          1]])
    return Rz @ Ry @ Rx
    

class Dataset(base.Dataset):

    def __init__(self, opt, split="train", load_3D=True):
        if split == "test":
            split = "val"
        
        super().__init__(opt, split)
        self.path = OVP3R_DATA + "/"
        self.opt = opt
        self.load_3D = load_3D
        self.subsets = opt.data.finetune.subset.split(',')
        self.category_dict = {}
        self.category_list = []
        for subset in self.subsets:
            subset_path = "{}/{}".format(self.path, subset)
            # categories = [name[:-5] for name in os.listdir(os.path.join(self.path, "seen_list")) if name.endswith(".list")]
            categories = [name[:-11] for name in os.listdir("{}/lists".format(subset_path)) if name.endswith("_train.list")]
            if getattr(opt.data.finetune, "exclude_unseen", False):
                if subset == "PartNet":
                    categories = [c for c in categories if c not in PARTNET_UNSEEN_CATEGORIES]
                elif subset == "ShapeNetPart":
                    categories = [c for c in categories if c not in _SHAPENETPART_UNSEEN_SYNSETS]
            self.category_dict[subset] = categories
            self.category_list += [cat for cat in categories]
        
        # for val set, we use only max 10 images per category (configurable via max_val_imgs)
        if split == "val":
            self.max_imgs = opt.data.finetune.get('max_val_imgs', 10)
            self.data_percentage = 1
        else:
            self.max_imgs = np.inf
            self.data_percentage = opt.data.finetune.percentage
        
        # dict that map category name to label
        self.cat2label = {}
        # list that map from label to category name
        self.label2cat = []
        accum_idx = 0
        for cat in self.category_list:
            self.cat2label[cat] = accum_idx
            self.label2cat.append(cat)
            accum_idx += 1
        
        # get data list
        self.list = self.get_list(opt, split)
    
    # read the list file, return a list of (category, object_name, sample_id)
    def get_list(self, opt, split):
        allowed_cats = opt.data.finetune.get('categories', None)
        if allowed_cats is not None:
            allowed_cats = set(str(c) for c in allowed_cats)
        data_list = []
        for subset in self.subsets:
            for cat in self.category_dict[subset]:
                if allowed_cats is not None and cat not in allowed_cats:
                    continue
                list_fname = f"{self.path}/{subset}/lists/{cat}_{split}.list"
                # list_fname = f"{self.path}/seen_list/{cat}.list"
                if not os.path.exists(list_fname):
                    continue
                lines = open(list_fname).read().splitlines()
                lines = lines[:round(self.data_percentage*len(lines))]
                for i, img_fname in enumerate(lines):
                    if i >= self.max_imgs: break
                    name = '.'.join(img_fname.split('.')[:-1])
                    object_name = name.split('_')[-2]
                    sample_id = name.split('_')[-1]
                    data_list.append((subset, cat, object_name, sample_id))
        return data_list

    def id_filename_mapping(self, opt, outpath):
        outfile = open(outpath, 'w')
        for i in range(len(self.list)):
            subset, category, object_name, sample_id = self.list[i]
            fname = f"{category}/{category}_{object_name}_{sample_id}"
            image_fname = f"{self.path}/{subset}/images_processed/{fname}.png"
            mask_fname = f"{self.path}/{subset}/masks/{fname}.png"
            pc_name = f"{category}/{category}_{object_name}"
            pc_fname = f"{self.path}/{subset}/part_gt/{pc_name}.npy"
            outfile.write("{} {} {} {}\n".format(i, image_fname, mask_fname, pc_fname))
        outfile.close()

    def get_image(self, subset, category, object_name, sample_id):
        fname = f"{category}/{category}_{object_name}_{sample_id}"
        image_fname = f"{self.path}/{subset}/images_processed/{fname}.png"
        mask_fname = f"{self.path}/{subset}/masks/{fname}.png"
        image = PIL.Image.open(image_fname).convert("RGB")
        mask = PIL.Image.open(mask_fname).convert("L")
        mask_np = np.array(mask)

        #binarize
        mask_np[mask_np <= 50] = 0
        mask_np[mask_np >= 50] = 1.0

        image = PIL.Image.merge("RGBA", (*image.split(), mask))
        bbox = self.get_bbox_from_mask(mask_np, 0.5)
        return image, bbox

    def get_mask(self, subset, category, object_name, sample_id):
        """Return PNG mask as [1, H, W] float32 tensor (binarised at 50)."""
        fname = f"{category}/{category}_{object_name}_{sample_id}"
        mask_fname = f"{self.path}/{subset}/masks/{fname}.png"
        mask_np = np.array(PIL.Image.open(mask_fname).convert("L"), dtype=np.float32)
        mask_np = (mask_np > 50).astype(np.float32)
        return torch.from_numpy(mask_np).unsqueeze(0)  # [1, H, W]
    
    def get_merged(self, subset, category, object_name):
        """Returns the merged_gt/{cat}/{cat}_{obj}.npy dict -- {"part_gt":
        {...}, "gt": {view_id: {...}, ...}} -- produced by
        merge_gt_partgt.py/merge_gt_partnet.py, or None if this object
        hasn't been migrated to the merged format yet. Same convention as
        data/synthetic.py's get_merged() -- PartNet's original gt/+part_gt/
        files no longer exist at all (2026-08-21 migration), so this is
        required for PartNet; ShapeNetPart is mostly still unmigrated."""
        merged_fname = f"{self.path}/{subset}/merged_gt/{category}/{category}_{object_name}.npy"
        if os.path.exists(merged_fname):
            return np.load(merged_fname, allow_pickle=True).item()
        return None

    def get_attribute(self, subset, category, object_name, sample_id, merged=None):
        if merged is not None:
            if sample_id not in merged["gt"]:
                raise FileNotFoundError(
                    errno.ENOENT, "view missing from merged_gt", f"{category}_{object_name}_{sample_id} (in merged file)"
                )
            view = merged["gt"][sample_id]
            depth = view["depth"]
            K = torch.from_numpy(view["intr"])
            Rt = view["extr"]
        else:
            fname = f"{category}/{category}_{object_name}_{sample_id}"
            attr_fname = f"{self.path}/{subset}/gt/{fname}.npy"
            attr_dict = np.load(attr_fname, allow_pickle=True).item()
            depth = attr_dict["depth"]
            K = torch.from_numpy(attr_dict["intr"])
            Rt = attr_dict["extr"]

        depth = torch.tensor(depth).unsqueeze(0)
        assert depth.shape[1] == self.opt.H
        mask = 1 - (depth == 0).float()
        return depth, mask, K, Rt

    def get_ground_truth(self, subset, category, object_name, merged=None):
        if merged is not None:
            # merge scripts' own unwrap() already stripped the 0-d
            # object-array wrapping raw part_gt files have, so "point"/"sdf"
            # are already the plain dicts here -- unlike the else branch
            # below, no further .item() needed.
            pc = merged["part_gt"]["point"]
            sdf = merged["part_gt"]["sdf"]
        else:
            fname = f"{category}/{category}_{object_name}"
            gt_fname = f"{self.path}/{subset}/part_gt/{fname}.npy"
            gt_dict = np.load(gt_fname, allow_pickle=True).item()
            # gt_dict: point, sdf
            pc = gt_dict["point"].item()
            sdf = gt_dict["sdf"].item()
        points     = pc["points"]                  # (N, 3)
        sample_pt  = np.array(sdf['sample_pt'])   # (M, 3)

        # Apply per-category rotation correction for ShapeNetPart GT point cloud only.
        # sample_pt (SDF query points) must stay in the original object canonical space
        # because pose_gt was computed relative to that space — rotating sample_pt here
        # would double-rotate it when pose_gt is applied in the compute graph.
        if subset == "ShapeNetPart":
            angles = _SNP_ROTATIONS.get(category, _SNP_DEFAULT_ROT)
            R = _euler_to_rot(*angles)
            points = (R @ points.T).T

        gt_sample_points = torch.from_numpy(sample_pt).float()
        gt_sample_sdf = torch.from_numpy(sdf['sample_sdf']).float() - 0.003
        gt_sample_part = torch.tensor(sdf['index'], dtype=torch.long)
        # Load per-point part labels from PC (key differs by subset)
        pc_labels_raw = pc.get("part", pc.get("labels", None))
        dpc = {"points": torch.from_numpy(points).float()}
        if pc_labels_raw is not None:
            dpc["label"] = torch.from_numpy(np.array(pc_labels_raw)).long()
        # Convert point-wise labels to padded binary masks
        gt_sample = self.convert_to_mask(gt_sample_part)
        return dpc, gt_sample_points, gt_sample_sdf, gt_sample_part, gt_sample
        
    def convert_to_mask(self, gt_sample_part, max_num_parts=10):
        """
        Convert point-wise part indices to binary masks, padded to max_num_parts.
        Returns:
          labels:    [max_num_parts]  - part class index, -1 for padding
          masks:     [P, max_num_parts] - binary masks, 0 for padding
          num_masks: int - number of valid (non-padded) GT masks
        """
        P = gt_sample_part.shape[0]
        unique_classes = torch.unique(gt_sample_part)
        labels_list = []
        masks_list = []
        for k in unique_classes.tolist():
            mask_k = (gt_sample_part == k).float()   # [P]
            if mask_k.sum() <= 0:
                continue
            labels_list.append(k)
            masks_list.append(mask_k)

        T = len(labels_list)
        # Pad to max_num_parts
        padded_labels = torch.full((max_num_parts,), -1, dtype=torch.long)
        padded_masks  = torch.zeros(P, max_num_parts, dtype=torch.float32)
        if T > 0:
            padded_labels[:T] = torch.tensor(labels_list, dtype=torch.long)
            padded_masks[:, :T] = torch.stack(masks_list, dim=1)   # [P, T]

        return {
            "labels":    padded_labels,   # [max_num_parts]
            "masks":     padded_masks,    # [P, max_num_parts]
            "num_masks": T,
        }
    
    
    def __getitem__(self, idx):
        opt = self.opt
        subset, category, object_name, sample_id = self.list[idx]
        sample = dict(idx=idx)
        sample.update(
            category_label=self.cat2label[category],
            subset=subset,
            category=category,
            object=object_name,
        )
        
        # loaded once, threaded through both get_attribute() and
        # get_ground_truth() below (same pattern as data/synthetic.py's
        # _getitem()), instead of each independently checking for/loading
        # the merged file.
        merged = self.get_merged(subset, category, object_name)

        # load attributes
        depth, mask_input_map, K, Rt = self.get_attribute(subset, category, object_name, sample_id, merged=merged)
        R = np.zeros((3,4))
        R[:3,:3] = Rt[:3,:3]
        t = Rt[:3,3]
        t = camera.pose(t=t)
        pose = camera.pose.compose([R, t])
        sample.update(
            pose_gt=pose.float(),
            intr=K.float(),
        )
        
        # load images; use PNG mask for mask_input_map (depth==0 mask has ~3k wrong pixels for PartNet)
        image, bbox = self.get_image(subset, category, object_name, sample_id)
        rgb_input_map = self.preprocess_image(opt, image, bbox)
        mask_input_map = self.get_mask(subset, category, object_name, sample_id)
        sample.update(
            rgb_input_map=rgb_input_map,
            mask_input_map=mask_input_map,
            depth_input_map=depth,
        )
        
        if not self.load_3D:
            return sample

        # load ground truth
        dpc, gt_sample_points, gt_sample_sdf, gt_sample_part, gt_sample = self.get_ground_truth(subset, category, object_name, merged=merged)
        gt_sample_label = gt_sample["labels"]    # [max_num_parts]
        gt_sample_mask  = gt_sample["masks"]     # [N_total, max_num_parts]
        gt_num_masks    = gt_sample["num_masks"] # int - number of valid GT masks
        sample.update(dpc=dpc)
        sample.update(
            gt_sample_label=gt_sample_label,
            gt_num_masks=torch.tensor(gt_num_masks, dtype=torch.long),
        )

        # sample the sdf points if needed
        if opt.training.n_sdf_points:
            sample_idx = torch.randperm(gt_sample_points.shape[0])[:opt.training.n_sdf_points]
            gt_sample_points = gt_sample_points[sample_idx]
            gt_sample_sdf    = gt_sample_sdf[sample_idx]
            gt_sample_part   = gt_sample_part[sample_idx]
            gt_sample_mask   = gt_sample_mask[sample_idx]   # [N_sdf, max_num_parts]
        sample.update(
            gt_sample_points=gt_sample_points,
            gt_sample_sdf=gt_sample_sdf,
            gt_sample_part=gt_sample_part,
            gt_sample_mask=gt_sample_mask,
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
