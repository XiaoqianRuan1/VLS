import os as _os
OVP3R_DATA = _os.environ.get("OVP3R_DATA", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "datasets"))
"""
data/finetune_unseen.py -- the true zero-shot generalization test set: the 16
categories held out from training across PartNet (PartNet/unseen_list/, 11
categories) and ShapeNetPart (ShapeNetPart/unseen_list/, 5 categories), i.e.
data.synthetic.PARTNET_UNSEEN_CATEGORIES + SHAPENETPART_UNSEEN_CATEGORIES.

data/finetune.py's own Dataset scans {subset}/lists/*_train.list instead,
which is a different, larger, mostly-disjoint set of categories (49 total in
practice: 15 ShapeNetPart + 34 PartNet) that happen to have training-list
files -- not the held-out-for-generalization split. This module is for
per-epoch monitoring of true unseen-category performance during distill.yaml
training; reuses finetune.Dataset's I/O helpers (get_image, get_attribute,
get_mask, preprocess_image) exactly like eval_distill_seen_unseen_cd.py's
PartNetCDDataset does, generalized to also cover ShapeNetPart.
"""
import os
import numpy as np
import torch

import utils.camera as camera
from . import base
from . import finetune

BASE_PATH = OVP3R_DATA

# (subset name, unseen_list dir, filename suffix before category name is stripped)
_UNSEEN_SOURCES = [
    ("PartNet", "unseen_list", ".list"),
    ("ShapeNetPart", "unseen_list", ".list"),
]


def collate_skip_none(batch):
    from torch.utils.data.dataloader import default_collate
    batch = [x for x in batch if x is not None]
    return default_collate(batch) if batch else None


class Dataset(finetune.Dataset):

    def __init__(self, opt, split="train", load_3D=True, seed=0):
        base.Dataset.__init__(self, opt, split="val" if split == "test" else split)
        self.path = BASE_PATH
        self.opt = opt
        self.load_3D = load_3D
        self.subsets = [s for s, _, _ in _UNSEEN_SOURCES]

        max_per_cat = opt.data.finetune.get('max_val_imgs', 10)
        rng = np.random.default_rng(seed)

        self.category_list = []
        self._items = []
        for subset, list_dir_name, suffix in _UNSEEN_SOURCES:
            list_dir = os.path.join(self.path, subset, list_dir_name)
            if not os.path.isdir(list_dir):
                raise FileNotFoundError(list_dir)
            cats = sorted(f[:-len(suffix)] for f in os.listdir(list_dir) if f.endswith(suffix))
            self.category_list += cats
            for cat in cats:
                lines = [l.strip() for l in
                         open(os.path.join(list_dir, f"{cat}{suffix}")).read().splitlines() if l.strip()]
                if max_per_cat and len(lines) > max_per_cat:
                    idx = rng.choice(len(lines), max_per_cat, replace=False)
                    lines = [lines[i] for i in idx]
                for line in lines:
                    name = '.'.join(line.split('.')[:-1])
                    tokens = name.split('_')
                    object_name, sample_id = tokens[-2], tokens[-1]
                    self._items.append((subset, cat, object_name, sample_id))

        self.cat2label = {c: i for i, c in enumerate(self.category_list)}
        self.label2cat = list(self.category_list)
        self.list = self._items

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        subset, category, object_name, sample_id = self._items[idx]
        try:
            return self._load_item(idx, subset, category, object_name, sample_id)
        except FileNotFoundError as e:
            print(f"[SKIP] {subset}/{category}/{object_name}_{sample_id}: {e.filename}")
            return None

    def _load_item(self, idx, subset, category, object_name, sample_id):
        opt = self.opt
        sample = dict(idx=idx, subset=subset, category=category, object=object_name,
                      category_label=self.cat2label[category])

        # get_merged() inherited from finetune.Dataset -- see its docstring.
        # Required for PartNet: its original gt/+part_gt/ files no longer
        # exist at all after the 2026-08-21 inode-consolidation migration.
        merged = self.get_merged(subset, category, object_name)

        image, bbox = self.get_image(subset, category, object_name, sample_id)
        rgb_input_map = self.preprocess_image(opt, image, bbox)
        depth, _unused_mask, K, Rt = self.get_attribute(subset, category, object_name, sample_id, merged=merged)
        mask_input_map = self.get_mask(subset, category, object_name, sample_id)

        sample.update(rgb_input_map=rgb_input_map, mask_input_map=mask_input_map,
                      depth_input_map=depth, intr=K.float())

        R = np.zeros((3, 4)); R[:3, :3] = Rt[:3, :3]
        t = camera.pose(t=Rt[:3, 3])
        sample["pose_gt"] = camera.pose.compose([R, t]).float()

        sample["dpc"] = {"points": self._get_points(subset, category, object_name, merged=merged)}
        return sample

    def _get_points(self, subset, category, object_name, merged=None):
        if merged is not None:
            pc_dict = merged["part_gt"]["point"]
        else:
            gt_fname = os.path.join(self.path, subset, "part_gt", category,
                                     f"{category}_{object_name}.npy")
            gt_dict = np.load(gt_fname, allow_pickle=True).item()
            pc_dict = gt_dict["point"].item()
        points = pc_dict["points"].astype(np.float32)
        # Per-category rotation correction for ShapeNetPart GT (see
        # finetune.py's get_ground_truth, same constants): ShapeNetPart's raw
        # canonical orientation doesn't match the camera convention pose_gt
        # was computed against, unlike PartNet which needs no correction.
        # Missing this made the 5 ShapeNetPart-unseen categories' CD look like
        # ~0.07-0.29 instead of the ~0.03-0.06 PartNet-unseen categories get.
        if subset == "ShapeNetPart":
            angles = finetune._SNP_ROTATIONS.get(category, finetune._SNP_DEFAULT_ROT)
            R = finetune._euler_to_rot(*angles).astype(np.float32)
            points = (R @ points.T).T
        N = 10000
        M = len(points)
        idx_pc = np.random.default_rng(0).choice(M, N, replace=(M < N))
        return torch.from_numpy(points[idx_pc])
