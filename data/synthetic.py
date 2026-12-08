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

def collate_skip_none(batch):
    """Drop samples that failed to load (see Dataset.__getitem__'s
    FileNotFoundError handling below) before the default collate. Returns
    None if the whole batch was unavailable -- callers must skip that too."""
    from torch.utils.data.dataloader import default_collate
    batch = [x for x in batch if x is not None]
    return default_collate(batch) if batch else None

# PartNet categories held out for zero-shot part-segmentation evaluation
# (see PartNet/unseen_list/). These must never appear in shape-branch
# pretraining, or the "unseen" fine-tuning evaluation is contaminated.
PARTNET_UNSEEN_CATEGORIES = [
    "Bucket", "DishWasher", "Dispenser", "FoldingChair", "KitchenPot",
    "Pot", "Refrigerator", "Remote", "Switch", "Table", "Window",
]

# ShapeNetPart categories held out for zero-shot part-segmentation evaluation
# (see ShapeNetPart/unseen_list/). Same leakage concern as PartNet-unseen above.
SHAPENETPART_UNSEEN_CATEGORIES = ["Bag", "Earphone", "Guitar", "Rocket", "Table"]

# ShapeNet55 synset IDs naming the same real-world category as a PartNet-unseen
# or ShapeNetPart-unseen category above. These need excluding from the
# ShapeNet55 subset (Table is shared by both unseen lists, listed once).
SHAPENET55_UNSEEN_OVERLAP = {
    "DishWasher": "03207941",
    "Pot": "03991062",
    "Remote": "04074963",
    "Table": "04379243",
    "Bag": "02773838",
    "Earphone": "03261776",
    "Guitar": "03467517",
    "Rocket": "04099429",
}

# objaverse category folders are plain lowercase English names (not synset IDs),
# so unlike ShapeNet55 they can be matched directly against the unseen lists by
# lowercased name. Confirmed overlap (2026-07-24): bucket, dishwasher, dispenser,
# pot, refrigerator, table, earphone, guitar all exist as objaverse categories
# with hundreds-to-thousands of samples each — leaking these into pretraining
# would contaminate the corresponding "unseen" fine-tuning evaluation.
OBJAVERSE_UNSEEN_NAMES = {c.lower() for c in PARTNET_UNSEEN_CATEGORIES + SHAPENETPART_UNSEEN_CATEGORIES}

class Dataset(base.Dataset):

    def __init__(self, opt, split="train", load_3D=True):
        if split == "test":
            split = "val"

        super().__init__(opt, split)
        self.path = OVP3R_DATA + "/"
        self.load_3D = load_3D
        self.subsets = opt.data.synthetic.subset.split(',')
        self.category_dict = {}
        self.category_list = []
        for subset in self.subsets:
            subset_path = "{}/{}".format(self.path, subset)
            # ShapeNetPart has no lists_filtered/ dir -- its equivalent
            # (identical format, synset-ID category names) is lists_processed/.
            list_dir = "{}/lists_filtered".format(subset_path)
            if not os.path.isdir(list_dir):
                list_dir = "{}/lists_processed".format(subset_path)
            categories = [name[:-11] for name in os.listdir(list_dir) if name.endswith("_train.list")]
            if getattr(opt.data.synthetic, "exclude_unseen", False):
                if subset == "PartNet":
                    categories = [c for c in categories if c not in PARTNET_UNSEEN_CATEGORIES]
                elif subset == "ShapeNet55":
                    excluded_synsets = set(SHAPENET55_UNSEEN_OVERLAP.values())
                    categories = [c for c in categories if c not in excluded_synsets]
                else:
                    categories = [c for c in categories if c.lower() not in OBJAVERSE_UNSEEN_NAMES]
            self.category_dict[subset] = categories
            self.category_list += [cat for cat in categories]

        # for val set, we use only max 10 images per category
        if split == "val": 
            self.max_imgs = 3
            self.data_percentage = 1
        else:
            self.max_imgs = np.inf
            self.data_percentage = opt.data.synthetic.percentage
        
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
        # Per-category repeat factor for the train split only, e.g.
        # --data.synthetic.oversample="{Eyeglasses: 4, FoldingChair: 6}" --
        # repeats that category's list entries N times per epoch so weak-CD
        # categories get proportionally more gradient updates without
        # touching any list files on disk. No-op (factor 1) for any category
        # not named in the dict, and ignored entirely on the val split so
        # per-epoch eval sample counts stay unaffected.
        oversample = getattr(opt.data.synthetic, "oversample", None) or {}
        data_list = []
        for subset in self.subsets:
            for cat in self.category_dict[subset]:
                list_fname = f"{self.path}/{subset}/part_lists/{cat}_{split}.list"
                if not os.path.exists(list_fname):
                    list_fname = f"{self.path}/{subset}/lists_filtered/{cat}_{split}.list"
                if not os.path.exists(list_fname):
                    list_fname = f"{self.path}/{subset}/lists_processed/{cat}_{split}.list"
                if not os.path.exists(list_fname):
                    continue
                lines = open(list_fname).read().splitlines()
                lines = lines[:round(self.data_percentage*len(lines))]
                repeat = int(oversample.get(cat, 1)) if split == "train" else 1
                for i, img_fname in enumerate(lines):
                    if i >= self.max_imgs: break
                    name = '.'.join(img_fname.split('.')[:-1])
                    object_name = name.split('_')[-2]
                    sample_id = name.split('_')[-1]
                    data_list.extend([(subset, cat, object_name, sample_id)] * repeat)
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
    
    def get_merged(self, subset, category, object_name):
        """Returns the merged_gt/{cat}/{cat}_{obj}.npy dict -- {"part_gt":
        {...}, "gt": {view_id: {...}, ...}} -- produced by
        merge_gt_partgt.py/merge_gt_partnet.py, or None if this object
        hasn't been migrated to the merged format yet. Merging is an
        in-progress, category-by-category process (started 2026-08-21), so
        both formats must be supported side by side: get_attribute() and
        get_ground_truth() fall back to the original separate part_gt/+gt/
        files whenever this returns None. Loaded once per sample in
        _getitem() and passed to both, so a migrated object costs one file
        read instead of two."""
        merged_fname = f"{self.path}/{subset}/merged_gt/{category}/{category}_{object_name}.npy"
        if os.path.exists(merged_fname):
            return np.load(merged_fname, allow_pickle=True).item()
        return None

    def get_attribute(self, subset, category, object_name, sample_id, merged=None):
        if merged is not None:
            # Real and depth/-reconstructed views are stored identically
            # (see merge_gt_partnet.py's reconstruct_view()) -- both are
            # already-unwrapped plain arrays, no further handling needed.
            # Shouldn't happen given the merge scripts' verify-before-delete
            # guarantee, but raise the same FileNotFoundError the old-format
            # path would on a missing file, rather than an uncaught KeyError,
            # so __getitem__'s existing [SKIP]-and-continue handling still
            # applies instead of crashing the whole training run.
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
            # merge_gt_partgt.py's unwrap() already resolved the 0-d
            # object-array wrapping when the merged file was built, but for
            # PartNet/ShapeNetPart that only strips one level -- "point" is
            # still {"points":..., "labels"/"part":...} underneath, same as
            # the raw file, just without the outer 0-d array. ShapeNet55/
            # objaverse's "point" was never wrapped at all, so it's already
            # the plain (N,3) array here.
            pc = merged["part_gt"]["point"]
            if isinstance(pc, dict):
                pc = pc["points"]
            sdf = merged["part_gt"]["sdf"]
        else:
            fname = f"{category}/{category}_{object_name}"
            gt_fname = f"{self.path}/{subset}/part_gt/{fname}.npy"
            gt_dict = np.load(gt_fname, allow_pickle=True).item()
            pc = gt_dict["point"]
            if isinstance(pc, np.ndarray) and pc.dtype == object:
                # PartNet/ShapeNetPart: gt_dict["point"] is a 0-d object array
                # wrapping {"points": ..., "part"/"labels": ...} -- unlike
                # ShapeNet55/objaverse, where it's already a plain (N,3) float
                # array directly (see data/finetune.py's identical handling).
                pc = pc.item()["points"]
            sdf = gt_dict["sdf"]
            if isinstance(sdf, np.ndarray):
                sdf = sdf.item()
        gt_sample_points = torch.from_numpy(sdf['sample_pt']).float()
        gt_sample_sdf = torch.from_numpy(sdf['sample_sdf']).float() - 0.003
        # PartNet's part_gt files have no 'visual_embeddings' key (confirmed
        # across all 50 categories -- unlike ShapeNet55/objaverse, PartNet was
        # annotated with discrete sdf['index'] part labels instead of
        # continuous CLIP visual embeddings). Use a zero placeholder of the
        # same [M, 128] shape so batching/collate still works, and flag
        # has_visual=False so graph_distill.py's compute_loss() excludes this
        # sample from loss.visual instead of training against zeros.
        if 'visual_embeddings' in sdf:
            gt_sample_visual = torch.from_numpy(sdf['visual_embeddings']).float()
            has_visual = True
        else:
            gt_sample_visual = torch.zeros(gt_sample_points.shape[0], 128)
            has_visual = False
        dpc = {"points": torch.from_numpy(pc).float()}
        return dpc, gt_sample_points, gt_sample_sdf, gt_sample_visual, has_visual
    
    
    
    def __getitem__(self, idx):
        subset, category, object_name, sample_id = self.list[idx]
        try:
            return self._getitem(idx, subset, category, object_name, sample_id)
        except FileNotFoundError as e:
            # ShapeNet55/objaverse GT/image coverage is incomplete for some
            # categories (e.g. ShapeNet55/03046257 has only 650 of the 2907
            # samples listed in its own _train.list -- confirmed 2026-07-25).
            # Skip rather than crash the whole training run; setup_loader's
            # collate_fn is expected to filter out the resulting Nones.
            print(f"[SKIP] {subset}/{category}/{object_name}_{sample_id}: {e.filename}")
            return None

    def _getitem(self, idx, subset, category, object_name, sample_id):
        opt = self.opt
        sample = dict(idx=idx)
        sample.update(
            category_label=self.cat2label[category],
            subset=subset,
            category=category,
            object=object_name,
        )
        
        # Loaded once (if this object has been migrated -- see get_merged())
        # and threaded through both get_attribute() and get_ground_truth()
        # below, instead of each independently checking for/loading the
        # merged file, which would read it from disk twice per sample.
        merged = self.get_merged(subset, category, object_name)

        # load attribute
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
        
        # load images
        image, bbox = self.get_image(subset, category, object_name, sample_id)
        rgb_input_map = self.preprocess_image(opt, image, bbox)
        sample.update(
            rgb_input_map=rgb_input_map,
            mask_input_map=mask_input_map,
            depth_input_map=depth,
        )
        
        if not self.load_3D:
            return sample

        # load ground truth
        dpc, gt_sample_points, gt_sample_sdf, gt_sample_visual, has_visual = self.get_ground_truth(subset, category, object_name, merged=merged)
        sample.update(dpc=dpc)

        if opt.training.n_sdf_points:
            sample_idx = torch.randperm(gt_sample_points.shape[0])[:opt.training.n_sdf_points]
            gt_sample_points = gt_sample_points[sample_idx]
            gt_sample_sdf    = gt_sample_sdf[sample_idx]
            gt_sample_visual = gt_sample_visual[sample_idx]

        sample.update(
            gt_sample_points=gt_sample_points,
            gt_sample_sdf=gt_sample_sdf,
            gt_sample_visual=gt_sample_visual,
            has_visual=has_visual,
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
