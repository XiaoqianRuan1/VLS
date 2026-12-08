"""
Build the authoritative PartNet part-name/index testing dataset.

Scans every PartNet/part_gt/**/*.npy file (the raw ground truth) directly,
rather than trusting any previously hand-maintained mapping file, since two
such files (global_idx_to_part_name.npy vs part_dict.npy/part_embedding.npy)
were found to disagree: they use incompatible global-index conventions
(global_idx_to_part_name.npy places ShapeNetPart at 0-49, colliding with
PartNet's own 0-49 range; part_dict.npy/part_embedding.npy/regenerate_gt.py's
"+246" shift place PartNet at 0-245 and ShapeNetPart at 246-295, matching
what's actually baked into every part_gt/*.npy file's sdf['index'] field on
disk today).

Output: partnet_test_dict.npy
  {category: {subtype: {local_idx: {"name": str, "global_idx": int}}}}
For single-subtype categories, subtype key equals the category name itself.

local_idx = rank of global_idx among that (category, subtype)'s own sorted
global indices -- this is the label space the model's per-query text lookup
predicts into, so eval code needs both local_idx (to build the ordered
text-prompt list) and global_idx (to map raw sdf['index'] GT values back to
that local space) together, which no existing file provided in one place.
"""

import os
import numpy as np

BASE       = "/work/hdd/bfrb/xruan3/OVP3R"
PARTNET_GT = os.path.join(BASE, "PartNet", "part_gt")


def get_subtype(part_name_str, cat):
    if " of " in part_name_str:
        return part_name_str.split(" of ")[1].strip()
    return cat


def clean_name(raw):
    return raw.split(" of ")[0].replace("_", " ").strip()


if __name__ == "__main__":
    categories = sorted(os.listdir(PARTNET_GT))
    result = {}
    global_collisions = {}

    for cat in categories:
        cat_dir = os.path.join(PARTNET_GT, cat)
        if not os.path.isdir(cat_dir):
            continue

        # subtype -> {global_idx: name}
        subtype_map = {}

        for fname in sorted(f for f in os.listdir(cat_dir) if f.endswith(".npy")):
            fpath = os.path.join(cat_dir, fname)
            try:
                d = np.load(fpath, allow_pickle=True).item()
                sdf = d["sdf"]
                if isinstance(sdf, np.ndarray):
                    sdf = sdf.item()
                for g_idx, part_str in zip(sdf["index"], sdf["part"]):
                    g = int(g_idx)
                    part_str = str(part_str)
                    sub = get_subtype(part_str, cat)
                    name = clean_name(part_str)
                    subtype_map.setdefault(sub, {})
                    if g in subtype_map[sub] and subtype_map[sub][g] != name:
                        global_collisions.setdefault(g, set()).add((cat, sub, subtype_map[sub][g]))
                        global_collisions[g].add((cat, sub, name))
                    subtype_map[sub][g] = name
            except Exception as e:
                print(f"  [WARN] {cat}/{fname}: {e}")

        if not subtype_map:
            print(f"  [SKIP] {cat}: no data")
            continue

        cat_result = {}
        for sub, gmap in subtype_map.items():
            ordered_globals = sorted(gmap.keys())
            cat_result[sub] = {
                i: {"name": gmap[g], "global_idx": g}
                for i, g in enumerate(ordered_globals)
            }
        result[cat] = cat_result

    if global_collisions:
        print("\n[ERROR] global-index collisions found (should be none):")
        for g, entries in sorted(global_collisions.items()):
            print(f"  global_idx={g}: {entries}")
    else:
        print("\nNo global-index collisions across categories/subtypes -- ground truth is consistent.")

    out_path = os.path.join(BASE, "partnet_test_dict.npy")
    np.save(out_path, result)

    total_parts = sum(len(v) for cat in result.values() for v in cat.values())
    all_globals = sorted({
        entry["global_idx"]
        for cat in result.values() for sub in cat.values() for entry in sub.values()
    })
    print(f"\nSaved {len(result)} categories, {total_parts} (category,subtype,local_idx) entries -> {out_path}")
    print(f"Global index range: {min(all_globals)}-{max(all_globals)}, {len(all_globals)} distinct values")
    missing = sorted(set(range(min(all_globals), max(all_globals) + 1)) - set(all_globals))
    print(f"Gaps in global range (reserved/unused slots): {missing}")
