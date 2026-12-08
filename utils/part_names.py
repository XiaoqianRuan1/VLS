"""
Build and cache a global_idx → part_name mapping covering both ShapeNetPart and PartNet.

ShapeNetPart (global indices 0–49):
  Source: ShapeNetPart/part_name/shapenet_part.npy
  Format: {'part_idx': [...], 'part_name': ['body of Airplane', ...]}

PartNet (global indices 50–295):
  Source: PartNet/part_gt/{cat}/*.npy  →  sdf['index'] + sdf['part']
  Format: sdf['part'][i] = e.g. 'clock_body of normal_clock'

Usage:
  from utils.part_names import get_global_part_name, build_global_idx_to_name

  idx_to_name = build_global_idx_to_name()   # call once at startup
  name = get_global_part_name(global_idx, idx_to_name)
"""

import os
import numpy as np

BASE_PATH = "/work/hdd/bfrb/xruan3/OVP3R"

_CACHE = None   # module-level cache so we scan only once


def build_global_idx_to_name(base_path: str = BASE_PATH) -> dict:
    """
    Returns {global_idx (int): part_name_string}.

    ShapeNetPart: read from shapenet_part.npy (indices 0–49).
    PartNet:      scan part_gt/**/*.npy and read sdf['part'] + sdf['index'].
                  Only reads one file per (category, index) pair for speed.
    """
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    idx_to_name = {}

    # ── ShapeNetPart (indices 0–49) ───────────────────────────────────────────
    snp_path = os.path.join(base_path, "ShapeNetPart", "part_name", "shapenet_part.npy")
    if os.path.exists(snp_path):
        snp = np.load(snp_path, allow_pickle=True).item()
        for i, name in enumerate(snp["part_name"]):
            idx_to_name[i] = str(name)
    else:
        print(f"[part_names] WARNING: {snp_path} not found — ShapeNetPart names unavailable")

    # ── PartNet (indices 50–295) ──────────────────────────────────────────────
    # Scan GT files; stop once we've seen each global index at least once.
    partnet_gt = os.path.join(base_path, "PartNet", "part_gt")
    if os.path.isdir(partnet_gt):
        for cat in sorted(os.listdir(partnet_gt)):
            cat_dir = os.path.join(partnet_gt, cat)
            if not os.path.isdir(cat_dir):
                continue
            for fname in os.listdir(cat_dir):
                if not fname.endswith(".npy"):
                    continue
                try:
                    d   = np.load(os.path.join(cat_dir, fname),
                                  allow_pickle=True).item()
                    sdf = d["sdf"].item()
                    for idx, name in zip(sdf["index"], sdf["part"]):
                        g = int(idx)
                        if g not in idx_to_name:
                            idx_to_name[g] = str(name)
                except Exception:
                    pass
    else:
        print(f"[part_names] WARNING: {partnet_gt} not found — PartNet names unavailable")

    _CACHE = idx_to_name
    return idx_to_name


def get_global_part_name(global_idx: int, idx_to_name: dict) -> str:
    """
    Return a short human-readable part name for a global part index.

    Names in shapenet_part.npy are already clean: 'body of Airplane'.
    PartNet names from sdf['part'] look like 'clock_body of normal_clock';
    we strip the category suffix and clean underscores.
    """
    raw = idx_to_name.get(global_idx, f"part_{global_idx}")

    # Strip ' of <category>' suffix (both datasets use this format)
    if " of " in raw:
        raw = raw.split(" of ")[0]

    # Replace underscores with spaces and title-case
    raw = raw.replace("_", " ").strip()
    return raw


def get_local_part_name(cat: str, local_idx: int, idx_to_name: dict,
                         global_to_local: dict) -> str:
    """
    Given a category + local_idx (0..K-1), return a human-readable part name.

    global_to_local: {cat: {global_idx: local_idx}}  (from graph.global_to_local)
    idx_to_name:     from build_global_idx_to_name()
    """
    g2l = global_to_local.get(cat, {})
    # Invert: local_idx → global_idx
    local_to_global = {l: g for g, l in g2l.items()}
    global_idx = local_to_global.get(local_idx, -1)
    if global_idx < 0:
        return f"part_{local_idx}"
    return get_global_part_name(global_idx, idx_to_name)
