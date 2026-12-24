"""RAW-FABRID (CC BY 4.0): 709 line-scan images of 1792 x 1024 at 4 pixels per mm, 204 with pixel masks.

Expected folder (from the dataset description, data.mendeley.com/datasets/db6g85xsyg/1):

    <root>/images/*.png                          all 709 images, defective and defect-free
    <root>/masks/<same name>.png                 204 masks, 255 = defect; an image without a mask is defect-free
    <root>/RAW_FABRID_HighRes_Metadata.csv       filename, fabric origin, defect area

Only the full-resolution images are used. The ready-made 256 x 256 patches (the MVTec folder) are ignored,
because a train patch and a test patch may come from the same image.

Which fabric an image belongs to is read from the metadata. The column names were not known when this was
written, so they are looked up in the real header at load time. If no column names a fabric or a maker, the
tiles all get the group "raw", and the caller must split by source image and say so wherever the result appears.
At down=2 a pixel is 0.5 mm and a 64-pixel tile is 32 mm, the scale assumed by detectors.Web.
"""
from __future__ import annotations

import csv
import glob
import os

import cv2
import numpy as np

from .data import Tiles, cut_tiles, downscale

METADATA = "RAW_FABRID_HighRes_Metadata.csv"
PIXELS_PER_MM = 4.0
GROUP_WORDS = ("origin", "manufactur", "maker", "supplier", "fabric")     # a header containing one of these names a group
FILE_WORDS = ("file", "image", "name")


def _stem(name: str) -> str:
    return os.path.splitext(os.path.basename(name.strip()))[0]


def read_groups(root: str, group_col: str | None = None):
    """(column used or None, {image stem: group}). Raises if the header cannot be read unambiguously."""
    path = os.path.join(root, METADATA)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    cols = list(rows[0]) if rows else []
    key = next((c for c in cols if any(w in c.lower() for w in FILE_WORDS)), cols[0] if cols else None)
    if group_col is None:
        found = [c for c in cols if c != key and any(w in c.lower() for w in GROUP_WORDS)]
        if len(found) > 1:
            raise ValueError(f"{METADATA} has several columns that could name the fabric: {found}. Pass group_col=.")
        group_col = found[0] if found else None
    elif group_col not in cols:
        raise ValueError(f"group_col {group_col!r} is not in the header {cols}")
    if group_col is None:
        return None, {}
    return group_col, {_stem(r[key]): r[group_col].strip().replace(" ", "_") or "unknown" for r in rows}


def load(root: str, side: int = 64, down: int = 2, min_defect_px: float = 8.0, group_col: str | None = None) -> Tiles:
    files = sorted(glob.glob(os.path.join(root, "images", "*.png")))
    if not files:
        raise FileNotFoundError(f"no RAW-FABRID images under {root}/images; see webspi.data.SOURCES for the download page")
    col, groups = read_groups(root, group_col)
    missing = [os.path.basename(f) for f in files if col and _stem(f) not in groups]
    if missing:
        raise ValueError(f"{len(missing)} images are not in {METADATA}, for example {missing[:3]}")
    X, y, fab, src = [], [], [], []
    for sid, f in enumerate(files):
        img = cv2.imread(f, 0)
        mask_file = os.path.join(root, "masks", os.path.basename(f))
        mask = np.zeros_like(img)
        if os.path.exists(mask_file):
            mask = cv2.imread(mask_file, 0)
            if mask.shape != img.shape:
                mask = cv2.resize(mask, img.shape[::-1], interpolation=cv2.INTER_NEAREST)
            if mask.max() == 0:
                continue                      # a mask with no defect in it: label unknown
        small, m = downscale(img, mask, down)
        tiles, labels = cut_tiles(small, m, side, 0, min_defect_px)
        X += tiles; y += labels; fab += [groups[_stem(f)] if col else "raw"] * len(tiles); src += [sid] * len(tiles)
    return Tiles(np.stack(X).astype(np.float32) / 255.0, np.array(y), np.array(fab), np.array(src))
