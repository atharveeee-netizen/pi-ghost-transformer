"""Lusitano: 4096 x 1024 line-scan images from a Portuguese mill, in the layout of MVTec AD.

Expected folder (from the dataset page, kailashhambarde.github.io/Lusitano):

    <root>/train/...        defect-free training images (the page offers 6,000 in version 2; the paper says 32,000)
    <root>/test/good/...    defect-free test images
    <root>/test/<other>/... defective test images (every folder of test/ except "good" and "ground_truth")

The folder names below train/ and test/ were not known when this was written, so the loader takes every image
under train/, every image under test/good/ and every image under the other folders of test/. Count the files
with scripts/v2/check_data.py before trusting a split: the paper gives two test-set sizes (1,038 + 1,646 in
Table 2 and 1,100 + 1,300 in the text) and the page agrees with Table 2.

Only the IMAGE is labelled. Every tile of a defective image gets y = 1, so a tile-level score means nothing;
use metrics.image_level to score an image by its highest tile. Tiles carry the group "train" or "test", so
data.leave_one_fabric_out(tiles, "test") is the whole split. There are no real defects to train on: the
network sees drawn ones. The pixel size is not stated, so no tile size in mm is known.

The full set is too large to hold as tiles (a 4096 x 1024 image is 256 tiles at down=2), so train_images,
test_images and tiles_per_train_image cap it; None means everything. The subset is drawn with `seed`.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np

from .data import Tiles, cut_tiles, downscale

EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _images(folder: str, skip=()):
    out = []
    for dirpath, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        out += [os.path.join(dirpath, n) for n in sorted(names) if n.lower().endswith(EXTENSIONS)]
    return out


def find_images(root: str):
    """(train, test normal, test defective) file lists, each sorted."""
    train = _images(os.path.join(root, "train"))
    good = _images(os.path.join(root, "test", "good"))
    bad = _images(os.path.join(root, "test"), skip=("good", "ground_truth"))
    return train, good, bad


def _pick(files, n, rng):
    return files if n is None or n >= len(files) else [files[i] for i in sorted(rng.choice(len(files), n, replace=False))]


def load(root: str, side: int = 64, down: int = 2, train_images: int | None = None, test_images: int | None = None,
         tiles_per_train_image: int | None = None, seed: int = 0) -> Tiles:
    train, good, bad = find_images(root)
    if not train or not good or not bad:
        raise FileNotFoundError(f"expected train/, test/good/ and a defect folder in test/ under {root}; found "
                                f"{len(train)} train, {len(good)} good test, {len(bad)} defective test images")
    rng = np.random.default_rng(seed)
    plan = [(f, 0, "train") for f in _pick(train, train_images, rng)] + \
           [(f, 0, "test") for f in _pick(good, test_images, rng)] + [(f, 1, "test") for f in _pick(bad, test_images, rng)]
    X, y, fab, src = [], [], [], []
    for sid, (f, label, group) in enumerate(plan):
        img = cv2.imread(f, 0)
        small, _ = downscale(img, np.zeros_like(img), down)
        tiles, _ = cut_tiles(small, np.zeros(small.shape, np.float32), side)
        if group == "train" and tiles_per_train_image is not None and tiles_per_train_image < len(tiles):
            tiles = [tiles[i] for i in sorted(rng.choice(len(tiles), tiles_per_train_image, replace=False))]
        X += tiles; y += [label] * len(tiles); fab += [group] * len(tiles); src += [sid] * len(tiles)
    return Tiles(np.stack(X).astype(np.float32) / 255.0, np.array(y), np.array(fab), np.array(src))
