"""AITEX at native detail: no squashing, fabric only, labels from masks, groups kept.

The earlier loader resized each 4096 x 256 image to 64 x 64. That shrinks the median
defect to 0.37 of a pixel and mixes in the table beside the fabric (a quarter of the
image width). Here each image is halved with area averaging and cut into 64 x 64 tiles.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Tiles:
    x: np.ndarray        # (n, side, side) reflectance in [0, 1]
    y: np.ndarray        # 1 = defective
    fabric: np.ndarray   # fabric code, e.g. "02"
    image: np.ndarray    # source image id: the unit of independence for splits and CIs

    def __len__(self):
        return len(self.y)

    def __getitem__(self, m):
        return Tiles(self.x[m], self.y[m], self.fabric[m], self.image[m])


def fabric_start(img: np.ndarray, side: int) -> int:
    """First tile column on the fabric (AITEX images start with table, clamps and selvedge)."""
    nb = img.shape[1] // side
    blocks = img[: img.shape[0] // side * side, : nb * side].reshape(-1, side, nb, side)
    level = np.median(blocks, axis=(1, 3)).mean(0)
    high = np.percentile(blocks, 99.5, axis=(1, 3)).max(0)
    half = np.arange(nb // 2, nb)
    trend = np.polyval(np.polyfit(half, level[half], 1), np.arange(nb))
    mh = np.median(high[half])
    for c in range(nb // 2 - 1, -1, -1):
        if abs(level[c] - trend[c]) > 0.15 * trend[c] + 4 or high[c] > max(1.5 * mh, mh + 45):
            return min(c + 2, nb // 2)
    return 0


def load_aitex(root: str, side: int = 64, down: int = 2, min_defect_px: float = 8.0) -> Tiles:
    X, y, fab, src = [], [], [], []
    files = sorted(glob.glob(f"{root}/NODefect_images/*/*.png")) + sorted(glob.glob(f"{root}/Defect_images/*.png"))
    if not files:
        raise FileNotFoundError(f"no AITEX images under {root}")
    for sid, f in enumerate(files):
        img, base = cv2.imread(f, 0), os.path.basename(f)[:-4]
        mask = np.zeros_like(img)
        if f"{os.sep}Defect_images{os.sep}" in f:
            for g in glob.glob(f"{root}/Mask_images/{base}_mask*.png"):
                m = cv2.imread(g, 0)
                if m.shape != img.shape:
                    m = cv2.resize(m, img.shape[::-1], interpolation=cv2.INTER_NEAREST)
                mask = np.maximum(mask, m)
            if mask.max() == 0:
                continue                      # defect image without a mask: label unknown
        size = (img.shape[1] // down, img.shape[0] // down)
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize((mask > 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        for r in range(0, small.shape[0] - side + 1, side):
            for c in range(fabric_start(small, side) * side, small.shape[1] - side + 1, side):
                a = m[r:r + side, c:c + side].sum()
                if 0 < a < min_defect_px:
                    continue                  # a sliver of a defect: ambiguous, drop
                X.append(small[r:r + side, c:c + side])
                y.append(int(a > 0)); fab.append(base.split("_")[-1]); src.append(sid)
    return Tiles(np.stack(X).astype(np.float32) / 255.0, np.array(y), np.array(fab), np.array(src))


def leave_one_fabric_out(t: Tiles, fabric: str):
    """Boolean masks (train, test). Nothing of the held-out fabric reaches training."""
    return t.fabric != fabric, t.fabric == fabric


def split_by_image(t: Tiles, fractions, seed: int):
    """Disjoint masks by source image, stratified by 'image has a defect'."""
    rng = np.random.default_rng(seed)
    out = [np.zeros(len(t), bool) for _ in fractions]
    bad = np.unique(t.image[t.y == 1])
    for ids in (bad, np.setdiff1d(np.unique(t.image), bad)):
        ids = rng.permutation(ids)
        cut = np.round(np.cumsum(fractions) * len(ids)).astype(int)
        for m, part in zip(out, np.split(ids, cut[:-1])):
            m |= np.isin(t.image, part)
    return out


def synth_defect(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one plausible yarn fault on a normal tile (training and stress tests only)."""
    s = x.shape[0]
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    cy, cx = rng.uniform(6, s - 6, 2)
    if rng.random() < 0.6:                    # missing, thick or broken yarn: a thin line
        a = rng.choice([0, np.pi / 2]) + rng.normal(0, 0.12)
        u = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
        v = -(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)
        w, half = rng.uniform(0.7, 2.2), rng.uniform(5, 40)
        shape = np.exp(-0.5 * (v / w) ** 2) / (1 + np.exp((np.abs(u) - half) / 1.0))
    else:                                     # knot, stain, hole: a blob
        ry, rx = rng.uniform(1.5, 7, 2)
        shape = np.exp(-0.5 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2))
    amp = rng.choice([-1, 1]) * rng.uniform(0.12, 0.55) * x.mean()
    return np.clip(x + amp * shape, 0, 1).astype(np.float32)
