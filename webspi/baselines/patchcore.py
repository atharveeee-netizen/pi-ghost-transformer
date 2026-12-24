"""PatchCore (Roth et al. 2022) on the camera image: the strong camera-side method.

A memory bank of patch features is built from defect-free TRAINING tiles as the camera sees them (same light, same
noise as the test tiles). A tile's score is the largest distance from any of its patches to the nearest bank patch.
Nothing is trained; the backbone is a fixed ImageNet network.

Choices that are ours, not the paper's, and are fixed in the configs: tiles are enlarged to `image_size`, the bank
holds `bank_tiles` normal tiles, a greedy k-centre coreset keeps `coreset` of their patches, and the camera image is
clipped to [0, 1] before the backbone sees it. The backbone returns feature maps; the default is torchvision's
wide_resnet50_2 (layer2 and layer3, ImageNet weights, fetched on first use, so the first fit needs a network).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import engine

_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def wide_resnet50_features() -> nn.Module:
    """wide_resnet50_2 with ImageNet weights, returning its layer2 and layer3 maps."""
    from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
    class Features(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval().requires_grad_(False)

        def forward(self, x):
            n = self.net
            a = n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))
            return [a, n.layer3(a)]
    return Features()


def greedy_coreset(f: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """Indices of n rows of f, each as far as possible from those already chosen (k-centre on a 128-d projection)."""
    if n >= len(f):
        return torch.arange(len(f))
    proj = torch.randn(f.shape[1], 128, generator=torch.Generator().manual_seed(seed)).to(f.device) / 128 ** 0.5
    z = f @ proj
    first = int(np.random.default_rng(seed).integers(len(z)))
    chosen, dist = [first], (z - z[first]).norm(dim=1)
    for _ in range(n - 1):
        i = int(dist.argmax())
        chosen.append(i)
        dist = torch.minimum(dist, (z - z[i]).norm(dim=1))
    return torch.tensor(chosen)


class PatchCore:
    name = "patchcore"

    def __init__(self, backbone: nn.Module | None = None, image_size: int = 112, bank_tiles: int = 500,
                 coreset: float = 0.1, seed: int = 0, batch: int = 32):
        self.backbone, self.image_size, self.bank_tiles = backbone, image_size, bank_tiles
        self.coreset, self.seed, self.batch = coreset, seed, batch
        self.banks = {}

    def _net(self, device):
        if self.backbone is None:
            self.backbone = wide_resnet50_features()
        return self.backbone.to(device).eval()

    @torch.no_grad()
    def _patches(self, obs: torch.Tensor, device) -> torch.Tensor:
        """(B, patches, channels): neighbourhood-averaged features of the layers, joined at the finest map's grid."""
        B, N = obs.shape
        side = int(round(N ** 0.5))
        img = F.interpolate(obs.clamp(0, 1).view(B, 1, side, side), size=self.image_size, mode="bilinear",
                            align_corners=False).expand(-1, 3, -1, -1)
        mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (_MEAN, _STD))
        maps = [F.avg_pool2d(m, 3, 1, 1) for m in self._net(device)((img - mean) / std)]
        maps = [maps[0]] + [F.interpolate(m, size=maps[0].shape[-2:], mode="bilinear", align_corners=False) for m in maps[1:]]
        return torch.cat(maps, 1).flatten(2).transpose(1, 2)

    @staticmethod
    def _check(front):
        if isinstance(front, engine.SpiFront):
            raise TypeError("PatchCore reads a camera image; a single pixel has none")

    def fit(self, fronts, tiles):
        """One memory bank per camera front end, from normal training tiles observed through that front end."""
        rng = np.random.default_rng(self.seed)
        pick = rng.permutation(np.flatnonzero(tiles.y == 0))[:self.bank_tiles]
        for front in fronts:
            self._check(front)
            feats = torch.cat([self._patches(obs, front.device).flatten(0, 1)
                               for _, obs in engine.observations(front, tiles.x[pick], self.seed + 7919, self.batch)])
            keep = greedy_coreset(feats, max(1, math.ceil(self.coreset * len(feats))), self.seed)
            self.banks[front] = feats[keep.to(feats.device)]
        return self

    @torch.no_grad()
    def scores(self, front, x: np.ndarray, seed: int = 0, batch: int | None = None) -> np.ndarray:
        """(n, 1): the camera has one stage."""
        self._check(front)
        if front not in self.banks:
            raise KeyError("this front end has no memory bank: pass it to fit() first")
        bank, out = self.banks[front], []
        for _, obs in engine.observations(front, x, seed, batch or self.batch):
            p = self._patches(obs, front.device)
            d = torch.cdist(p.flatten(0, 1), bank).min(1).values.view(len(p), -1)
            out.append(d.amax(1))
        return torch.cat(out)[:, None].cpu().numpy()
