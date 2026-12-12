"""
Frozen-encoder feature cache: every frame pushed through a frozen pretrained
encoder ONCE, pooled features stored on disk. Training a head on these is
seconds per epoch instead of minutes, because nothing convolutional/attention
runs in the training loop.

Encoders (policy.ENCODERS): dinov2_vits14 / dinov2_vitb14 (self-supervised,
designed to be used frozen, substantial lighting/color invariance from their
training recipe) and resnet18 (ImageNet-supervised, for comparison).

What survives and what doesn't:
  + mirror augmentation: features of the flipped image are cached as a second
    row, and the labels flip with it (same scheme as the image loader)
  - color jitter / random affine do NOT survive -- features come from fixed
    pixels. DINOv2's built-in invariances cover part of that; supervised
    ResNet features cover less.

Storage: [N, 2, C] float16 (row 0 = original, row 1 = mirrored), keyed like
obs_cache by "trial/frame".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import obs_cache
from policy import load_frozen_encoder


def cache_path(data_dir, crop_top: int, image_size: Tuple[int, int], encoder: str) -> Path:
    h, w = image_size
    return (Path(data_dir).resolve().parent / 'cache_il'
            / f"{Path(data_dir).name}_crop{crop_top}_{h}x{w}_{encoder}_feat")


class FeatCache:
    def __init__(self, root: Path, index: Dict[str, int]):
        self.root = Path(root)
        self.index = index
        self._array = None

    @property
    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = np.load(self.root / 'features.npy', mmap_mode='r')
        return self._array

    def get(self, trial_number: int, frame_index: int, mirrored: bool) -> np.ndarray:
        row = self.index[f"{trial_number}/{frame_index}"]
        return np.asarray(self.array[row, 1 if mirrored else 0], dtype=np.float32)

    @property
    def feat_dim(self) -> int:
        return self.array.shape[-1]


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def encode_batch(enc, x: torch.Tensor, in_size) -> torch.Tensor:
    """x: [B,3,H,W] in [0,1]. Resize for the encoder if it demands a size
    (ViT/14 wants multiples of 14), ImageNet-normalize, encode."""
    if in_size is not None and tuple(x.shape[-2:]) != tuple(in_size):
        x = F.interpolate(x, size=tuple(in_size), mode='bilinear', align_corners=False)
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return enc((x - mean) / std)


class ConcatFeatCache:
    """Fusion of several part caches: get() concatenates their features.
    Costs nothing to build when the parts already exist."""

    def __init__(self, parts):
        self.parts = parts
        self.index = parts[0].index

    def get(self, trial_number: int, frame_index: int, mirrored: bool) -> np.ndarray:
        return np.concatenate([p.get(trial_number, frame_index, mirrored)
                               for p in self.parts])

    @property
    def feat_dim(self) -> int:
        return sum(p.feat_dim for p in self.parts)


@torch.no_grad()
def build_or_load(data_dir, crop_top: int, image_size: Tuple[int, int],
                  encoder: str = 'dinov2_vits14', device: str = 'cpu',
                  batch: int = 128, verbose: bool = True):
    if '+' in encoder:
        return ConcatFeatCache([build_or_load(data_dir, crop_top, image_size, p,
                                              device, batch, verbose)
                                for p in encoder.split('+')])
    root = cache_path(data_dir, crop_top, image_size, encoder)
    if (root / 'features.npy').exists() and (root / 'index.json').exists():
        index = json.load(open(root / 'index.json'))
        if verbose:
            print(f"Feature cache [{encoder}]: {len(index)} frames x2 ({root})")
        return FeatCache(root, index)

    images = obs_cache.build_or_load(data_dir, crop_top, image_size, verbose=verbose)
    enc, feat_dim, in_size = load_frozen_encoder(encoder, device)
    n = len(images.index)
    root.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(root / 'features.npy', mode='w+', dtype=np.float16,
                                    shape=(n, 2, feat_dim))
    if verbose:
        print(f"Encoding {n} frames (x2 for mirrors) with frozen {encoder} on {device} ...")
    for s in range(0, n, batch):
        rows = np.asarray(images.array[s:s + batch])        # [B, H, W, 3] uint8 RGB
        x = torch.from_numpy(rows).to(device).permute(0, 3, 1, 2).float().div_(255)
        out[s:s + batch, 0] = encode_batch(enc, x, in_size).half().cpu().numpy()
        out[s:s + batch, 1] = encode_batch(enc, torch.flip(x, dims=[3]), in_size).half().cpu().numpy()
        if verbose and (s // batch) % 20 == 0:
            print(f"  {min(s + batch, n)}/{n}")
    out.flush()
    json.dump(images.index, open(root / 'index.json', 'w'))
    if verbose:
        print(f"Feature cache built -> {root}")
    return FeatCache(root, images.index)


if __name__ == '__main__':
    import argparse
    from dataloader import DEFAULT_DATA_DIR, IMAGE_SIZE, recorded_crops
    from policy import ENCODERS
    p = argparse.ArgumentParser(description="Precompute frozen-encoder features.")
    p.add_argument('--data-dir', default=str(DEFAULT_DATA_DIR))
    p.add_argument('--encoder', default='dinov2_vits14', choices=sorted(ENCODERS))
    p.add_argument('--batch', type=int, default=128)
    a = p.parse_args()
    device = ('cuda' if torch.cuda.is_available()
              else 'mps' if torch.backends.mps.is_available() else 'cpu')
    crop = max(recorded_crops(a.data_dir).values())
    build_or_load(a.data_dir, crop, IMAGE_SIZE, a.encoder, device=device, batch=a.batch)


# ------------------------------------------------------------- flight/eval use
_to_unit = None

def preprocess_unit(image_rgb: np.ndarray, image_size: Tuple[int, int]) -> torch.Tensor:
    """RGB uint8 (already cropped) -> [3,H,W] float in [0,1], with the SAME
    PIL resize the caches used, so flight features match cached features."""
    global _to_unit
    import torchvision.transforms as T
    if _to_unit is None or _to_unit[0] != tuple(image_size):
        _to_unit = (tuple(image_size),
                    T.Compose([T.ToPILImage(), T.Resize(tuple(image_size)), T.ToTensor()]))
    return _to_unit[1](image_rgb)


@torch.no_grad()
def encode_frame(enc, in_size, frame_bgr: np.ndarray, crop_top: int,
                 image_size: Tuple[int, int], device: str = 'cpu') -> torch.Tensor:
    """Raw 480-row BGR receiver frame -> [1, feat_dim] frozen-encoder features,
    through the exact pipeline the cache was built with."""
    import cv2
    if frame_bgr.shape[0] != 480:
        raise ValueError(f"expected the raw 480-row frame, got {frame_bgr.shape}")
    rgb = cv2.cvtColor(frame_bgr[crop_top:], cv2.COLOR_BGR2RGB)
    x = preprocess_unit(rgb, image_size).unsqueeze(0).to(device)
    return encode_batch(enc, x, in_size)
