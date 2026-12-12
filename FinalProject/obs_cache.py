"""
On-disk cache of the decoded, cropped, resized training images.

Every epoch otherwise re-decodes ~22k JPEGs and resizes 370x640 -> 144x256,
which makes the data loader, not the GPU, the bottleneck. The resize is the
FIRST step of the dataset's transform (ToPILImage -> Resize -> augment), and
augmentation happens after it, so caching the post-resize uint8 image is
exactly equivalent to decoding it every time -- the augmentations still see
fresh randomness.

The cache is keyed by (data_dir, crop_top, image_size) and built with the same
torchvision Resize the dataset uses, so it cannot drift from the real
preprocessing. Delete the folder to rebuild.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torchvision.transforms as transforms


def cache_dir(data_dir, crop_top: int, image_size: Tuple[int, int]) -> Path:
    h, w = image_size
    return Path(data_dir).resolve().parent / 'cache_il' / f"{Path(data_dir).name}_crop{crop_top}_{h}x{w}"


class ObsCache:
    """Memory-mapped [N, H, W, 3] uint8 RGB images, indexed by (trial, frame)."""

    def __init__(self, root: Path, index: Dict[str, int], image_size: Tuple[int, int]):
        self.root = Path(root)
        self.index = index
        self.image_size = tuple(image_size)
        self._array = None     # opened lazily, so DataLoader workers each mmap their own

    @property
    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = np.load(self.root / 'images.npy', mmap_mode='r')
        return self._array

    def get(self, trial_number: int, frame_index: int) -> Optional[np.ndarray]:
        row = self.index.get(f"{trial_number}/{frame_index}")
        return None if row is None else np.asarray(self.array[row])

    def __len__(self) -> int:
        return len(self.index)


def _frame_paths(data_dir: Path) -> list:
    """[(trial_number, frame_index, image path, crop recorded with)] for every frame."""
    out = []
    for trial_dir in sorted(d for d in Path(data_dir).iterdir()
                            if d.is_dir() and d.name.startswith('trial_')):
        log_path, meta_path = trial_dir / 'data_log.json', trial_dir / 'metadata.json'
        if not log_path.exists() or not meta_path.exists():
            continue
        recorded_crop = json.load(open(meta_path))['crop_top']
        trial_number = int(trial_dir.name.split('_')[1])
        for i, entry in enumerate(json.load(open(log_path))):
            out.append((trial_number, i, trial_dir / entry['image_path'], recorded_crop))
    return out


def build_or_load(data_dir, crop_top: int, image_size: Tuple[int, int],
                  workers: int = 8, verbose: bool = True) -> ObsCache:
    root = cache_dir(data_dir, crop_top, image_size)
    index_path, images_path = root / 'index.json', root / 'images.npy'
    if index_path.exists() and images_path.exists():
        index = json.load(open(index_path))
        if verbose:
            size_gb = images_path.stat().st_size / 1e9
            print(f"Image cache: {len(index)} frames, {size_gb:.2f} GB ({root})")
        return ObsCache(root, index, image_size)

    frames = _frame_paths(data_dir)
    if not frames:
        raise ValueError(f"no frames found under {data_dir}")
    root.mkdir(parents=True, exist_ok=True)
    h, w = image_size
    if verbose:
        print(f"Building image cache for {len(frames)} frames -> {root} "
              f"({len(frames) * h * w * 3 / 1e9:.2f} GB, one time)")

    # np.lib.format.open_memmap so the result is a real .npy that np.load can mmap.
    array = np.lib.format.open_memmap(images_path, mode='w+', dtype=np.uint8,
                                      shape=(len(frames), h, w, 3))
    resize = transforms.Compose([transforms.ToPILImage(), transforms.Resize(image_size)])

    def work(job):
        row, (trial_number, frame_index, path, recorded_crop) = job
        extra = crop_top - recorded_crop
        if extra < 0:
            raise ValueError(f"{path} was recorded at crop {recorded_crop} > crop_top={crop_top}")
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"failed to read {path}")
        rgb = cv2.cvtColor(bgr[extra:], cv2.COLOR_BGR2RGB)
        array[row] = np.asarray(resize(rgb))
        return f"{trial_number}/{frame_index}"

    index = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:   # cv2 decode releases the GIL
        for done, key in enumerate(pool.map(work, enumerate(frames)), start=1):
            index[key] = done - 1
            if verbose and done % 2000 == 0:
                print(f"  {done}/{len(frames)}")
    array.flush()
    json.dump(index, open(index_path, 'w'))
    if verbose:
        print(f"Image cache built: {len(index)} frames")
    return ObsCache(root, index, image_size)


if __name__ == '__main__':
    import argparse
    from dataloader import DEFAULT_DATA_DIR, IMAGE_SIZE, recorded_crops
    p = argparse.ArgumentParser(description="Build the resized-image cache used for training.")
    p.add_argument('--data-dir', default=str(DEFAULT_DATA_DIR))
    p.add_argument('--crop-top', type=int, default=None)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    crop = a.crop_top if a.crop_top is not None else max(recorded_crops(a.data_dir).values())
    build_or_load(a.data_dir, crop, IMAGE_SIZE, workers=a.workers)
