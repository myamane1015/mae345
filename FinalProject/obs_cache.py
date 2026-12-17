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


class PoleMasks:
    """Per-frame pole masks, row-aligned with the image cache (built by
    polemask/: Grounding DINO + SAM 2.1). Stored bit-packed: [N, H, W/8] uint8."""

    def __init__(self, root: Path, index: Dict[str, int], image_size: Tuple[int, int]):
        self.root, self.index, self.image_size = Path(root), index, tuple(image_size)
        self._array = None

    @property
    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = np.load(self.root / 'masks_packed.npy', mmap_mode='r')
        return self._array

    def get(self, trial_number: int, frame_index: int) -> Optional[np.ndarray]:
        """Boolean [H, W] mask (True = pole pixel), or None if this frame has none stored."""
        row = self.index.get(f"{trial_number}/{frame_index}")
        if row is None or row >= len(self.array):
            return None
        return np.unpackbits(np.asarray(self.array[row]), axis=1)[:, :self.image_size[1]].astype(bool)


def load_pole_masks(data_dir, crop_top: int, image_size: Tuple[int, int]) -> PoleMasks:
    cache = cache_dir(data_dir, crop_top, image_size)
    root = cache.with_name(cache.name + '_polemask')
    if not (root / 'masks_packed.npy').exists():
        raise FileNotFoundError(f"no pole masks at {root}; build them with polemask/ first")
    return PoleMasks(root, json.load(open(cache / 'index.json')), image_size)


def recolor_poles(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                  params: Optional[dict] = None):
    """Give the poles in an RGB uint8 image a different color; everything
    outside `mask` is untouched. Returns (image, params) so the same recoloring
    can be replayed on the other frames of a history stack.

    Three kinds of change, because the unseen poles could be any of them:
      rotate - shift every pole's hue by one random angle (poles keep differing
               from each other: red/blue becomes e.g. green/yellow)
      paint  - all poles one random hue (a course of single-colored poles)
      gray   - no color at all: white, gray or black poles
    Shading is kept (only hue/saturation change, brightness is scaled), so the
    pole still looks like the same lit cylinder, just in another color."""
    if params is None:
        kind = rng.choice(['rotate', 'paint', 'gray'], p=[0.45, 0.35, 0.20])
        params = {'kind': str(kind), 'hue': int(rng.integers(0, 180)),
                  'sat': float(rng.uniform(0.6, 1.3)), 'val': float(rng.uniform(0.6, 1.25))}
    if not mask.any():
        return image, params
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if params['kind'] == 'rotate':
        h[mask] = (h[mask] + params['hue']) % 180
        s[mask] = np.clip(s[mask] * params['sat'], 0, 255)
    elif params['kind'] == 'paint':
        h[mask] = params['hue']
        s[mask] = np.clip(np.maximum(s[mask], 90) * params['sat'], 0, 255)
    else:
        s[mask] = s[mask] * 0.08
    v[mask] = np.clip(v[mask] * params['val'], 0, 255)
    # Copy back only the masked pixels: the HSV round trip is lossy, and
    # nothing outside the poles may change.
    out = image.copy()
    out[mask] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)[mask]
    return out, params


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


def append_new_frames(data_dir, crop_top: int, image_size: Tuple[int, int],
                      workers: int = 8) -> int:
    """Add frames that are on disk but not yet in the cache, in place.

    The cache is the only full copy of the older demos' images (their JPEGs
    were never copied to the cluster), so it can't be rebuilt from scratch.
    Rows are appended to images.npy where they stand and the .npy header is
    rewritten with the new row count; nothing is copied, which matters on a
    16 GB home quota. Returns how many frames were added."""
    root = cache_dir(data_dir, crop_top, image_size)
    index_path, images_path = root / 'index.json', root / 'images.npy'
    if not images_path.exists():
        build_or_load(data_dir, crop_top, image_size, workers=workers)
        return len(json.load(open(index_path)))
    index = json.load(open(index_path))
    new = [f for f in _frame_paths(data_dir) if f"{f[0]}/{f[1]}" not in index]
    if not new:
        print(f"Image cache up to date ({len(index)} frames)")
        return 0
    # Frames whose JPEG isn't on disk yet are skipped, not an error: push
    # uploads images in chunks, and a later chunk caches the rest.
    present = [f for f in new if Path(f[2]).exists()]
    if len(present) < len(new):
        skipped = sorted({f[0] for f in new} - {f[0] for f in present})
        print(f"Skipping {len(new) - len(present)} frames of trials {skipped} (images not uploaded yet)")
    new = present
    if not new:
        print(f"Nothing to append yet ({len(index)} frames cached)")
        return 0

    h, w = image_size
    resize = transforms.Compose([transforms.ToPILImage(), transforms.Resize(image_size)])

    def work(job):
        trial_number, frame_index, path, recorded_crop = job
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"failed to read {path}")
        rgb = cv2.cvtColor(bgr[crop_top - recorded_crop:], cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(np.asarray(resize(rgb), dtype=np.uint8))

    print(f"Appending {len(new)} new frames from trials {sorted({f[0] for f in new})} to {root}")
    with open(images_path, 'r+b') as fh:
        version = np.lib.format.read_magic(fh)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = read_header(fh)
        header_len = fh.tell()
        if fortran or dtype != np.uint8 or tuple(shape[1:]) != (h, w, 3):
            raise ValueError(f"unexpected cache layout {shape} {dtype}")
        rows = shape[0]
        if len(index) != rows:
            raise ValueError(f"index has {len(index)} entries but images.npy has {rows} rows")
        fh.seek(header_len + rows * h * w * 3)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k, (frame, image) in enumerate(zip(new, pool.map(work, new))):
                fh.write(image.tobytes())
                index[f"{frame[0]}/{frame[1]}"] = rows + k
        # Rewrite the header for the new row count; it must keep its length.
        header = {'descr': np.lib.format.dtype_to_descr(dtype), 'fortran_order': False,
                  'shape': (rows + len(new), h, w, 3)}
        buf = __import__('io').BytesIO()
        {(1, 0): np.lib.format.write_array_header_1_0,
         (2, 0): np.lib.format.write_array_header_2_0}[version](buf, header)
        if len(buf.getvalue()) != header_len:
            raise RuntimeError("npy header length changed; rebuild the cache instead")
        fh.seek(0)
        fh.write(buf.getvalue())
    tmp = index_path.with_suffix('.json.tmp')
    json.dump(index, open(tmp, 'w'))
    tmp.replace(index_path)                    # index last: a crash leaves the old index valid
    print(f"Image cache now {len(index)} frames")
    return len(new)


if __name__ == '__main__':
    import argparse
    from dataloader import DEFAULT_DATA_DIR, IMAGE_SIZE, recorded_crops
    p = argparse.ArgumentParser(description="Build the resized-image cache used for training.")
    p.add_argument('--data-dir', default=str(DEFAULT_DATA_DIR))
    p.add_argument('--crop-top', type=int, default=None)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--append', action='store_true',
                   help="add frames of new trials to an existing cache in place")
    a = p.parse_args()
    crop = a.crop_top if a.crop_top is not None else max(recorded_crops(a.data_dir).values())
    if a.append:
        append_new_frames(a.data_dir, crop, IMAGE_SIZE, workers=a.workers)
    else:
        build_or_load(a.data_dir, crop, IMAGE_SIZE, workers=a.workers)
