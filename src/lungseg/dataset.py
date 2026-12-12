"""PyTorch dataset over the 256x256 cache (images in [0, 255], masks stored as {0, 1})."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from lungseg.config import DEFAULT_DATA_DIR


def load_cached_image(path: Path) -> np.ndarray:
    """Load a cached grayscale X-ray as float32 in [0, 1], shape (H, W)."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.uint8)
    return arr.astype(np.float32) / 255.0


def load_cached_mask(path: Path) -> np.ndarray:
    """Load a cached mask as float32 {0, 1}, shape (H, W).

    The cache stores masks as raw 0/1 pixel values (NOT 0/255). This function reads
    them as-is and refuses anything else, so a mask can never silently become empty
    through a /255 or >127 threshold.
    """
    with Image.open(path) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    values = np.unique(arr)
    if not set(values.tolist()) <= {0, 1}:
        raise ValueError(
            f"Mask {path} has values {values[:10].tolist()}; expected only {{0, 1}}. "
            "Rebuild the cache with 'python -m lungseg preprocess'."
        )
    return arr.astype(np.float32)


def ids_for_role(folds_df: pd.DataFrame, fold: int, role: str) -> list[str]:
    """Return sorted image ids with the given role ('train' | 'val' | 'test') in a fold."""
    col = f"role_in_fold_{fold}"
    if col not in folds_df.columns:
        raise KeyError(f"folds.csv has no column '{col}'.")
    return sorted(folds_df.loc[folds_df[col] == role, "id"].tolist())


def random_affine_pair(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    max_rotate_deg: float = 10.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
    max_shift_frac: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same random rotation/scale/shift to an image (linear) and mask (nearest).

    No left-right flip: chest anatomy is not mirror-symmetric (heart sits on one side).
    """
    h, w = image.shape
    angle = rng.uniform(-max_rotate_deg, max_rotate_deg)
    scale = rng.uniform(*scale_range)
    tx = rng.uniform(-max_shift_frac, max_shift_frac) * w
    ty = rng.uniform(-max_shift_frac, max_shift_frac) * h
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    matrix[:, 2] += (tx, ty)
    img_out = cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    mask_out = cv2.warpAffine(
        mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    return img_out, mask_out


def random_intensity(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random brightness/contrast/gamma jitter, clipped to [0, 1]."""
    contrast = rng.uniform(0.85, 1.15)
    brightness = rng.uniform(-0.08, 0.08)
    gamma = rng.uniform(0.85, 1.15)
    out = np.clip(image * contrast + brightness, 0.0, 1.0)
    return np.power(out, gamma, dtype=np.float32)


class LungSegDataset(Dataset):
    """Image/mask pairs from data/cache_256, returned as (1, H, W) float tensors."""

    def __init__(
        self,
        ids: Sequence[str],
        cache_dir: Path = DEFAULT_DATA_DIR / "cache_256",
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        if len(ids) == 0:
            raise ValueError("LungSegDataset got an empty id list.")
        self.ids = list(ids)
        self.cache_dir = Path(cache_dir)
        self.augment = augment
        self.seed = seed
        self._epoch = 0
        missing = [
            i
            for i in self.ids
            if not (self.cache_dir / "images" / f"{i}.png").is_file()
            or not (self.cache_dir / "masks" / f"{i}.png").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing cached files for {len(missing)} ids, e.g. {missing[:3]}")

    def set_epoch(self, epoch: int) -> None:
        """Change the augmentation stream each epoch while staying reproducible."""
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, object]:
        image_id = self.ids[index]
        image = load_cached_image(self.cache_dir / "images" / f"{image_id}.png")
        mask = load_cached_mask(self.cache_dir / "masks" / f"{image_id}.png")
        if self.augment:
            rng = np.random.default_rng((self.seed, self._epoch, index))
            image, mask = random_affine_pair(image, mask, rng)
            image = random_intensity(image, rng)
        return {
            "id": image_id,
            "image": torch.from_numpy(np.ascontiguousarray(image))[None],
            "mask": torch.from_numpy(np.ascontiguousarray(mask))[None],
        }
