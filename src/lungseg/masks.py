"""Mask loading, combination, and lung-coverage statistics."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


def load_binary_mask(path: Path) -> np.ndarray:
    """Load a mask PNG as a binary uint8 array with values in {0, 1}."""
    with Image.open(path) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return (arr > 0).astype(np.uint8)


def combine_masks(left_mask: np.ndarray, right_mask: np.ndarray) -> np.ndarray:
    """Combine left and right binary masks with logical OR into {0, 1} uint8."""
    if left_mask.shape != right_mask.shape:
        raise ValueError(
            f"Left mask shape {left_mask.shape} does not match right mask shape {right_mask.shape}."
        )
    return np.logical_or(left_mask > 0, right_mask > 0).astype(np.uint8)


def compute_lung_percentage(mask: np.ndarray) -> float:
    """Return the percentage of pixels that belong to the lung mask."""
    if mask.size == 0:
        raise ValueError("Cannot compute lung percentage of an empty mask.")
    return 100.0 * float(np.count_nonzero(mask)) / float(mask.size)


def summarize_lung_percentages(percentages: list[float] | np.ndarray) -> dict[str, float]:
    """Compute count, min, median, and max over per-image lung percentages."""
    arr = np.asarray(percentages, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("No lung percentage values provided.")
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }
