"""Preprocessing pipeline to build the 256x256 image and binary mask cache."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from lungseg.config import CACHE_SIZE, DEFAULT_DATA_DIR, DEFAULT_DATASET_DIR
from lungseg.inventory import sha256_file
from lungseg.masks import combine_masks, load_binary_mask

CACHE_MANIFEST_COLUMNS = [
    "id",
    "image_path",
    "mask_path",
    "image_sha256",
    "mask_sha256",
    "width",
    "height",
]


def load_grayscale_array(path: Path) -> np.ndarray:
    """Load an image file as a single-channel 2D uint8 grayscale numpy array."""
    with Image.open(path) as img:
        if img.mode != "L":
            img = img.convert("L")
        return np.asarray(img, dtype=np.uint8)


def resize_xray_area(gray: np.ndarray, size: tuple[int, int] = CACHE_SIZE) -> np.ndarray:
    """Resize a 2D grayscale X-ray using OpenCV INTER_AREA interpolation."""
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def resize_mask_nearest(mask: np.ndarray, size: tuple[int, int] = CACHE_SIZE) -> np.ndarray:
    """Resize a binary mask using INTER_NEAREST and re-binarise strictly to {0, 1}."""
    resized = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    return (resized > 0).astype(np.uint8)


def run_preprocess(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    manifest_path: Path = DEFAULT_DATA_DIR / "manifest.csv",
    cache_dir: Path = DEFAULT_DATA_DIR / "cache_256",
    size: tuple[int, int] = CACHE_SIZE,
) -> pd.DataFrame:
    """Generate 256x256 grayscale images and {0, 1} binary masks plus cache_manifest.csv."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run 'python -m lungseg inventory' first."
        )

    manifest_df = pd.read_csv(manifest_path).sort_values("id").reset_index(drop=True)
    images_out_dir = cache_dir / "images"
    masks_out_dir = cache_dir / "masks"
    images_out_dir.mkdir(parents=True, exist_ok=True)
    masks_out_dir.mkdir(parents=True, exist_ok=True)

    width, height = size
    rows: list[dict[str, object]] = []

    for image_id in manifest_df["id"]:
        filename = f"{image_id}.png"
        cxr_path = dataset_dir / "CXR_png" / filename
        left_path = dataset_dir / "ManualMask" / "leftMask" / filename
        right_path = dataset_dir / "ManualMask" / "rightMask" / filename

        gray = load_grayscale_array(cxr_path)
        gray_resized = resize_xray_area(gray, size=size)

        left_mask = load_binary_mask(left_path)
        right_mask = load_binary_mask(right_path)
        combined_mask = combine_masks(left_mask, right_mask)
        mask_resized = resize_mask_nearest(combined_mask, size=size)

        img_out_path = images_out_dir / filename
        mask_out_path = masks_out_dir / filename
        Image.fromarray(gray_resized, mode="L").save(img_out_path)
        Image.fromarray(mask_resized, mode="L").save(mask_out_path)

        rows.append(
            {
                "id": image_id,
                "image_path": f"images/{filename}",
                "mask_path": f"masks/{filename}",
                "image_sha256": sha256_file(img_out_path),
                "mask_sha256": sha256_file(mask_out_path),
                "width": width,
                "height": height,
            }
        )

    cache_manifest_df = pd.DataFrame(rows, columns=CACHE_MANIFEST_COLUMNS)
    cache_manifest_path = cache_dir / "cache_manifest.csv"
    cache_manifest_df.to_csv(cache_manifest_path, index=False, lineterminator="\n")
    return cache_manifest_df
