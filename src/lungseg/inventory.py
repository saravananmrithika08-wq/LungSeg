"""Dataset inventory, integrity verification, and manifest generation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd
from PIL import Image

from lungseg.config import DEFAULT_DATA_DIR, DEFAULT_DATASET_DIR, EXPECTED_IMAGE_COUNT
from lungseg.masks import (
    combine_masks,
    compute_lung_percentage,
    load_binary_mask,
    summarize_lung_percentages,
)

MANIFEST_COLUMNS = [
    "id",
    "image_sha256",
    "left_sha256",
    "right_sha256",
    "width",
    "height",
    "label",
]


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_label(image_id: str) -> str:
    """Infer class label from MontgomerySet image ID suffix (_0 -> normal, _1 -> tb)."""
    if image_id.endswith("_0"):
        return "normal"
    if image_id.endswith("_1"):
        return "tb"
    raise ValueError(
        f"Image ID '{image_id}' does not end with '_0' (normal) or '_1' (tb)."
    )


def _list_png_map(directory: Path, description: str) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing {description} directory: {directory}")
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not files:
        raise ValueError(f"No PNG files found in {description} directory: {directory}")
    return {p.name: p for p in files}


def run_inventory(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_manifest: Path = DEFAULT_DATA_DIR / "manifest.csv",
    expected_count: int | None = EXPECTED_IMAGE_COUNT,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Verify images/masks, compute SHA-256 and lung %, and write manifest.csv."""
    cxr_map = _list_png_map(dataset_dir / "CXR_png", "CXR_png")
    left_map = _list_png_map(dataset_dir / "ManualMask" / "leftMask", "ManualMask/leftMask")
    right_map = _list_png_map(dataset_dir / "ManualMask" / "rightMask", "ManualMask/rightMask")

    cxr_names = set(cxr_map)
    left_names = set(left_map)
    right_names = set(right_map)

    errors: list[str] = []
    if missing_left := sorted(cxr_names - left_names):
        errors.append(f"Missing left masks for: {missing_left[:5]} (total {len(missing_left)})")
    if missing_right := sorted(cxr_names - right_names):
        errors.append(f"Missing right masks for: {missing_right[:5]} (total {len(missing_right)})")
    if extra_left := sorted(left_names - cxr_names):
        errors.append(f"Extra left masks without CXR: {extra_left[:5]} (total {len(extra_left)})")
    if extra_right := sorted(right_names - cxr_names):
        errors.append(f"Extra right masks without CXR: {extra_right[:5]} (total {len(extra_right)})")
    if expected_count is not None and len(cxr_map) != expected_count:
        errors.append(f"Expected {expected_count} CXR images, found {len(cxr_map)}.")
    if errors:
        raise ValueError("Dataset inventory check failed:\n" + "\n".join(errors))

    rows: list[dict[str, object]] = []
    lung_percentages: list[float] = []

    for filename in sorted(cxr_map):
        cxr_path = cxr_map[filename]
        left_path = left_map[filename]
        right_path = right_map[filename]
        image_id = cxr_path.stem
        label = infer_label(image_id)

        with Image.open(cxr_path) as cxr_img:
            cxr_size = cxr_img.size
        with Image.open(left_path) as left_img:
            left_size = left_img.size
        with Image.open(right_path) as right_img:
            right_size = right_img.size

        if not (cxr_size == left_size == right_size):
            raise ValueError(
                f"Dimension mismatch for '{filename}': "
                f"CXR={cxr_size}, leftMask={left_size}, rightMask={right_size}."
            )

        left_arr = load_binary_mask(left_path)
        right_arr = load_binary_mask(right_path)
        combined = combine_masks(left_arr, right_arr)
        lung_percentages.append(compute_lung_percentage(combined))

        width, height = cxr_size
        rows.append(
            {
                "id": image_id,
                "image_sha256": sha256_file(cxr_path),
                "left_sha256": sha256_file(left_path),
                "right_sha256": sha256_file(right_path),
                "width": width,
                "height": height,
                "label": label,
            }
        )

    manifest_df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS).sort_values("id").reset_index(drop=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(output_manifest, index=False, lineterminator="\n")

    lung_summary = summarize_lung_percentages(lung_percentages)
    return manifest_df, lung_summary
