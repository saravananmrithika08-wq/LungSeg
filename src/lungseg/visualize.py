"""Visualization utilities for dataset and mask verification."""

from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lungseg.config import DEFAULT_DATA_DIR, DEFAULT_DATASET_DIR, DEFAULT_OUTPUTS_DIR, RANDOM_SEED
from lungseg.masks import combine_masks, compute_lung_percentage, load_binary_mask
from lungseg.preprocess import load_grayscale_array, resize_mask_nearest, resize_xray_area


def create_data_check_figure(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    manifest_path: Path = DEFAULT_DATA_DIR / "manifest.csv",
    output_path: Path = DEFAULT_OUTPUTS_DIR / "data_check.png",
    seed: int = RANDOM_SEED,
    display_size: tuple[int, int] = (512, 512),
) -> list[str]:
    """Plot 6 random X-rays (3 normal, 3 TB) with combined lung mask outlines."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run 'python -m lungseg inventory' first."
        )

    manifest_df = pd.read_csv(manifest_path).sort_values("id").reset_index(drop=True)
    normal_ids = manifest_df.loc[manifest_df["label"] == "normal", "id"].tolist()
    tb_ids = manifest_df.loc[manifest_df["label"] == "tb", "id"].tolist()

    if len(normal_ids) < 3 or len(tb_ids) < 3:
        raise ValueError("Need at least 3 normal and 3 tb images to generate data_check.png.")

    rng = np.random.default_rng(seed)
    chosen_normal = rng.choice(normal_ids, size=3, replace=False).tolist()
    chosen_tb = rng.choice(tb_ids, size=3, replace=False).tolist()
    selected = [(img_id, "normal") for img_id in chosen_normal] + [
        (img_id, "tb") for img_id in chosen_tb
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 9), constrained_layout=True)
    for ax, (image_id, label) in zip(axes.flat, selected):
        filename = f"{image_id}.png"
        gray = load_grayscale_array(dataset_dir / "CXR_png" / filename)
        left_mask = load_binary_mask(dataset_dir / "ManualMask" / "leftMask" / filename)
        right_mask = load_binary_mask(dataset_dir / "ManualMask" / "rightMask" / filename)
        combined = combine_masks(left_mask, right_mask)
        lung_pct = compute_lung_percentage(combined)

        disp_img = resize_xray_area(gray, size=display_size)
        disp_mask = resize_mask_nearest(combined, size=display_size)

        rgb = cv2.cvtColor(disp_img, cv2.COLOR_GRAY2RGB)
        contours, _ = cv2.findContours(disp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, color=(0, 255, 128), thickness=2)

        ax.imshow(rgb)
        ax.set_title(f"{image_id} ({label})\nLung: {lung_pct:.1f}%", fontsize=10)
        ax.axis("off")

    fig.suptitle(
        "MontgomerySet Data Check (seed=42: 3 normal, 3 TB, combined lung mask contour)",
        fontsize=12,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return [img_id for img_id, _ in selected]
