"""Command-line interface for lungseg."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from lungseg.config import (
    CACHE_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUTS_DIR,
    EXPECTED_IMAGE_COUNT,
    NUM_FOLDS,
    RANDOM_SEED,
    VAL_FRACTION,
)
from lungseg.folds import run_folds, summarize_folds
from lungseg.inventory import run_inventory
from lungseg.preprocess import run_preprocess
from lungseg.visualize import create_data_check_figure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lungseg",
        description="Montgomery County CXR lung segmentation data tools.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inv_p = subparsers.add_parser("inventory", help="Verify dataset and generate data/manifest.csv.")
    inv_p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    inv_p.add_argument("--manifest", type=Path, default=DEFAULT_DATA_DIR / "manifest.csv")
    inv_p.add_argument("--expected-count", type=int, default=EXPECTED_IMAGE_COUNT)

    folds_p = subparsers.add_parser("folds", help="Generate stratified 5-fold split in data/folds.csv.")
    folds_p.add_argument("--manifest", type=Path, default=DEFAULT_DATA_DIR / "manifest.csv")
    folds_p.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR / "folds.csv")
    folds_p.add_argument("--num-folds", type=int, default=NUM_FOLDS)
    folds_p.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    folds_p.add_argument("--seed", type=int, default=RANDOM_SEED)

    prep_p = subparsers.add_parser("preprocess", help="Build 256x256 image/mask cache.")
    prep_p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    prep_p.add_argument("--manifest", type=Path, default=DEFAULT_DATA_DIR / "manifest.csv")
    prep_p.add_argument("--cache-dir", type=Path, default=DEFAULT_DATA_DIR / "cache_256")
    prep_p.add_argument("--size", type=int, default=CACHE_SIZE[0])

    vis_p = subparsers.add_parser("data-check", help="Generate outputs/data_check.png.")
    vis_p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    vis_p.add_argument("--manifest", type=Path, default=DEFAULT_DATA_DIR / "manifest.csv")
    vis_p.add_argument("--output", type=Path, default=DEFAULT_OUTPUTS_DIR / "data_check.png")
    vis_p.add_argument("--seed", type=int, default=RANDOM_SEED)

    train_p = subparsers.add_parser("train", help="Task L2: train/evaluate U-Net on one fold or all folds.")
    train_p.add_argument("--fold", default="all", help="Fold index 0-4, or 'all' (default).")
    train_p.add_argument("--epochs", type=int, default=80)
    train_p.add_argument("--patience", type=int, default=20)
    train_p.add_argument("--batch-size", type=int, default=8)
    train_p.add_argument("--lr", type=float, default=1e-3)
    train_p.add_argument("--base-channels", type=int, default=32)
    train_p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    train_p.add_argument("--num-workers", type=int, default=0)
    train_p.add_argument("--seed", type=int, default=RANDOM_SEED)
    train_p.add_argument("--folds-csv", type=Path, default=DEFAULT_DATA_DIR / "folds.csv")
    train_p.add_argument("--cache-dir", type=Path, default=DEFAULT_DATA_DIR / "cache_256")
    train_p.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUTS_DIR / "train")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inventory":
        manifest_df, lung_summary = run_inventory(
            dataset_dir=args.dataset_dir,
            output_manifest=args.manifest,
            expected_count=args.expected_count,
        )
        counts = manifest_df["label"].value_counts().to_dict()
        print(f"Total images: {len(manifest_df)}")
        print(f"Label counts: normal={counts.get('normal', 0)}, tb={counts.get('tb', 0)}")
        print(
            "Lung pixel % (combined left|right): "
            f"min={lung_summary['min']:.2f}%, "
            f"median={lung_summary['median']:.2f}%, "
            f"max={lung_summary['max']:.2f}%"
        )
        print(f"Manifest saved to: {args.manifest}")
        return 0

    if args.command == "folds":
        folds_df = run_folds(
            manifest_path=args.manifest,
            output_folds=args.output,
            num_folds=args.num_folds,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
        summary_df = summarize_folds(folds_df, num_folds=args.num_folds)
        print(summary_df.to_string(index=False))
        print(f"Folds saved to: {args.output}")
        return 0

    if args.command == "preprocess":
        cache_df = run_preprocess(
            dataset_dir=args.dataset_dir,
            manifest_path=args.manifest,
            cache_dir=args.cache_dir,
            size=(args.size, args.size),
        )
        print(f"Cached {len(cache_df)} image/mask pairs at {args.size}x{args.size} in {args.cache_dir}")
        return 0

    if args.command == "data-check":
        selected = create_data_check_figure(
            dataset_dir=args.dataset_dir,
            manifest_path=args.manifest,
            output_path=args.output,
            seed=args.seed,
        )
        print(f"Saved data check plot ({', '.join(selected)}) to {args.output}")
        return 0

    if args.command == "train":
        from lungseg.train import TrainConfig, summarize_cv, train_fold

        folds = list(range(NUM_FOLDS)) if str(args.fold) == "all" else [int(args.fold)]
        for k in folds:
            cfg = TrainConfig(
                fold=k,
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                lr=args.lr,
                base_channels=args.base_channels,
                device=args.device,
                num_workers=args.num_workers,
                seed=args.seed,
                folds_csv=str(args.folds_csv),
                cache_dir=str(args.cache_dir),
                out_dir=str(args.out_dir),
            )
            train_fold(cfg)
        cv_df = summarize_cv(args.out_dir)
        print(cv_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"Results saved to: {args.out_dir}")
        return 0

    return 1
