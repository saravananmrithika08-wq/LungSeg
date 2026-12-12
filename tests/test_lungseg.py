"""Tests for lungseg inventory, masks, folds, and preprocessing."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from lungseg.config import DEFAULT_DATA_DIR, NUM_FOLDS, RANDOM_SEED, VAL_FRACTION
from lungseg.folds import build_folds, run_folds
from lungseg.inventory import run_inventory, sha256_file
from lungseg.masks import combine_masks, compute_lung_percentage, summarize_lung_percentages
from lungseg.preprocess import resize_mask_nearest, run_preprocess


def _make_synthetic_dataset(root: Path, n_normal: int = 10, n_tb: int = 10) -> Path:
    cxr_dir = root / "CXR_png"
    left_dir = root / "ManualMask" / "leftMask"
    right_dir = root / "ManualMask" / "rightMask"
    cxr_dir.mkdir(parents=True, exist_ok=True)
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n_normal):
        name = f"SYN_{i:04d}_0.png"
        Image.fromarray(np.full((64, 64), 120, dtype=np.uint8), mode="L").save(cxr_dir / name)
        left = np.zeros((64, 64), dtype=np.uint8)
        left[16:48, 8:28] = 255
        right = np.zeros((64, 64), dtype=np.uint8)
        right[16:48, 36:56] = 255
        Image.fromarray(left, mode="L").save(left_dir / name)
        Image.fromarray(right, mode="L").save(right_dir / name)

    for i in range(n_tb):
        name = f"SYN_{i + n_normal:04d}_1.png"
        Image.fromarray(np.full((64, 64), 100, dtype=np.uint8), mode="L").save(cxr_dir / name)
        left = np.zeros((64, 64), dtype=np.uint8)
        left[20:44, 10:26] = 255
        right = np.zeros((64, 64), dtype=np.uint8)
        right[20:44, 38:54] = 255
        Image.fromarray(left, mode="L").save(left_dir / name)
        Image.fromarray(right, mode="L").save(right_dir / name)

    return root


def _load_real_or_synthetic_manifest(tmp_path: Path) -> pd.DataFrame:
    manifest_path = DEFAULT_DATA_DIR / "manifest.csv"
    if manifest_path.is_file():
        return pd.read_csv(manifest_path)
    ds = _make_synthetic_dataset(tmp_path / "ds", n_normal=80, n_tb=58)
    df, _ = run_inventory(ds, tmp_path / "manifest.csv", expected_count=138)
    return df


def test_every_id_in_exactly_one_test_fold(tmp_path: Path) -> None:
    manifest_df = _load_real_or_synthetic_manifest(tmp_path)
    folds_df = build_folds(manifest_df, num_folds=NUM_FOLDS, val_fraction=VAL_FRACTION, seed=RANDOM_SEED)

    assert len(folds_df) == len(manifest_df)
    assert set(folds_df["id"]) == set(manifest_df["id"])
    assert set(folds_df["fold"]).issubset(set(range(NUM_FOLDS)))

    test_appearances = pd.Series(0, index=folds_df["id"])
    for k in range(NUM_FOLDS):
        in_test_k = folds_df[f"role_in_fold_{k}"] == "test"
        assert (folds_df.loc[in_test_k, "fold"] == k).all()
        assert (folds_df.loc[~in_test_k, "fold"] != k).all()
        test_appearances.loc[folds_df.loc[in_test_k, "id"]] += 1

    assert (test_appearances == 1).all()


def test_no_id_in_both_train_and_test_in_any_fold(tmp_path: Path) -> None:
    manifest_df = _load_real_or_synthetic_manifest(tmp_path)
    folds_df = build_folds(manifest_df, num_folds=NUM_FOLDS, val_fraction=VAL_FRACTION, seed=RANDOM_SEED)

    for k in range(NUM_FOLDS):
        col = f"role_in_fold_{k}"
        assert set(folds_df[col]).issubset({"train", "val", "test"})
        train_ids = set(folds_df.loc[folds_df[col] == "train", "id"])
        val_ids = set(folds_df.loc[folds_df[col] == "val", "id"])
        test_ids = set(folds_df.loc[folds_df[col] == "test", "id"])

        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)
        assert train_ids.isdisjoint(val_ids)
        assert len(train_ids) + len(val_ids) + len(test_ids) == len(manifest_df)


def test_fold_label_proportions_within_one_image_of_overall_ratio(tmp_path: Path) -> None:
    manifest_df = _load_real_or_synthetic_manifest(tmp_path)
    folds_df = build_folds(manifest_df, num_folds=NUM_FOLDS, val_fraction=VAL_FRACTION, seed=RANDOM_SEED)

    total = len(folds_df)
    overall_normal_ratio = (folds_df["label"] == "normal").sum() / total
    overall_tb_ratio = (folds_df["label"] == "tb").sum() / total

    for k in range(NUM_FOLDS):
        fold_rows = folds_df[folds_df["fold"] == k]
        fold_size = len(fold_rows)
        normal_count = int((fold_rows["label"] == "normal").sum())
        tb_count = int((fold_rows["label"] == "tb").sum())

        expected_normal = fold_size * overall_normal_ratio
        expected_tb = fold_size * overall_tb_ratio
        assert abs(normal_count - expected_normal) <= 1.0 + 1e-9
        assert abs(tb_count - expected_tb) <= 1.0 + 1e-9


def test_rerunning_folds_produces_identical_file(tmp_path: Path) -> None:
    manifest_df = _load_real_or_synthetic_manifest(tmp_path)
    manifest_path = tmp_path / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False, lineterminator="\n")

    out_a = tmp_path / "folds_a.csv"
    out_b = tmp_path / "folds_b.csv"
    run_folds(manifest_path=manifest_path, output_folds=out_a)
    run_folds(manifest_path=manifest_path, output_folds=out_b)

    assert out_a.read_bytes() == out_b.read_bytes()

    real_folds = DEFAULT_DATA_DIR / "folds.csv"
    if real_folds.is_file() and (DEFAULT_DATA_DIR / "manifest.csv").is_file():
        out_real_rerun = tmp_path / "folds_real_rerun.csv"
        run_folds(manifest_path=DEFAULT_DATA_DIR / "manifest.csv", output_folds=out_real_rerun)
        assert real_folds.read_bytes() == out_real_rerun.read_bytes()


def test_cached_masks_contain_only_zero_and_one(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset(tmp_path / "ds", n_normal=3, n_tb=3)
    manifest_path = tmp_path / "manifest.csv"
    run_inventory(ds, manifest_path, expected_count=6)
    cache_dir = tmp_path / "cache_256"
    cache_df = run_preprocess(ds, manifest_path, cache_dir, size=(256, 256))

    for _, row in cache_df.iterrows():
        mask_path = cache_dir / row["mask_path"]
        img_path = cache_dir / row["image_path"]
        with Image.open(mask_path) as m:
            arr = np.asarray(m)
        assert arr.shape == (256, 256)
        assert set(np.unique(arr).tolist()).issubset({0, 1})
        assert sha256_file(mask_path) == row["mask_sha256"]
        assert sha256_file(img_path) == row["image_sha256"]

    real_cache_manifest = DEFAULT_DATA_DIR / "cache_256" / "cache_manifest.csv"
    if real_cache_manifest.is_file():
        real_df = pd.read_csv(real_cache_manifest)
        assert len(real_df) == 138
        for _, row in real_df.iterrows():
            mask_path = DEFAULT_DATA_DIR / "cache_256" / row["mask_path"]
            with Image.open(mask_path) as m:
                arr = np.asarray(m)
            assert arr.shape == (256, 256)
            assert set(np.unique(arr).tolist()).issubset({0, 1})


def test_inventory_errors_on_missing_or_mismatched_mask(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset(tmp_path / "ds_missing", n_normal=2, n_tb=2)
    (ds / "ManualMask" / "rightMask" / "SYN_0000_0.png").unlink()
    with pytest.raises(ValueError, match="Missing right masks"):
        run_inventory(ds, tmp_path / "m1.csv", expected_count=4)

    ds2 = _make_synthetic_dataset(tmp_path / "ds_mismatch", n_normal=2, n_tb=2)
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8), mode="L").save(
        ds2 / "ManualMask" / "leftMask" / "SYN_0000_0.png"
    )
    with pytest.raises(ValueError, match="Dimension mismatch"):
        run_inventory(ds2, tmp_path / "m2.csv", expected_count=4)


def test_mask_combine_and_resize_rebinarise() -> None:
    left = np.array([[0, 255], [0, 0]], dtype=np.uint8)
    right = np.array([[0, 0], [255, 0]], dtype=np.uint8)
    combined = combine_masks(left, right)
    assert set(np.unique(combined).tolist()) == {0, 1}
    assert compute_lung_percentage(combined) == pytest.approx(50.0)
    summary = summarize_lung_percentages([20.0, 30.0, 40.0])
    assert summary == {"count": 3, "min": 20.0, "median": 30.0, "max": 40.0}

    resized = resize_mask_nearest(combined, size=(8, 8))
    assert resized.shape == (8, 8)
    assert set(np.unique(resized).tolist()).issubset({0, 1})
