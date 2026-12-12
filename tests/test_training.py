"""Tests for Task L2: mask loading, dataset, model, metrics, and a real training step."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from lungseg.config import DEFAULT_DATA_DIR, NUM_FOLDS
from lungseg.dataset import LungSegDataset, ids_for_role, load_cached_mask, random_affine_pair
from lungseg.metrics import bce_dice_loss, binary_metrics
from lungseg.model import UNet

CACHE_DIR = DEFAULT_DATA_DIR / "cache_256"
FOLDS_CSV = DEFAULT_DATA_DIR / "folds.csv"
needs_cache = pytest.mark.skipif(
    not (CACHE_DIR / "cache_manifest.csv").is_file() or not FOLDS_CSV.is_file(),
    reason="Run 'python -m lungseg folds' and 'python -m lungseg preprocess' first.",
)


def test_mask_loader_rejects_0_255_masks(tmp_path: Path) -> None:
    bad = np.zeros((8, 8), dtype=np.uint8)
    bad[2:6, 2:6] = 255
    Image.fromarray(bad, mode="L").save(tmp_path / "bad.png")
    with pytest.raises(ValueError, match="expected only"):
        load_cached_mask(tmp_path / "bad.png")


def test_mask_loader_keeps_0_1_values(tmp_path: Path) -> None:
    good = np.zeros((8, 8), dtype=np.uint8)
    good[2:6, 2:6] = 1
    Image.fromarray(good, mode="L").save(tmp_path / "good.png")
    loaded = load_cached_mask(tmp_path / "good.png")
    assert loaded.sum() == 16 and set(np.unique(loaded)) == {0.0, 1.0}


@needs_cache
def test_every_real_cached_mask_is_nonempty_0_1() -> None:
    ids = pd.read_csv(CACHE_DIR / "cache_manifest.csv")["id"]
    for image_id in ids:
        mask = load_cached_mask(CACHE_DIR / "masks" / f"{image_id}.png")
        lung_fraction = mask.mean()
        assert 0.05 < lung_fraction < 0.5, f"{image_id}: lung fraction {lung_fraction:.3f}"


@needs_cache
def test_fold_roles_never_overlap() -> None:
    folds_df = pd.read_csv(FOLDS_CSV)
    for k in range(NUM_FOLDS):
        tr, va, te = (set(ids_for_role(folds_df, k, r)) for r in ("train", "val", "test"))
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert len(tr | va | te) == len(folds_df)


@needs_cache
def test_dataset_item_shapes_and_ranges() -> None:
    folds_df = pd.read_csv(FOLDS_CSV)
    ds = LungSegDataset(ids_for_role(folds_df, 0, "train")[:4], CACHE_DIR, augment=True, seed=1)
    item = ds[0]
    assert item["image"].shape == (1, 256, 256) and item["mask"].shape == (1, 256, 256)
    assert 0.0 <= float(item["image"].min()) and float(item["image"].max()) <= 1.0
    assert set(torch.unique(item["mask"]).tolist()) <= {0.0, 1.0}
    assert float(item["mask"].mean()) > 0.05


def test_affine_moves_image_and_mask_together() -> None:
    img = np.zeros((64, 64), np.float32)
    mask = np.zeros((64, 64), np.float32)
    img[20:40, 10:30] = 1.0
    mask[20:40, 10:30] = 1.0
    out_img, out_mask = random_affine_pair(img, mask, np.random.default_rng(3))
    assert set(np.unique(out_mask).tolist()) <= {0.0, 1.0}
    overlap = binary_metrics(out_img > 0.5, out_mask > 0.5)["dice"]
    assert overlap > 0.9


def test_binary_metrics_known_values() -> None:
    target = np.zeros((10, 10), bool)
    target[:, :5] = True
    pred = np.zeros((10, 10), bool)
    pred[:, :4] = True
    m = binary_metrics(pred, target)
    assert m["dice"] == pytest.approx(80 / 90)
    assert m["iou"] == pytest.approx(40 / 50)
    assert binary_metrics(target, target)["dice"] == 1.0
    assert binary_metrics(np.zeros_like(target), np.zeros_like(target))["dice"] == 1.0


def test_unet_output_shape() -> None:
    model = UNet(1, 1, base=8, depth=4)
    out = model(torch.zeros(2, 1, 256, 256))
    assert out.shape == (2, 1, 256, 256)


@needs_cache
def test_few_steps_on_real_data_reduce_loss() -> None:
    torch.manual_seed(0)
    folds_df = pd.read_csv(FOLDS_CSV)
    ds = LungSegDataset(ids_for_role(folds_df, 0, "train")[:4], CACHE_DIR, augment=False)
    images = torch.stack([ds[i]["image"] for i in range(4)])
    masks = torch.stack([ds[i]["mask"] for i in range(4)])
    model = UNet(1, 1, base=8, depth=4)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(25):
        opt.zero_grad()
        loss = bce_dice_loss(model(images), masks)
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < 0.7 * first
