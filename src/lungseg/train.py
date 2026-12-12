"""Task L2: train/evaluate a U-Net per fold, then summarise cross-validation."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lungseg.config import DEFAULT_DATA_DIR, DEFAULT_OUTPUTS_DIR, NUM_FOLDS, RANDOM_SEED
from lungseg.dataset import LungSegDataset, ids_for_role
from lungseg.metrics import bce_dice_loss, binary_metrics
from lungseg.model import UNet, count_parameters


@dataclass
class TrainConfig:
    fold: int = 0
    epochs: int = 80
    patience: int = 20
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    base_channels: int = 32
    depth: int = 4
    threshold: float = 0.5
    seed: int = RANDOM_SEED
    num_workers: int = 0
    device: str = "auto"
    folds_csv: str = str(DEFAULT_DATA_DIR / "folds.csv")
    cache_dir: str = str(DEFAULT_DATA_DIR / "cache_256")
    out_dir: str = str(DEFAULT_OUTPUTS_DIR / "train")
    max_train_batches: int | None = None  # for quick smoke runs only


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _collate(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "id": [b["id"] for b in batch],
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
    }


@torch.no_grad()
def predict_and_score(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    keep_predictions: bool = False,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per-image Dice/IoU/precision/recall on a loader (no augmentation)."""
    model.eval()
    rows: list[dict[str, object]] = []
    preds: dict[str, np.ndarray] = {}
    for batch in loader:
        logits = model(batch["image"].to(device))
        probs = torch.sigmoid(logits).float().cpu().numpy()[:, 0]
        masks = batch["mask"].numpy()[:, 0]
        for image_id, prob, mask in zip(batch["id"], probs, masks):
            pred = prob >= threshold
            rows.append({"id": image_id, **binary_metrics(pred, mask > 0.5)})
            if keep_predictions:
                preds[image_id] = pred.astype(np.uint8)
    return pd.DataFrame(rows), preds


def save_preview(
    test_df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    cache_dir: Path,
    out_path: Path,
    n_each: int = 3,
) -> None:
    """Worst and best test images by Dice: truth outline green, prediction outline red."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lungseg.dataset import load_cached_image, load_cached_mask

    ordered = test_df.sort_values("dice")
    picks = list(ordered.head(n_each).itertuples()) + list(ordered.tail(n_each).itertuples())
    fig, axes = plt.subplots(2, n_each, figsize=(4 * n_each, 9.2))
    for ax, row in zip(axes.ravel(), picks):
        img = load_cached_image(cache_dir / "images" / f"{row.id}.png")
        gt = load_cached_mask(cache_dir / "masks" / f"{row.id}.png").astype(np.uint8)
        rgb = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        for mask, colour in ((gt, (0, 230, 118)), (preds[row.id], (255, 60, 60))):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, contours, -1, colour, 1)
        ax.imshow(rgb)
        ax.set_title(f"{row.id}\nDice {row.dice:.3f}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Test set: 3 worst (top) and 3 best (bottom). Green = truth, red = model", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def train_fold(cfg: TrainConfig, verbose: bool = True) -> dict[str, object]:
    """Train on a fold's train ids, pick the best epoch on val Dice, score the test ids once."""
    seed_everything(cfg.seed + cfg.fold)
    device = resolve_device(cfg.device)
    cache_dir = Path(cfg.cache_dir)
    fold_dir = Path(cfg.out_dir) / f"fold_{cfg.fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_csv(cfg.folds_csv)
    train_ids = ids_for_role(folds_df, cfg.fold, "train")
    val_ids = ids_for_role(folds_df, cfg.fold, "val")
    test_ids = ids_for_role(folds_df, cfg.fold, "test")
    overlap = (set(train_ids) & set(val_ids)) | (set(train_ids) & set(test_ids)) | (set(val_ids) & set(test_ids))
    if overlap:
        raise RuntimeError(f"Split leak in fold {cfg.fold}: {sorted(overlap)[:5]}")

    train_ds = LungSegDataset(train_ids, cache_dir, augment=True, seed=cfg.seed + cfg.fold)
    val_ds = LungSegDataset(val_ids, cache_dir, augment=False)
    test_ds = LungSegDataset(test_ids, cache_dir, augment=False)
    gen = torch.Generator().manual_seed(cfg.seed + cfg.fold)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, generator=gen, drop_last=True,
        num_workers=cfg.num_workers, collate_fn=_collate, pin_memory=pin,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=_collate, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=_collate, pin_memory=pin)

    model = UNet(1, 1, base=cfg.base_channels, depth=cfg.depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if verbose:
        print(
            f"[fold {cfg.fold}] device={device} train={len(train_ids)} val={len(val_ids)} "
            f"test={len(test_ids)} params={count_parameters(model):,}"
        )

    history: list[dict[str, float]] = []
    best_dice, best_epoch, bad_epochs = -math.inf, -1, 0
    ckpt_path = fold_dir / "best.pt"
    start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_ds.set_epoch(epoch)
        losses = []
        for step, batch in enumerate(train_loader):
            if cfg.max_train_batches is not None and step >= cfg.max_train_batches:
                break
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            loss = bce_dice_loss(logits.float(), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()

        val_df, _ = predict_and_score(model, val_loader, device, cfg.threshold)
        val_dice = float(val_df["dice"].mean())
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": float(np.mean(losses)),
            "val_dice": val_dice,
            "val_iou": float(val_df["iou"].mean()),
            "seconds": round(time.time() - start, 1),
        }
        history.append(row)
        improved = val_dice > best_dice
        if improved:
            best_dice, best_epoch, bad_epochs = val_dice, epoch, 0
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "epoch": epoch, "val_dice": val_dice}, ckpt_path)
        else:
            bad_epochs += 1
        if verbose:
            print(
                f"[fold {cfg.fold}] epoch {epoch:3d} loss {row['train_loss']:.4f} "
                f"val_dice {val_dice:.4f}{' *' if improved else ''} ({row['seconds']}s)"
            )
        pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False, lineterminator="\n")
        if bad_epochs >= cfg.patience:
            if verbose:
                print(f"[fold {cfg.fold}] early stop: no val gain for {cfg.patience} epochs")
            break

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    test_df, preds = predict_and_score(model, test_loader, device, cfg.threshold, keep_predictions=True)
    test_df = test_df.merge(folds_df[["id", "label"]], on="id", how="left")
    test_df.to_csv(fold_dir / "test_metrics.csv", index=False, lineterminator="\n", float_format="%.6f")
    save_preview(test_df, preds, cache_dir, fold_dir / "test_preview.png")

    summary = {
        "fold": cfg.fold,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_dice": best_dice,
        "test_n": len(test_df),
        "test_dice_mean": float(test_df["dice"].mean()),
        "test_dice_std": float(test_df["dice"].std(ddof=1)),
        "test_dice_min": float(test_df["dice"].min()),
        "test_iou_mean": float(test_df["iou"].mean()),
        "test_dice_normal": float(test_df.loc[test_df.label == "normal", "dice"].mean()),
        "test_dice_tb": float(test_df.loc[test_df.label == "tb", "dice"].mean()),
        "worst_test_id": str(test_df.loc[test_df["dice"].idxmin(), "id"]),
        "minutes": round((time.time() - start) / 60, 2),
        "device": str(device),
    }
    (fold_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if verbose:
        print(
            f"[fold {cfg.fold}] TEST dice {summary['test_dice_mean']:.4f} ± {summary['test_dice_std']:.4f} "
            f"(normal {summary['test_dice_normal']:.4f}, tb {summary['test_dice_tb']:.4f}) best epoch {best_epoch}"
        )
    return summary


def summarize_cv(out_dir: Path, num_folds: int = NUM_FOLDS) -> pd.DataFrame:
    """Collect fold summaries and write cv_summary.csv plus a mean/std row."""
    rows = []
    for k in range(num_folds):
        path = out_dir / f"fold_{k}" / "summary.json"
        if path.is_file():
            rows.append(json.loads(path.read_text()))
    if not rows:
        raise FileNotFoundError(f"No fold summaries under {out_dir}")
    df = pd.DataFrame(rows)
    cols = ["fold", "best_epoch", "best_val_dice", "test_n", "test_dice_mean", "test_dice_std",
            "test_dice_min", "test_iou_mean", "test_dice_normal", "test_dice_tb", "worst_test_id", "minutes"]
    df = df[cols]
    df.to_csv(out_dir / "cv_summary.csv", index=False, lineterminator="\n", float_format="%.4f")

    all_tests = pd.concat(
        [pd.read_csv(out_dir / f"fold_{int(k)}" / "test_metrics.csv").assign(fold=int(k)) for k in df["fold"]]
    )
    all_tests.to_csv(out_dir / "all_test_metrics.csv", index=False, lineterminator="\n", float_format="%.6f")
    overall = {
        "folds_done": int(len(df)),
        "images_scored": int(len(all_tests)),
        "fold_dice_mean": float(df["test_dice_mean"].mean()),
        "fold_dice_std": float(df["test_dice_mean"].std(ddof=1)) if len(df) > 1 else 0.0,
        "image_dice_mean": float(all_tests["dice"].mean()),
        "image_dice_median": float(all_tests["dice"].median()),
        "image_iou_mean": float(all_tests["iou"].mean()),
        "dice_normal": float(all_tests.loc[all_tests.label == "normal", "dice"].mean()),
        "dice_tb": float(all_tests.loc[all_tests.label == "tb", "dice"].mean()),
    }
    (out_dir / "cv_overall.json").write_text(json.dumps(overall, indent=2) + "\n")
    return df
