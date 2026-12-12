"""Deterministic stratified 5-fold and per-fold train/val/test split generation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from lungseg.config import DEFAULT_DATA_DIR, NUM_FOLDS, RANDOM_SEED, VAL_FRACTION


def build_folds(
    manifest_df: pd.DataFrame,
    num_folds: int = NUM_FOLDS,
    val_fraction: float = VAL_FRACTION,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create a stratified k-fold split with a stratified per-fold validation subset."""
    required = {"id", "label"}
    if missing := required - set(manifest_df.columns):
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    if manifest_df["id"].duplicated().any():
        raise ValueError("Manifest contains duplicate 'id' entries.")

    df = manifest_df[["id", "label"]].sort_values("id").reset_index(drop=True)
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)

    folds = [-1] * len(df)
    for fold_idx, (_, test_idx) in enumerate(skf.split(df["id"], df["label"])):
        for idx in test_idx:
            folds[idx] = fold_idx

    if any(f < 0 for f in folds):
        raise RuntimeError("Failed to assign every image to a test fold.")

    out = pd.DataFrame(
        {
            "id": df["id"],
            "fold": folds,
            "label": df["label"],
        }
    )

    for k in range(num_folds):
        roles = [""] * len(out)
        non_test_indices: list[int] = []
        for idx, assigned_fold in enumerate(folds):
            if assigned_fold == k:
                roles[idx] = "test"
            else:
                non_test_indices.append(idx)

        non_test_labels = out.loc[non_test_indices, "label"]
        train_idx, val_idx = train_test_split(
            non_test_indices,
            test_size=val_fraction,
            stratify=non_test_labels,
            random_state=seed,
        )
        for idx in train_idx:
            roles[idx] = "train"
        for idx in val_idx:
            roles[idx] = "val"

        out[f"role_in_fold_{k}"] = roles

    return out


def run_folds(
    manifest_path: Path = DEFAULT_DATA_DIR / "manifest.csv",
    output_folds: Path = DEFAULT_DATA_DIR / "folds.csv",
    num_folds: int = NUM_FOLDS,
    val_fraction: float = VAL_FRACTION,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Read manifest.csv, generate stratified folds, and write folds.csv."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run 'python -m lungseg inventory' first."
        )
    manifest_df = pd.read_csv(manifest_path)
    folds_df = build_folds(
        manifest_df,
        num_folds=num_folds,
        val_fraction=val_fraction,
        seed=seed,
    )
    output_folds.parent.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(output_folds, index=False, lineterminator="\n")
    return folds_df


def summarize_folds(folds_df: pd.DataFrame, num_folds: int = NUM_FOLDS) -> pd.DataFrame:
    """Return per-fold counts by role (train/val/test) and label (normal/tb)."""
    rows: list[dict[str, int]] = []
    for k in range(num_folds):
        col = f"role_in_fold_{k}"
        row: dict[str, int] = {"fold": k}
        for role in ("train", "val", "test"):
            sub = folds_df[folds_df[col] == role]
            row[f"{role}_normal"] = int((sub["label"] == "normal").sum())
            row[f"{role}_tb"] = int((sub["label"] == "tb").sum())
            row[f"{role}_total"] = int(len(sub))
        rows.append(row)
    return pd.DataFrame(rows)
