# LungSeg

Chest X-ray lung segmentation with a U-Net on the Montgomery County CXR dataset (138 X-rays: 80 normal, 58 TB).

**Result: 0.973 ± 0.004 Dice** (5-fold cross-validation, every image tested by a model that never trained on it).
Normal 0.979, TB 0.964. Full details, per-fold table and limits: [RESULTS.md](RESULTS.md).

![Cross-validation results](cv_results.png)

> Research and learning project, not a medical device. The dataset is not included; download it from the NIH/NLM Montgomery County collection and point `config.py` at it.

## Dataset & Patient-Level Split Note

- Source dataset (read-only, never modified): `C:\Users\Admin\MontgomerySet`
  - `CXR_png/*.png` (138 chest X-rays)
  - `ManualMask/leftMask/*.png` and `ManualMask/rightMask/*.png`
- Labels are encoded in the filename stem: `_0` = `normal`, `_1` = `tb`.
- **Patient-level split**: Each Montgomery County CXR image corresponds to a distinct patient, so an image-level split (`data/folds.csv`) is a patient-level split with zero patient leakage across folds.

## Project Structure

- `src/lungseg/`: Python package (`inventory`, `masks`, `folds`, `preprocess`, `visualize`, `cli`).
- `data/manifest.csv`: Dataset inventory with SHA-256 checksums, dimensions, and labels.
- `data/folds.csv`: 5-fold stratified split (seed 42) with per-fold 15% stratified validation split (seed 42).
- `data/cache_256/`: Preprocessed `256x256` grayscale images (`AREA` interpolation) and re-binarised masks (`NEAREST` interpolation, values `{0, 1}`), plus `cache_manifest.csv`.
- `outputs/data_check.png`: Visual check of 6 random X-rays (3 normal, 3 TB, seed 42) with combined lung mask contours.
- `tests/`: `pytest` verification suite.

## Usage

```bash
pip install -e . --no-build-isolation --no-deps
python -m lungseg inventory
python -m lungseg folds
python -m lungseg preprocess
python -m lungseg data-check
pytest
```

## Task L2: U-Net Training

```bash
pip install torch            # GPU build: see pytorch.org for the CUDA wheel matching your driver
python -m lungseg train --fold 0          # one fold (quick check)
python -m lungseg train                   # all 5 folds + cross-validation summary
```

- Model: plain U-Net (4 levels, 32 base channels, batch norm, 7.76M parameters), 1-channel 256x256 input.
- Loss: BCE + soft Dice. Optimiser: AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, 80 epochs max, early stop after 20 epochs without validation gain.
- Augmentation (train only): rotation ±10°, scale 0.9–1.1, shift ±5%, brightness/contrast/gamma jitter. No left-right flip (chest anatomy is not mirror-symmetric).
- Model selection uses each fold's **validation** set only; the **test** set is scored once with the best checkpoint.
- Masks are read as raw `{0, 1}` values; the loader refuses any other values (guards against an accidental `/255` that would empty every mask).
- Mixed precision runs automatically on CUDA; CPU works but is slow (about 45 s per epoch on 2 cores).

Outputs in `outputs/train/`:

- `fold_k/best.pt`, `history.csv`, `test_metrics.csv` (per-image Dice/IoU/precision/recall + label), `summary.json`, `test_preview.png` (3 worst + 3 best test images).
- `cv_summary.csv` (one row per fold), `all_test_metrics.csv` (all 138 test predictions), `cv_overall.json` (fold mean ± std, per-image mean/median, normal vs TB Dice).

Report the **mean ± std across folds**: each test fold has only 27–28 images, so one fold alone is noisy.
