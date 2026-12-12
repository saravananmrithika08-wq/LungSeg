# LungSeg: Lung Segmentation on Chest X-rays (Montgomery County set)

## Summary

A U-Net segments both lungs on chest X-rays. With 5-fold cross-validation on the 138-image Montgomery County set, **every image was tested by a model that never saw it in training**.

| Metric | Result |
|---|---|
| **Dice (mean ± std across 5 folds)** | **0.973 ± 0.004** |
| Dice, all 138 images (mean / median) | 0.973 / 0.980 |
| IoU (mean) | 0.948 |
| Dice, normal X-rays (n=80) | 0.979 |
| Dice, TB X-rays (n=58) | 0.964 |
| Precision / recall, normal | 0.974 / 0.985 |
| Precision / recall, TB | 0.969 / 0.961 |

## Data

- Montgomery County CXR set: 138 X-rays (80 normal, 58 TB) with manual left and right lung masks. Each image is a different patient, so the split has no patient overlap.
- Left and right masks merged into one lung mask. Images and masks resized to 256 x 256 (smooth resizing for X-rays, nearest-neighbour for masks so they stay pure 0/1).
- Original scans are two shapes (4020 x 4892 and 4892 x 4020), so resizing to a square stretches them slightly (about 20%) in opposite directions. The lungs still look natural in the check images.

## Method

- **Model:** plain U-Net (4 levels, 32 base channels, batch norm, 7.76 M parameters).
- **Loss:** binary cross-entropy + soft Dice. **Optimiser:** AdamW, learning rate 1e-3, cosine schedule.
- **Augmentation (training only):** rotation ±10°, scale 0.9–1.1, shift ±5%, brightness/contrast/gamma jitter. No left-right flip, because chest anatomy is not mirror-symmetric.
- **Validation:** stratified 5-fold split (seed 42). Inside each fold, 15% of the training images are held out for validation. The best epoch is chosen on validation Dice only.
- **Testing:** each fold's test images are scored once, with the best checkpoint.
- **Training length:** up to 30 epochs per fold (early stop after 10 epochs without gain), on CPU.

## Results per fold

| Fold | Test images | Best epoch | Dice mean | Dice std | Worst image (Dice) |
|---:|---:|---:|---:|---:|---|
| 0 | 28 | 30 | 0.9694 | 0.0246 | MCUCXR_0126_1 (0.878) |
| 1 | 28 | 20 | 0.9725 | 0.0203 | MCUCXR_0258_1 (0.874) |
| 2 | 28 | 28 | 0.9727 | 0.0165 | MCUCXR_0311_1 (0.914) |
| 3 | 27 | 29 | 0.9700 | 0.0290 | MCUCXR_0251_1 (0.856) |
| 4 | 27 | 24 | 0.9801 | 0.0069 | MCUCXR_0348_1 (0.954) |
| **Mean ± std** | 138 | | **0.9730 ± 0.0042** | | |

![Cross-validation results](cv_results.png)

## Where the model struggles

- Only 6 of 138 images scored below 0.93 Dice, and all 6 are TB cases. The five worst are MCUCXR_0251_1 (0.856), 0258_1 (0.874), 0126_1 (0.878), 0150_1 (0.897) and 0309_1 (0.906).
- In these cases a large dense white patch (fluid or advanced disease) hides part of the lung. The model's outline stops at the patch, while the doctors' outline continues behind it. This is why TB scores (0.964) are lower than normal scores (0.979).
- A few top-of-lung outlines are slightly ragged near the collarbones (for example MCUCXR_0002_0).

## Limits (please state these when you present the work)

- **One dataset, one hospital.** The model has not been tested on X-rays from other scanners or countries, so it may do worse there.
- **Small set.** With 27–28 test images per fold, one fold's score is noisy. Report the 5-fold mean ± std, not a single fold.
- **Only 30 epochs on CPU.** More training or a larger model could add a little, but 0.973 is already close to the agreement between human annotators on this task.
- This is a research and learning project, not a medical device.

## Reproduce

```
pip install -e .
python -m lungseg inventory
python -m lungseg folds
python -m lungseg preprocess
python -m lungseg data-check
pytest                                   # 16 tests
python -m lungseg train --epochs 30 --patience 10
```

Outputs are written to `outputs/train/` (`cv_summary.csv`, `cv_overall.json`, `all_test_metrics.csv`, and per-fold `best.pt`, `history.csv`, `test_metrics.csv`, `test_preview.png`).
