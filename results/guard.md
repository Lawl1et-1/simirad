# Query guard calibration

Model `biomedclip`, index `flat` (31,440 images). alpha = 0.01 (split-conformal quantile on the validation splits), k = 10.

**Image-type threshold: 0.8831** (the lowest per-archive value, so every archive keeps at least 1 - alpha of its validation images).

| archive | modality | validation images | type threshold (this archive) | similarity threshold | effective alpha |
|---|---|---|---|---|---|
| chestmnist | chest X-ray | 1000 | 0.9065 | 0.9215 | 0.0100 |
| pneumoniamnist | chest X-ray | 524 | 0.8940 | 0.9111 | 0.0095 |
| iu_xray | chest X-ray | 410 | 0.8831 | 0.8962 | 0.0097 |

## Held-out evaluation (never used for calibration)

| set | kind | n | type check passed | answered (>=1 result) | results kept of top-5 | AUROC | refused by IU similarity threshold alone |
|---|---|---|---|---|---|---|---|
| chestmnist test queries | genuine (in-type) | 1000 | 0.999 | 0.988 | 4.885 |  |  |
| pneumoniamnist test queries | genuine (in-type) | 624 | 0.998 | 0.998 | 4.978 |  |  |
| iu_xray test queries | genuine (in-type) | 328 | 0.997 | 0.997 | 4.982 |  |  |
| dermoscopy (dermamnist 224 px) | out-of-type | 1000 | 0.000 |  |  | 1.000 | 1.000 |
| breast ultrasound (breastmnist 224 px) | out-of-type | 156 | 0.000 |  |  | 1.000 | 1.000 |
| blood microscopy (bloodmnist 64 px) | out-of-type | 1000 | 0.000 |  |  | 0.999 | 1.000 |

`type check passed` is the share accepted as a supported image (want ~1 for genuine queries, ~0 for out-of-type images). `answered` and `results kept` use the app's default top-5 with the archive filter set to the query's own archive. AUROC compares type scores of all genuine test queries with each out-of-type set (1 = perfectly separated).

## Spot checks (single images)

| input | type score | decision |
|---|---|---|
| photo of a person | 0.534 | refused: unsupported image type |
| brain MRI slice | 0.640 | refused: unsupported image type |
| logo graphic | 0.388 | refused: unsupported image type |
| blank grey image | 0.517 | refused: unsupported image type |
| random noise | 0.591 | refused: unsupported image type |
