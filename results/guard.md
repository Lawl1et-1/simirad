# Query guard calibration

Model `biomedclip`, index `flat` (15,121 images). alpha = 0.01 (split-conformal quantile on the validation splits), k = 10.

**Image-type threshold: 0.8595** (the lowest per-archive value, so every archive keeps at least 1 - alpha of its validation images).

| archive | modality | validation images | type threshold (this archive) | similarity threshold | effective alpha |
|---|---|---|---|---|---|
| iu_xray | chest X-ray | 410 | 0.8831 | 0.8962 | 0.0097 |
| nih_cxr14 | chest X-ray | 341 | 0.8595 | 0.8951 | 0.0088 |
| kermany | chest X-ray | 525 | 0.9154 | 0.9253 | 0.0095 |
| montgomery | chest X-ray | 16 | 0.8987 | 0.9383 | 0.0588 |
| shenzhen | chest X-ray | 82 | 0.8910 | 0.9084 | 0.0120 |

## Held-out evaluation (never used for calibration)

| set | kind | n | type check passed | answered (>=1 result) | results kept of top-5 | AUROC | refused by IU similarity threshold alone |
|---|---|---|---|---|---|---|---|
| iu_xray test queries | genuine (in-type) | 328 | 1.000 | 1.000 | 4.985 |  |  |
| nih_cxr14 test queries | genuine (in-type) | 967 | 0.997 | 0.988 | 4.890 |  |  |
| kermany test queries | genuine (in-type) | 624 | 1.000 | 0.998 | 4.971 |  |  |
| montgomery test queries | genuine (in-type) | 21 | 1.000 | 0.857 | 4.143 |  |  |
| shenzhen test queries | genuine (in-type) | 139 | 1.000 | 1.000 | 4.892 |  |  |
| dermoscopy (dermamnist 224 px) | out-of-type | 1000 | 0.000 |  |  | 1.000 | 1.000 |
| breast ultrasound (breastmnist 224 px) | out-of-type | 156 | 0.000 |  |  | 1.000 | 1.000 |
| fundus photo (retinamnist 224 px) | out-of-type | 400 | 0.000 |  |  | 1.000 | 1.000 |
| abdominal ct (organamnist 64 px) | out-of-type | 1000 | 0.000 |  |  | 1.000 | 1.000 |
| retinal oct (octmnist 64 px) | out-of-type | 1000 | 0.000 |  |  | 1.000 | 1.000 |
| blood microscopy (bloodmnist 64 px) | out-of-type | 1000 | 0.000 |  |  | 1.000 | 1.000 |

`type check passed` is the share accepted as a supported image (want ~1 for genuine queries, ~0 for out-of-type images). `answered` and `results kept` use the app's default top-5 with the archive filter set to the query's own archive. AUROC compares type scores of all genuine test queries with each out-of-type set (1 = perfectly separated).

## Spot checks (single images)

| input | type score | decision |
|---|---|---|
| photo of a person | 0.536 | refused: unsupported image type |
| brain MRI slice | 0.640 | refused: unsupported image type |
| logo graphic | 0.388 | refused: unsupported image type |
| blank grey image | 0.485 | refused: unsupported image type |
| random noise | 0.587 | refused: unsupported image type |
