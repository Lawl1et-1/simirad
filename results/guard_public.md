## Guard of the online demo (public archive)

Recalibrated on the validation splits of iu_xray, nih_cxr14, kermany (alpha = 0.01): image-type threshold 0.8595; similarity thresholds iu_xray 0.8962, kermany 0.9253, nih_cxr14 0.8951.

| set | n | type check passed | answered (>=1 result) | AUROC vs genuine |
|---|---|---|---|---|
| iu_xray test queries | 328 | 1.000 | 1.000 | nan |
| nih_cxr14 test queries | 967 | 0.997 | 0.988 | nan |
| kermany test queries | 624 | 1.000 | 0.998 | nan |
| dermoscopy (unsupported type) | 1000 | 0.000 | nan | 1.000 |
| breast_ultrasound (unsupported type) | 156 | 0.000 | nan | 1.000 |
| fundus_photo (unsupported type) | 400 | 0.000 | nan | 1.000 |
| abdominal_ct (unsupported type) | 1000 | 0.000 | nan | 1.000 |
| retinal_oct (unsupported type) | 1000 | 0.000 | nan | 1.000 |
| blood_microscopy (unsupported type) | 1000 | 0.000 | nan | 1.000 |
