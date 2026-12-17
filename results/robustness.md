# Robustness

## Augmented queries

501 held-out queries (up to 120 per source, seeded), combined archive. overlap@10 = share of the unperturbed top-10 still in the top-10.

| perturbation | biomedclip | biomedclip_ft | resnet50 |
|---|---|---|---|
| rotate 5 deg | 0.302 | 0.311 | 0.262 |
| rotate 10 deg | 0.169 | 0.196 | 0.207 |
| rotate 15 deg | 0.105 | 0.123 | 0.161 |
| contrast x0.7 | 0.503 | 0.570 | 0.643 |
| contrast x1.3 | 0.660 | 0.660 | 0.521 |
| gamma 0.7 | 0.655 | 0.632 | 0.671 |
| gamma 1.5 | 0.624 | 0.618 | 0.577 |
| JPEG q50 | 0.439 | 0.414 | 0.107 |
| JPEG q20 | 0.175 | 0.155 | 0.040 |
| JPEG q10 | 0.040 | 0.029 | 0.013 |
| resolution 112 px | 0.077 | 0.086 | 0.037 |
| resolution 64 px | 0.034 | 0.035 | 0.012 |

### Detail

| model | perturbation | overlap@10 | top-1 unchanged | P@10 change |
|---|---|---|---|---|
| biomedclip | rotate 5 deg | 0.302 | +0.144 | -0.022 |
| biomedclip | rotate 10 deg | 0.169 | +0.074 | -0.057 |
| biomedclip | rotate 15 deg | 0.105 | +0.034 | -0.093 |
| biomedclip | contrast x0.7 | 0.503 | +0.331 | -0.037 |
| biomedclip | contrast x1.3 | 0.660 | +0.531 | +0.003 |
| biomedclip | gamma 0.7 | 0.655 | +0.515 | -0.016 |
| biomedclip | gamma 1.5 | 0.624 | +0.475 | -0.007 |
| biomedclip | JPEG q50 | 0.439 | +0.273 | -0.018 |
| biomedclip | JPEG q20 | 0.175 | +0.052 | -0.077 |
| biomedclip | JPEG q10 | 0.040 | +0.012 | -0.153 |
| biomedclip | resolution 112 px | 0.077 | +0.016 | -0.122 |
| biomedclip | resolution 64 px | 0.034 | +0.004 | -0.143 |
| biomedclip_ft | rotate 5 deg | 0.311 | +0.158 | -0.016 |
| biomedclip_ft | rotate 10 deg | 0.196 | +0.090 | -0.046 |
| biomedclip_ft | rotate 15 deg | 0.123 | +0.064 | -0.074 |
| biomedclip_ft | contrast x0.7 | 0.570 | +0.397 | -0.028 |
| biomedclip_ft | contrast x1.3 | 0.660 | +0.569 | +0.002 |
| biomedclip_ft | gamma 0.7 | 0.632 | +0.509 | -0.015 |
| biomedclip_ft | gamma 1.5 | 0.618 | +0.437 | -0.008 |
| biomedclip_ft | JPEG q50 | 0.414 | +0.240 | -0.021 |
| biomedclip_ft | JPEG q20 | 0.155 | +0.064 | -0.073 |
| biomedclip_ft | JPEG q10 | 0.029 | +0.012 | -0.144 |
| biomedclip_ft | resolution 112 px | 0.086 | +0.024 | -0.096 |
| biomedclip_ft | resolution 64 px | 0.035 | +0.004 | -0.111 |
| resnet50 | rotate 5 deg | 0.262 | +0.154 | -0.089 |
| resnet50 | rotate 10 deg | 0.207 | +0.122 | -0.106 |
| resnet50 | rotate 15 deg | 0.161 | +0.068 | -0.112 |
| resnet50 | contrast x0.7 | 0.643 | +0.527 | -0.025 |
| resnet50 | contrast x1.3 | 0.521 | +0.381 | -0.023 |
| resnet50 | gamma 0.7 | 0.671 | +0.537 | -0.008 |
| resnet50 | gamma 1.5 | 0.577 | +0.447 | -0.013 |
| resnet50 | JPEG q50 | 0.107 | +0.032 | -0.062 |
| resnet50 | JPEG q20 | 0.040 | +0.012 | -0.140 |
| resnet50 | JPEG q10 | 0.013 | +0.006 | -0.225 |
| resnet50 | resolution 112 px | 0.037 | +0.016 | -0.148 |
| resnet50 | resolution 64 px | 0.012 | +0.008 | -0.167 |

## Same-patient flooding and diversification

Repeat-patient results = top-10 entries whose patient (IU: study) already appears higher in the list. Diversified = best image per patient, then no near-duplicates (cos >= 0.995).

| model | query source | queries | repeat-patient results in top-10 | queries with >= 1 repeat | P@10 plain | P@10 diversified |
|---|---|---|---|---|---|---|
| biomedclip | iu_xray | 328 | 0.076 | 0.061 | 0.500 | 0.499 |
| biomedclip | nih_cxr14 | 967 | 1.713 | 0.660 | 0.295 | 0.283 |
| biomedclip | kermany | 624 | 0.197 | 0.157 | 0.858 | 0.858 |
| biomedclip | montgomery | 21 | 0.190 | 0.095 | 0.581 | 0.576 |
| biomedclip | shenzhen | 139 | 0.079 | 0.058 | 0.667 | 0.668 |
| biomedclip_ft | iu_xray | 328 | 0.095 | 0.088 | 0.513 | 0.512 |
| biomedclip_ft | nih_cxr14 | 967 | 1.703 | 0.680 | 0.295 | 0.280 |
| biomedclip_ft | kermany | 624 | 0.151 | 0.131 | 0.859 | 0.859 |
| biomedclip_ft | montgomery | 21 | 0.000 | 0.000 | 0.576 | 0.576 |
| biomedclip_ft | shenzhen | 139 | 0.129 | 0.094 | 0.607 | 0.610 |
| resnet50 | iu_xray | 328 | 0.070 | 0.052 | 0.478 | 0.477 |
| resnet50 | nih_cxr14 | 967 | 1.022 | 0.528 | 0.295 | 0.293 |
| resnet50 | kermany | 624 | 0.125 | 0.104 | 0.795 | 0.795 |
| resnet50 | montgomery | 21 | 0.000 | 0.000 | 0.581 | 0.581 |
| resnet50 | shenzhen | 139 | 0.029 | 0.029 | 0.642 | 0.643 |

## Near-duplicates in the archive (biomedclip)

| archive images | nearest neighbour cos >= 0.995 | of which same patient | of which different patient | cross-source |
|---|---|---|---|---|
| 15121 | 48 | 48 | 0 | 0 |
