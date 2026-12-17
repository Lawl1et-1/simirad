# Cross-institution and per-finding retrieval

Relevant = shares at least one common-vocabulary finding with the query ('no finding' matches 'no finding'). Queries: held-out query splits; archives: archive splits. Sources: iu_xray, nih_cxr14, kermany, montgomery, shenzhen.

## Same vs cross institution (paired: same queries, two archives)

Drop = same-institution AP minus cross-institution AP (positive = worse in the other hospital's archive). 95% CIs resample whole patients (cluster bootstrap).

Chance = share of the archive relevant to the query: when it differs a lot between the two archives, the drop mixes domain shift with a change in label prevalence. Montgomery <-> Shenzhen (same TB/normal labels, similar prevalence) and NIH <-> IU (adult findings) are the cleanest comparisons.

| model | queries from | archive | n | patients | chance same | chance cross | same-institution mAP | cross-institution mAP | drop [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| biomedclip | iu_xray | nih_cxr14 | 296 | 152 | 0.455 | 0.417 | 0.484 | 0.477 | +0.007 [-0.000, +0.015] |
| biomedclip | iu_xray | kermany | 196 | 100 | 0.630 | 0.270 | 0.672 | 0.548 | +0.124 [+0.100, +0.146] |
| biomedclip | iu_xray | montgomery | 270 | 139 | 0.491 | 0.447 | 0.523 | 0.548 | -0.026 [-0.041, -0.010] |
| biomedclip | iu_xray | shenzhen | 255 | 132 | 0.514 | 0.385 | 0.547 | 0.476 | +0.071 [+0.056, +0.083] |
| biomedclip | nih_cxr14 | iu_xray | 967 | 62 | 0.273 | 0.248 | 0.300 | 0.264 | +0.036 [+0.029, +0.044] |
| biomedclip | nih_cxr14 | kermany | 347 | 48 | 0.577 | 0.290 | 0.577 | 0.364 | +0.212 [+0.177, +0.241] |
| biomedclip | nih_cxr14 | montgomery | 804 | 59 | 0.323 | 0.306 | 0.352 | 0.356 | -0.004 [-0.018, +0.010] |
| biomedclip | nih_cxr14 | shenzhen | 716 | 57 | 0.334 | 0.233 | 0.358 | 0.280 | +0.078 [+0.063, +0.094] |
| biomedclip | kermany | iu_xray | 624 | 404 | 0.559 | 0.245 | 0.762 | 0.265 | +0.497 [+0.449, +0.543] |
| biomedclip | kermany | nih_cxr14 | 624 | 404 | 0.559 | 0.233 | 0.762 | 0.278 | +0.484 [+0.435, +0.530] |
| biomedclip | kermany | montgomery | 234 | 202 | 0.265 | 0.604 | 0.678 | 0.716 | -0.038 [-0.059, -0.019] |
| biomedclip | kermany | shenzhen | 234 | 202 | 0.265 | 0.499 | 0.678 | 0.498 | +0.180 [+0.159, +0.200] |
| biomedclip | montgomery | iu_xray | 21 | 21 | 0.505 | 0.348 | 0.613 | 0.383 | +0.230 [+0.129, +0.337] |
| biomedclip | montgomery | shenzhen | 21 | 21 | 0.505 | 0.500 | 0.613 | 0.562 | +0.051 [-0.018, +0.119] |
| biomedclip | shenzhen | iu_xray | 139 | 139 | 0.500 | 0.294 | 0.616 | 0.331 | +0.285 [+0.234, +0.338] |
| biomedclip | shenzhen | nih_cxr14 | 68 | 68 | 0.499 | 0.569 | 0.649 | 0.687 | -0.038 [-0.075, +0.007] |
| biomedclip | shenzhen | kermany | 64 | 64 | 0.499 | 0.265 | 0.650 | 0.722 | -0.073 [-0.095, -0.049] |
| biomedclip | shenzhen | montgomery | 139 | 139 | 0.500 | 0.492 | 0.616 | 0.580 | +0.037 [+0.019, +0.056] |
| biomedclip_ft | iu_xray | nih_cxr14 | 296 | 152 | 0.455 | 0.417 | 0.494 | 0.504 | -0.010 [-0.019, -0.000] |
| biomedclip_ft | iu_xray | kermany | 196 | 100 | 0.630 | 0.270 | 0.687 | 0.593 | +0.094 [+0.073, +0.114] |
| biomedclip_ft | iu_xray | montgomery | 270 | 139 | 0.491 | 0.447 | 0.533 | 0.543 | -0.010 [-0.026, +0.006] |
| biomedclip_ft | iu_xray | shenzhen | 255 | 132 | 0.514 | 0.385 | 0.558 | 0.468 | +0.090 [+0.074, +0.103] |
| biomedclip_ft | nih_cxr14 | iu_xray | 967 | 62 | 0.273 | 0.248 | 0.308 | 0.267 | +0.041 [+0.033, +0.049] |
| biomedclip_ft | nih_cxr14 | kermany | 347 | 48 | 0.577 | 0.290 | 0.579 | 0.336 | +0.242 [+0.210, +0.269] |
| biomedclip_ft | nih_cxr14 | montgomery | 804 | 59 | 0.323 | 0.306 | 0.359 | 0.359 | -0.001 [-0.015, +0.017] |
| biomedclip_ft | nih_cxr14 | shenzhen | 716 | 57 | 0.334 | 0.233 | 0.365 | 0.286 | +0.079 [+0.058, +0.102] |
| biomedclip_ft | kermany | iu_xray | 624 | 404 | 0.559 | 0.245 | 0.746 | 0.275 | +0.471 [+0.423, +0.518] |
| biomedclip_ft | kermany | nih_cxr14 | 624 | 404 | 0.559 | 0.233 | 0.746 | 0.295 | +0.451 [+0.401, +0.499] |
| biomedclip_ft | kermany | montgomery | 234 | 202 | 0.265 | 0.604 | 0.675 | 0.736 | -0.061 [-0.082, -0.042] |
| biomedclip_ft | kermany | shenzhen | 234 | 202 | 0.265 | 0.499 | 0.675 | 0.566 | +0.109 [+0.092, +0.125] |
| biomedclip_ft | montgomery | iu_xray | 21 | 21 | 0.505 | 0.348 | 0.628 | 0.393 | +0.235 [+0.135, +0.346] |
| biomedclip_ft | montgomery | shenzhen | 21 | 21 | 0.505 | 0.500 | 0.628 | 0.582 | +0.046 [-0.018, +0.110] |
| biomedclip_ft | shenzhen | iu_xray | 139 | 139 | 0.500 | 0.294 | 0.612 | 0.353 | +0.260 [+0.206, +0.316] |
| biomedclip_ft | shenzhen | nih_cxr14 | 68 | 68 | 0.499 | 0.569 | 0.639 | 0.721 | -0.081 [-0.123, -0.033] |
| biomedclip_ft | shenzhen | kermany | 64 | 64 | 0.499 | 0.265 | 0.635 | 0.709 | -0.074 [-0.093, -0.053] |
| biomedclip_ft | shenzhen | montgomery | 139 | 139 | 0.500 | 0.492 | 0.612 | 0.601 | +0.011 [-0.006, +0.029] |
| resnet50 | iu_xray | nih_cxr14 | 296 | 152 | 0.455 | 0.417 | 0.471 | 0.444 | +0.027 [+0.020, +0.033] |
| resnet50 | iu_xray | kermany | 196 | 100 | 0.630 | 0.270 | 0.652 | 0.250 | +0.403 [+0.374, +0.419] |
| resnet50 | iu_xray | montgomery | 270 | 139 | 0.491 | 0.447 | 0.509 | 0.504 | +0.004 [-0.008, +0.017] |
| resnet50 | iu_xray | shenzhen | 255 | 132 | 0.514 | 0.385 | 0.532 | 0.401 | +0.131 [+0.115, +0.145] |
| resnet50 | nih_cxr14 | iu_xray | 967 | 62 | 0.273 | 0.248 | 0.286 | 0.253 | +0.033 [+0.025, +0.040] |
| resnet50 | nih_cxr14 | kermany | 347 | 48 | 0.577 | 0.290 | 0.575 | 0.260 | +0.315 [+0.290, +0.340] |
| resnet50 | nih_cxr14 | montgomery | 804 | 59 | 0.323 | 0.306 | 0.336 | 0.345 | -0.008 [-0.021, +0.005] |
| resnet50 | nih_cxr14 | shenzhen | 716 | 57 | 0.334 | 0.233 | 0.344 | 0.282 | +0.063 [+0.050, +0.078] |
| resnet50 | kermany | iu_xray | 624 | 404 | 0.559 | 0.245 | 0.674 | 0.263 | +0.410 [+0.353, +0.466] |
| resnet50 | kermany | nih_cxr14 | 624 | 404 | 0.559 | 0.233 | 0.674 | 0.255 | +0.418 [+0.362, +0.473] |
| resnet50 | kermany | montgomery | 234 | 202 | 0.265 | 0.604 | 0.450 | 0.547 | -0.096 [-0.118, -0.074] |
| resnet50 | kermany | shenzhen | 234 | 202 | 0.265 | 0.499 | 0.450 | 0.468 | -0.018 [-0.040, +0.005] |
| resnet50 | montgomery | iu_xray | 21 | 21 | 0.505 | 0.348 | 0.593 | 0.355 | +0.238 [+0.122, +0.363] |
| resnet50 | montgomery | shenzhen | 21 | 21 | 0.505 | 0.500 | 0.593 | 0.536 | +0.057 [+0.005, +0.104] |
| resnet50 | shenzhen | iu_xray | 139 | 139 | 0.500 | 0.294 | 0.600 | 0.312 | +0.288 [+0.235, +0.343] |
| resnet50 | shenzhen | nih_cxr14 | 68 | 68 | 0.499 | 0.569 | 0.623 | 0.627 | -0.004 [-0.042, +0.040] |
| resnet50 | shenzhen | kermany | 64 | 64 | 0.499 | 0.265 | 0.624 | 0.255 | +0.370 [+0.344, +0.396] |
| resnet50 | shenzhen | montgomery | 139 | 139 | 0.500 | 0.492 | 0.600 | 0.544 | +0.056 [+0.043, +0.069] |

## All pairs

| model | query source | archive source | n queries | mAP | P@10 | chance |
|---|---|---|---|---|---|---|
| biomedclip | iu_xray | iu_xray | 328 | 0.448 | 0.501 | 0.422 |
| biomedclip | iu_xray | nih_cxr14 | 296 | 0.477 | 0.487 | 0.417 |
| biomedclip | iu_xray | kermany | 196 | 0.548 | 0.496 | 0.270 |
| biomedclip | iu_xray | montgomery | 270 | 0.548 | 0.530 | 0.447 |
| biomedclip | iu_xray | shenzhen | 255 | 0.476 | 0.500 | 0.385 |
| biomedclip | nih_cxr14 | iu_xray | 967 | 0.264 | 0.257 | 0.248 |
| biomedclip | nih_cxr14 | nih_cxr14 | 967 | 0.300 | 0.311 | 0.273 |
| biomedclip | nih_cxr14 | kermany | 347 | 0.364 | 0.247 | 0.290 |
| biomedclip | nih_cxr14 | montgomery | 804 | 0.356 | 0.272 | 0.306 |
| biomedclip | nih_cxr14 | shenzhen | 716 | 0.280 | 0.228 | 0.233 |
| biomedclip | kermany | iu_xray | 624 | 0.265 | 0.281 | 0.245 |
| biomedclip | kermany | nih_cxr14 | 624 | 0.278 | 0.340 | 0.233 |
| biomedclip | kermany | kermany | 624 | 0.762 | 0.879 | 0.559 |
| biomedclip | kermany | montgomery | 234 | 0.716 | 0.665 | 0.604 |
| biomedclip | kermany | shenzhen | 234 | 0.498 | 0.429 | 0.499 |
| biomedclip | montgomery | iu_xray | 21 | 0.383 | 0.433 | 0.348 |
| biomedclip | montgomery | nih_cxr14 | 13 | 0.646 | 0.677 | 0.540 |
| biomedclip | montgomery | kermany | 12 | 0.612 | 0.733 | 0.304 |
| biomedclip | montgomery | montgomery | 21 | 0.613 | 0.676 | 0.505 |
| biomedclip | montgomery | shenzhen | 21 | 0.562 | 0.633 | 0.500 |
| biomedclip | shenzhen | iu_xray | 139 | 0.331 | 0.368 | 0.294 |
| biomedclip | shenzhen | nih_cxr14 | 68 | 0.687 | 0.728 | 0.569 |
| biomedclip | shenzhen | kermany | 64 | 0.722 | 0.941 | 0.265 |
| biomedclip | shenzhen | montgomery | 139 | 0.580 | 0.604 | 0.492 |
| biomedclip | shenzhen | shenzhen | 139 | 0.616 | 0.771 | 0.500 |
| biomedclip_ft | iu_xray | iu_xray | 328 | 0.457 | 0.525 | 0.422 |
| biomedclip_ft | iu_xray | nih_cxr14 | 296 | 0.504 | 0.483 | 0.417 |
| biomedclip_ft | iu_xray | kermany | 196 | 0.593 | 0.698 | 0.270 |
| biomedclip_ft | iu_xray | montgomery | 270 | 0.543 | 0.490 | 0.447 |
| biomedclip_ft | iu_xray | shenzhen | 255 | 0.468 | 0.559 | 0.385 |
| biomedclip_ft | nih_cxr14 | iu_xray | 967 | 0.267 | 0.259 | 0.248 |
| biomedclip_ft | nih_cxr14 | nih_cxr14 | 967 | 0.308 | 0.317 | 0.273 |
| biomedclip_ft | nih_cxr14 | kermany | 347 | 0.336 | 0.261 | 0.290 |
| biomedclip_ft | nih_cxr14 | montgomery | 804 | 0.359 | 0.304 | 0.306 |
| biomedclip_ft | nih_cxr14 | shenzhen | 716 | 0.286 | 0.232 | 0.233 |
| biomedclip_ft | kermany | iu_xray | 624 | 0.275 | 0.312 | 0.245 |
| biomedclip_ft | kermany | nih_cxr14 | 624 | 0.295 | 0.352 | 0.233 |
| biomedclip_ft | kermany | kermany | 624 | 0.746 | 0.882 | 0.559 |
| biomedclip_ft | kermany | montgomery | 234 | 0.736 | 0.704 | 0.604 |
| biomedclip_ft | kermany | shenzhen | 234 | 0.566 | 0.587 | 0.499 |
| biomedclip_ft | montgomery | iu_xray | 21 | 0.393 | 0.448 | 0.348 |
| biomedclip_ft | montgomery | nih_cxr14 | 13 | 0.665 | 0.715 | 0.540 |
| biomedclip_ft | montgomery | kermany | 12 | 0.596 | 0.800 | 0.304 |
| biomedclip_ft | montgomery | montgomery | 21 | 0.628 | 0.652 | 0.505 |
| biomedclip_ft | montgomery | shenzhen | 21 | 0.582 | 0.643 | 0.500 |
| biomedclip_ft | shenzhen | iu_xray | 139 | 0.353 | 0.389 | 0.294 |
| biomedclip_ft | shenzhen | nih_cxr14 | 68 | 0.721 | 0.810 | 0.569 |
| biomedclip_ft | shenzhen | kermany | 64 | 0.709 | 0.938 | 0.265 |
| biomedclip_ft | shenzhen | montgomery | 139 | 0.601 | 0.622 | 0.492 |
| biomedclip_ft | shenzhen | shenzhen | 139 | 0.612 | 0.742 | 0.500 |
| resnet50 | iu_xray | iu_xray | 328 | 0.436 | 0.481 | 0.422 |
| resnet50 | iu_xray | nih_cxr14 | 296 | 0.444 | 0.446 | 0.417 |
| resnet50 | iu_xray | kermany | 196 | 0.250 | 0.269 | 0.270 |
| resnet50 | iu_xray | montgomery | 270 | 0.504 | 0.523 | 0.447 |
| resnet50 | iu_xray | shenzhen | 255 | 0.401 | 0.416 | 0.385 |
| resnet50 | nih_cxr14 | iu_xray | 967 | 0.253 | 0.249 | 0.248 |
| resnet50 | nih_cxr14 | nih_cxr14 | 967 | 0.286 | 0.299 | 0.273 |
| resnet50 | nih_cxr14 | kermany | 347 | 0.260 | 0.227 | 0.290 |
| resnet50 | nih_cxr14 | montgomery | 804 | 0.345 | 0.302 | 0.306 |
| resnet50 | nih_cxr14 | shenzhen | 716 | 0.282 | 0.331 | 0.233 |
| resnet50 | kermany | iu_xray | 624 | 0.263 | 0.295 | 0.245 |
| resnet50 | kermany | nih_cxr14 | 624 | 0.255 | 0.272 | 0.233 |
| resnet50 | kermany | kermany | 624 | 0.674 | 0.805 | 0.559 |
| resnet50 | kermany | montgomery | 234 | 0.547 | 0.465 | 0.604 |
| resnet50 | kermany | shenzhen | 234 | 0.468 | 0.431 | 0.499 |
| resnet50 | montgomery | iu_xray | 21 | 0.355 | 0.376 | 0.348 |
| resnet50 | montgomery | nih_cxr14 | 13 | 0.577 | 0.685 | 0.540 |
| resnet50 | montgomery | kermany | 12 | 0.285 | 0.483 | 0.304 |
| resnet50 | montgomery | montgomery | 21 | 0.593 | 0.648 | 0.505 |
| resnet50 | montgomery | shenzhen | 21 | 0.536 | 0.552 | 0.500 |
| resnet50 | shenzhen | iu_xray | 139 | 0.312 | 0.358 | 0.294 |
| resnet50 | shenzhen | nih_cxr14 | 68 | 0.627 | 0.693 | 0.569 |
| resnet50 | shenzhen | kermany | 64 | 0.255 | 0.397 | 0.265 |
| resnet50 | shenzhen | montgomery | 139 | 0.544 | 0.553 | 0.492 |
| resnet50 | shenzhen | shenzhen | 139 | 0.600 | 0.702 | 0.500 |

## Per finding (combined archive, P@10)

| model | finding | n queries | P@10 | 95% CI | archive prevalence |
|---|---|---|---|---|---|
| biomedclip | no finding | 832 | 0.617 | [0.573, 0.667] | 0.522 |
| biomedclip | atelectasis | 166 | 0.162 | [0.126, 0.193] | 0.056 |
| biomedclip | cardiomegaly | 133 | 0.199 | [0.132, 0.266] | 0.045 |
| biomedclip | consolidation | 66 | 0.047 | [0.025, 0.066] | 0.012 |
| biomedclip | edema | 46 | 0.065 | [0.025, 0.083] | 0.008 |
| biomedclip | effusion | 165 | 0.253 | [0.192, 0.319] | 0.038 |
| biomedclip | emphysema | 51 | 0.047 | [0.030, 0.060] | 0.017 |
| biomedclip | fibrosis | 30 | 0.060 | [0.021, 0.100] | 0.011 |
| biomedclip | hernia | 16 | 0.006 | [0.000, 0.012] | 0.006 |
| biomedclip | infiltration | 222 | 0.221 | [0.147, 0.292] | 0.045 |
| biomedclip | mass | 45 | 0.042 | [0.020, 0.064] | 0.009 |
| biomedclip | nodule | 44 | 0.045 | [0.025, 0.071] | 0.024 |
| biomedclip | pleural thickening | 66 | 0.036 | [0.024, 0.050] | 0.011 |
| biomedclip | pneumonia | 411 | 0.907 | [0.875, 0.933] | 0.210 |
| biomedclip | pneumothorax | 118 | 0.062 | [0.023, 0.105] | 0.008 |
| biomedclip | tuberculosis | 87 | 0.518 | [0.462, 0.577] | 0.017 |
| biomedclip | opacity | 46 | 0.161 | [0.115, 0.216] | 0.058 |
| biomedclip | granuloma | 25 | 0.084 | [0.050, 0.124] | 0.048 |
| biomedclip_ft | no finding | 832 | 0.624 | [0.577, 0.678] | 0.522 |
| biomedclip_ft | atelectasis | 166 | 0.154 | [0.125, 0.177] | 0.056 |
| biomedclip_ft | cardiomegaly | 133 | 0.247 | [0.161, 0.327] | 0.045 |
| biomedclip_ft | consolidation | 66 | 0.059 | [0.030, 0.087] | 0.012 |
| biomedclip_ft | edema | 46 | 0.083 | [0.032, 0.104] | 0.008 |
| biomedclip_ft | effusion | 165 | 0.259 | [0.196, 0.315] | 0.038 |
| biomedclip_ft | emphysema | 51 | 0.035 | [0.018, 0.044] | 0.017 |
| biomedclip_ft | fibrosis | 30 | 0.057 | [0.011, 0.100] | 0.011 |
| biomedclip_ft | hernia | 16 | 0.000 | [0.000, 0.000] | 0.006 |
| biomedclip_ft | infiltration | 222 | 0.238 | [0.159, 0.319] | 0.045 |
| biomedclip_ft | mass | 45 | 0.036 | [0.005, 0.070] | 0.009 |
| biomedclip_ft | nodule | 44 | 0.048 | [0.026, 0.073] | 0.024 |
| biomedclip_ft | pleural thickening | 66 | 0.039 | [0.024, 0.060] | 0.011 |
| biomedclip_ft | pneumonia | 411 | 0.884 | [0.850, 0.912] | 0.210 |
| biomedclip_ft | pneumothorax | 118 | 0.068 | [0.031, 0.114] | 0.008 |
| biomedclip_ft | tuberculosis | 87 | 0.425 | [0.372, 0.478] | 0.017 |
| biomedclip_ft | opacity | 46 | 0.135 | [0.094, 0.182] | 0.058 |
| biomedclip_ft | granuloma | 25 | 0.112 | [0.080, 0.145] | 0.048 |
| resnet50 | no finding | 832 | 0.615 | [0.590, 0.642] | 0.522 |
| resnet50 | atelectasis | 166 | 0.138 | [0.107, 0.164] | 0.056 |
| resnet50 | cardiomegaly | 133 | 0.064 | [0.049, 0.090] | 0.045 |
| resnet50 | consolidation | 66 | 0.074 | [0.036, 0.107] | 0.012 |
| resnet50 | edema | 46 | 0.070 | [0.021, 0.095] | 0.008 |
| resnet50 | effusion | 165 | 0.120 | [0.081, 0.162] | 0.038 |
| resnet50 | emphysema | 51 | 0.033 | [0.018, 0.042] | 0.017 |
| resnet50 | fibrosis | 30 | 0.047 | [0.020, 0.077] | 0.011 |
| resnet50 | hernia | 16 | 0.031 | [0.000, 0.047] | 0.006 |
| resnet50 | infiltration | 222 | 0.225 | [0.155, 0.279] | 0.045 |
| resnet50 | mass | 45 | 0.022 | [0.010, 0.032] | 0.009 |
| resnet50 | nodule | 44 | 0.039 | [0.021, 0.058] | 0.024 |
| resnet50 | pleural thickening | 66 | 0.023 | [0.012, 0.036] | 0.011 |
| resnet50 | pneumonia | 411 | 0.887 | [0.852, 0.916] | 0.210 |
| resnet50 | pneumothorax | 118 | 0.041 | [0.025, 0.053] | 0.008 |
| resnet50 | tuberculosis | 87 | 0.493 | [0.425, 0.560] | 0.017 |
| resnet50 | opacity | 46 | 0.093 | [0.054, 0.141] | 0.058 |
| resnet50 | granuloma | 25 | 0.144 | [0.083, 0.208] | 0.048 |

## Fine-tuned minus zero-shot BiomedCLIP (paired, per pair)

| query source | archive source | n | zero-shot mAP | fine-tuned mAP | change [95% CI] |
|---|---|---|---|---|---|
| iu_xray | iu_xray | 328 | 0.448 | 0.457 | +0.009 [+0.007, +0.011] |
| iu_xray | nih_cxr14 | 296 | 0.477 | 0.504 | +0.027 [+0.022, +0.031] |
| iu_xray | kermany | 196 | 0.548 | 0.593 | +0.045 [+0.032, +0.057] |
| iu_xray | montgomery | 270 | 0.548 | 0.543 | -0.006 [-0.012, +0.001] |
| iu_xray | shenzhen | 255 | 0.476 | 0.468 | -0.008 [-0.013, -0.003] |
| nih_cxr14 | iu_xray | 967 | 0.264 | 0.267 | +0.003 [+0.001, +0.006] |
| nih_cxr14 | nih_cxr14 | 967 | 0.300 | 0.308 | +0.008 [+0.005, +0.013] |
| nih_cxr14 | kermany | 347 | 0.364 | 0.336 | -0.028 [-0.043, -0.016] |
| nih_cxr14 | montgomery | 804 | 0.356 | 0.359 | +0.003 [-0.004, +0.010] |
| nih_cxr14 | shenzhen | 716 | 0.280 | 0.286 | +0.006 [-0.008, +0.026] |
| kermany | iu_xray | 624 | 0.265 | 0.275 | +0.010 [+0.008, +0.012] |
| kermany | nih_cxr14 | 624 | 0.278 | 0.295 | +0.017 [+0.014, +0.020] |
| kermany | kermany | 624 | 0.762 | 0.746 | -0.016 [-0.022, -0.009] |
| kermany | montgomery | 234 | 0.716 | 0.736 | +0.020 [+0.015, +0.026] |
| kermany | shenzhen | 234 | 0.498 | 0.566 | +0.069 [+0.064, +0.074] |
| montgomery | iu_xray | 21 | 0.383 | 0.393 | +0.010 [+0.005, +0.014] |
| montgomery | montgomery | 21 | 0.613 | 0.628 | +0.015 [-0.010, +0.042] |
| montgomery | shenzhen | 21 | 0.562 | 0.582 | +0.020 [+0.000, +0.039] |
| shenzhen | iu_xray | 139 | 0.331 | 0.353 | +0.022 [+0.013, +0.031] |
| shenzhen | nih_cxr14 | 68 | 0.687 | 0.721 | +0.034 [+0.030, +0.037] |
| shenzhen | kermany | 64 | 0.722 | 0.709 | -0.013 [-0.025, -0.001] |
| shenzhen | montgomery | 139 | 0.580 | 0.601 | +0.021 [+0.013, +0.030] |
| shenzhen | shenzhen | 139 | 0.616 | 0.612 | -0.004 [-0.012, +0.004] |
