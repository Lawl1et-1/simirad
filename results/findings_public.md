## Projected raddino for the public demo (public sources only)

The projection shipped with the public demo is trained on the archive splits of IU X-Ray, NIH ChestX-ray14 and Kermany only, selected on their validation splits (grid: weight decay 1e-4 / 1e-2, with and without class balancing; chosen: weight decay 0.0001, balancing True, validation per-finding mAP 0.1896), and scored once on their 1919 test queries against the public archive (14579 images). Ranking: cosine in the projection space. 95% intervals resample whole patients. RAD-DINO saw every NIH image in its self-supervised pretraining (no labels).

| metric | app today (visual BiomedCLIP) | projected raddino (public) | difference [95% CI] |
|---|---|---|---|
| P@10 | 0.427 [0.377, 0.488] | 0.475 [0.424, 0.538] | 0.048 [0.036, 0.061] |
| AP | 0.346 [0.306, 0.394] | 0.430 [0.383, 0.489] | 0.084 [0.075, 0.096] |
| nDCG@10 | 0.428 [0.379, 0.490] | 0.477 [0.426, 0.540] | 0.049 [0.036, 0.062] |

By query source (P@10, micro):

| query source | (query, finding) pairs | P@10 app | P@10 new | diff [95% CI] |
|---|---|---|---|---|
| iu_xray | 405 | 0.416 | 0.477 | 0.061 [0.035, 0.088] |
| nih_cxr14 | 1367 | 0.227 | 0.263 | 0.037 [0.020, 0.055] |
| kermany | 624 | 0.871 | 0.937 | 0.065 [0.049, 0.082] |

Per finding (P@10):

| finding | queries | P@10 app | P@10 new | P@10 diff |
|---|---|---|---|---|
| no finding | 757 | 0.61 | 0.64 | 0.03 [0.00, 0.06] |
| atelectasis | 166 | 0.17 | 0.24 | 0.07 [0.03, 0.11] |
| cardiomegaly | 133 | 0.21 | 0.28 | 0.07 [0.02, 0.13] |
| consolidation | 66 | 0.05 | 0.14 | 0.09 [0.02, 0.17] |
| edema | 46 | 0.07 | 0.18 | 0.11 [0.01, 0.16] |
| effusion | 162 | 0.26 | 0.35 | 0.09 [0.03, 0.15] |
| emphysema | 51 | 0.05 | 0.08 | 0.04 [-0.01, 0.11] |
| fibrosis | 30 | 0.07 | 0.14 | 0.07 [0.00, 0.16] |
| hernia | 16 | 0.01 | 0.11 | 0.11 [-0.00, 0.24] |
| infiltration | 220 | 0.24 | 0.31 | 0.07 [0.03, 0.10] |
| mass | 45 | 0.04 | 0.06 | 0.02 [-0.02, 0.08] |
| nodule | 43 | 0.04 | 0.07 | 0.03 [-0.02, 0.09] |
| pleural thickening | 64 | 0.04 | 0.07 | 0.03 [-0.00, 0.06] |
| pneumonia | 410 | 0.91 | 0.94 | 0.03 [0.02, 0.05] |
| pneumothorax | 118 | 0.06 | 0.13 | 0.07 [0.02, 0.14] |
| opacity | 46 | 0.18 | 0.25 | 0.07 [-0.00, 0.15] |
| granuloma | 23 | 0.10 | 0.11 | 0.01 [-0.07, 0.08] |

(16 s)
