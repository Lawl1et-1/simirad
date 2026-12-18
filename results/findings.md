## Finding-based retrieval: the same finding as the query

Heads trained on 15,121 archive (train) images of the five sources, selected on their validation splits, evaluated once on 2,079 held-out test queries. Per finding: the test queries labelled with it, against the archive images of the sources that label it (a source that never labels a finding cannot count as a hit or a miss). Intervals: 95%, resampling whole patients. Run time 4 min.

Every mode ranks with the app's display options off (one image per patient, reports first). 'match' ranks exactly as the app's option 'Match the predicted findings' does.

### Selection on validation

Every weight and the recommended mode were chosen on the validation splits (macro P@10 over findings with at least 3 validation queries), before the final test run.

Development note, for honesty: earlier versions of this evaluation were scored on the test queries, and four things changed after that. (1) The blend and soft-match modes were added. (2) The classifier became unweighted, so that its probabilities are calibrated (an earlier soft match rewarded exams with many labels: it raised the metric while returning exams without the query's finding). (3) 'match' now ranks as the app does, with the keyword engine's evidence (labels, MeSH tags, report sentences) instead of the dataset labels. (4) A finding counts as confident only at a probability of at least 0.5, and 'no finding' is never matched together with a finding: on an example query in the app, a pneumonia probability of 0.15 had passed its threshold (a threshold set for the precision of a group of predictions). None of these changes was chosen by its effect on a test number, and the choice among the final modes uses validation only.

| mode | validation macro P@10 |
|---|---|
| visual BiomedCLIP (app today) | 0.196 |
| projected biomedclip | 0.217 |
| blend visual + projected biomedclip (0.75) | 0.219 |
| match (biomedclip classifier) | 0.208 |
| soft match (biomedclip classifier, 0.2) | 0.214 |
| visual raddino | 0.255 |
| projected raddino | 0.300 |
| blend visual + projected raddino (0.75) | 0.292 |
| match (raddino classifier) | 0.256 |
| soft match (raddino classifier, 0.5) | 0.284 |
| visual xrv_chex | 0.182 |
| projected xrv_chex | 0.204 |
| blend visual + projected xrv_chex (0.25) | 0.211 |
| match (xrv_chex classifier) | 0.212 |
| soft match (xrv_chex classifier, 0.5) | 0.205 |

### Summary on the test queries (findings with at least 5 test queries)

| mode | metric | macro over findings | micro (query, finding) [95% CI] | difference vs app today [95% CI] |
|---|---|---|---|---|
| visual BiomedCLIP (app today) | P@10 | 0.206 | 0.440 [0.394, 0.502] |  |
| visual BiomedCLIP (app today) | AP | 0.137 | 0.350 [0.314, 0.397] |  |
| visual BiomedCLIP (app today) | nDCG@10 | 0.211 | 0.443 [0.397, 0.504] |  |
| projected biomedclip | P@10 | 0.224 | 0.448 [0.401, 0.510] | 0.009 [0.003, 0.014] |
| projected biomedclip | AP | 0.168 | 0.394 [0.352, 0.448] | 0.043 [0.036, 0.052] |
| projected biomedclip | nDCG@10 | 0.226 | 0.449 [0.402, 0.510] | 0.007 [0.001, 0.012] |
| blend visual + projected biomedclip (0.75) | P@10 | 0.224 | 0.448 [0.402, 0.509] | 0.008 [0.003, 0.013] |
| blend visual + projected biomedclip (0.75) | AP | 0.166 | 0.392 [0.350, 0.445] | 0.041 [0.035, 0.049] |
| blend visual + projected biomedclip (0.75) | nDCG@10 | 0.226 | 0.449 [0.403, 0.510] | 0.007 [0.001, 0.012] |
| match (biomedclip classifier) | P@10 | 0.214 | 0.450 [0.401, 0.514] | 0.010 [0.005, 0.016] |
| match (biomedclip classifier) | AP | 0.177 | 0.423 [0.373, 0.487] | 0.073 [0.059, 0.091] |
| match (biomedclip classifier) | nDCG@10 | 0.218 | 0.452 [0.403, 0.516] | 0.009 [0.004, 0.015] |
| soft match (biomedclip classifier, 0.2) | P@10 | 0.222 | 0.491 [0.438, 0.562] | 0.052 [0.034, 0.070] |
| soft match (biomedclip classifier, 0.2) | AP | 0.189 | 0.482 [0.431, 0.549] | 0.131 [0.115, 0.153] |
| soft match (biomedclip classifier, 0.2) | nDCG@10 | 0.223 | 0.492 [0.438, 0.563] | 0.049 [0.031, 0.068] |
| visual raddino | P@10 | 0.241 | 0.472 [0.422, 0.537] | 0.033 [0.021, 0.046] |
| visual raddino | AP | 0.155 | 0.357 [0.317, 0.408] | 0.006 [0.001, 0.013] |
| visual raddino | nDCG@10 | 0.244 | 0.476 [0.426, 0.540] | 0.033 [0.021, 0.048] |
| projected raddino | P@10 | 0.278 | 0.502 [0.451, 0.568] | 0.063 [0.050, 0.076] |
| projected raddino | AP | 0.216 | 0.449 [0.402, 0.510] | 0.099 [0.087, 0.114] |
| projected raddino | nDCG@10 | 0.279 | 0.504 [0.453, 0.570] | 0.062 [0.049, 0.076] |
| blend visual + projected raddino (0.75) | P@10 | 0.277 | 0.504 [0.453, 0.571] | 0.064 [0.052, 0.077] |
| blend visual + projected raddino (0.75) | AP | 0.213 | 0.447 [0.400, 0.507] | 0.096 [0.085, 0.111] |
| blend visual + projected raddino (0.75) | nDCG@10 | 0.278 | 0.505 [0.453, 0.572] | 0.062 [0.050, 0.075] |
| match (raddino classifier) | P@10 | 0.242 | 0.493 [0.439, 0.563] | 0.053 [0.043, 0.066] |
| match (raddino classifier) | AP | 0.213 | 0.470 [0.417, 0.538] | 0.120 [0.100, 0.144] |
| match (raddino classifier) | nDCG@10 | 0.245 | 0.494 [0.440, 0.564] | 0.052 [0.041, 0.064] |
| soft match (raddino classifier, 0.5) | P@10 | 0.278 | 0.544 [0.488, 0.614] | 0.105 [0.082, 0.127] |
| soft match (raddino classifier, 0.5) | AP | 0.239 | 0.549 [0.497, 0.619] | 0.199 [0.180, 0.223] |
| soft match (raddino classifier, 0.5) | nDCG@10 | 0.279 | 0.545 [0.488, 0.614] | 0.102 [0.079, 0.126] |
| visual xrv_chex | P@10 | 0.185 | 0.410 [0.366, 0.468] | -0.030 [-0.041, -0.020] |
| visual xrv_chex | AP | 0.129 | 0.341 [0.305, 0.387] | -0.010 [-0.014, -0.006] |
| visual xrv_chex | nDCG@10 | 0.187 | 0.411 [0.367, 0.469] | -0.032 [-0.044, -0.021] |
| projected xrv_chex | P@10 | 0.204 | 0.420 [0.376, 0.478] | -0.020 [-0.032, -0.008] |
| projected xrv_chex | AP | 0.155 | 0.374 [0.334, 0.427] | 0.024 [0.017, 0.031] |
| projected xrv_chex | nDCG@10 | 0.203 | 0.421 [0.377, 0.480] | -0.021 [-0.035, -0.009] |
| blend visual + projected xrv_chex (0.25) | P@10 | 0.218 | 0.443 [0.399, 0.501] | 0.003 [-0.006, 0.011] |
| blend visual + projected xrv_chex (0.25) | AP | 0.156 | 0.379 [0.338, 0.431] | 0.029 [0.023, 0.035] |
| blend visual + projected xrv_chex (0.25) | nDCG@10 | 0.221 | 0.445 [0.401, 0.502] | 0.002 [-0.007, 0.010] |
| match (xrv_chex classifier) | P@10 | 0.216 | 0.436 [0.390, 0.496] | -0.004 [-0.011, 0.002] |
| match (xrv_chex classifier) | AP | 0.174 | 0.410 [0.363, 0.472] | 0.060 [0.048, 0.076] |
| match (xrv_chex classifier) | nDCG@10 | 0.219 | 0.438 [0.392, 0.498] | -0.005 [-0.012, 0.001] |
| soft match (xrv_chex classifier, 0.5) | P@10 | 0.204 | 0.488 [0.439, 0.552] | 0.048 [0.035, 0.062] |
| soft match (xrv_chex classifier, 0.5) | AP | 0.190 | 0.504 [0.454, 0.572] | 0.154 [0.137, 0.175] |
| soft match (xrv_chex classifier, 0.5) | nDCG@10 | 0.207 | 0.490 [0.442, 0.553] | 0.048 [0.033, 0.062] |

**Decision rule** (written down before the final run): the app's default changes only if the mode recommended on validation gains at least 0.02 in micro P@10 on the test queries, at the lower end of its 95% interval, with the image-type check unchanged. projected raddino: +0.063 [+0.050, +0.076], so the default would change.


### By query source: micro P@10 over (query, finding) pairs (difference vs the app today)

| mode | IU X-Ray (407 pairs) | NIH ChestX-ray14 (1367 pairs) | Kermany (624 pairs) | TB sets (160 pairs) |
|---|---|---|---|---|
| visual BiomedCLIP (app today) | 0.415 | 0.226 | 0.859 | 0.691 |
| projected biomedclip | 0.425 (+0.010) | 0.235 (+0.009) | 0.863 (+0.004) | 0.710 (+0.019) |
| blend visual + projected biomedclip (0.75) | 0.417 (+0.002) | 0.236 (+0.010) | 0.862 (+0.004) | 0.716 (+0.024) |
| match (biomedclip classifier) | 0.442 (+0.027) | 0.227 (+0.001) | 0.858 (-0.000) | 0.784 (+0.093) |
| soft match (biomedclip classifier, 0.2) | 0.548 (+0.133) | 0.262 (+0.035) | 0.887 (+0.029) | 0.764 (+0.073) |
| visual raddino | 0.440 (+0.025) | 0.238 (+0.011) † | 0.921 (+0.063) | 0.808 (+0.117) |
| projected raddino | 0.476 (+0.061) | 0.266 (+0.039) † | 0.938 (+0.080) | 0.890 (+0.199) |
| blend visual + projected raddino (0.75) | 0.479 (+0.064) | 0.266 (+0.040) † | 0.941 (+0.082) | 0.891 (+0.199) |
| match (raddino classifier) | 0.471 (+0.057) | 0.247 (+0.020) † | 0.941 (+0.082) | 0.906 (+0.214) |
| soft match (raddino classifier, 0.5) | 0.598 (+0.183) | 0.298 (+0.072) † | 0.955 (+0.097) | 0.907 (+0.216) |
| visual xrv_chex | 0.397 (-0.018) | 0.212 (-0.014) | 0.798 (-0.061) | 0.616 (-0.075) |
| projected xrv_chex | 0.412 (-0.003) | 0.218 (-0.008) | 0.796 (-0.063) | 0.706 (+0.014) |
| blend visual + projected xrv_chex (0.25) | 0.413 (-0.002) | 0.239 (+0.013) | 0.829 (-0.030) | 0.755 (+0.064) |
| match (xrv_chex classifier) | 0.427 (+0.012) | 0.228 (+0.002) | 0.814 (-0.045) | 0.761 (+0.070) |
| soft match (xrv_chex classifier, 0.5) | 0.537 (+0.122) | 0.277 (+0.051) | 0.851 (-0.008) | 0.752 (+0.061) |

† RAD-DINO saw these images (archive, validation and test) in its self-supervised pretraining.


### Per finding: the app today vs projected raddino (recommended on validation)

| finding | queries | patients | archive images with it | P@10 app | P@10 new | P@10 diff | AP app | AP new | AP diff | nDCG@10 app | nDCG@10 new | nDCG@10 diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no finding | 832 | 424 | 7887 | 0.62 [0.57, 0.67] | 0.66 [0.61, 0.72] | 0.05 [0.02, 0.07] | 0.58 [0.57, 0.60] | 0.66 [0.64, 0.67] | 0.07 [0.07, 0.08] | 0.62 [0.57, 0.66] | 0.67 [0.61, 0.72] | 0.05 [0.02, 0.08] |
| atelectasis | 166 | 58 | 838 | 0.17 [0.13, 0.20] | 0.23 [0.19, 0.27] | 0.06 [0.03, 0.10] | 0.10 [0.09, 0.10] | 0.13 [0.12, 0.14] | 0.04 [0.03, 0.05] | 0.16 [0.13, 0.20] | 0.24 [0.19, 0.28] | 0.08 [0.03, 0.12] |
| cardiomegaly | 133 | 37 | 676 | 0.21 [0.14, 0.28] | 0.28 [0.22, 0.35] | 0.06 [0.02, 0.14] | 0.09 [0.08, 0.10] | 0.17 [0.14, 0.19] | 0.08 [0.06, 0.10] | 0.22 [0.15, 0.30] | 0.29 [0.22, 0.36] | 0.06 [0.02, 0.14] |
| consolidation | 66 | 21 | 178 | 0.05 [0.03, 0.07] | 0.14 [0.08, 0.20] | 0.08 [0.02, 0.15] | 0.04 [0.03, 0.05] | 0.08 [0.07, 0.09] | 0.03 [0.02, 0.05] | 0.05 [0.03, 0.09] | 0.14 [0.08, 0.20] | 0.08 [0.01, 0.16] |
| edema | 46 | 11 | 125 | 0.07 [0.03, 0.09] | 0.16 [0.08, 0.20] | 0.09 [0.00, 0.13] | 0.04 [0.02, 0.06] | 0.11 [0.05, 0.14] | 0.07 [0.03, 0.08] | 0.08 [0.03, 0.10] | 0.16 [0.07, 0.20] | 0.08 [-0.01, 0.13] |
| effusion | 162 | 37 | 570 | 0.26 [0.19, 0.34] | 0.34 [0.28, 0.39] | 0.08 [0.03, 0.13] | 0.12 [0.10, 0.13] | 0.19 [0.16, 0.21] | 0.07 [0.05, 0.09] | 0.27 [0.20, 0.36] | 0.34 [0.27, 0.39] | 0.06 [0.01, 0.11] |
| emphysema | 51 | 17 | 251 | 0.05 [0.03, 0.06] | 0.07 [0.02, 0.17] | 0.02 [-0.03, 0.13] | 0.03 [0.02, 0.03] | 0.04 [0.03, 0.05] | 0.01 [0.01, 0.02] | 0.05 [0.03, 0.06] | 0.07 [0.02, 0.17] | 0.02 [-0.03, 0.13] |
| fibrosis | 30 | 18 | 165 | 0.07 [0.02, 0.11] | 0.16 [0.07, 0.26] | 0.09 [0.03, 0.17] | 0.03 [0.02, 0.03] | 0.10 [0.06, 0.13] | 0.07 [0.04, 0.10] | 0.08 [0.02, 0.14] | 0.16 [0.08, 0.26] | 0.09 [0.02, 0.16] |
| hernia | 16 | 4 | 88 | 0.01 [0.00, 0.01] | 0.08 [0.00, 0.19] | 0.07 [-0.01, 0.19] | 0.01 [0.01, 0.01] | 0.05 [0.01, 0.11] | 0.04 [0.00, 0.10] | 0.00 [0.00, 0.01] | 0.10 [0.00, 0.23] | 0.09 [-0.01, 0.23] |
| infiltration | 220 | 47 | 656 | 0.24 [0.17, 0.30] | 0.31 [0.24, 0.37] | 0.08 [0.03, 0.12] | 0.13 [0.10, 0.14] | 0.17 [0.14, 0.18] | 0.04 [0.03, 0.06] | 0.24 [0.17, 0.31] | 0.32 [0.24, 0.39] | 0.08 [0.04, 0.12] |
| mass | 45 | 16 | 130 | 0.04 [0.02, 0.06] | 0.06 [0.01, 0.12] | 0.02 [-0.02, 0.06] | 0.02 [0.02, 0.02] | 0.05 [0.03, 0.07] | 0.03 [0.01, 0.04] | 0.04 [0.02, 0.07] | 0.07 [0.02, 0.14] | 0.02 [-0.02, 0.09] |
| nodule | 43 | 23 | 360 | 0.04 [0.02, 0.06] | 0.05 [0.02, 0.09] | 0.01 [-0.03, 0.05] | 0.04 [0.03, 0.04] | 0.05 [0.04, 0.06] | 0.01 [0.00, 0.02] | 0.04 [0.02, 0.06] | 0.06 [0.02, 0.11] | 0.02 [-0.02, 0.07] |
| pleural thickening | 64 | 29 | 166 | 0.04 [0.03, 0.06] | 0.07 [0.03, 0.11] | 0.03 [-0.01, 0.07] | 0.02 [0.02, 0.02] | 0.04 [0.03, 0.05] | 0.02 [0.01, 0.03] | 0.04 [0.03, 0.06] | 0.08 [0.03, 0.12] | 0.04 [-0.01, 0.07] |
| pneumonia | 410 | 215 | 3170 | 0.91 [0.88, 0.93] | 0.94 [0.91, 0.96] | 0.03 [0.02, 0.05] | 0.72 [0.69, 0.74] | 0.93 [0.91, 0.95] | 0.21 [0.19, 0.24] | 0.91 [0.88, 0.94] | 0.94 [0.91, 0.96] | 0.03 [0.02, 0.04] |
| pneumothorax | 118 | 17 | 114 | 0.06 [0.02, 0.10] | 0.15 [0.07, 0.22] | 0.09 [0.02, 0.16] | 0.02 [0.02, 0.03] | 0.06 [0.03, 0.07] | 0.03 [0.01, 0.05] | 0.07 [0.02, 0.12] | 0.15 [0.07, 0.22] | 0.08 [0.01, 0.15] |
| tuberculosis | 87 | 86 | 263 | 0.59 [0.54, 0.65] | 0.90 [0.86, 0.94] | 0.31 [0.24, 0.38] | 0.23 [0.21, 0.26] | 0.80 [0.76, 0.84] | 0.57 [0.52, 0.61] | 0.62 [0.56, 0.68] | 0.90 [0.85, 0.95] | 0.28 [0.22, 0.35] |
| opacity | 46 | 24 | 872 | 0.18 [0.13, 0.24] | 0.25 [0.18, 0.33] | 0.07 [-0.00, 0.15] | 0.13 [0.12, 0.13] | 0.17 [0.14, 0.20] | 0.04 [0.01, 0.07] | 0.19 [0.13, 0.25] | 0.24 [0.16, 0.32] | 0.05 [-0.01, 0.12] |
| granuloma | 23 | 12 | 717 | 0.10 [0.06, 0.15] | 0.13 [0.09, 0.17] | 0.03 [-0.03, 0.08] | 0.11 [0.11, 0.12] | 0.11 [0.10, 0.12] | -0.00 [-0.01, 0.01] | 0.10 [0.06, 0.14] | 0.11 [0.08, 0.15] | 0.01 [-0.04, 0.06] |

### Per finding: the app today vs match (biomedclip classifier) (the app's option)

| finding | queries | patients | archive images with it | P@10 app | P@10 new | P@10 diff | AP app | AP new | AP diff | nDCG@10 app | nDCG@10 new | nDCG@10 diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no finding | 832 | 424 | 7887 | 0.62 [0.57, 0.67] | 0.62 [0.57, 0.67] | 0.00 [-0.01, 0.01] | 0.58 [0.57, 0.60] | 0.64 [0.62, 0.67] | 0.06 [0.05, 0.08] | 0.62 [0.57, 0.66] | 0.62 [0.57, 0.67] | 0.00 [-0.01, 0.01] |
| atelectasis | 166 | 58 | 838 | 0.17 [0.13, 0.20] | 0.17 [0.13, 0.20] | 0.00 [0.00, 0.00] | 0.10 [0.09, 0.10] | 0.10 [0.09, 0.10] | -0.00 [-0.00, 0.00] | 0.16 [0.13, 0.20] | 0.16 [0.13, 0.20] | 0.00 [-0.00, 0.00] |
| cardiomegaly | 133 | 37 | 676 | 0.21 [0.14, 0.28] | 0.21 [0.14, 0.27] | -0.00 [-0.01, 0.00] | 0.09 [0.08, 0.10] | 0.09 [0.08, 0.10] | 0.00 [-0.00, 0.00] | 0.22 [0.15, 0.30] | 0.22 [0.14, 0.30] | -0.00 [-0.01, 0.00] |
| consolidation | 66 | 21 | 178 | 0.05 [0.03, 0.07] | 0.05 [0.03, 0.07] | -0.00 [-0.02, 0.00] | 0.04 [0.03, 0.05] | 0.04 [0.03, 0.05] | 0.00 [-0.00, 0.00] | 0.05 [0.03, 0.09] | 0.05 [0.03, 0.08] | -0.00 [-0.02, 0.00] |
| edema | 46 | 11 | 125 | 0.07 [0.03, 0.09] | 0.07 [0.03, 0.10] | 0.00 [0.00, 0.01] | 0.04 [0.02, 0.06] | 0.05 [0.02, 0.06] | 0.00 [0.00, 0.01] | 0.08 [0.03, 0.10] | 0.08 [0.03, 0.10] | 0.00 [0.00, 0.01] |
| effusion | 162 | 37 | 570 | 0.26 [0.19, 0.34] | 0.27 [0.20, 0.35] | 0.01 [0.00, 0.02] | 0.12 [0.10, 0.13] | 0.14 [0.10, 0.17] | 0.02 [0.00, 0.05] | 0.27 [0.20, 0.36] | 0.28 [0.20, 0.37] | 0.01 [0.00, 0.02] |
| emphysema | 51 | 17 | 251 | 0.05 [0.03, 0.06] | 0.05 [0.03, 0.06] | -0.00 [-0.01, 0.00] | 0.03 [0.02, 0.03] | 0.03 [0.02, 0.03] | -0.00 [-0.00, 0.00] | 0.05 [0.03, 0.06] | 0.05 [0.03, 0.06] | -0.00 [-0.01, 0.00] |
| fibrosis | 30 | 18 | 165 | 0.07 [0.02, 0.11] | 0.07 [0.02, 0.11] | 0.00 [0.00, 0.00] | 0.03 [0.02, 0.03] | 0.03 [0.02, 0.03] | -0.00 [-0.00, 0.00] | 0.08 [0.02, 0.14] | 0.08 [0.02, 0.14] | 0.00 [0.00, 0.00] |
| hernia | 16 | 4 | 88 | 0.01 [0.00, 0.01] | 0.01 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.01 [0.01, 0.01] | 0.01 [0.01, 0.01] | -0.00 [-0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] |
| infiltration | 220 | 47 | 656 | 0.24 [0.17, 0.30] | 0.24 [0.16, 0.30] | -0.00 [-0.01, 0.00] | 0.13 [0.10, 0.14] | 0.12 [0.10, 0.14] | -0.00 [-0.00, 0.00] | 0.24 [0.17, 0.31] | 0.24 [0.17, 0.31] | -0.00 [-0.01, 0.00] |
| mass | 45 | 16 | 130 | 0.04 [0.02, 0.06] | 0.04 [0.02, 0.06] | 0.00 [0.00, 0.00] | 0.02 [0.02, 0.02] | 0.02 [0.02, 0.02] | 0.00 [0.00, 0.00] | 0.04 [0.02, 0.07] | 0.04 [0.02, 0.07] | 0.00 [0.00, 0.00] |
| nodule | 43 | 23 | 360 | 0.04 [0.02, 0.06] | 0.03 [0.02, 0.05] | -0.01 [-0.02, 0.00] | 0.04 [0.03, 0.04] | 0.03 [0.03, 0.04] | -0.00 [-0.00, 0.00] | 0.04 [0.02, 0.06] | 0.03 [0.01, 0.04] | -0.01 [-0.03, 0.00] |
| pleural thickening | 64 | 29 | 166 | 0.04 [0.03, 0.06] | 0.04 [0.02, 0.05] | -0.00 [-0.01, 0.00] | 0.02 [0.02, 0.02] | 0.02 [0.02, 0.02] | -0.00 [-0.00, 0.00] | 0.04 [0.03, 0.06] | 0.04 [0.02, 0.06] | -0.00 [-0.01, 0.00] |
| pneumonia | 410 | 215 | 3170 | 0.91 [0.88, 0.93] | 0.94 [0.91, 0.97] | 0.04 [0.02, 0.05] | 0.72 [0.69, 0.74] | 0.95 [0.93, 0.97] | 0.23 [0.21, 0.25] | 0.91 [0.88, 0.94] | 0.95 [0.91, 0.97] | 0.03 [0.02, 0.05] |
| pneumothorax | 118 | 17 | 114 | 0.06 [0.02, 0.10] | 0.06 [0.02, 0.10] | 0.00 [0.00, 0.00] | 0.02 [0.02, 0.03] | 0.02 [0.02, 0.03] | -0.00 [-0.00, 0.00] | 0.07 [0.02, 0.12] | 0.07 [0.02, 0.12] | 0.00 [0.00, 0.00] |
| tuberculosis | 87 | 86 | 263 | 0.59 [0.54, 0.65] | 0.73 [0.66, 0.80] | 0.14 [0.10, 0.18] | 0.23 [0.21, 0.26] | 0.64 [0.56, 0.73] | 0.41 [0.34, 0.48] | 0.62 [0.56, 0.68] | 0.74 [0.67, 0.81] | 0.12 [0.08, 0.16] |
| opacity | 46 | 24 | 872 | 0.18 [0.13, 0.24] | 0.18 [0.13, 0.24] | 0.00 [0.00, 0.00] | 0.13 [0.12, 0.13] | 0.12 [0.12, 0.13] | -0.00 [-0.00, -0.00] | 0.19 [0.13, 0.25] | 0.19 [0.13, 0.25] | 0.00 [0.00, 0.00] |
| granuloma | 23 | 12 | 717 | 0.10 [0.06, 0.15] | 0.09 [0.04, 0.14] | -0.02 [-0.04, 0.00] | 0.11 [0.11, 0.12] | 0.11 [0.10, 0.11] | -0.01 [-0.01, 0.00] | 0.10 [0.06, 0.14] | 0.09 [0.04, 0.13] | -0.01 [-0.03, 0.00] |

### The earlier benchmark's relevance (a hit shares any finding with the query), whole archive

| mode | queries | P@10 | mAP | P@10 diff vs app |
|---|---|---|---|---|
| visual BiomedCLIP (app today) | 2079 | 0.524 [0.481, 0.575] | 0.412 [0.380, 0.452] |  |
| projected biomedclip | 2079 | 0.531 [0.489, 0.583] | 0.455 [0.418, 0.504] | 0.008 [0.001, 0.014] |
| blend visual + projected biomedclip (0.75) | 2079 | 0.531 [0.489, 0.583] | 0.453 [0.416, 0.502] | 0.008 [0.001, 0.014] |
| match (biomedclip classifier) | 2079 | 0.538 [0.493, 0.594] | 0.500 [0.454, 0.558] | 0.015 [0.008, 0.022] |
| soft match (biomedclip classifier, 0.2) | 2079 | 0.586 [0.534, 0.647] | 0.571 [0.525, 0.628] | 0.062 [0.042, 0.082] |
| visual raddino | 2079 | 0.566 [0.521, 0.622] | 0.420 [0.387, 0.464] | 0.043 [0.029, 0.057] |
| projected raddino | 2079 | 0.600 [0.555, 0.655] | 0.534 [0.495, 0.583] | 0.076 [0.061, 0.091] |
| blend visual + projected raddino (0.75) | 2079 | 0.602 [0.557, 0.657] | 0.532 [0.493, 0.581] | 0.078 [0.064, 0.093] |
| match (raddino classifier) | 2079 | 0.588 [0.539, 0.648] | 0.555 [0.505, 0.615] | 0.065 [0.052, 0.078] |
| soft match (raddino classifier, 0.5) | 2079 | 0.644 [0.593, 0.703] | 0.652 [0.609, 0.708] | 0.120 [0.096, 0.145] |
| visual xrv_chex | 2079 | 0.487 [0.448, 0.537] | 0.402 [0.371, 0.441] | -0.036 [-0.052, -0.023] |
| projected xrv_chex | 2079 | 0.502 [0.463, 0.550] | 0.438 [0.402, 0.484] | -0.022 [-0.037, -0.008] |
| blend visual + projected xrv_chex (0.25) | 2079 | 0.530 [0.491, 0.580] | 0.444 [0.408, 0.491] | 0.006 [-0.004, 0.015] |
| match (xrv_chex classifier) | 2079 | 0.519 [0.477, 0.573] | 0.487 [0.444, 0.542] | -0.004 [-0.013, 0.004] |
| soft match (xrv_chex classifier, 0.5) | 2079 | 0.582 [0.540, 0.636] | 0.601 [0.558, 0.657] | 0.058 [0.043, 0.073] |

### Cross-institution (queries of one source, archive of another, findings both label)

| queries from | archive | mode | (query, finding) pairs | P@10 | AP |
|---|---|---|---|---|---|
| nih_cxr14 | iu_xray | visual BiomedCLIP (app today) | 1038 | 0.126 [0.086, 0.169] | 0.051 [0.039, 0.063] |
| nih_cxr14 | iu_xray | projected raddino | 1038 | 0.193 [0.145, 0.240] | 0.098 [0.076, 0.122] |
| iu_xray | nih_cxr14 | visual BiomedCLIP (app today) | 142 | 0.062 [0.045, 0.082] | 0.054 [0.046, 0.062] |
| iu_xray | nih_cxr14 | projected raddino | 142 | 0.162 [0.120, 0.207] | 0.096 [0.079, 0.114] |
| kermany | nih_cxr14 | visual BiomedCLIP (app today) | 390 | 0.016 [0.012, 0.021] | 0.020 [0.019, 0.021] |
| kermany | nih_cxr14 | projected raddino | 390 | 0.026 [0.021, 0.032] | 0.024 [0.023, 0.024] |
| kermany | iu_xray | visual BiomedCLIP (app today) | 390 | 0.022 [0.017, 0.027] | 0.012 [0.011, 0.012] |
| kermany | iu_xray | projected raddino | 390 | 0.110 [0.106, 0.114] | 0.081 [0.079, 0.083] |

### The finding classifiers

| encoder | test macro AUROC | val macro AUROC (selection) | head | best val AUROC with class balancing | queries with a confident finding | all confident findings correct | precision target (val) |
|---|---|---|---|---|---|---|---|
| biomedclip | 0.751 | 0.791 | 256 hidden, wd 0.01 | 0.784 | 727 / 2079 | 562 / 727 | 0.900 |
| raddino | 0.800 | 0.841 | 256 hidden, wd 0.0001 | 0.837 | 1003 / 2079 | 849 / 1003 | 0.900 |
| xrv_chex | 0.723 | 0.768 | 256 hidden, wd 0.01 | 0.762 | 668 / 2079 | 527 / 668 | 0.900 |

Test AUROC per finding (findings with at least 3 positive and 3 negative test queries):

| finding | biomedclip | raddino | xrv_chex |
|---|---|---|---|
| no finding | 0.789 | 0.860 | 0.757 |
| atelectasis | 0.652 | 0.727 | 0.633 |
| cardiomegaly | 0.884 | 0.883 | 0.773 |
| consolidation | 0.668 | 0.721 | 0.607 |
| edema | 0.817 | 0.873 | 0.782 |
| effusion | 0.815 | 0.804 | 0.731 |
| emphysema | 0.730 | 0.742 | 0.663 |
| fibrosis | 0.815 | 0.849 | 0.846 |
| hernia | 0.656 | 0.948 | 0.621 |
| infiltration | 0.713 | 0.713 | 0.687 |
| mass | 0.743 | 0.741 | 0.645 |
| nodule | 0.536 | 0.573 | 0.526 |
| pleural thickening | 0.604 | 0.691 | 0.666 |
| pneumonia | 0.974 | 0.981 | 0.969 |
| pneumothorax | 0.830 | 0.814 | 0.789 |
| tuberculosis | 0.971 | 0.994 | 0.957 |
| opacity | 0.708 | 0.777 | 0.636 |
| granuloma | 0.611 | 0.714 | 0.731 |

RAD-DINO saw every NIH ChestX-ray14 image used here (archive, validation and test) during its self-supervised pretraining (images only, no labels); its NIH numbers may be optimistic.

### Five random held-out queries (public sources)

![Queries with the app's top 5 and the recommended mode's top 5](findings_examples.png)

- **kermany/query/test_PNEUMONIA_person138_bacteria_659.jpeg** (pneumonia; model estimate, not a diagnosis: pneumonia 0.98, opacity 0.19): app today 5/5 share a finding, recommended 5/5
- **nih_cxr14/query/00000506_023.png** (atelectasis; model estimate, not a diagnosis: opacity 0.36, effusion 0.34): app today 3/5 share a finding, recommended 1/5
- **nih_cxr14/query/00001248_032.png** (pleural thickening; model estimate, not a diagnosis: no finding 0.47, effusion 0.36): app today 0/5 share a finding, recommended 2/5
- **kermany/query/test_PNEUMONIA_person130_bacteria_627.jpeg** (pneumonia; model estimate, not a diagnosis: pneumonia 1.00, cardiomegaly 0.42): app today 5/5 share a finding, recommended 5/5
- **nih_cxr14/query/00000506_012.png** (effusion; model estimate, not a diagnosis: no finding 0.29, opacity 0.27): app today 1/5 share a finding, recommended 2/5
