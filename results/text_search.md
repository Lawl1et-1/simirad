## Text search (validation splits)

1,374 validation images from 5 sources. Prompt: "a chest X-ray showing <finding>" ("a normal chest X-ray" for no finding), fixed beforehand. Chance = prevalence.

### Text -> image

| finding | positives | AP | chance | P@10 | AP within source | chance within source | sources |
|---|---|---|---|---|---|---|---|
| no finding | 649 | 0.704 | 0.472 | 0.9 | 0.751 | 0.499 | iu_xray, kermany, montgomery, nih_cxr14, shenzhen |
| atelectasis | 72 | 0.050 | 0.052 | 0.0 | 0.095 | 0.097 | iu_xray, nih_cxr14 |
| cardiomegaly | 42 | 0.028 | 0.031 | 0.0 | 0.151 | 0.053 | iu_xray, nih_cxr14 |
| consolidation | 14 | 0.015 | 0.010 | 0.0 | 0.055 | 0.029 | nih_cxr14 |
| edema | 6 | 0.012 | 0.004 | 0.0 |  |  |  |
| effusion | 42 | 0.107 | 0.031 | 0.2 | 0.236 | 0.054 | iu_xray, nih_cxr14 |
| emphysema | 13 | 0.012 | 0.009 | 0.0 | 0.024 | 0.017 | iu_xray, nih_cxr14 |
| fibrosis | 13 | 0.017 | 0.009 | 0.0 | 0.030 | 0.018 | iu_xray, nih_cxr14 |
| hernia | 9 | 0.023 | 0.007 | 0.0 | 0.091 | 0.022 | iu_xray |
| infiltration | 73 | 0.082 | 0.053 | 0.1 | 0.120 | 0.099 | iu_xray, nih_cxr14 |
| mass | 18 | 0.146 | 0.013 | 0.2 | 0.139 | 0.025 | iu_xray, nih_cxr14 |
| nodule | 23 | 0.027 | 0.017 | 0.1 | 0.038 | 0.029 | iu_xray, nih_cxr14 |
| pleural thickening | 17 | 0.048 | 0.012 | 0.1 | 0.077 | 0.022 | iu_xray, nih_cxr14 |
| pneumonia | 380 | 0.428 | 0.277 | 0.3 | 0.826 | 0.709 | kermany |
| pneumothorax | 11 | 0.029 | 0.008 | 0.0 | 0.056 | 0.026 | nih_cxr14 |
| tuberculosis | 48 | 0.383 | 0.035 | 0.7 | 0.793 | 0.494 | montgomery, shenzhen |
| opacity | 61 | 0.069 | 0.044 | 0.0 | 0.163 | 0.149 | iu_xray |
| granuloma | 57 | 0.044 | 0.041 | 0.0 | 0.189 | 0.134 | iu_xray |

Mean over the 18 findings: pooled AP 0.124 vs chance 0.063. Within one source (17 findings): AP 0.226 vs chance 0.146; above chance for 16 of 17.

### Steering an image query with text (image + finding prompt, w = 0.5)

| finding | queries | P@10 image | P@10 image + text | archive prevalence |
|---|---|---|---|---|
| atelectasis | 72 | 0.114 | 0.101 | 0.056 |
| cardiomegaly | 42 | 0.186 | 0.288 | 0.045 |
| consolidation | 14 | 0.086 | 0.171 | 0.012 |
| edema | 6 | 0.033 | 0.067 | 0.008 |
| effusion | 42 | 0.160 | 0.498 | 0.038 |
| emphysema | 13 | 0.062 | 0.054 | 0.017 |
| fibrosis | 13 | 0.054 | 0.192 | 0.011 |
| hernia | 9 | 0.033 | 0.000 | 0.006 |
| infiltration | 73 | 0.123 | 0.233 | 0.045 |
| mass | 18 | 0.039 | 0.056 | 0.009 |
| nodule | 23 | 0.052 | 0.030 | 0.024 |
| pleural thickening | 17 | 0.053 | 0.112 | 0.011 |
| pneumonia | 380 | 0.907 | 0.932 | 0.210 |
| pneumothorax | 11 | 0.018 | 0.027 | 0.008 |
| tuberculosis | 48 | 0.487 | 0.831 | 0.017 |
| opacity | 61 | 0.131 | 0.154 | 0.058 |
| granuloma | 57 | 0.102 | 0.075 | 0.048 |

Mean over 17 findings: P@10 0.155 with the image alone, 0.225 with the text added.
