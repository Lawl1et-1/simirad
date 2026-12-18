## Browser demo vs the Python app: 50 random held-out queries

50 test queries drawn at random from the held-out query splits of the three public sources (original files, uploaded as a user would), searched in the real demo page in headless Chrome (local copy of the published assets) and in the Python app (`simirad-app` in hosted mode, same archive, its own PyTorch model and guard), both with their defaults: k = 5 (and k = 10 for the top-10 overlap), one result per patient, exams with a report first. Targets: embedding cosine >= 0.999 on average and the same top-1 for >= 98% of queries.

| backend | queries | n | same accept/refuse | same top-1 | same top-5 list (order too) | top-5 overlap | top-10 overlap | mean abs score diff | embedding cosine (mean / min) |
|---|---|---|---|---|---|---|---|---|---|
| WebAssembly | ALL | 50 | 50/50 | 50/50 | 50/50 | 1.000 | 1.000 | 6.7e-06 | 1.0000000 / 0.9999999 |
| WebAssembly | iu_xray | 13 | 13/13 | 13/13 | 13/13 | 1.000 | 1.000 | 5.1e-06 | 1.0000000 / 0.9999999 |
| WebAssembly | kermany | 14 | 14/14 | 14/14 | 14/14 | 1.000 | 1.000 | 6.4e-06 | 1.0000000 / 0.9999999 |
| WebAssembly | nih_cxr14 | 23 | 23/23 | 23/23 | 23/23 | 1.000 | 1.000 | 7.7e-06 | 1.0000000 / 0.9999999 |
| WebGPU | ALL | 50 | 50/50 | 50/50 | 50/50 | 1.000 | 1.000 | 6.7e-06 | 1.0000000 / 0.9999999 |
| WebGPU | iu_xray | 13 | 13/13 | 13/13 | 13/13 | 1.000 | 1.000 | 5.1e-06 | 1.0000000 / 0.9999999 |
| WebGPU | kermany | 14 | 14/14 | 14/14 | 14/14 | 1.000 | 1.000 | 6.5e-06 | 1.0000000 / 0.9999999 |
| WebGPU | nih_cxr14 | 23 | 23/23 | 23/23 | 23/23 | 1.000 | 1.000 | 7.7e-06 | 1.0000000 / 0.9999999 |

### Region search (compressed region features)

Same 50 queries, one box per image (the right lung zone of a frontal view: x 15-45%, y 25-62% of the image), region
search in the real page (PCA-128 float16 features) vs the Python app (full float16 features), WebAssembly:
**same decision 50/50, same top-1 50/50, same list of 5 (order too) 48/50, overlap 0.996.**
