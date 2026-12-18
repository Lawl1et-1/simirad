## Guard in the browser vs the Python app

Browser guard: recalibrated on the ONNX (f16) embeddings of the validation splits with the same split-conformal rule (alpha = 0.01, k = 10), each threshold lowered by delta = 1e-05 so that the validation image defining it (accepted by Python: its score equals the threshold) is not refused because of ~1e-7 rounding differences. Image-type threshold 0.859496 (Python 0.859517); similarity thresholds iu_xray 0.896216 (Python 0.896213), nih_cxr14 0.895110 (Python 0.895127), kermany 0.925286 (Python 0.925296).

Decision per image: unsupported type, no similar exam (none of the 50 nearest images above its archive's threshold), or answered. "Browser with Python's thresholds" shows what happens without recalibration and margin. Browser embeddings here come from onnxruntime on this machine's CPU; the browser's WebAssembly build differs from them by ~1e-7, far below the margin.

| set | n | Python: unsupported | Python: no match | Python: answered | browser, same decision | browser with Python's thresholds, same | type scores within delta | max type-score diff | max top-1 score diff |
|---|---|---|---|---|---|---|---|---|---|
| iu_xray validation | 410 | 2 | 2 | 406 | 409/410 | 409/410 | 0 | 2.7e-05 | 3.1e-05 |
| iu_xray test queries | 328 | 0 | 0 | 328 | 328/328 | 328/328 | 0 | 2.7e-05 | 3.1e-05 |
| nih_cxr14 validation | 341 | 2 | 1 | 338 | 341/341 | 340/341 | 1 | 2.8e-05 | 2.7e-05 |
| nih_cxr14 test queries | 967 | 3 | 9 | 955 | 967/967 | 967/967 | 0 | 3.6e-05 | 4.2e-05 |
| kermany validation | 525 | 0 | 3 | 522 | 525/525 | 525/525 | 0 | 3.1e-05 | 3.5e-05 |
| kermany test queries | 624 | 0 | 1 | 623 | 624/624 | 624/624 | 0 | 3.0e-05 | 2.9e-05 |
| dermoscopy (unsupported type) | 1000 | 1000 | 0 | 0 | 1000/1000 | 1000/1000 | 0 | 6.9e-05 | 7.4e-05 |
| breast_ultrasound (unsupported type) | 156 | 156 | 0 | 0 | 156/156 | 156/156 | 0 | 3.9e-05 | 4.7e-05 |
| fundus_photo (unsupported type) | 400 | 400 | 0 | 0 | 400/400 | 400/400 | 0 | 5.4e-05 | 5.6e-05 |
| abdominal_ct (unsupported type) | 1000 | 1000 | 0 | 0 | 1000/1000 | 1000/1000 | 0 | 9.3e-05 | 1.0e-04 |
| retinal_oct (unsupported type) | 1000 | 1000 | 0 | 0 | 1000/1000 | 1000/1000 | 0 | 6.8e-05 | 6.9e-05 |
| blood_microscopy (unsupported type) | 1000 | 1000 | 0 | 0 | 1000/1000 | 1000/1000 | 0 | 6.4e-05 | 6.9e-05 |

**Same decision on 7,750 of 7,751 images.** The difference(s):

- iu_xray validation, image 315: Python no match, browser answered. Its best match in iu_xray scores 0.896213293 in the filtered search used for calibration and 0.896213174 in the app's unfiltered search (Python threshold 0.896213293).

Such an image is the validation image whose score defines a threshold: the Python app's own decision on it depends on the last bit of float32 rounding (FAISS computes the same dot product slightly differently with and without a filter), so no other implementation can be guaranteed to reproduce it.
