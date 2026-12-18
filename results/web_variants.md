## Image model variants vs PyTorch (validation images of every source)

Each ONNX variant of BiomedCLIP's image tower against the Python app's PyTorch model on validation images (100 per public source and every validation image of the two TB sets; only these aggregate numbers are published). Retrieval: top 10 of the public archive with the ONNX query vs the PyTorch query. Guard: the Python app's thresholds before the browser recalibration (see results/web_guard.md). Targets: embedding cosine >= 0.999 on average and the same top-1 for >= 98% of queries. Produced by `scripts/web_variants.py` (the dynamic int8 export is in results/web_models.md, the text tower's variants in results/web_text_variants.md).

| variant | images | n | cosine mean | cosine min | same top-1 | top-10 overlap | same guard decision | MB |
|---|---|---|---|---|---|---|---|---|
| fp32 | ALL | 398 | 1.0000000 | 0.9999996 | 1.000 | 1.000 | 1.000 | 345 |
| fp32 | iu_xray | 100 | 1.0000000 | 0.9999996 | 1.000 | 1.000 | 1.000 | 345 |
| fp32 | nih_cxr14 | 100 | 1.0000000 | 0.9999996 | 1.000 | 1.000 | 1.000 | 345 |
| fp32 | kermany | 100 | 1.0000000 | 0.9999996 | 1.000 | 1.000 | 1.000 | 345 |
| fp32 | montgomery | 16 | 1.0000000 | 0.9999998 | 1.000 | 1.000 | 1.000 | 345 |
| fp32 | shenzhen | 82 | 1.0000000 | 0.9999996 | 1.000 | 1.000 | 1.000 | 345 |
| fp16 storage (float32 arithmetic) | ALL | 398 | 1.0000000 | 0.9999994 | 1.000 | 1.000 | 0.997 | 173 |
| fp16 storage (float32 arithmetic) | iu_xray | 100 | 1.0000000 | 0.9999996 | 1.000 | 1.000 | 1.000 | 173 |
| fp16 storage (float32 arithmetic) | nih_cxr14 | 100 | 1.0000000 | 0.9999996 | 1.000 | 1.000 | 0.990 | 173 |
| fp16 storage (float32 arithmetic) | kermany | 100 | 1.0000000 | 0.9999994 | 1.000 | 1.000 | 1.000 | 173 |
| fp16 storage (float32 arithmetic) | montgomery | 16 | 0.9999999 | 0.9999995 | 1.000 | 1.000 | 1.000 | 173 |
| fp16 storage (float32 arithmetic) | shenzhen | 82 | 1.0000000 | 0.9999996 | 1.000 | 0.999 | 1.000 | 173 |
| weight-only int8 (per channel) | ALL | 398 | 0.9999465 | 0.9998412 | 0.962 | 0.964 | 0.997 | 91 |
| weight-only int8 (per channel) | iu_xray | 100 | 0.9999458 | 0.9998906 | 0.960 | 0.960 | 1.000 | 91 |
| weight-only int8 (per channel) | nih_cxr14 | 100 | 0.9999421 | 0.9998412 | 0.940 | 0.961 | 0.990 | 91 |
| weight-only int8 (per channel) | kermany | 100 | 0.9999499 | 0.9998711 | 0.990 | 0.976 | 1.000 | 91 |
| weight-only int8 (per channel) | montgomery | 16 | 0.9999462 | 0.9999164 | 0.938 | 0.969 | 1.000 | 91 |
| weight-only int8 (per channel) | shenzhen | 82 | 0.9999482 | 0.9998919 | 0.963 | 0.957 | 1.000 | 91 |

**The browser demo uses fp16 storage**: the same top-1 as PyTorch for every image at half the download of fp32.
Weight-only int8 keeps the embeddings close (cosine >= 0.9998) but changes the top result for 3.8% of the 398 images (target: at most 2%), so it was rejected.
