## Text model variants vs PyTorch

328 queries: 18 finding prompts, 10 free-text queries and 300 sentences from IU X-Ray validation reports. Top-1 and top-10: text-to-image search in the public archive (14,579 images) with the ONNX query vs the PyTorch query.

| model | queries | cosine mean | cosine min | same top-1 | top-10 overlap | MB |
|---|---|---|---|---|---|---|
| text fp32 | 328 | 1.00000 | 1.00000 | 1.000 | 1.000 | 439 |
| text f16 | 328 | 1.00000 | 1.00000 | 1.000 | 0.999 | 220 |
| text w8 | 328 | 0.99994 | 0.99976 | 0.939 | 0.972 | 111 |
