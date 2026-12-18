## The same-findings model for the browser (RAD-DINO + public projection head, ONNX)

60 validation images of the public sources (20 per source), the original files, letterboxed to 518 px. ONNX Runtime (CPU) vs PyTorch: cosine of the 256-d vector, and the top 10 in the public archive's projection.

| model | size | cosine min | cosine mean | same top-1 | top-10 overlap |
|---|---|---|---|---|---|
| fp32 | 347 MB | 1.000000 | 1.000000 | 100% | 100.0% |
| f16 | 174 MB | 1.000000 | 1.000000 | 100% | 100.0% |
