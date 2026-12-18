## Browser models vs PyTorch (validation images of the public sources)

300 validation images (100 per public source) and 18 finding prompts. Retrieval agreement: the top 10 of the public archive with the ONNX query vs the PyTorch query. CPU time: onnxruntime on this machine (the browser's WebAssembly is slower).

| model | embedding cosine (mean / min) | cell cosine (mean) | top-10 overlap | same top-1 | type-score shift | CPU ms / image |
|---|---|---|---|---|---|---|
| image fp32 | 1.0000 / 1.0000 | 1.0000 | 1.000 | 1.000 | 0.0000 | 183 |
| image int8 | 0.9976 / 0.9928 | 0.9964 | 0.768 | 0.650 | 0.0019 | 131 |
| text fp32 | 1.0000 / 1.0000 |  |  |  |  |  |
| text int8 | 0.9965 / 0.9945 |  |  |  |  |  |
