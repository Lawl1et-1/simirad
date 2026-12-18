## image_f16 in Chrome (onnxruntime-web 1.31.1) vs PyTorch

Validation images (10 per source), decoded and preprocessed by docs/demo, one WebAssembly thread (as on GitHub Pages). Retrieval and guard: public archive, current Python guard.

| backend | images | n | cosine mean | cosine min | cell cosine | same top-1 | top-10 overlap | same guard decision | ms / image | model load s |
|---|---|---|---|---|---|---|---|---|---|---|
| wasm | ALL | 50 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 | 1271 | 11.1 |
| wasm | iu_xray | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| wasm | nih_cxr14 | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| wasm | kermany | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| wasm | montgomery | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| wasm | shenzhen | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| webgpu | ALL | 50 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 | 507 | 3.2 |
| webgpu | iu_xray | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| webgpu | nih_cxr14 | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| webgpu | kermany | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| webgpu | montgomery | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
| webgpu | shenzhen | 10 | 1.000000 | 1.000000 | 1.000000 | 1.000 | 1.000 | 1.000 |  |  |
