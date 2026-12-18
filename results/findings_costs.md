## Cost of each encoder

One image, preprocessing included, median of 5-10 runs after 2 warm-up runs. CPU: Intel64 Family 6 Model 165 Stepping 2, GenuineIntel (4 threads); GPU: NVIDIA GeForce GTX 1660 Ti with Max-Q Design. The ONNX files were written to a scratch folder and checked with ONNX Runtime on CPU; nothing was ported to the browser demo.

| encoder | input | embedding | parameters | fp32 weights | CPU, 1 image | GPU, 1 image | ONNX export | ONNX file | ONNX Runtime CPU | classifier head |
|---|---|---|---|---|---|---|---|---|---|---|
| biomedclip | 224 px | 512 | 86.2 M | 345 MB | 234 ms | 27 ms | yes (cosine to PyTorch 1.000000) | 345 MB | 183 ms | 135,954 parameters |
| raddino | 518 px | 768 | 86.6 M | 346 MB | 1886 ms | 159 ms | yes (cosine to PyTorch 1.000000) | 347 MB | 1824 ms | 201,490 parameters |
| xrv_chex | 224 px | 1024 | 7.0 M | 28 MB | 96 ms | 23 ms | yes (cosine to PyTorch 1.000000) | 28 MB | 48 ms | 267,026 parameters |
