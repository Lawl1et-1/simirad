## Browser preprocessing vs the Python app

Chrome 159.0.8154.110 (headless), docs/demo/decode.js + preprocess.js, against Pillow as the Python app uses it (open, EXIF transpose, convert to RGB, letterbox to 224 with Pillow's bicubic resampler, CLIP normalization in float32). **101 of 101 files give a bit-identical model input.** "Resampler exact" feeds the browser's letterbox with Python's decoded pixels, to separate the resampler from the decoder.

| group | files | decoder | decoded pixels identical | max pixel diff | 224 px input identical | model input bit-exact | resampler exact (same decode) |
|---|---|---|---|---|---|---|---|
| IU X-Ray PNG (RGB) | 12 | png | 12/12 | 0 | 12/12 | 12/12 | 12/12 |
| NIH PNG (grey) | 12 | png | 12/12 | 0 | 12/12 | 12/12 | 12/12 |
| NIH PNG (RGBA) | 12 | png | 12/12 | 0 | 12/12 | 12/12 | 12/12 |
| Kermany JPEG (grey) | 12 | browser | 12/12 | 0 | 12/12 | 12/12 | 12/12 |
| Kermany JPEG (grey, ICC profile) | 12 | browser | 12/12 | 0 | 12/12 | 12/12 | 12/12 |
| Kermany JPEG (colour) | 12 | browser | 12/12 | 0 | 12/12 | 12/12 | 12/12 |
| Demo examples (PNG) | 5 | png | 5/5 | 0 | 5/5 | 5/5 | 5/5 |
| Synthetic: 16-bit grey (x257) | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 16-bit grey (12-bit range) | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 16-bit RGB | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 16-bit grey+alpha | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 8-bit grey+alpha | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 8-bit RGBA, varying alpha | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 1-bit grey | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 2-bit grey | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 4-bit grey, interlaced | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: palette 8-bit | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: palette 4-bit | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: palette 4-bit, interlaced | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: RGB 8-bit, interlaced | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: 16-bit grey, interlaced | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: PNG with EXIF orientation 6 | 1 | png | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: JPEG grey q90 | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: JPEG colour 4:2:0 q90 | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: JPEG colour 4:4:4 q95 | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: JPEG colour progressive | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: JPEG with EXIF orientation 6 | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: WebP lossy colour | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: WebP lossless grey | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: BMP grey | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
| Synthetic: GIF grey | 1 | browser | 1/1 | 0 | 1/1 | 1/1 | 1/1 |
