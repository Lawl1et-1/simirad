## Text search in Chrome vs the Python app

Tokenizer (docs/demo/tokenizer.js): **identical token ids for 702 of 703 strings** (finding prompts, IU X-Ray report sentences, edge cases with accents, ligatures, HTML entities, control characters, CJK, emoji and over-long text, and random strings). The 1 difference(s) come from ftfy's repair of mis-decoded UTF-8 ("mojibake"), which is not ported: it only changes text that was decoded with the wrong character set.

Text model (text_f16, onnxruntime-web 1.31.1, one WebAssembly thread) on 120 queries, JS tokenizer ids, vs PyTorch; retrieval in the public archive.

| model | backend | queries | cosine mean | cosine min | same top-1 | top-10 overlap | ms / query | model load s |
|---|---|---|---|---|---|---|---|---|
| text_f16 | wasm | 120 | 1.000000 | 0.999999 | 1.000 | 1.000 | 3156 | 16.9 |
