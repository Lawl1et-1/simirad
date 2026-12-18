# SimiRad handover (2026-12-18, fourth session)

## Goal

Put the SimiRad demo online **for free**, usable from the project page https://lawl1et-1.github.io/simirad/.
Hugging Face refuses Gradio/Docker Spaces on free accounts (HTTP 402), and the user chose **no paid option**, so the
demo is **fully client-side**: plain HTML/JS on GitHub Pages, models run by onnxruntime-web, large files served from
the public dataset repo `Lawl1et-1/simirad-archive` (folder `web/`).

## State: done

| Step | Result | Report |
|---|---|---|
| 1. Models | image **fp16 storage** (173 MB) and text **fp16 storage** (220 MB): cosine 1.0000, same top-1 100% vs PyTorch. Weight-only int8 rejected (image top-1 96%, text 94% on 328 queries); dynamic int8 rejected (65%). | `results/web_models.md`, `results/web_text_variants.md` |
| 2. Preprocessing | `docs/demo/decode.js` (own PNG decoder with Pillow's mode conversions) + `preprocess.js` (Pillow bicubic, float32 normalization): **101/101 files bit-identical model input** in Chrome, incl. JPEG/WebP/GIF/BMP via the browser decoder. | `results/web_preprocess.md` |
| 3. ONNX in Chrome | onnxruntime-web **1.31.1**, WASM and WebGPU: embedding and cell cosine 1.000000, same top-1 and guard decision 100% (50 validation images, 5 sources). WASM ~1.3 s/image (1 thread), WebGPU ~0.5 s. | `results/web_browser_models.md` |
| 4. Guard | recalibrated on ONNX embeddings, thresholds lowered by 1e-5: same decision as Python on **7,750/7,751** images; the one difference is the IU threshold-defining image, where Python's own answer depends on float32 rounding (filtered vs unfiltered FAISS). | `results/web_guard.md`, `D:/cache/simirad_web/guard_web.json` |
| Tokenizer | `docs/demo/tokenizer.js` (+ `text_tables.json` from `web.text_tables`): identical ids for 702/703 strings (ftfy mojibake repair not ported). Text model in Chrome: same top-1 120/120. | `results/web_text.md` |
| 5. Assets | `simirad-build-web --step assets` -> `D:/cache/simirad_web/upload/web/` (manifest, models, fp32 embeddings, meta.json, report shards, 256 px thumbs, exact 224 px squares, prompts, examples). | |
| Regions | PCA to 128 dims, **float16** (183 MB, loaded on the first region search): top result = full features in 300/300 validation searches, whole list 297/300; real page vs Python app on the 50 agreement queries: top-1 50/50, list 48/50. int8 plateaus at 97.7% (rounding of near-ties). | `results/web_regions.md` |
| 6. Web app | `docs/demo/` (index.html, app.css, app.js, engine.js, worker.js, decode.js, preprocess.js, tokenizer.js, ui.json, text_tables.json). Model in a Web Worker; Cache Storage for model/index; WebGPU self-test against a reference embedding (falls back to WASM). EN/FR + dark/light, defaults EN + dark, shared with the project page via localStorage/postMessage. DICOM left to the local app. | |
| 7. Teal | site, demo, Gradio app (`app.THEME`, teal-500), region box colour; contrast check `scripts/contrast.py` (24/24 pairs pass). New screenshots from the browser demo (`scripts/web_screenshots.py`). | |
| 8. Agreement | 50 random held-out queries, real page vs Python app: **50/50 same decision, same top-1, same top-5 list (order too)**, top-10 overlap 1.000, on WASM and WebGPU. | `results/web_agreement.md` |
| 9-10. Publish | assets in `Lawl1et-1/simirad-archive` (`web/`, 1.1 GB; CORS: the Hub echoes the origin, the CDN sends `*`); site pushed; live check (`scripts/web_live_check.py --url https://lawl1et-1.github.io/simirad/demo/`): ready in ~28 s on a first visit, ~4.5 s from the browser cache, image/guard/region/text searches OK, no console or HTTP errors; project page iframe follows EN/FR and dark/light; WASM path OK. | |

## Review fixes and keyword search (third and fourth sessions)

| Item | Result | Report |
|---|---|---|
| Review fixes | Gradio button contrast 5.47:1 (`scripts/contrast.py`, 32 pairs), theme button named at phone width, French number typography (0,912; 14 579), DermaMNIST credit, guard agreement stated as 7,750/7,751, WebGPU errors fall back to WebAssembly, image-variant table published. | `results/web_variants.md` |
| A. Keyword search | `keyword.py` + `vocab.py`: findings matched on NIH/Kermany/TB labels, IU MeSH tags and report sentences; negation, uncertainty ("possible") and history handled; synonyms EN/FR; all / any / without; "Why it matched" on every card; counts per source; with an image, matches ranked by similarity. The BiomedCLIP text search is an opt-in fallback. Report rules checked on held-out IU sentences (one annotator, not independent): round 2, 90/90 negations, 79/80 matches right. | `results/keyword_search.md` |
| A. Browser | `docs/demo/keyword.js` + `keywords.json` (0.8 MB, built by `simirad-build-web --step keywords`): same exams, tiers and summary as the Python app on 74 queries; uploaded to the dataset repo; live check OK (pneumonia: 3,254 matches). | `results/web_keywords.md` |
| A. Docs | README (keyword search section, old text search kept as the reason for the change), DATA.md (labels behind keyword search), project page text and screenshots. | |

## Paths and commands

| What | Where / command |
|---|---|
| Repo | `D:\rayanportfolio\simirad` (branch `main`, GitHub `Lawl1et-1/simirad`, Pages from `main /docs`) |
| Tests | `.venv\Scripts\python -m pytest -q` |
| Build steps | `simirad-build-web --step export / validate / guard / assets / regions / ui / upload` |
| Browser checks | `python -m simirad.webtest parity / models / tokenizer` (Playwright, real Chrome) |
| Agreement | `src/simirad/webtest.py: run_agreement`, report `scripts/web_agreement_report.py` |
| Local demo | serve `docs/` and the assets folder (see `webtest.StaticServer`), open `/demo/?assets=/assets/` |
| Screenshots | `python scripts/web_screenshots.py` |
| Hugging Face login | `D:\cache\huggingface\token` (OAuth, write access, expires 2027-01-17) |

## Known problems / notes

- The environment variable `HF_TOKEN` holds an **old read-only token** that overrides the login: run uploads with it
  unset (`env -u HF_TOKEN HF_HOME=D:/cache/huggingface ...`).
- C: is nearly full: keep caches on `D:\cache` (`HF_HOME`, `TORCH_HOME`, `TMP`).
- Region features cannot be exact in a browser at a reasonable size (full features: 731 MB); byte-range re-ranking
  from Hugging Face works (206, CORS) but 50 ranges took ~8 s, too slow per search. The demo labels the compression.
- Heatmaps: ~100 model passes (about 50 s with WebGPU on this laptop, 1-3 min on one WASM thread). GitHub Pages cannot
  send COOP/COEP headers, so WASM runs single-threaded.
- Never add AI/assistant attribution to commits or files; commits are authored as Lawl1et-1 (repo-local config).

## Part B (finding-based retrieval): in progress

Plan agreed with the user: survey chest X-ray encoders (licence and size first, everything on D:), embed the archive,
train a multi-label finding classifier and a projection head on the archive (train) splits with validation-based
selection (test queries untouched), report P@10 / mAP / nDCG per finding with patient-clustered bootstrap CIs, before
and after, cross-institution, 5 random qualitative examples incl. a pneumonia query; show "predicted findings (model
estimate, not a diagnosis)" and offer "match predicted findings" with a fallback to visual similarity; switch defaults
only if the gain is clear and the guard still works; check ONNX size/accuracy before any browser port; MIMIC-CXR loader
behind a config flag, nothing downloaded.

## Possible next steps (not started)

- Multi-threaded WebAssembly (4-8x faster heatmaps without WebGPU) would need cross-origin isolation, which GitHub
  Pages cannot send; a service-worker workaround (COOP/COEP added client-side) is possible but adds a reload on the
  first visit.
- The region features are the largest on-demand download (183 MB); a smaller exact format would need a better
  quantizer than per-component int8 (see results/web_regions.md).
