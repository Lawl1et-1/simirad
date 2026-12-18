# SimiRad handover (2026-12-18)

## Goal

Put the SimiRad demo online **for free**, usable from the project page https://lawl1et-1.github.io/simirad/.

Hugging Face refuses Gradio and Docker Spaces on free accounts. Creating `Lawl1et-1/simirad` (SDK gradio,
`cpu-basic`) returned **HTTP 402 Payment Required** at `POST https://huggingface.co/api/repos/create`, with this
message in the `X-Error-Message` header and the JSON body: "Static Spaces are free for everyone, but hosting Gradio
and Docker Spaces on free cpu-basic requires a PRO subscription." The user decided: **no paid option**. Build a
**fully client-side demo** (ONNX Runtime Web) on GitHub Pages, with large files served from the public Hugging Face
dataset repo `Lawl1et-1/simirad-archive` (created, still empty).

## User requirements (all still apply)

1. **Precision first** (before size and speed). No standard (dynamic) int8 quantization. Start from fp32; try fp16
   weights or weight-only quantization only if size is a problem, and keep the smallest variant that passes.
   - Validate against PyTorch on held-out images from **every source**. Report embedding cosine mean/min, same
     top-1, top-10 overlap. **Targets: cosine >= 0.999 on average, same top-1 >= 98%.** If a smaller model misses
     them, use the larger one.
   - The guard (chest X-ray check + similarity thresholds) must give the same accept/refuse decisions as Python;
     recalibrate it on the ONNX embeddings if needed.
   - Reproduce exactly the Python preprocessing (resize, crop, normalization, grayscale handling) and test it on
     the same images.
2. **Web app** in plain HTML/JS with ONNX Runtime Web (WebAssembly, WebGPU when available), same design as the
   current site. EN/FR switch and light/dark switch, **defaults English and dark**. Features: image search with
   filters and one result per patient, result cards with the report when available, guard refusal for
   non-chest-X-ray images, heatmaps, region search, text search. If a feature cannot match the Python quality, keep
   it but label it honestly, or leave it out and tell the user. Loading indicator; cache the model and index in the
   browser after the first visit.
3. **Data and hosting.** Host model and index files where CORS and size limits work (GitHub Pages or the HF dataset
   repo). Small result thumbnails. **Include IU X-Ray, NIH ChestX-ray14 and Kermany with attribution; exclude
   Montgomery and Shenzhen** (NLM terms: no sharing outside a research group). Keep the research-prototype
   disclaimer in the footer. Uploaded images never leave the browser, and the page must say so.
4. **Design: turquoise/teal accent instead of orange everywhere** (site and demo: buttons, links, highlights, focus
   rings, active EN/FR and theme switches, charts, screenshots). Text contrast >= 4.5:1 in light and dark mode;
   clearly visible focus ring. Update README and project screenshots to the new colour.
5. **Finish.** Test the live page in both languages and themes, desktop and phone widths. Compare **50 random
   queries** between the web app and the Python app and report the agreement. Update README and project page,
   commit, push, verify the live site. **Report the agreement numbers, and tell the user BEFORE publishing if they
   are below the targets.**

## Done (committed and pushed)

- Local Gradio app: polished layout, EN/FR (`?lang=fr`, `src/simirad/i18n.py`), dark/light (`?__theme=dark`),
  theme switch by postMessage from an embedding page, hosted mode (`load_hosted_service`), heatmaps (occlusion),
  region search, text search. **123 tests pass.**
- `simirad-build-space` (`src/simirad/deploy.py`) builds the public bundle at `D:/cache/simirad_bundle` (1.1 GB):
  14,579 images (IU 6,732 + NIH 3,691 + Kermany 4,156), `index/` (FAISS + metadata without local paths), its own
  guard (`results/guard_public.md`: all 6 unsupported types refused, AUROC 1.000), `regions.npy` (fp16, 731 MB),
  display JPEGs (512 px, parquet), examples, `text_search.csv`, dataset card. `deploy/space/` holds the (now unused)
  Gradio Space files, kept in case the user ever pays for PRO.
- Heatmap check for the 5 x 5 grid used on CPU: 91% of 160 held-out pairs (`results/explain_check_grid5.md`).

## In progress (committed as work in progress)

- `src/simirad/web.py`: ONNX export (`ImageTower` returns `embedding` [B,512] and `cells` [B,49,512]; `TextTower`),
  `fp16_storage()`, `weight_only_int8()` (MatMul/Gemm/Gather weights, per-channel scales), `validate_models()`,
  `compare_variants()`. Exported models are in `D:/cache/simirad_web/models/` (not in git):
  `image_fp32.onnx` 345 MB, `text_fp32.onnx` 439 MB, `vocab.txt` (PubMedBERT uncased, 28,895 tokens,
  `[PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3`), `image_int8`/`text_int8` (**rejected**), `image_w8` 90.5 MB.
- `results/web_models.md`: dynamic int8 is too lossy (image cosine 0.9976 mean, same top-1 only 65%, top-10 overlap
  0.77); ONNX fp32 is identical to PyTorch (cosine 1.0000, top-1 100%).
- `scripts/web_variants.py`: compares fp32 / fp16-storage / weight-only int8 against the Python app's model on
  validation images of all 5 sources. **It was stopped before finishing: no result yet.**
- `docs/demo/preprocess.js`: port of Pillow's 8-bit fixed-point bicubic resampler + Python round-half-to-even +
  float32 CLIP normalization. **Written, not tested yet.**
- `deploy/site_draft/index.html`: the redesigned project page (sticky nav, EN/FR, dark/light, defaults EN + dark,
  persisted in localStorage). It still uses the **orange** accent and an iframe to the non-existent HF Space: adapt
  it to the client-side app and teal before moving it back to `docs/index.html`.
- `deploy/site_draft/readme_data_hf_space.patch`: README/DATA.md wording written for the HF Space (not applied;
  reuse the licence and public-subset parts).

## Next steps, in order

1. **Pick the image model.** Run `scripts/web_variants.py` (about 10 min). Keep the smallest variant that reaches
   cosine >= 0.999 mean and same top-1 >= 98% on **validation** images (expected: fp16 storage, 172 MB; fallback
   fp32, 345 MB). Same for the text model. Weight-only int8 for the text model must also quantize the embedding
   table (already supported; re-run `weight_only_int8`).
2. **Preprocessing parity.** In Playwright (real Chrome, `channel="chrome"`), compare `preprocess.js` with Python
   (`simirad.web.preprocess`) pixel for pixel on IU PNGs, NIH PNGs (some RGBA), Kermany JPEGs, a 16-bit PNG and the
   dermoscopy PNG. Decide PNG decoding (exact samples: a JS PNG decoder such as UPNG.js, or
   `createImageBitmap(blob, {colorSpaceConversion: "none", premultiplyAlpha: "none"})`). Note: Python app uploads go
   through Gradio, which converts to RGB.
3. **ONNX in the browser** with onnxruntime-web **1.31.1** (jsDelivr `dist/ort.min.js` or `ort.webgpu.min.js` and its
   `.wasm` files); compare browser embeddings with PyTorch on the same images.
4. **Guard.** Recompute validation embeddings with the chosen ONNX model, recalibrate (same logic as
   `calibrate.calibrate_guard`), and check identical accept/refuse decisions vs Python on validation and on the 6
   unsupported-type sets.
5. **Web assets** (extend `web.py`, output `D:/cache/simirad_web/`): archive embeddings in **fp32** (fp16 rounding
   can flip near-ties), columnar `meta.json`, report shards, thumbnails (~256 px JPEG), the exact 224 px letterboxed
   store images as PNG (for exact result-side heatmaps, fetched on demand), region features (compress, e.g. PCA to D
   dims in fp16; choose D by agreement with the full features and label honestly), prompt embeddings, original
   example files, `manifest.json` (thresholds, sizes), `strings.json` generated from `i18n.py`.
6. **Web app** in `docs/` (ES modules): ORT session (WebGPU, else WASM), Cache Storage for model and index with a
   progress bar, search + guard + one result per patient + filters + reports first, cards, heatmaps (5 x 5 occlusion,
   first 3 cards), region search, text search (JS WordPiece tokenizer for PubMedBERT uncased; check ids against
   Python), "your images never leave your browser" notice, disclaimer footer, EN/FR + dark/light.
7. **Teal accent.** Suggested shades: light mode `#0f766e` (5.5:1 on white; white text on it 5.5:1), dark mode
   `#2dd4bf`/`#5eead4` on `#0f1115`, buttons with dark text `#042f2e`; focus ring teal-700 (light) / teal-300 (dark).
   Apply to the site, the demo, the Gradio app (`gr.themes.Default(primary_hue="teal")`), README charts
   (`results/guard_scores.png`, `results/qualitative.png` if they use orange) and all screenshots.
8. **Agreement test, locally** (serve `docs/` + assets with a local static server): 50 random held-out test queries,
   web app vs Python app: same accept/refuse, same top-1, top-5/top-10 overlap, mean |score difference|, embedding
   cosine. **If below targets, stop and tell the user before publishing.**
9. **Upload** assets to `Lawl1et-1/simirad-archive` (`HfApi().upload_large_folder(..., repo_type="dataset")`) and check
   CORS: `curl -I -H "Origin: https://lawl1et-1.github.io" https://huggingface.co/datasets/Lawl1et-1/simirad-archive/resolve/main/manifest.json`.
10. **Publish**: update README, DATA.md and `docs/index.html` (from the draft), new teal screenshots, commit, push,
    and verify the live page in both languages and themes, desktop and phone width. Report the numbers.

## Key decisions

- Free client-side demo on GitHub Pages; **no paid option**.
- **No dynamic int8** quantization. Targets: **cosine >= 0.999, same top-1 >= 98%**; model chosen on validation
  images, agreement reported on test queries.
- **Teal accent** instead of orange, contrast >= 4.5:1 in both modes.
- Archive: **IU X-Ray, NIH ChestX-ray14, Kermany** (14,579 images, with attribution). **Montgomery and Shenzhen
  excluded** from anything public.
- Defaults: **English and dark**; EN/FR and dark/light switches, remembered between visits.
- Reports are shown as written (English), also in the French UI.

## Paths and commands

| What | Where / command |
|---|---|
| Repo | `D:\rayanportfolio\simirad` (branch `main`, GitHub `Lawl1et-1/simirad`, Pages from `main /docs`) |
| Tests | `.venv\Scripts\python -m pytest -q` (123 passing) |
| Local app | `.venv\Scripts\simirad-app`, then `http://127.0.0.1:7860/?lang=fr&__theme=dark` |
| App screenshots | `.venv\Scripts\python scripts\screenshots.py --serve --query <png> --params "lang=en&__theme=dark"` |
| Public bundle | `.venv\Scripts\simirad-build-space` -> `D:\cache\simirad_bundle` |
| ONNX export / check | `.venv\Scripts\python -m simirad.web --step export` / `--step validate` |
| Variant comparison | `.venv\Scripts\python scripts\web_variants.py` -> `D:\cache\tmp\variants.csv` |
| Hugging Face login | stored in `D:\cache\huggingface\token` (OAuth, write access, expires 2027-01-17) |

## Known problems

- The environment variable `HF_TOKEN` holds an **old read-only token** that overrides the login. Run Hugging Face
  writes with it unset, e.g. in Git Bash: `env -u HF_TOKEN HF_HOME=D:/cache/huggingface .venv/Scripts/python ...`.
- C: is nearly full: keep every cache and download on `D:\cache` and pass `HF_HOME`, `TORCH_HOME`, `TMP`,
  `UV_CACHE_DIR` explicitly (the app's environment is stale). Install packages with the system Python's uv:
  `python -m uv pip install --python .venv/Scripts/python.exe <pkg>`.
- Full region features are 731 MB: too large for a browser; they need compression plus an agreement check.
- Heatmaps need about 100 forward passes: fine with WebGPU, slow in single-thread WebAssembly (GitHub Pages cannot
  send COOP/COEP headers for threads without a service-worker workaround).
- Browser and Pillow JPEG decoding may differ slightly: test before claiming exact parity.
- With Gradio, Playwright must wait for `load` (not `networkidle`): `gr.State` keeps a heartbeat open.
- Never add AI/assistant attribution to commits or files; commits are authored as Lawl1et-1 (repo-local config).

## Resume prompt

> Continue the SimiRad client-side demo in D:\rayanportfolio\simirad. Read docs/HANDOVER.md first and follow
> "Next steps" in order, starting with step 1 (model variant comparison). All requirements in the handover still
> apply, including the precision targets and telling me before publishing if the agreement is below them.
