"""Browser checks for the client-side demo, in real Chrome (Playwright, channel="chrome").

    python -m simirad.webtest parity     docs/demo decoding + preprocessing vs Pillow/Python -> results/web_preprocess.md

StaticServer serves local folders under URL prefixes (with the MIME types and CORS header a browser needs), so the
same pages can be tested against local assets before anything is uploaded.
"""

from __future__ import annotations

import argparse
import glob
import io
import random
import re
import shutil
import struct
import threading
import urllib.parse
import zlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"

MIME = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
        ".json": "application/json", ".html": "text/html; charset=utf-8", ".css": "text/css",
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif",
        ".bmp": "image/bmp", ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8", ".md": "text/plain",
        ".onnx": "application/octet-stream", ".bin": "application/octet-stream", "": "application/octet-stream"}


class _Handler(SimpleHTTPRequestHandler):
    extensions_map = MIME
    roots: dict[str, Path] = {}

    def translate_path(self, path):
        path = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
        for prefix in sorted(self.roots, key=len, reverse=True):
            if prefix == "" or path == prefix or path.startswith(prefix + "/"):
                return str(self.roots[prefix] / path[len(prefix):].lstrip("/"))
        return str(REPO / "__missing__")

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):     # the browser closing a connection is not an error
        import sys

        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


class StaticServer:
    """`with StaticServer({"": DOCS, "/assets": build_dir}) as s: s.url` -> http://127.0.0.1:<port>"""

    def __init__(self, roots: dict[str, Path | str], port: int = 0):
        norm = {("/" + k.strip("/")) if k.strip("/") else "": Path(v) for k, v in roots.items()}
        handler = type("H", (_Handler,), {"roots": norm})
        self.httpd = _QuietServer(("127.0.0.1", port), partial(handler))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def launch_chrome(p, webgpu: bool = False):
    args = ["--enable-unsafe-webgpu"] if webgpu else []
    return p.chromium.launch(channel="chrome", headless=True, args=args)


# ---------------------------------------------------------------------------------------------- parity test cases

ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def png_bytes(arr: np.ndarray, color: int, depth: int, interlace: bool = False, palette: bytes | None = None) -> bytes:
    """Minimal PNG writer (filter 0) for what Pillow cannot write: 2/4-bit grey, 16-bit grey+alpha, Adam7."""
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    a = arr.reshape(arr.shape[0], arr.shape[1], ch)

    def rows(sub):
        out = bytearray()
        for r in sub:
            if depth == 16:
                data = r.astype(">u2").tobytes()
            elif depth == 8:
                data = r.astype(np.uint8).tobytes()
            else:
                bits = np.unpackbits(r.astype(np.uint8).reshape(-1, 1), axis=1)[:, 8 - depth:].reshape(-1)
                data = np.packbits(bits).tobytes()
            out += b"\x00" + data
        return bytes(out)

    raw = (b"".join(rows(a[ys::dy, xs::dx]) for xs, ys, dx, dy in ADAM7 if a[ys::dy, xs::dx].size)
           if interlace else rows(a))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    h, w = a.shape[:2]
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, int(interlace)))
            + (chunk(b"PLTE", palette) if palette else b"") + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _save(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def python_view(data: bytes) -> Image.Image:
    """What the Python app's search receives for an uploaded file (Gradio's preprocessing)."""
    im = Image.open(io.BytesIO(data))
    if im.getexif().get(274, 1) != 1:
        im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def parity_cases(cfg, per_group: int = 12) -> list[tuple[str, str, bytes]]:
    """(group, file name, bytes): real files of every public source plus synthetic PNG/JPEG/WebP variants."""
    rng = random.Random(cfg.seed)
    cases = []

    def files(pattern, keep=lambda im: True, n=per_group):
        found = []
        paths = sorted(glob.glob(pattern, recursive=True))
        rng.shuffle(paths)
        for p in paths:
            with Image.open(p) as im:
                if keep(im):
                    found.append(p)
            if len(found) >= n:
                break
        return found

    cache = cfg["cache"]
    groups = [
        ("IU X-Ray PNG (RGB)", f"{cache['iu_xray']}/images/*.png", lambda im: True),
        ("NIH PNG (grey)", f"{cache['nih_cxr14']}/images/**/*.png", lambda im: im.mode == "L"),
        ("NIH PNG (RGBA)", f"{cache['nih_cxr14']}/images/**/*.png", lambda im: im.mode == "RGBA"),
        ("Kermany JPEG (grey)", f"{cache['kermany']}/images/**/*.jpeg",
         lambda im: im.mode == "L" and "icc_profile" not in im.info),
        ("Kermany JPEG (grey, ICC profile)", f"{cache['kermany']}/images/**/*.jpeg",
         lambda im: im.mode == "L" and "icc_profile" in im.info),
        ("Kermany JPEG (colour)", f"{cache['kermany']}/images/**/*.jpeg", lambda im: im.mode == "RGB"),
    ]
    for group, pattern, keep in groups:
        for p in files(pattern, keep):
            cases.append((group, Path(p).name, Path(p).read_bytes()))
    for p in sorted(Path(cfg["web"]["bundle_dir"], "examples").glob("*.png")):
        cases.append(("Demo examples (PNG)", p.name, p.read_bytes()))

    def first(group):
        return Image.open(io.BytesIO(next(c[2] for c in cases if c[0] == group)))

    nih = first("NIH PNG (grey)").convert("L")
    iu = first("IU X-Ray PNG (RGB)").convert("RGB")
    derm = Image.open(Path(cfg["web"]["bundle_dir"], "examples", "unsupported_dermoscopy_example.png")).convert("RGB")
    g8 = np.asarray(nih)
    exif = Image.Exif()
    exif[274] = 6
    alpha = Image.linear_gradient("L").resize(nih.size)
    pal = derm.quantize(200)
    pal16 = derm.quantize(16)
    synth = [
        ("16-bit grey (x257)", "grey16.png", png_bytes((g8.astype(np.uint16) * 257), 0, 16)),
        ("16-bit grey (12-bit range)", "grey12.png", png_bytes((g8.astype(np.uint16) * 16), 0, 16)),
        ("16-bit RGB", "rgb16.png", png_bytes((np.asarray(iu).astype(np.uint16) << 8) | (np.asarray(iu) ^ 0x5A), 2, 16)),
        ("16-bit grey+alpha", "la16.png",
         png_bytes(np.stack([g8.astype(np.uint16) * 257, np.asarray(alpha, np.uint16) * 257], -1), 4, 16)),
        ("8-bit grey+alpha", "la8.png", _save(Image.merge("LA", (nih, alpha)), "PNG")),
        ("8-bit RGBA, varying alpha", "rgba8.png", _save(Image.merge("RGBA", (*derm.split(), alpha.resize(derm.size))), "PNG")),
        ("1-bit grey", "grey1.png", _save(nih.convert("1"), "PNG")),
        ("2-bit grey", "grey2.png", png_bytes(g8 >> 6, 0, 2)),
        ("4-bit grey, interlaced", "grey4i.png", png_bytes(g8 >> 4, 0, 4, interlace=True)),
        ("palette 8-bit", "pal8.png", _save(pal, "PNG")),
        ("palette 4-bit", "pal4.png", _save(pal16, "PNG")),
        ("palette 4-bit, interlaced", "pal4i.png",
         png_bytes(np.asarray(pal16), 3, 4, interlace=True, palette=bytes(pal16.getpalette()[:48]))),
        ("RGB 8-bit, interlaced", "rgb8i.png", png_bytes(np.asarray(iu), 2, 8, interlace=True)),
        ("16-bit grey, interlaced", "grey16i.png", png_bytes(g8.astype(np.uint16) * 16, 0, 16, interlace=True)),
        ("PNG with EXIF orientation 6", "exif6.png", _save(iu, "PNG", exif=exif)),
        ("JPEG grey q90", "grey.jpg", _save(nih, "JPEG", quality=90)),
        ("JPEG colour 4:2:0 q90", "c420.jpg", _save(derm, "JPEG", quality=90)),
        ("JPEG colour 4:4:4 q95", "c444.jpg", _save(derm, "JPEG", quality=95, subsampling=0)),
        ("JPEG colour progressive", "cprog.jpg", _save(derm, "JPEG", quality=90, progressive=True)),
        ("JPEG with EXIF orientation 6", "exif6.jpg", _save(iu, "JPEG", quality=90, exif=exif)),
        ("WebP lossy colour", "c.webp", _save(derm, "WEBP", quality=90)),
        ("WebP lossless grey", "g.webp", _save(nih, "WEBP", lossless=True)),
        ("BMP grey", "g.bmp", _save(nih, "BMP")),
        ("GIF grey", "g.gif", _save(nih, "GIF")),
    ]
    cases += [("Synthetic: " + g, n, b) for g, n, b in synth]
    return cases


PARITY_JS = """
async (c) => {
  const { decodeImage } = await import('/demo/decode.js');
  const pre = await import('/demo/preprocess.js');
  const get = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer());
  const cmp = (a, b) => {
    if (!b || a.length !== b.length) return { equal: false, max: 255, frac: 1 };
    let max = 0, n = 0;
    for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (d) { n++; if (d > max) max = d; } }
    return { equal: n === 0, max, frac: n / a.length };
  };
  const bitDiff = (a, b) => { let n = 0; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++; return n; };
  const r = { name: c.name };
  try {
    const blob = new Blob([await get('/parity/files/' + c.name)]);
    let t = performance.now();
    const d = await decodeImage(blob);
    r.decode_ms = performance.now() - t;
    r.decoder = d.decoder;
    const refRgb = await get('/parity/ref/' + c.name + '.rgb');
    const dec = d.width === c.w && d.height === c.h ? cmp(d.rgb, refRgb) : { equal: false, max: 255, frac: 1 };
    r.dec_equal = dec.equal; r.dec_max = dec.max; r.dec_frac = dec.frac;
    t = performance.now();
    const sq = pre.letterbox(d.rgb, d.width, d.height);
    r.resize_ms = performance.now() - t;
    const refSq = await get('/parity/ref/' + c.name + '.sq');
    const s = cmp(sq, refSq);
    r.sq_equal = s.equal; r.sq_max = s.max; r.sq_frac = s.frac;
    r.resampler_exact = cmp(pre.letterbox(refRgb, c.w, c.h), refSq).equal;
    const refX = new Uint32Array((await get('/parity/ref/' + c.name + '.f32')).buffer);
    r.f32_bit_exact = bitDiff(new Uint32Array(pre.normalize(sq).buffer), refX) === 0;
    r.normalize_exact = bitDiff(new Uint32Array(pre.normalize(refSq).buffer), refX) === 0;
  } catch (e) { r.error = String((e && e.stack) || e); }
  return r;
}
"""


def run_parity(cfg, work: Path | None = None) -> tuple[pd.DataFrame, str]:
    from playwright.sync_api import sync_playwright

    from .data import letterbox
    from .web import preprocess

    work = Path(work or Path(cfg["cache"]["tmp"]) / "parity")
    shutil.rmtree(work, ignore_errors=True)
    (work / "files").mkdir(parents=True)
    (work / "ref").mkdir()
    (work / "index.html").write_text("<!doctype html><meta charset=utf-8><title>parity</title>", encoding="utf-8")
    meta = []
    for group, name, data in parity_cases(cfg):
        name = f"{len(meta):03d}_{name}"
        (work / "files" / name).write_bytes(data)
        im = python_view(data)
        (work / "ref" / f"{name}.rgb").write_bytes(np.asarray(im, np.uint8).tobytes())
        (work / "ref" / f"{name}.sq").write_bytes(np.asarray(letterbox(im, 224), np.uint8).tobytes())
        (work / "ref" / f"{name}.f32").write_bytes(preprocess(im).astype(np.float32).tobytes())
        meta.append({"group": group, "name": name, "w": im.size[0], "h": im.size[1], "bytes": len(data)})
    rows = []
    with StaticServer({"": DOCS, "/parity": work}) as srv, sync_playwright() as p:
        browser = launch_chrome(p)
        page = browser.new_page()
        page.goto(srv.url + "/parity/index.html")
        version = browser.version
        for m in meta:
            r = page.evaluate(PARITY_JS, m)
            rows.append({**m, **r})
            if r.get("error"):
                print("[parity]", m["name"], r["error"][:300])
        browser.close()
    t = pd.DataFrame(rows)
    return t, parity_markdown(t, version)


def parity_markdown(t: pd.DataFrame, version: str) -> str:
    from .evaluate import to_markdown

    def frac(s):
        return f"{int(s.sum())}/{len(s)}"

    g = t.groupby("group", sort=False)
    table = pd.DataFrame({
        "files": g.size(),
        "decoder": g["decoder"].agg(lambda s: ", ".join(sorted(set(s.dropna())))),
        "decoded pixels identical": g["dec_equal"].agg(frac),
        "max pixel diff": g["dec_max"].max(),
        "224 px input identical": g["sq_equal"].agg(frac),
        "model input bit-exact": g["f32_bit_exact"].agg(frac),
        "resampler exact (same decode)": g["resampler_exact"].agg(frac),
    }).reset_index()
    n, exact = len(t), int(t["f32_bit_exact"].sum())
    return ("## Browser preprocessing vs the Python app\n\n"
            f"Chrome {version} (headless), docs/demo/decode.js + preprocess.js, against Pillow as the Python app uses "
            "it (open, EXIF transpose, convert to RGB, letterbox to 224 with Pillow's bicubic resampler, CLIP "
            f"normalization in float32). **{exact} of {n} files give a bit-identical model input.** "
            "\"Resampler exact\" feeds the browser's letterbox with Python's decoded pixels, to separate the resampler "
            "from the decoder.\n\n" + to_markdown(table) + "\n")


# ------------------------------------------------------------------------------------- image model in the browser

ORT_VERSION = "1.31.1"
ORT_CDN = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"

INIT_JS = """
async ({cdn, model, backend}) => {
  if (backend === 'webgpu' && !(navigator.gpu && await navigator.gpu.requestAdapter())) return { error: 'no WebGPU adapter' };
  const ort = await import(cdn + (backend === 'webgpu' ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'));
  ort.env.wasm.wasmPaths = cdn;
  ort.env.wasm.numThreads = 1;                       // GitHub Pages is not cross-origin isolated: one thread
  window.ort = ort;
  window.dec = await import('/demo/decode.js');
  window.pre = await import('/demo/preprocess.js');
  const t = performance.now();
  const buf = await (await fetch(model)).arrayBuffer();
  window.session = await ort.InferenceSession.create(buf, { executionProviders: [backend] });
  return { load_s: (performance.now() - t) / 1000, isolated: self.crossOriginIsolated };
}
"""

RUN_JS = """
async (name) => {
  const d = await dec.decodeImage(await (await fetch('/parity/files/' + name)).blob());
  const x = pre.pixels(d.rgb, d.width, d.height);
  const t = performance.now();
  const r = await session.run({ pixels: new ort.Tensor('float32', x, [1, 3, 224, 224]) });
  const ms = performance.now() - t;
  const ref = new Float32Array(await (await fetch('/parity/ref/' + name + '.cells')).arrayBuffer());
  const c = r.cells.data, D = 512;
  let sum = 0;
  for (let k = 0; k < 49; k++) {
    let ab = 0, aa = 0, bb = 0;
    for (let j = 0; j < D; j++) { const a = c[k * D + j], b = ref[k * D + j]; ab += a * b; aa += a * a; bb += b * b; }
    sum += ab / Math.sqrt(aa * bb);
  }
  return { ms, embedding: Array.from(r.embedding.data), cell_cos: sum / 49 };
}
"""


def run_browser_models(cfg, model: str = "image_f16", backends=("wasm", "webgpu"), per_source: int = 10):
    """The image model in Chrome (onnxruntime-web) vs the Python app's PyTorch encoder, on validation images of every
    source: embedding and cell cosine, same top-1 / top-10 overlap in the public archive, same guard decision."""
    from playwright.sync_api import sync_playwright

    from .data import StoreDataset
    from .embed import get_encoder
    from .guard import GUARD_FILE, Guard, knn_type_scores
    from .index import SimiIndex
    from .region import cell_features

    work = Path(cfg["cache"]["tmp"]) / "browser_models"
    shutil.rmtree(work, ignore_errors=True)
    (work / "files").mkdir(parents=True)
    (work / "ref").mkdir()
    (work / "index.html").write_text("<!doctype html><meta charset=utf-8><title>models</title>", encoding="utf-8")
    rng = np.random.default_rng(cfg.seed)
    images, sources, names = [], [], []
    for src in ["iu_xray", "nih_cxr14", "kermany", "montgomery", "shenzhen"]:
        val = StoreDataset(cfg.path("store_dir"), src, "val")
        for i in rng.choice(len(val), min(per_source, len(val)), replace=False):
            im = Image.fromarray(val.get_array(int(i)))
            names.append(f"{src}_{int(i)}.png")
            im.save(work / "files" / names[-1])
            images.append(im)
            sources.append(src)
    sources = np.array(sources)
    enc = get_encoder("biomedclip", cfg)
    ref = enc.encode(images)
    with __import__("torch").no_grad():
        cells = np.concatenate([cell_features(enc, images[s:s + 16]) for s in range(0, len(images), 16)])
    for name, c in zip(names, cells):
        (work / "ref" / f"{name}.cells").write_bytes(c.astype(np.float32).tobytes())
    bundle = Path(cfg["web"]["bundle_dir"])
    index = SimiIndex.load(bundle / "index")
    guard = Guard.load(bundle / "index" / GUARD_FILE)
    ref_top = index.search_raw(ref, 10)[1]
    ref_ok = knn_type_scores(index, ref, guard.k) >= guard.type_threshold
    rows, embeddings = [], {}
    build = Path(cfg["web"]["build_dir"])
    with StaticServer({"": DOCS, "/parity": work, "/assets": build}) as srv, sync_playwright() as p:
        for backend in backends:
            browser = launch_chrome(p, webgpu=backend == "webgpu")
            page = browser.new_page()
            page.goto(srv.url + "/parity/index.html")
            info = page.evaluate(INIT_JS, {"cdn": ORT_CDN, "model": f"/assets/models/{model}.onnx", "backend": backend})
            if info.get("error"):
                rows.append({"backend": backend, "images": info["error"]})
                browser.close()
                continue
            res = [page.evaluate(RUN_JS, n) for n in names]
            browser.close()
            e = np.array([r["embedding"] for r in res], np.float32)
            embeddings[backend] = e
            cos = (e * ref).sum(1) / np.linalg.norm(e, axis=1)
            top = index.search_raw(e, 10)[1]
            ok = knn_type_scores(index, e, guard.k) >= guard.type_threshold
            ms = np.array([r["ms"] for r in res])
            for src in [None, *dict.fromkeys(sources)]:
                m = np.ones(len(names), bool) if src is None else sources == src
                rows.append({"backend": backend, "images": src or "ALL", "n": int(m.sum()),
                             "cosine mean": f"{cos[m].mean():.6f}", "cosine min": f"{cos[m].min():.6f}",
                             "cell cosine": f"{np.mean([r['cell_cos'] for r, k in zip(res, m) if k]):.6f}",
                             "same top-1": f"{np.mean(top[m, 0] == ref_top[m, 0]):.3f}",
                             "top-10 overlap": f"{np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top[m], ref_top[m])]):.3f}",
                             "same guard decision": f"{np.mean(ok[m] == ref_ok[m]):.3f}",
                             "ms / image": f"{np.median(ms[1:] if len(ms) > 1 else ms):.0f}" if src is None else "",
                             "model load s": f"{info['load_s']:.1f}" if src is None else ""})
    return pd.DataFrame(rows).fillna(""), embeddings


# ------------------------------------------------------------------------------------------------------ tokenizer

TOKEN_EDGE = [
    "", " ", "Pleural effusion", "  pleural   effusion  ", "NORMAL", "No Finding", "normal", "no findings",
    "cardiomégalie", "épanchement pleural droit", "Ödem", "naïve", "Crème brûlée", "\ufb01brosis", "\ufb02uid",
    "\uff23\uff38\uff32", "\u201ccurly\u201d \u2018quotes\u2019", "x-ray of chest", "CXR shows effusion", "a radiograph",
    "film", "filmy opacity", "cxrs", "écxr", "&amp; &lt;b&gt;", "&amp;amp;amp;", "<b>bold</b> &amp;amp;", "P&EACUTE;REZ",
    "&notit; &not that", "&#233;t&#xE9;", "&#x41;&#128512;", "&#0; &#x110000; &#x80;", "&#1;x", "&nTILDE; &NTILDE;",
    "tab\tseparated", "line\nbreak", "cr\rlf\r\n", "nbsp\u00a0here", "\u2028sep\u2029", "\x85nel", "\x1c\x1d\x1e\x1fx",
    "zero\u200bwidth", "soft\u00adhyphen", "\ufeffbom", "ctrl\x07bell\x0bvt\x0cff", "\x1b[31mred\x1b[0m",
    "\x80\x9f\x81 c1", "\u80ba\u708e pneumonia", "emoji \U0001F600 heart \u2764", "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u0391\u03a3",
    "\u0130stanbul", "stra\u00dfe", "\u01c5 digraph", "e\u0301 combining", "a" * 150, "supercalifragilistic" * 6,
    "COVID-19", "T2-weighted", "5 mm nodule", "1.5 cm", "s/p CABG", "left lower lobe (LLL) opacity; r/o pneumonia.",
    "word " * 300, "effusion" * 40, "$100 + 5% = <> ^ ` | ~", "\u00bfqu\u00e9? \u00a1s\u00ed!", "l\u2019opacit\u00e9",
]


def tokenizer_cases(cfg, n_sentences: int = 300, n_fuzz: int = 300) -> list[str]:
    import re

    from .data import StoreDataset
    from .vocab import VOCAB

    rng = random.Random(cfg.seed)
    texts = list(VOCAB) + [f"a chest X-ray showing {f}" for f in VOCAB] + TOKEN_EDGE
    val = StoreDataset(cfg.path("store_dir"), "iu_xray", "val").meta
    sentences = []
    for col in ("findings", "impression", "indication"):
        for t in val[col].dropna().astype(str):
            sentences += [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
    sentences = list(dict.fromkeys(sentences))
    rng.shuffle(sentences)
    texts += sentences[:n_sentences]
    pool = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?'\"()[]{}-_/\\&#<>%+=*@")
            + list("éèàçùÀÉÖßøœæñüÅ") + ["\ufb01", "\ufb02", "\uff21", "\uff10", "\u3000", "\u201c", "\u2019", "\u00a0",
                                           "\t", "\n", "\u2028", "\x85", "\x07", "\u200b", "\u00ad", "\ufeff", "\u80ba",
                                           "\U0001F600", "\u0301", "&amp;", "&eacute;", "&#233;", "&lt;", "\u0130",
                                           "\u03a3", "\x80", "\x1b[0m", "xray", "CXR", "film"])
    for _ in range(n_fuzz):
        texts.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 40))))
    return texts


TOKEN_JS = """
async (texts) => {
  const t = await import('/demo/tokenizer.js');
  if (!t.tokenizerReady()) await t.loadTokenizer('/assets/models/vocab.txt', '/demo/text_tables.json');
  return texts.map((x) => Array.from(t.queryIds(x)));
}
"""


def run_tokenizer_check(cfg) -> tuple[int, int, list]:
    """docs/demo/tokenizer.js ids vs the Python app's (prompt_for + open_clip tokenizer), in Chrome."""
    import open_clip
    from playwright.sync_api import sync_playwright

    from .textsearch import prompt_for

    texts = tokenizer_cases(cfg)
    tok = open_clip.get_tokenizer(cfg["embedding"]["models"]["biomedclip"]["name"])
    ref = [tok([prompt_for(x)])[0].tolist() for x in texts]
    build = Path(cfg["web"]["build_dir"])
    with StaticServer({"": DOCS, "/assets": build, "/parity": DOCS}) as srv, sync_playwright() as p:
        browser = launch_chrome(p)
        page = browser.new_page()
        page.goto(srv.url + "/demo/text_tables.json")
        got = page.evaluate(TOKEN_JS, texts)
        browser.close()
    bad = [(x, r, g) for x, r, g in zip(texts, ref, got) if r != g]
    return len(texts) - len(bad), len(texts), bad


TEXT_INIT_JS = """
async ({cdn, model, backend}) => {
  const ort = await import(cdn + (backend === 'webgpu' ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'));
  ort.env.wasm.wasmPaths = cdn;
  ort.env.wasm.numThreads = 1;
  window.ort = ort;
  window.tok = await import('/demo/tokenizer.js');
  await tok.loadTokenizer('/assets/models/vocab.txt', '/demo/text_tables.json');
  const t = performance.now();
  const buf = await (await fetch(model)).arrayBuffer();
  window.tsession = await ort.InferenceSession.create(buf, { executionProviders: [backend] });
  return { load_s: (performance.now() - t) / 1000 };
}
"""

TEXT_RUN_JS = """
async (texts) => {
  const out = [];
  for (const x of texts) {
    const ids = tok.queryIds(x);
    const t = performance.now();
    const r = await tsession.run({ input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]) });
    out.push({ ms: performance.now() - t, embedding: Array.from(r.embedding.data) });
  }
  return out;
}
"""


def run_browser_text(cfg, model: str = "text_f16", backend: str = "wasm", n: int = 120) -> tuple[pd.DataFrame, list]:
    """Text model in Chrome (JS tokenizer + onnxruntime-web) vs the Python app's text encoder: embedding cosine and
    text-to-image retrieval agreement in the public archive."""
    import open_clip
    import torch
    import torch.nn.functional as F
    from playwright.sync_api import sync_playwright

    from .index import SimiIndex
    from .textsearch import prompt_for

    texts = [t for t in tokenizer_cases(cfg, n_fuzz=0) if t.strip()][:n]
    name = cfg["embedding"]["models"]["biomedclip"]["name"]
    m, _ = open_clip.create_model_from_pretrained(name)
    m.eval()
    tok = open_clip.get_tokenizer(name)
    with torch.no_grad():
        ref = np.concatenate([F.normalize(m.encode_text(tok([prompt_for(x)])), dim=-1).numpy() for x in texts])
    index = SimiIndex.load(Path(cfg["web"]["bundle_dir"]) / "index")
    archive = index.index.reconstruct_n(0, len(index))
    build = Path(cfg["web"]["build_dir"])
    with StaticServer({"": DOCS, "/assets": build}) as srv, sync_playwright() as p:
        browser = launch_chrome(p, webgpu=backend == "webgpu")
        page = browser.new_page()
        page.goto(srv.url + "/demo/text_tables.json")
        info = page.evaluate(TEXT_INIT_JS, {"cdn": ORT_CDN, "model": f"/assets/models/{model}.onnx", "backend": backend})
        res = []
        for s in range(0, len(texts), 20):
            res += page.evaluate(TEXT_RUN_JS, texts[s:s + 20])
        browser.close()
    e = np.array([r["embedding"] for r in res], np.float32)
    cos = (e * ref).sum(1)
    r_rank = np.argsort(-(archive @ ref.T), axis=0)[:10].T
    w_rank = np.argsort(-(archive @ e.T), axis=0)[:10].T
    row = {"model": model, "backend": backend, "queries": len(texts), "cosine mean": f"{cos.mean():.6f}",
           "cosine min": f"{cos.min():.6f}", "same top-1": f"{np.mean(r_rank[:, 0] == w_rank[:, 0]):.3f}",
           "top-10 overlap": f"{np.mean([len(set(a) & set(b)) / 10 for a, b in zip(r_rank, w_rank)]):.3f}",
           "ms / query": f"{np.median([r['ms'] for r in res][1:]):.0f}", "model load s": f"{info['load_s']:.1f}"}
    return pd.DataFrame([row]), texts


# ----------------------------------------------------------------------------------------- web app vs Python app

def agreement_queries(cfg, n: int = 50) -> list[dict]:
    """n random held-out test queries of the public sources (original files, as a user would upload them)."""
    from .data import StoreDataset

    rng = np.random.default_rng(cfg.seed + 7)
    pool = []
    for src in cfg["deploy"]["public_sources"]:
        q = StoreDataset(cfg.path("store_dir"), src, "query")
        for i, p in enumerate(q.meta["image_path"].astype(str)):
            if p and Path(p).exists():
                pool.append({"source": src, "row": i, "path": p, "item_id": q.meta["item_id"].iloc[i]})
    picks = rng.choice(len(pool), n, replace=False)
    return [pool[int(i)] for i in sorted(picks)]


def python_app_results(service, data: bytes, k: int, box=None, text=None, rank_by: str | None = None) -> dict:
    """What the Python app (hosted mode, the online demo's archive and guard) shows for an uploaded file."""
    from .app import search_view

    img = python_view(data) if data is not None else None
    v = search_view(service, img, k, None, None, None, True, True, box, text, lang="en", rank_by=rank_by)
    status = "ok" if len(v.results) else ("unsupported" if "Unsupported image type" in v.summary else "no_match")
    return {"status": status, "ids": [int(i) for i in v.results.get("index_id", [])],
            "scores": [float(s) for s in v.results.get("score", [])]}


AGREE_JS = """
async ({file, k, text, box, rank}) => {
  const S = window.simirad.state;
  const before = window.simirad.searches;
  document.querySelector('#sr-k').value = String(k);
  document.querySelector('#sr-text').value = text || '';
  const r = document.querySelector(`input[name="sr-rank"][value="${rank || 'findings'}"]`);
  if (r) r.checked = true;
  return before;
}
"""


def run_agreement(cfg, site: Path, n: int = 50, backend: str = "wasm",
                  rank: str = "findings") -> tuple[pd.DataFrame, dict]:
    """The web app (real page in Chrome, local copy of the assets) vs the Python app on n random held-out queries:
    same accept/refuse decision, same top-1, top-5 / top-10 overlap, score difference, query embedding cosine."""
    from playwright.sync_api import sync_playwright

    from .app import load_hosted_service

    service = load_hosted_service(cfg, cfg["web"]["bundle_dir"])
    queries = agreement_queries(cfg, n)
    py = []
    for q in queries:
        data = Path(q["path"]).read_bytes()
        e = service.encode_query(python_view(data))
        py.append({k: python_app_results(service, data, k, rank_by=rank) for k in (5, 10)} | {"embedding": e})
    rows = []
    with StaticServer({"": DOCS, "/assets": site}) as srv, sync_playwright() as p:
        browser = launch_chrome(p, webgpu=backend == "webgpu")
        page = browser.new_page()
        page.on("console", lambda m: m.type == "error" and print("[browser]", m.text[:300]))
        page.goto(f"{srv.url}/demo/?assets=/assets/&debug=1&lang=en&backend={backend}")
        page.wait_for_function("window.simirad && (window.simirad.ready() || window.simirad.error())", timeout=900000)
        err = page.evaluate("window.simirad.error()")
        if err:
            raise RuntimeError(f"web app failed to load: {err}")
        for q, ref in zip(queries, py):
            loaded = page.evaluate("window.simirad.queries")
            page.set_input_files("#sr-file", q["path"])
            page.wait_for_function(f"window.simirad.queries > {loaded}", timeout=60000)
            got = {}
            for k in (5, 10):
                before = page.evaluate(AGREE_JS, {"file": q["path"], "k": k, "text": "", "box": None, "rank": rank})
                page.click("#sr-search")
                page.wait_for_function(f"window.simirad.searches > {before}", timeout=300000)
                got[k] = page.evaluate("window.simirad.view()")
            emb = np.array(got[5]["embedding"], np.float32)
            r5, r10, w5, w10 = ref[5], ref[10], got[5], got[10]
            same_status = r5["status"] == w5["status"]
            row = {"source": q["source"], "item_id": q["item_id"], "python": r5["status"], "web": w5["status"],
                   "same decision": same_status,
                   "embedding cosine": float(emb @ ref["embedding"] / np.linalg.norm(emb) / np.linalg.norm(ref["embedding"]))}
            if r5["status"] == "ok" and w5["status"] == "ok":
                row["same top-1"] = r5["ids"][0] == w5["ids"][0]
                row["same top-5 list"] = r5["ids"] == w5["ids"]
                row["top-5 overlap"] = len(set(r5["ids"]) & set(w5["ids"])) / max(len(r5["ids"]), 1)
                row["top-10 overlap"] = len(set(r10["ids"]) & set(w10["ids"])) / max(len(r10["ids"]), 1)
                common = [i for i in r10["ids"] if i in w10["ids"]]
                row["mean |score diff|"] = float(np.mean([abs(r10["scores"][r10["ids"].index(i)] - w10["scores"][w10["ids"].index(i)])
                                                          for i in common])) if common else np.nan
            rows.append(row)
            print(f"[agree] {len(rows)}/{len(queries)} {q['source']} {row}", flush=True)
        browser.close()
    t = pd.DataFrame(rows)
    ok = t.dropna(subset=["same top-1"]) if "same top-1" in t else t.iloc[0:0]
    summary = {"queries": len(t), "same decision": float(t["same decision"].mean()),
               "embedding cosine mean": float(t["embedding cosine"].mean()),
               "embedding cosine min": float(t["embedding cosine"].min()),
               "same top-1": float(ok["same top-1"].mean()) if len(ok) else float("nan"),
               "same top-5 list": float(ok["same top-5 list"].mean()) if len(ok) else float("nan"),
               "top-5 overlap": float(ok["top-5 overlap"].mean()) if len(ok) else float("nan"),
               "top-10 overlap": float(ok["top-10 overlap"].mean()) if len(ok) else float("nan"),
               "mean |score diff|": float(ok["mean |score diff|"].mean()) if len(ok) else float("nan"),
               "backend": backend, "ranking": rank}
    return t, summary


KEYWORD_JS = """
async ({k, text, mode}) => {
  const before = window.simirad.searches;
  document.querySelector('#sr-k').value = String(k);
  document.querySelector('#sr-text').value = text;
  document.querySelector(`input[name="sr-kw-mode"][value="${mode}"]`).checked = true;
  document.querySelector('#sr-use-model').checked = false;
  return before;
}
"""

KEYWORD_TEXTS = ["pneumonia", "effusion", "cardiomegaly", "no finding", "atelectasis", "nodule", "mass", "hernia",
                 "pneumothorax", "edema", "emphysema", "fibrosis", "infiltration", "consolidation", "pleural thickening",
                 "opacity", "granuloma", "tuberculosis", "bacterial pneumonia", "pneumonie virale",
                 "effusion and cardiomegaly", "effusion or cardiomegaly", "effusion without pneumothorax",
                 "small left pleural effusions", "pas de pneumonie", "pacemaker", "-pneumonia opacity"]


def _plain(md: str) -> str:
    """The Python app's summary markdown as the page shows it (bold and italics markers dropped)."""
    return re.sub(r"\*\*|(?<![\w])_|_(?![\w])", "", md).replace("  \n", "\n").strip()


def run_keyword_agreement(cfg, site: Path, n_images: int = 10, backend: str = "wasm") -> tuple[pd.DataFrame, dict]:
    """Keyword search in the web app (real page in Chrome, local copy of the assets) vs the Python app on the same
    public archive: the shown exams (k = 5 and 10, one per patient, reports first), their tiers, and the summary
    text, for finding queries alone and with n_images held-out query images (ranked by similarity in both)."""
    from playwright.sync_api import sync_playwright

    from .app import load_hosted_service, search_view

    service = load_hosted_service(cfg, cfg["web"]["bundle_dir"])
    cases = [{"text": t, "mode": m, "image": None} for t in KEYWORD_TEXTS for m in ("all", "any")]
    cases += [{"text": t, "mode": "all", "image": q["path"]} for q in agreement_queries(cfg, n_images)
              for t in ("pneumonia", "effusion or cardiomegaly")]
    rows = []
    with StaticServer({"": DOCS, "/assets": site}) as srv, sync_playwright() as p:
        browser = launch_chrome(p, webgpu=backend == "webgpu")
        page = browser.new_page()
        page.on("console", lambda m: m.type == "error" and print("[browser]", m.text[:300]))
        page.goto(f"{srv.url}/demo/?assets=/assets/&debug=1&lang=en&backend={backend}")
        page.wait_for_function("window.simirad && (window.simirad.ready() || window.simirad.error())", timeout=900000)
        if page.evaluate("window.simirad.error()"):
            raise RuntimeError(f"web app failed to load: {page.evaluate('window.simirad.error()')}")
        shown = None
        for c in cases:
            if c["image"] != shown:
                if c["image"] is None:
                    page.click("#sr-remove")
                else:
                    loaded = page.evaluate("window.simirad.queries")
                    page.set_input_files("#sr-file", c["image"])
                    page.wait_for_function(f"window.simirad.queries > {loaded}", timeout=60000)
                shown = c["image"]
            img = python_view(Path(c["image"]).read_bytes()) if c["image"] else None
            row = {"query": c["text"], "mode": c["mode"], "image": Path(c["image"]).name if c["image"] else ""}
            for k in (5, 10):
                v = search_view(service, img, k, None, None, None, True, True, None, c["text"], lang="en",
                                kw_mode=c["mode"])
                before = page.evaluate(KEYWORD_JS, {"k": k, "text": c["text"], "mode": c["mode"]})
                page.click("#sr-search")
                page.wait_for_function(f"window.simirad.searches > {before}", timeout=300000)
                w = page.evaluate("window.simirad.view()")
                ids = [int(i) for i in v.results.get("index_id", [])]
                tiers = list(v.results.get("tier", []))
                row[f"same list k={k}"] = ids == (w.get("ids") or [])
                row[f"same tiers k={k}"] = tiers == [t for t in (w.get("tiers") or [])]
                if k == 5:
                    row["same summary"] = _plain(v.summary) == (w.get("summary") or "").strip()
                    row["python summary"], row["web summary"] = _plain(v.summary)[:300], (w.get("summary") or "")[:300]
            rows.append(row)
            print(f"[keyword] {len(rows)}/{len(cases)} {c['text']!r} {c['mode']} {row['image'] or '-'}: "
                  f"{row['same list k=5']} {row['same list k=10']} {row['same summary']}", flush=True)
        browser.close()
    t = pd.DataFrame(rows)
    alone, with_image = t[t["image"] == ""], t[t["image"] != ""]
    summary = {"queries": len(t), "finding only": len(alone), "with an image": len(with_image), "backend": backend}
    for name, g in (("finding only", alone), ("with an image", with_image)):
        for col in ("same list k=5", "same list k=10", "same tiers k=5", "same summary"):
            summary[f"{name}: {col}"] = float(g[col].mean()) if len(g) else float("nan")
    return t, summary


REGION_JS = """
async (box) => {
  const before = window.simirad.searches;
  window.simirad.state.box = { box };
  document.querySelector('#sr-k').value = '5';
  document.querySelector('#sr-text').value = '';
  return before;
}
"""


def run_region_agreement(cfg, site: Path, n: int = 50, backend: str = "wasm") -> tuple[pd.DataFrame, dict]:
    """Region search in the web app (compressed features) vs the Python app (full features), on the agreement
    queries with one box per image (the right lung zone of a frontal view, in the image's own pixels)."""
    from playwright.sync_api import sync_playwright

    from .app import load_hosted_service

    service = load_hosted_service(cfg, cfg["web"]["bundle_dir"])
    queries = agreement_queries(cfg, n)
    rows = []
    with StaticServer({"": DOCS, "/assets": site}) as srv, sync_playwright() as p:
        browser = launch_chrome(p, webgpu=backend == "webgpu")
        page = browser.new_page()
        page.goto(f"{srv.url}/demo/?assets=/assets/&debug=1&lang=en&backend={backend}")
        page.wait_for_function("window.simirad && (window.simirad.ready() || window.simirad.error())", timeout=900000)
        for q in queries:
            data = Path(q["path"]).read_bytes()
            img = python_view(data)
            w, h = img.size
            box = [0.15 * w, 0.25 * h, 0.45 * w, 0.62 * h]
            ref = python_app_results(service, data, 5, box=tuple(box))
            loaded = page.evaluate("window.simirad.queries")
            page.set_input_files("#sr-file", q["path"])
            page.wait_for_function(f"window.simirad.queries > {loaded}", timeout=60000)
            before = page.evaluate(REGION_JS, box)
            page.click("#sr-search")
            page.wait_for_function(f"window.simirad.searches > {before}", timeout=600000)
            got = page.evaluate("window.simirad.view()")
            row = {"source": q["source"], "item_id": q["item_id"], "python": ref["status"], "web": got["status"],
                   "mode": got.get("mode")}
            if ref["status"] == "ok" and got["status"] == "ok":
                row["same top-1"] = ref["ids"][0] == got["ids"][0]
                row["same list"] = ref["ids"] == got["ids"]
                row["overlap"] = len(set(ref["ids"]) & set(got["ids"])) / len(ref["ids"])
            rows.append(row)
            print(f"[region] {len(rows)}/{len(queries)} {row}", flush=True)
        browser.close()
    t = pd.DataFrame(rows)
    ok = t.dropna(subset=["same top-1"])
    return t, {"queries": len(t), "same decision": float((t["python"] == t["web"]).mean()),
               "same top-1": float(ok["same top-1"].mean()), "same list": float(ok["same list"].mean()),
               "overlap": float(ok["overlap"].mean()), "backend": backend}


def main(argv=None):
    from .config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["parity", "models", "tokenizer", "keywords", "agreement"])
    ap.add_argument("--rank", default="findings", choices=["findings", "appearance"])
    ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--model", default="image_f16")
    ap.add_argument("--per-source", type=int, default=10)
    ap.add_argument("--backends", default="wasm,webgpu")
    args = ap.parse_args(argv)
    cfg = load_config()
    if args.check == "parity":
        t, md = run_parity(cfg)
        t.to_csv(Path(cfg["cache"]["tmp"]) / "parity.csv", index=False)
        (cfg.path("results_dir") / "web_preprocess.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.check == "models":
        from .evaluate import to_markdown

        t, _ = run_browser_models(cfg, args.model, args.backends.split(","), args.per_source)
        md = (f"## {args.model} in Chrome (onnxruntime-web {ORT_VERSION}) vs PyTorch\n\n"
              f"Validation images ({args.per_source} per source), decoded and preprocessed by docs/demo, one "
              "WebAssembly thread (as on GitHub Pages). Retrieval and guard: public archive, current Python guard.\n\n"
              + to_markdown(t) + "\n")
        (cfg.path("results_dir") / "web_browser_models.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.check == "agreement":
        from .evaluate import to_markdown

        site = Path(cfg["web"]["build_dir"]) / "upload" / "web"
        t, summary = run_agreement(cfg, site, n=args.n, backend=args.backends.split(",")[0], rank=args.rank)
        t.to_csv(Path(cfg["cache"]["tmp"]) / f"agreement_{args.rank}.csv", index=False)
        md = (f"## Image search in Chrome vs the Python app: rank by {args.rank}\n\n"
              f"{summary['queries']} random held-out queries of the public sources, the real page (docs/demo, local copy "
              f"of the public archive's assets, {summary['backend']}, one thread) and the Python app's hosted mode, "
              "same archive and guard, k = 5 and 10, one result per patient.\n\n"
              + to_markdown(pd.DataFrame([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in summary.items()}]))
              + "\n")
        (cfg.path("results_dir") / f"web_agreement_{args.rank}.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.check == "keywords":
        site = Path(cfg["web"]["build_dir"]) / "upload" / "web"
        t, summary = run_keyword_agreement(cfg, site, backend=args.backends.split(",")[0])
        t.to_csv(Path(cfg["cache"]["tmp"]) / "keyword_agreement.csv", index=False)
        lines = ["## Keyword search in Chrome vs the Python app", "",
                 "The web page (docs/demo, local copy of the public archive's assets, "
                 f"{summary['backend']}) and the Python app on the same public archive: the exams shown (k = 5 and 10, "
                 "one per patient, reports first), their tiers (definite / possible) and the summary text. "
                 f"{summary['finding only']} finding queries (each with 'all' and 'any'), and "
                 f"{summary['with an image']} queries combining a finding with a held-out image (ranked by "
                 "similarity, which the browser computes with its own model).", "",
                 "| queries | same list (k = 5) | same list (k = 10) | same tiers (k = 5) | same summary |",
                 "|---|---|---|---|---|"]
        for name in ("finding only", "with an image"):
            lines.append(f"| {name} | " + " | ".join(f"{summary[f'{name}: {c}']:.0%}" for c in
                         ("same list k=5", "same list k=10", "same tiers k=5", "same summary")) + " |")
        diff = t[~(t["same list k=5"] & t["same list k=10"] & t["same summary"])]
        if len(diff):
            lines += ["", "Differences:", ""] + [f"* {r['query']!r} ({r['mode']}, {r['image'] or 'no image'}): "
                                                 f"lists {r['same list k=5']}/{r['same list k=10']}, summary "
                                                 f"{r['same summary']}" for _, r in diff.iterrows()]
        md = "\n".join(lines) + "\n"
        (cfg.path("results_dir") / "web_keywords.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.check == "tokenizer":
        from .evaluate import to_markdown

        ok, n, bad = run_tokenizer_check(cfg)
        print(f"[tokenizer] identical ids: {ok}/{n}")
        t, texts = run_browser_text(cfg)
        md = ("## Text search in Chrome vs the Python app\n\n"
              f"Tokenizer (docs/demo/tokenizer.js): **identical token ids for {ok} of {n} strings** (finding prompts, "
              "IU X-Ray report sentences, edge cases with accents, ligatures, HTML entities, control characters, CJK, "
              "emoji and over-long text, and random strings). "
              + (f"The {n - ok} difference(s) come from ftfy's repair of mis-decoded UTF-8 (\"mojibake\"), which is "
                 "not ported: it only changes text that was decoded with the wrong character set.\n\n" if bad else "\n\n")
              + f"Text model ({t.iloc[0]['model']}, onnxruntime-web {ORT_VERSION}, one WebAssembly thread) on "
              f"{len(texts)} queries, JS tokenizer ids, vs PyTorch; retrieval in the public archive.\n\n"
              + to_markdown(t) + "\n")
        (cfg.path("results_dir") / "web_text.md").write_text(md, encoding="utf-8")
        print(md)
        for x, r, g in bad[:15]:
            print(ascii(x)[:120])
            print("  py:", [i for i in r if i][:40])
            print("  js:", [i for i in g if i][:40])


if __name__ == "__main__":
    main()
