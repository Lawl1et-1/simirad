"""Client-side demo: everything the browser needs to run SimiRad without a server.

    simirad-build-web             export + validate the ONNX models, write the web assets to web.build_dir
    simirad-build-web --upload    ... then push them to the dataset repo (web/ folder)

The browser runs BiomedCLIP's image tower (and, on demand, its text tower) with onnxruntime-web; nothing the visitor
uploads leaves the browser. The archive is the public part used by the online demo (see deploy.py): its embeddings
come from the PyTorch model, and the query model is int8-quantized ONNX, so the guard thresholds are recalibrated
with the quantized model on the validation splits (never the test queries).

Assets (web.build_dir):
  models/image_int8.onnx   pixels [B,3,224,224] -> embedding [B,512] (L2-normalized), cells [B,49,512]
  models/text_int8.onnx    input_ids [B,256] -> embedding [B,512] (L2-normalized); models/vocab.txt
  embeddings.f16.bin       archive embeddings [N,512] float16
  meta.json                per image: source, label, findings, institution, view, sex, age, patient, study, ids
  reports/NNN.json         reports, 1,000 images per file (fetched for the shown results only)
  regions.i8.bin, regions.json   region cell features [N,49,D] int8 after PCA to D dims (+ mean, components, scales)
  images/NN/ID.jpg         display images (512 px)
  prompts.json             text embeddings of "a chest X-ray showing <finding>" for every finding (quick picks)
  examples/                example queries + captions;  manifest.json: thresholds, sizes, versions
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
CONTEXT = 256


class ImageTower(torch.nn.Module):
    """BiomedCLIP image tower with the global embedding and the 7 x 7 projected patch cells as outputs."""

    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, pixels):
        trunk = self.visual.trunk
        tokens = trunk.forward_features(pixels)                         # [B, 1 + 196, 768], final LayerNorm
        emb = F.normalize(self.visual.head(trunk.forward_head(tokens, pre_logits=True)), dim=-1)
        patches = self.visual.head(tokens[:, 1:, :])                    # [B, 196, 512], same projection
        b = patches.shape[0]
        fmap = patches.transpose(1, 2).reshape(b, patches.shape[2], 14, 14)
        cells = F.avg_pool2d(fmap, 2).flatten(2).transpose(1, 2)        # [B, 49, 512] (region.cell_features)
        return emb, cells


class TextTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return F.normalize(self.model.encode_text(input_ids), dim=-1)


def preprocess(img: Image.Image, size: int = 224) -> np.ndarray:
    """Letterbox + CLIP normalization as float32 [3, size, size] (the browser does the same on a canvas)."""
    from .data import letterbox

    x = np.asarray(letterbox(img, size), dtype=np.float32) / 255.0
    return ((x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)).transpose(2, 0, 1)


def export_models(cfg, out: Path) -> dict[str, Path]:
    import open_clip
    from onnxruntime.quantization import QuantType, quantize_dynamic

    name = cfg["embedding"]["models"]["biomedclip"]["name"]
    model, _ = open_clip.create_model_from_pretrained(name)
    model.eval()
    tok = open_clip.get_tokenizer(name)
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"{k}.onnx" for k in ("image_fp32", "text_fp32", "image_int8", "text_int8")}
    with torch.no_grad():
        torch.onnx.export(ImageTower(model.visual), torch.zeros(1, 3, 224, 224), paths["image_fp32"],
                          input_names=["pixels"], output_names=["embedding", "cells"], opset_version=17,
                          dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}, "cells": {0: "batch"}},
                          dynamo=False)
        ids = tok(["a chest X-ray showing pleural effusion"])
        torch.onnx.export(TextTower(model), ids, paths["text_fp32"], input_names=["input_ids"],
                          output_names=["embedding"], opset_version=17,
                          dynamic_axes={"input_ids": {0: "batch"}, "embedding": {0: "batch"}}, dynamo=False)
    for src, dst in (("image_fp32", "image_int8"), ("text_fp32", "text_int8")):
        quantize_dynamic(str(paths[src]), str(paths[dst]), weight_type=QuantType.QInt8)
    vocab = getattr(getattr(tok, "tokenizer", None), "vocab", None)
    if vocab:  # WordPiece vocabulary in id order, for the JavaScript tokenizer
        (out / "vocab.txt").write_text("\n".join(t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])),
                                       encoding="utf-8")
    return paths


def weight_only_int8(src: Path, dst: Path, min_size: int = 4096) -> dict:
    """Store every large MatMul/Gemm weight as int8 with one scale per output channel, dequantized inside the
    graph (DequantizeLinear) so all arithmetic stays float32. About 4x smaller than float32, and much closer to
    it than dynamic quantization, which also quantizes activations."""
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    users = {}
    for node in g.node:
        for k, name in enumerate(node.input):
            users.setdefault(name, []).append((node, k))
    done, new_nodes = 0, []
    for name, init in list(inits.items()):
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.ndim != 2 or w.size < min_size:
            continue
        uses = users.get(name, [])
        matmul = uses and all(n.op_type in ("MatMul", "Gemm") and k == 1 for n, k in uses)
        gather = uses and all(n.op_type == "Gather" and k == 0 for n, k in uses)
        if not (matmul or gather):
            continue
        axis = 1  # MatMul B is [in, out]: one scale per output column
        if gather or any(n.op_type == "Gemm" and any(a.name == "transB" and a.i == 1 for a in n.attribute)
                         for n, _ in uses):
            axis = 0  # embedding table [vocab, dim] or Gemm with transB: one scale per row
        scale = np.maximum(np.abs(w).max(axis=1 - axis), 1e-12) / 127.0
        q = np.clip(np.round(w / np.expand_dims(scale, 1 - axis)), -127, 127).astype(np.int8)
        g.initializer.remove(init)
        g.initializer.extend([numpy_helper.from_array(q, name + "_q"),
                              numpy_helper.from_array(scale.astype(np.float32), name + "_scale"),
                              numpy_helper.from_array(np.zeros(scale.shape, np.int8), name + "_zero")])
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_scale", name + "_zero"], [name],
                                          axis=axis, name=name + "_dequant"))
        done += 1
    for node in reversed(new_nodes):
        g.node.insert(0, node)
    onnx.save(m, str(dst))
    return {"weights": done, "mb": dst.stat().st_size / 1e6}


def fp16_storage(src: Path, dst: Path, min_size: int = 4096) -> dict:
    """Store large float32 weights as float16 and cast them back to float32 inside the graph: half the download,
    arithmetic unchanged (float32)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    done, new_nodes = 0, []
    for init in list(g.initializer):
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.size < min_size:
            continue
        name = init.name
        g.initializer.remove(init)
        g.initializer.append(numpy_helper.from_array(w.astype(np.float16), name + "_f16"))
        new_nodes.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT, name=name + "_cast"))
        done += 1
    for node in reversed(new_nodes):
        g.node.insert(0, node)
    onnx.save(m, str(dst))
    return {"weights": done, "mb": dst.stat().st_size / 1e6}


def session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_image_embed(sess, images: list[Image.Image], batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    embs, cells = [], []
    for s in range(0, len(images), batch):
        x = np.stack([preprocess(im) for im in images[s:s + batch]])
        e, c = sess.run(None, {"pixels": x})
        embs.append(e)
        cells.append(c)
    return np.concatenate(embs), np.concatenate(cells)


def validate_models(cfg, models: Path, bundle: Path, per_source: int = 100) -> str:
    """Quantized ONNX vs PyTorch on validation images of the public sources: embedding and cell agreement,
    retrieval agreement against the public archive, type-score shift, text agreement, CPU speed."""
    import time

    import open_clip

    from .data import StoreDataset
    from .guard import knn_type_scores
    from .index import SimiIndex
    from .region import cell_features
    from .vocab import VOCAB

    name = cfg["embedding"]["models"]["biomedclip"]["name"]
    model, _ = open_clip.create_model_from_pretrained(name)
    model.eval()
    tok = open_clip.get_tokenizer(name)
    index = SimiIndex.load(bundle / "index")
    rng = np.random.default_rng(cfg.seed)
    images = []
    for src in cfg["deploy"]["public_sources"]:
        val = StoreDataset(cfg.path("store_dir"), src, "val")
        images += [Image.fromarray(val.get_array(int(i))) for i in rng.choice(len(val), min(per_source, len(val)), False)]
    enc = type("E", (), {})()
    enc.visual, enc.device = model.visual, "cpu"
    enc.preprocess = lambda im: torch.from_numpy(preprocess(im))
    with torch.no_grad():
        pt = F.normalize(torch.cat([model.visual(torch.from_numpy(np.stack([preprocess(im) for im in images[s:s + 32]])))
                                    for s in range(0, len(images), 32)]), dim=-1).numpy()
    pt_cells = np.concatenate([cell_features(enc, images[s:s + 32]) for s in range(0, len(images), 32)])
    rows, out = [], []
    for kind in ("fp32", "int8"):
        sess = session(models / f"image_{kind}.onnx")
        t = time.time()
        e, c = onnx_image_embed(sess, images)
        ms = (time.time() - t) / len(images) * 1000
        cos = (e * pt).sum(1)
        cc = (c * pt_cells).sum(-1) / (np.linalg.norm(c, axis=-1) * np.linalg.norm(pt_cells, axis=-1))
        top_pt, top_q = index.search_raw(pt, 10)[1], index.search_raw(e, 10)[1]
        overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top_pt, top_q)])
        top1 = np.mean(top_pt[:, 0] == top_q[:, 0])
        dts = np.abs(knn_type_scores(index, e, 10) - knn_type_scores(index, pt, 10)).mean()
        rows.append({"model": f"image {kind}", "embedding cosine (mean / min)": f"{cos.mean():.4f} / {cos.min():.4f}",
                     "cell cosine (mean)": f"{cc.mean():.4f}", "top-10 overlap": f"{overlap:.3f}",
                     "same top-1": f"{top1:.3f}", "type-score shift": f"{dts:.4f}", "CPU ms / image": f"{ms:.0f}"})
    prompts = [f"a chest X-ray showing {f}" for f in VOCAB]
    with torch.no_grad():
        t_pt = F.normalize(model.encode_text(tok(prompts)), dim=-1).numpy()
    for kind in ("fp32", "int8"):
        sess = session(models / f"text_{kind}.onnx")
        t_q = np.concatenate([sess.run(None, {"input_ids": tok([p]).numpy()})[0] for p in prompts])
        cos = (t_q * t_pt).sum(1)
        rows.append({"model": f"text {kind}", "embedding cosine (mean / min)": f"{cos.mean():.4f} / {cos.min():.4f}"})
    table = pd.DataFrame(rows).fillna("")
    from .evaluate import to_markdown

    md = ("## Browser models vs PyTorch (validation images of the public sources)\n\n"
          f"{len(images)} validation images ({per_source} per public source) and {len(prompts)} finding prompts. "
          "Retrieval agreement: the top 10 of the public archive with the ONNX query vs the PyTorch query. CPU time: "
          "onnxruntime on this machine (the browser's WebAssembly is slower).\n\n" + to_markdown(table) + "\n")
    return md


def compare_variants(cfg, models: Path, bundle: Path, variants: list[str], per_source: int = 100) -> pd.DataFrame:
    """Each ONNX variant against the Python app's model (PyTorch, as simirad-app runs it) on VALIDATION images of
    every source: embedding cosine, same top-1 and top-10 overlap in the public archive, same guard decision."""
    import open_clip

    from .data import StoreDataset
    from .embed import get_encoder
    from .guard import Guard, GUARD_FILE, knn_type_scores
    from .index import SimiIndex
    from .vocab import VOCAB

    index = SimiIndex.load(bundle / "index")
    guard = Guard.load(bundle / "index" / GUARD_FILE)
    enc = get_encoder("biomedclip", cfg)                       # the Python app's encoder (PyTorch)
    rng = np.random.default_rng(cfg.seed)
    images, sources = [], []
    for src in ["iu_xray", "nih_cxr14", "kermany", "montgomery", "shenzhen"]:
        val = StoreDataset(cfg.path("store_dir"), src, "val")
        picks = rng.choice(len(val), min(per_source, len(val)), replace=False)
        images += [Image.fromarray(val.get_array(int(i))) for i in picks]
        sources += [src] * len(picks)
    sources = np.array(sources)
    ref = enc.encode(images)
    ref_top = index.search_raw(ref, 10)[1]
    ref_ok = knn_type_scores(index, ref, guard.k) >= guard.type_threshold
    rows = []
    for v in variants:
        sess = session(models / f"image_{v}.onnx")
        e, _ = onnx_image_embed(sess, images)
        top = index.search_raw(e, 10)[1]
        ok = knn_type_scores(index, e, guard.k) >= guard.type_threshold
        cos = (e * ref).sum(1)
        for src in [None, *dict.fromkeys(sources)]:
            m = np.ones(len(sources), bool) if src is None else sources == src
            rows.append({"model": f"image {v}", "images": src or "ALL", "n": int(m.sum()),
                         "cosine mean": cos[m].mean(), "cosine min": cos[m].min(),
                         "same top-1": float(np.mean(top[m, 0] == ref_top[m, 0])),
                         "top-10 overlap": float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top[m], ref_top[m])])),
                         "same guard decision": float(np.mean(ok[m] == ref_ok[m])),
                         "MB": (models / f"image_{v}.onnx").stat().st_size / 1e6})
    name = cfg["embedding"]["models"]["biomedclip"]["name"]
    model, _ = open_clip.create_model_from_pretrained(name)
    model.eval()
    tok = open_clip.get_tokenizer(name)
    texts = [f"a chest X-ray showing {f}" for f in VOCAB] + [
        "pleural effusion", "cardiomegaly with pulmonary edema", "right upper lobe consolidation",
        "small left apical pneumothorax", "normal chest radiograph", "pediatric pneumonia", "miliary tuberculosis",
        "post-operative changes with sternotomy wires", "hyperinflated lungs, emphysema", "calcified granuloma"]
    archive = index.index.reconstruct_n(0, len(index))
    with torch.no_grad():
        t_ref = F.normalize(model.encode_text(tok(texts)), dim=-1).numpy()
    ref_rank = np.argsort(-(archive @ t_ref.T), axis=0)[:10].T
    for v in variants:
        if not (models / f"text_{v}.onnx").exists():
            continue
        sess = session(models / f"text_{v}.onnx")
        t = np.concatenate([sess.run(None, {"input_ids": tok([x]).numpy()})[0] for x in texts])
        rank = np.argsort(-(archive @ t.T), axis=0)[:10].T
        cos = (t * t_ref).sum(1)
        rows.append({"model": f"text {v}", "images": "28 queries", "n": len(texts), "cosine mean": cos.mean(),
                     "cosine min": cos.min(), "same top-1": float(np.mean(rank[:, 0] == ref_rank[:, 0])),
                     "top-10 overlap": float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(rank, ref_rank)])),
                     "same guard decision": np.nan, "MB": (models / f"text_{v}.onnx").stat().st_size / 1e6})
    return pd.DataFrame(rows)


def guard_check(cfg, models: Path, bundle: Path, variant: str = "f16", delta: float = 1e-5) -> tuple[dict, str]:
    """Guard thresholds for the browser and a check that they give the Python app's accept/refuse decisions.

    The Python app's guard (bundle/index/guard.json) was calibrated on PyTorch embeddings of the validation splits.
    Here it is recalibrated, with the same split-conformal rule, on the ONNX model's embeddings of the same images,
    then every threshold is lowered by `delta`. Reason: each threshold IS the score of one validation image (the
    k-th smallest), which Python accepts (score >= threshold); in the browser that image's score differs from
    Python's by ~1e-7, so without the margin it could be refused. The check then compares the decision
    (unsupported type / no similar exam / answered) of the Python app (PyTorch embeddings, Python thresholds) with
    the browser's (ONNX embeddings, these thresholds) on every validation and test image of the public sources and
    every image of the unsupported-type sets, and counts the images whose score lies within `delta` of a threshold.
    """
    from .data import StoreDataset
    from .embed import load_embeddings
    from .evaluate import to_markdown
    from .guard import GUARD_FILE, Guard, best_match_scores, conformal_threshold, knn_type_scores
    from .index import SimiIndex

    index = SimiIndex.load(bundle / "index")
    py = Guard.load(bundle / "index" / GUARD_FILE)
    public = list(cfg["deploy"]["public_sources"])
    cache = Path(cfg["web"]["build_dir"]) / "check"
    cache.mkdir(parents=True, exist_ok=True)
    sets = []
    for src in public:
        sets += [(f"{src} validation", src, "val"), (f"{src} test queries", src, "query")]
    sets += [(f"{s['name']} (unsupported type)", f"ood_{s['name']}", "test") for s in cfg["guard"]["ood_sets"]]
    sess = None
    emb_py, emb_web = {}, {}
    for name, store, role in sets:
        emb_py[name] = load_embeddings(cfg, "biomedclip", store, role)
        f = cache / f"{store}_{role}_{variant}.npy"
        if not f.exists():
            sess = sess or session(models / f"image_{variant}.onnx")
            ds = StoreDataset(cfg.path("store_dir"), store, role)
            parts = []
            for s in range(0, len(ds), 64):
                parts.append(onnx_image_embed(sess, [Image.fromarray(ds.get_array(i))
                                                     for i in range(s, min(s + 64, len(ds)))])[0])
            np.save(f, np.concatenate(parts))
            print(f"[guard] {name}: {len(ds)} ONNX embeddings", flush=True)
        emb_web[name] = np.load(f)

    k, alpha = py.k, py.alpha
    type_thr, sims, calib = {}, {}, {}
    for src in public:
        v = emb_web[f"{src} validation"]
        t, t_eff = conformal_threshold(knn_type_scores(index, v, k), alpha)
        s, s_eff = conformal_threshold(best_match_scores(index, v, src), alpha)
        type_thr[src], sims[src] = t, s
        calib[src] = {"n_val": int(len(v)), "type_threshold": t, "sim_threshold": s, "alpha_effective": t_eff}
    web = {"k": k, "alpha": alpha, "delta": delta, "type_threshold": min(type_thr.values()) - delta,
           "sim_thresholds": {d: t - delta for d, t in sims.items()}, "calibration": calib,
           "python": {"type_threshold": py.type_threshold, "sim_thresholds": py.sim_thresholds}}
    dataset = index.meta["dataset"].to_numpy()

    def decide(emb, t_thr, s_thr):
        ts = knn_type_scores(index, emb, k)
        scores, ids = index.search_raw(emb, 50)       # the app's candidates for k = 5 with one result per patient
        thr = np.vectorize(lambda d: s_thr.get(d, max(s_thr.values())))(dataset[ids])
        answered = (scores >= thr).any(1)
        return np.where(ts < t_thr, "unsupported", np.where(answered, "answered", "no match")), ts, scores[:, 0]

    rows, diffs = [], []
    for name, _, _ in sets:
        a, ts_a, top_a = decide(emb_py[name], py.type_threshold, py.sim_thresholds)
        b, ts_b, top_b = decide(emb_web[name], web["type_threshold"], web["sim_thresholds"])
        for i in np.flatnonzero(a != b):
            own = name.split(" ")[0]
            bp = float(best_match_scores(index, emb_py[name][i:i + 1], own)[0]) if own in py.sim_thresholds else float("nan")
            sc, ids = index.search_raw(emb_py[name][i:i + 1], 1, datasets=[own]) if own in py.sim_thresholds else (None, None)
            plain = float(index.search_raw(emb_py[name][i:i + 1], 50)[0][0][np.flatnonzero(dataset[index.search_raw(
                emb_py[name][i:i + 1], 50)[1][0]] == own)[0]]) if own in py.sim_thresholds else float("nan")
            diffs.append(f"{name}, image {i}: Python {a[i]}, browser {b[i]}. Its best match in {own} scores "
                         f"{bp:.9f} in the filtered search used for calibration and {plain:.9f} in the app's unfiltered "
                         f"search (Python threshold {py.sim_thresholds.get(own, float('nan')):.9f}).")
        naive, _, _ = decide(emb_web[name], py.type_threshold, py.sim_thresholds)
        near = int((np.abs(ts_a - py.type_threshold) < delta).sum())
        rows.append({"set": name, "n": len(a), "Python: unsupported": int((a == "unsupported").sum()),
                     "Python: no match": int((a == "no match").sum()), "Python: answered": int((a == "answered").sum()),
                     "browser, same decision": f"{int((a == b).sum())}/{len(a)}",
                     "browser with Python's thresholds, same": f"{int((a == naive).sum())}/{len(a)}",
                     "type scores within delta": near,
                     "max type-score diff": f"{np.abs(ts_a - ts_b).max():.1e}",
                     "max top-1 score diff": f"{np.abs(top_a - top_b).max():.1e}"})
    t = pd.DataFrame(rows)
    web["agreement"] = {r["set"]: r["browser, same decision"] for r in rows}
    md = ("## Guard in the browser vs the Python app\n\n"
          f"Browser guard: recalibrated on the ONNX ({variant}) embeddings of the validation splits with the same "
          f"split-conformal rule (alpha = {alpha}, k = {k}), each threshold lowered by delta = {delta:g} so that the "
          "validation image defining it (accepted by Python: its score equals the threshold) is not refused because of "
          "~1e-7 rounding differences. Image-type threshold "
          f"{web['type_threshold']:.6f} (Python {py.type_threshold:.6f}); similarity thresholds "
          + ", ".join(f"{d} {v:.6f} (Python {py.sim_thresholds[d]:.6f})" for d, v in web["sim_thresholds"].items())
          + ".\n\nDecision per image: unsupported type, no similar exam (none of the 50 nearest images above its "
          "archive's threshold), or answered. \"Browser with Python's thresholds\" shows what happens without "
          "recalibration and margin. Browser embeddings here come from onnxruntime on this machine's CPU; the "
          "browser's WebAssembly build differs from them by ~1e-7, far below the margin.\n\n" + to_markdown(t) + "\n")
    total = int(sum(int(r["browser, same decision"].split("/")[1]) for r in rows))
    same = int(sum(int(r["browser, same decision"].split("/")[0]) for r in rows))
    md += f"\n**Same decision on {same:,} of {total:,} images.**"
    if diffs:
        md += (" The difference(s):\n\n" + "\n".join(f"- {d}" for d in diffs) + "\n\nSuch an image is the validation "
               "image whose score defines a threshold: the Python app's own decision on it depends on the last bit of "
               "float32 rounding (FAISS computes the same dot product slightly differently with and without a filter), "
               "so no other implementation can be guaranteed to reproduce it.\n")
    web["same_decisions"] = [same, total]
    return web, md


WEB_STRINGS = {
    "web_privacy": {
        "en": "**Your images never leave your browser.** The model runs on this device: nothing you upload or type is "
              "sent anywhere. The only downloads are the public archive, the models and the ONNX Runtime library "
              "(from the jsDelivr CDN).",
        "fr": "**Vos images ne quittent jamais votre navigateur.** Le modèle tourne sur cet appareil : rien de ce que "
              "vous déposez ou tapez n'est envoyé. Les seuls téléchargements sont l'archive publique, les modèles et "
              "la bibliothèque ONNX Runtime (depuis le CDN jsDelivr)."},
    "web_first_visit": {
        "en": "The first visit downloads about {mb} MB (the image model and the archive index), plus 15 to 30 MB for "
              "ONNX Runtime; your browser keeps them for the next visits.",
        "fr": "La première visite télécharge environ {mb} Mo (le modèle d'image et l'index de l'archive), plus 15 à "
              "30 Mo pour ONNX Runtime ; votre navigateur les garde pour les visites suivantes."},
    "web_progress": {"en": "Downloading {what}: {done} of {total} MB", "fr": "Téléchargement de {what} : {done} sur {total} Mo"},
    "web_what_model": {"en": "the image model", "fr": "le modèle d'image"},
    "web_what_index": {"en": "the archive index", "fr": "l'index de l'archive"},
    "web_what_text": {"en": "the text model", "fr": "le modèle de texte"},
    "web_what_keywords": {"en": "the keyword index", "fr": "l'index des mots-clés"},
    "web_what_findings": {"en": "the findings model", "fr": "le modèle des anomalies"},
    "web_findings_model": {
        "en": "The same-findings model ({mb} MB) downloads once, the first time you search with an image. It is "
              "slower than the appearance ranking: on our test laptop, about 6 s per new image with WebGPU and 14 s "
              "without.",
        "fr": "Le modèle des anomalies ({mb} Mo) se télécharge une fois, à la première recherche par image. Il est "
              "plus lent que le classement par aspect : sur notre ordinateur de test, environ 6 s par nouvelle image "
              "avec WebGPU et 14 s sans."},
    "web_findings_busy": {"en": "Comparing findings with RAD-DINO (a few seconds)…",
                          "fr": "Comparaison des anomalies avec RAD-DINO (quelques secondes)…"},
    "web_findings_busy_s": {"en": "Comparing findings with RAD-DINO (about {s} s, as for the last image)…",
                            "fr": "Comparaison des anomalies avec RAD-DINO (environ {s} s, comme pour la dernière image)…"},
    "web_what_regions": {"en": "the region features", "fr": "les caractéristiques de région"},
    "web_starting": {"en": "Starting the model…", "fr": "Démarrage du modèle…"},
    "web_ready": {"en": "Ready: everything runs in your browser ({backend}).",
                  "fr": "Prêt : tout tourne dans votre navigateur ({backend})."},
    "web_backend_webgpu": {"en": "WebGPU, on the graphics card", "fr": "WebGPU, sur la carte graphique"},
    "web_backend_wasm": {"en": "WebAssembly, on the processor", "fr": "WebAssembly, sur le processeur"},
    "web_ready_fallback": {
        "en": "Ready: everything runs in your browser ({backend}). WebGPU did not work correctly on this device (an "
              "error, or a result that differed from the reference), so the demo uses the processor instead.",
        "fr": "Prêt : tout tourne dans votre navigateur ({backend}). WebGPU n'a pas fonctionné correctement sur cet "
              "appareil (une erreur, ou un résultat différent de la référence) : la démo utilise donc le processeur."},
    "web_load_error": {"en": "**The demo could not load:** {e}. Check your connection, then reload the page.",
                       "fr": "**La démo n'a pas pu se charger :** {e}. Vérifiez votre connexion, puis rechargez la page."},
    "web_decode_error": {"en": "This file could not be read as an image ({e}). Use a PNG or JPEG file.",
                         "fr": "Ce fichier n'a pas pu être lu comme une image ({e}). Utilisez un fichier PNG ou JPEG."},
    "web_dicom": {"en": "DICOM files are not supported in the browser demo: convert them to PNG, or use the local app "
                        "(it anonymizes DICOM files when reading them).",
                  "fr": "Les fichiers DICOM ne sont pas pris en charge dans la démo du navigateur : convertissez-les en "
                        "PNG, ou utilisez l'application locale (elle anonymise les fichiers DICOM à la lecture)."},
    "web_drop": {"en": "Drop a chest X-ray here, paste it (Ctrl+V), or", "fr": "Déposez une radiographie thoracique ici, collez-la (Ctrl+V), ou"},
    "web_choose": {"en": "choose a file", "fr": "choisissez un fichier"},
    "web_remove": {"en": "Remove the image", "fr": "Retirer l'image"},
    "web_quick": {"en": "Quick picks:", "fr": "Choix rapides :"},
    "web_text_model": {
        "en": "It downloads the text model ({mb} MB) once, the first time you use it.",
        "fr": "Elle télécharge le modèle de texte ({mb} Mo) une fois, à la première utilisation."},
    "web_heat_time": {
        "en": " In your browser they are computed for the first {n} cards only: about {passes} model passes, roughly "
              "{s} s on this device.",
        "fr": " Dans votre navigateur, elles sont calculées pour les {n} premières cartes seulement : environ {passes} "
              "passages du modèle, soit à peu près {s} s sur cet appareil."},
    "web_heat_progress": {"en": "Computing heatmaps: {done} of {total} model passes…",
                          "fr": "Calcul des cartes de chaleur : {done} passages du modèle sur {total}…"},
    "web_cancel": {"en": "Cancel", "fr": "Annuler"},
    "web_busy": {"en": "Searching…", "fr": "Recherche…"},
    "web_region_compressed": {
        "en": "In the browser, region features are compressed (PCA to {d} dimensions, {storage}): on {n} validation "
              "region searches, the top result was the same as with the full features in {top1} of cases, and the "
              "whole list of 5 in {full}.",
        "fr": "Dans le navigateur, les caractéristiques de région sont compressées (ACP à {d} dimensions, {storage}) : "
              "sur {n} recherches de région de validation, le premier résultat était le même qu'avec les "
              "caractéristiques complètes dans {top1} des cas, et la liste entière des 5 dans {full}."},
    "web_about_model": {
        "en": "**Model.** BiomedCLIP ViT-B/16 image and text towers exported to ONNX (weights stored as float16, "
              "arithmetic in float32) and run by onnxruntime-web {v} in your browser; {dim}-d L2-normalized embeddings, "
              "exact search over all {n} archive vectors, similarity = cosine. Research prototype: see README.md and "
              "DATA.md for evaluation, data sources and licences.",
        "fr": "**Modèle.** Les tours image et texte de BiomedCLIP ViT-B/16, exportées en ONNX (poids stockés en "
              "float16, calculs en float32) et exécutées par onnxruntime-web {v} dans votre navigateur ; plongements de "
              "dimension {dim} normalisés L2, recherche exacte parmi les {n} vecteurs de l'archive, similarité = "
              "cosinus. Prototype de recherche : voir README.md et DATA.md pour l'évaluation, les sources des données "
              "et les licences."},
    "web_about_guard": {
        "en": "In the browser the thresholds were recalibrated on the browser model's embeddings of the same "
              "validation images (each lowered by {delta}); they give the Python app's decision on {same} of the {n} "
              "validation, test and unsupported-type images checked.",
        "fr": "Dans le navigateur, les seuils ont été recalibrés sur les plongements du modèle du navigateur pour les "
              "mêmes images de validation (chacun abaissé de {delta}) ; ils donnent la décision de l'application "
              "Python pour {same} des {n} images de validation, de test et de types non pris en charge vérifiées."},
    "web_about_guard_diff": {
        "en": "The images that differ have a score exactly on a threshold, where the Python app's own answer depends "
              "on float32 rounding.",
        "fr": "Les images qui diffèrent ont un score exactement sur un seuil, où la réponse de l'application Python "
              "elle-même dépend de l'arrondi en float32."},
    "web_lang": {"en": "Language", "fr": "Langue"},
    "web_light": {"en": "Light mode", "fr": "Mode clair"},
    "web_dark": {"en": "Dark mode", "fr": "Mode sombre"},
    "web_to_light": {"en": "Switch to light mode", "fr": "Passer en mode clair"},
    "web_to_dark": {"en": "Switch to dark mode", "fr": "Passer en mode sombre"},
    "web_skip": {"en": "Skip to the demo", "fr": "Aller à la démo"},
    "web_quick_aria": {"en": "Quick picks", "fr": "Choix rapides"},
    "web_back": {"en": "Project page", "fr": "Page du projet"},
    "web_nav": {"en": "Site", "fr": "Site"},
    "web_nav_demo": {"en": "Demo", "fr": "Démo"},
    "web_nav_features": {"en": "Features", "fr": "Fonctions"},
    "web_nav_how": {"en": "How it works", "fr": "Fonctionnement"},
    "web_nav_results": {"en": "Results", "fr": "Résultats"},
    "web_nav_data": {"en": "Data", "fr": "Données"},
    "web_nav_run": {"en": "Run it", "fr": "L'installer"},
    "web_title": {"en": "SimiRad demo", "fr": "Démo SimiRad"},
    "web_query_shown": {"en": "Query image", "fr": "Image requête"},
    "web_gallery_alt": {"en": "Result {n}", "fr": "Résultat {n}"},
}


def ui_data() -> dict:
    """docs/demo/ui.json: the Python app's UI strings (i18n.py) plus the web demo's own, display names, and the
    turbo colour map used by the heatmap overlays."""
    from matplotlib import colormaps

    from .app import DATASET_NAMES, TABLE_COLUMNS
    from .i18n import DATASET_NAMES_FR, FINDINGS_FR, MODALITIES_FR, STRINGS

    clash = set(STRINGS) & set(WEB_STRINGS)
    if clash:
        raise ValueError(f"web strings shadow app strings: {sorted(clash)}")
    turbo = colormaps["turbo"](np.linspace(0, 1, 256))[:, :3]
    return {"strings": {**STRINGS, **WEB_STRINGS}, "findings_fr": FINDINGS_FR, "dataset_names": DATASET_NAMES,
            "dataset_names_fr": DATASET_NAMES_FR, "modalities_fr": MODALITIES_FR, "table_columns": TABLE_COLUMNS,
            "turbo": [[round(float(c), 5) for c in rgb] for rgb in turbo]}


def text_tables() -> dict:
    """Data the JavaScript tokenizer (docs/demo/tokenizer.js) needs to clean text exactly like the Python app's
    BiomedCLIP tokenizer (open_clip HFTokenizer: ftfy.fix_text, html.unescape twice, whitespace clean): Python's
    whitespace set, ftfy's character tables and HTML entities, and html.unescape's tables."""
    import html as html_mod
    import html.entities

    import ftfy.chardata as fc

    def s(v):
        return "" if v is None else (chr(v) if isinstance(v, int) else v)

    return {
        "space": [c for c in range(0x110000) if chr(c).isspace()],
        "ligatures": {str(k): s(v) for k, v in fc.LIGATURES.items()},
        "width": {str(k): s(v) for k, v in fc.WIDTH_MAP.items()},
        "control": sorted(fc.CONTROL_CHARS),
        "c1": {str(c): bytes([c]).decode("sloppy-windows-1252") for c in range(0x80, 0xA0)},
        "ftfy_entities": dict(fc.HTML_ENTITIES),
        "html5": dict(html.entities.html5),
        "invalid_charrefs": {str(k): v for k, v in html_mod._invalid_charrefs.items()},
        "invalid_codepoints": sorted(html_mod._invalid_codepoints),
    }


META_COLUMNS = ["dataset", "label", "finding_labels", "institution", "country", "view", "sex", "age", "patient_id",
                "study_id", "item_id", "mesh"]
REPORT_KEYS = ("indication", "comparison", "findings", "impression", "report")
DICT_MAX = 400          # columns with at most this many distinct values are dictionary-encoded in meta.json


def _txt(v) -> str:
    return "" if v is None or (np.ndim(v) == 0 and pd.isna(v)) else str(v).strip()


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def build_assets(cfg, out: Path, guard_web: dict, image_model: str = "image_f16",
                 text_model: str = "text_f16", thumb: int = 256) -> dict:
    """Everything the browser demo loads, written to `out` (uploaded to the dataset repo's web/ folder):

      models/            image and text ONNX models (fp16 storage, float32 arithmetic) + vocab.txt
      embeddings.f32.bin archive embeddings [N, 512] float32 (the PyTorch vectors of the Python app's index)
      meta.json          per image (index order): source, labels, findings, view, sex, age, patient, study, ids,
                         MeSH, whether a report exists; columns with few values are dictionary-encoded
      reports/NN.json    reports of images NN*1000 .. NN*1000+999 (fetched for the shown results only)
      thumbs/NN/ID.jpg   result thumbnails (longest side `thumb` px)
      squares/NN/ID.png  the exact letterboxed 224 px image each archive vector was computed from (result heatmaps)
      regions.*.bin      region cell features after PCA (see region_check) + regions_basis.f32.bin [512, D]
      prompts.json       text embeddings of the finding quick picks (as the Python app embeds those words)
      examples/          example queries;  manifest.json: sizes, hashes, guard thresholds, notes, about text
    """
    import io as _io

    import pyarrow.parquet as pq

    from .data import StoreDataset
    from .i18n import LANGS
    from .index import SimiIndex
    from .textsearch import quality_note
    from .vocab import VOCAB

    bundle = Path(cfg["web"]["bundle_dir"])
    index = SimiIndex.load(bundle / "index")
    meta = index.meta.reset_index(drop=True)
    n = len(meta)
    out.mkdir(parents=True, exist_ok=True)
    models_src = Path(cfg["web"]["build_dir"]) / "models"
    (out / "models").mkdir(exist_ok=True)
    for name in (f"{image_model}.onnx", f"{text_model}.onnx", "vocab.txt"):
        dst = out / "models" / name
        if not dst.exists() or dst.stat().st_size != (models_src / name).stat().st_size:
            shutil.copyfile(models_src / name, dst)

    emb = index.index.reconstruct_n(0, n).astype(np.float32)
    (out / "embeddings.f32.bin").write_bytes(emb.tobytes())

    cols = {}
    for c in META_COLUMNS:
        vals = [_txt(v) for v in meta[c]] if c in meta else [""] * n
        uniq = list(dict.fromkeys(vals))
        if len(uniq) <= DICT_MAX:
            code = {v: i for i, v in enumerate(uniq)}
            cols[c] = {"values": uniq, "codes": [code[v] for v in vals]}
        else:
            cols[c] = vals
    has_report = [any(_txt(r.get(k)) for k in REPORT_KEYS) for _, r in meta.iterrows()]
    cols["has_report"] = [int(h) for h in has_report]
    (out / "meta.json").write_text(json.dumps({"n": n, "columns": cols}, ensure_ascii=False, separators=(",", ":")),
                                   encoding="utf-8")

    (out / "reports").mkdir(exist_ok=True)
    for s in range(0, n, 1000):
        shard = {}
        for i in range(s, min(s + 1000, n)):
            if has_report[i]:
                r = meta.iloc[i]
                shard[str(i)] = {k: _txt(r.get(k)) for k in REPORT_KEYS if _txt(r.get(k))}
        (out / "reports" / f"{s // 1000:02d}.json").write_text(json.dumps(shard, ensure_ascii=False), encoding="utf-8")

    # thumbnails from the bundle's display JPEGs; squares from the local stores the archive was embedded from
    for f in sorted((bundle / "images").glob("*.parquet")):
        t = pq.read_table(f)
        for i, jpeg in zip(t.column("index_id").to_pylist(), t.column("jpeg").to_pylist()):
            p = out / "thumbs" / f"{i // 1000:02d}" / f"{i}.jpg"
            if p.exists():
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            im = Image.open(_io.BytesIO(jpeg)).convert("RGB")
            im.thumbnail((thumb, thumb), Image.BICUBIC)
            a = np.asarray(im)
            if (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all():
                im = im.convert("L")
            im.save(p, "JPEG", quality=85, optimize=True)
    rows = {}
    for src in sorted(meta["dataset"].unique()):
        ds = StoreDataset(cfg.path("store_dir"), src, "archive")
        rows.update({iid: (ds, j) for j, iid in enumerate(ds.meta["item_id"])})
    for i, iid in enumerate(meta["item_id"]):
        p = out / "squares" / f"{i // 1000:02d}" / f"{i}.png"
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        ds, j = rows[iid]
        a = np.asarray(ds.get_array(j))
        im = Image.fromarray(a)
        if a.ndim == 3 and (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all():
            im = Image.fromarray(a[..., 0])
        im.save(p, "PNG")

    # finding quick picks: the text embeddings the Python app computes for these words
    import open_clip
    import torch
    import torch.nn.functional as F

    from .textsearch import prompt_for

    name = cfg["embedding"]["models"]["biomedclip"]["name"]
    model, _ = open_clip.create_model_from_pretrained(name)
    model.eval()
    tok = open_clip.get_tokenizer(name)
    with torch.no_grad():
        pe = F.normalize(model.encode_text(tok([prompt_for(f) for f in VOCAB])), dim=-1).numpy()
    (out / "prompts.json").write_text(json.dumps({f: [round(float(x), 8) for x in v] for f, v in zip(VOCAB, pe)}),
                                      encoding="utf-8")

    (out / "examples").mkdir(exist_ok=True)
    examples = json.loads((bundle / "examples" / "examples.json").read_text(encoding="utf-8"))
    for e in examples:
        shutil.copyfile(bundle / "examples" / e["file"], out / "examples" / e["file"])
    # reference for the browser's self-test: the Python app's embedding of the first example (app.encode_query)
    from .data import letterbox
    from .embed import get_encoder

    enc = get_encoder("biomedclip", cfg)
    with Image.open(out / "examples" / examples[0]["file"]) as im:
        ref = enc.encode([letterbox(im.convert("RGB"), 224)])[0]
    check = {"file": examples[0]["file"], "embedding": [round(float(x), 8) for x in ref]}
    from .guard import GUARD_FILE, Guard

    guard_web = {**guard_web, "modalities": Guard.load(bundle / "index" / GUARD_FILE).modalities}
    n_reports = int((meta["report"].astype(str).str.len() > 0).sum()) if "report" in meta else 0

    csv = bundle / "text_search.csv"
    inst = meta.groupby("dataset")["institution"].first().to_dict()
    counts = meta["dataset"].value_counts().to_dict()
    files = file_table(out)
    manifest = {
        "version": pd.Timestamp.now().strftime("%Y%m%d%H%M"), "count": n, "dim": int(emb.shape[1]),
        "image_model": f"models/{image_model}.onnx", "text_model": f"models/{text_model}.onnx",
        "vocab": "models/vocab.txt", "datasets": {d: {"n": int(counts[d]), "institution": inst.get(d, "")}
                                                   for d in sorted(counts)},
        "guard": guard_web, "findings_vocab": list(VOCAB), "regions": None,
        "heatmap": {"grid": int(cfg["web"]["heatmap_grid"]), "cards": int(cfg["web"]["heatmap_cards"])},
        "text_note": {lang: quality_note(csv, False, lang) for lang in LANGS},
        "text_short": {lang: quality_note(csv, True, lang) for lang in LANGS},
        "examples": examples, "files": files, "thumb_px": thumb, "check": check, "n_reports": n_reports,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------------- the "same findings" ranking

class FindingsNet(torch.nn.Module):
    """RAD-DINO + the public projection head as one graph: pixels [b, 3, 518, 518] (letterboxed, RAD-DINO's mean and
    std) -> unit vector [b, 256] in the projection space (projected.ProjectedRanking.encode)."""

    def __init__(self, raddino, head):
        super().__init__()
        self.raddino, self.head = raddino, head

    def forward(self, pixels):
        f = F.normalize(self.raddino(pixel_values=pixels).pooler_output, dim=-1)
        h = self.head.body((f - self.head.mean) / self.head.std)
        return F.normalize(h, dim=-1)


def _public_rows(cfg, meta: pd.DataFrame) -> pd.DataFrame:
    """The public index rows with the store and row each archive image was embedded from (by item id)."""
    from .data import StoreDataset

    where = {}
    for src in sorted(meta["dataset"].unique()):
        ds = StoreDataset(cfg.path("store_dir"), src, "archive")
        where.update({iid: (f"{src}_archive", j) for j, iid in enumerate(ds.meta["item_id"])})
    rows = [where[i] for i in meta["item_id"]]
    return pd.DataFrame({"store": [r[0] for r in rows], "store_row": [r[1] for r in rows]})


def findings_assets(cfg, out: Path, build: Path, per_source: int = 20) -> tuple[dict, str]:
    """The "same findings" ranking for the public demo: the projected archive (hosted bundle: findings/projection.npy
    and the head; browser: projection.f32.bin), and RAD-DINO + the public head exported to ONNX (fp16 storage, float32
    arithmetic), checked against PyTorch on validation images of the public sources."""
    from .data import StoreDataset, load_image_file
    from .embed import RadDinoEncoder, rad_dino_tensor
    from .findings import load_head
    from .index import SimiIndex
    from .projected import ENCODER, PUBLIC_HEAD, RANK_P10, ProjectedRanking, archive_projection

    bundle = Path(cfg["web"]["bundle_dir"])
    meta = SimiIndex.load(bundle / "index").meta.reset_index(drop=True)
    head_path = cfg.root / PUBLIC_HEAD
    head = load_head(head_path)
    archive = archive_projection(cfg, _public_rows(cfg, meta), head)
    (bundle / "findings").mkdir(exist_ok=True)
    np.save(bundle / "findings" / "projection.npy", archive)
    shutil.copyfile(head_path, bundle / "findings" / f"{ENCODER}_projection.pt")
    (out / "projection.f32.bin").write_bytes(archive.astype(np.float32).tobytes())

    enc = RadDinoEncoder(cfg["embedding"]["models"][ENCODER]["name"], device="cpu")
    net = FindingsNet(enc.model, head).eval()
    fp32, f16 = build / "models" / "findings_fp32.onnx", build / "models" / "findings_f16.onnx"
    with torch.no_grad():
        torch.onnx.export(net, torch.zeros(1, 3, 518, 518), fp32, input_names=["pixels"], output_names=["embedding"],
                          opset_version=17, dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}},
                          dynamo=False)
    fp16_storage(fp32, f16)
    shutil.copyfile(f16, out / "models" / "findings_f16.onnx")

    # check: validation images of the public sources (never the test queries), PyTorch vs ONNX
    ranking = ProjectedRanking(enc, head, archive, public=True)
    sessions = {"fp32": session(fp32), "f16": session(f16)}
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for src in sorted(meta["dataset"].unique()):
        v = StoreDataset(cfg.path("store_dir"), src, "val")
        for i in rng.choice(len(v), min(per_source, len(v)), replace=False):
            path = str(v.meta["image_path"].iloc[int(i)])
            img = load_image_file(path)[0].convert("RGB") if path and Path(path).exists() else \
                Image.fromarray(v.get_array(int(i)))
            ref = ranking.encode(img)
            x = rad_dino_tensor(img).numpy()[None]
            top_ref = np.argsort(-(archive @ ref), kind="stable")[:10]
            row = {"source": src}
            for name, sess in sessions.items():
                e = sess.run(None, {"pixels": x})[0][0]
                top = np.argsort(-(archive @ e), kind="stable")[:10]
                row[f"{name} cosine"] = float(e @ ref / np.linalg.norm(e))
                row[f"{name} same top-1"] = bool(top[0] == top_ref[0])
                row[f"{name} top-10 overlap"] = len(set(top) & set(top_ref)) / 10
            rows.append(row)
    t = pd.DataFrame(rows)
    summ = {name: {"cosine min": float(t[f"{name} cosine"].min()), "cosine mean": float(t[f"{name} cosine"].mean()),
                   "same top-1": float(t[f"{name} same top-1"].mean()),
                   "top-10 overlap": float(t[f"{name} top-10 overlap"].mean()),
                   "MB": (fp32 if name == "fp32" else f16).stat().st_size / 1e6} for name in sessions}
    md = (f"## The same-findings model for the browser (RAD-DINO + public projection head, ONNX)\n\n"
          f"{len(t)} validation images of the public sources ({per_source} per source), the original files, "
          "letterboxed to 518 px. ONNX Runtime (CPU) vs PyTorch: cosine of the 256-d vector, and the top 10 in the "
          "public archive's projection.\n\n| model | size | cosine min | cosine mean | same top-1 | top-10 overlap |\n"
          "|---|---|---|---|---|---|\n" + "".join(
              f"| {name} | {v['MB']:.0f} MB | {v['cosine min']:.6f} | {v['cosine mean']:.6f} | {v['same top-1']:.0%} | "
              f"{v['top-10 overlap']:.1%} |\n" for name, v in summ.items()))
    info = {"model": "models/findings_f16.onnx", "archive": "projection.f32.bin", "dim": int(archive.shape[1]),
            "size": 518, "mean": 0.5307, "std": 0.2583, "p10": list(RANK_P10["public"]),
            "version": _sha256(out / "projection.f32.bin")[:12]}
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    m["findings"] = info
    m["files"] = file_table(out)
    m["version"] = pd.Timestamp.now().strftime("%Y%m%d%H%M")
    (out / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    return summ, md


def file_table(out: Path) -> dict:
    """Sizes and hashes of the large files (progress bars and cache checks); per-image files are left out."""
    files = {}
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        if p.is_file() and not rel.startswith(("thumbs/", "squares/", "reports/", "examples/", "regions/")) \
                and rel != "manifest.json":
            files[rel] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
    return files


def add_regions(cfg, out: Path, basis: np.ndarray, dims: int, storage: str = "int8", agreement: dict | None = None,
                exact: bool = False) -> dict:
    """Write the region features for the browser and record them in manifest.json.

    Compressed features (uncentred PCA to `dims`, int8 with one scale per component, or float16) rank every archive
    image; with `exact`, the browser then re-ranks a shortlist with the full float16 features the Python app uses,
    fetched by byte range from regions_full.f16.bin (image i, row r: offset ((i * 7 + r) * 7) * 512 * 2)."""
    bundle = Path(cfg["web"]["bundle_dir"])
    full = np.load(bundle / "index" / "regions.npy", mmap_mode="r")
    n = len(full)
    u = basis[:, :dims].astype(np.float32)
    z = np.concatenate([(np.asarray(full[s:s + 1024], np.float32) @ u) for s in range(0, n, 1024)])
    if storage == "int8":
        zq, scale = quantize_int8(z)
        rfile = "regions.i8.bin"
    elif storage == "int4":                              # two values per byte, low nibble first, stored as v + 8
        s = np.maximum(np.abs(z).reshape(-1, z.shape[-1]).max(0), 1e-12) / 7.0
        v = (np.clip(np.round(z / s), -7, 7) + 8).astype(np.uint8).reshape(-1, dims)
        zq, scale = (v[:, 0::2] | (v[:, 1::2] << 4)).astype(np.uint8), s.astype(np.float32)
        rfile = "regions.i4.bin"
    else:
        zq, scale = z.astype(np.float16), np.ones(z.shape[-1], np.float32)
        rfile = "regions.f16.bin"
    (out / rfile).write_bytes(np.ascontiguousarray(zq).tobytes())
    (out / "regions_basis.f32.bin").write_bytes(np.ascontiguousarray(u).tobytes())
    if exact:
        dst = out / "regions_full.f16.bin"
        if not dst.exists() or dst.stat().st_size != full.nbytes:
            with open(dst, "wb") as f:
                for s in range(0, n, 1024):
                    f.write(np.ascontiguousarray(full[s:s + 1024], dtype=np.float16).tobytes())
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["regions"] = {"grid": 7, "dims": int(dims), "storage": storage, "file": rfile,
                           "basis": "regions_basis.f32.bin", "scale": [float(x) for x in scale],
                           "full": "regions_full.f16.bin" if exact else None, "full_dim": int(full.shape[-1]),
                           "agreement": agreement or {}}
    manifest["files"] = file_table(out)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest["regions"]


_KW_KIND = {"label": 0, "mesh": 1, "report": 2}
_KW_STATUS = {"positive": 0, "uncertain": 1, "historical": 2}
_KW_FIELD = {"findings": 0, "impression": 1, "report": 2}


def _u16(text: str) -> int:
    """Length in UTF-16 code units (how JavaScript strings count)."""
    return len(text.encode("utf-16-le")) // 2


def keyword_data(meta: pd.DataFrame) -> dict:
    """What the browser's keyword search (docs/demo/keyword.js) needs: the query vocabulary of keyword.py and, per
    finding, the evidence of every archive image, computed by the Python app's own code (keyword.KeywordIndex) so
    that both find exactly the same exams. An evidence item is [kind, status, detail] for a label or MeSH tag, and
    [2, status, field, clause start, clause end, mention start, mention end] for a report sentence: offsets into the
    field's text as reports/NN.json holds it (clause) and into the clause (mention), in UTF-16 code units."""
    from . import keyword as K

    meta = meta.reset_index(drop=True)
    kw = K.KeywordIndex(meta)
    evidence = {}
    for c in K.CONCEPTS:
        rows = []
        for row, evs in sorted(kw.evidence(c).items()):
            texts = dict(K.report_fields(meta.iloc[row].to_dict())) if any(e.kind == "report" for e in evs) else {}
            enc = []
            for e in evs:
                if e.kind != "report":
                    enc.append([_KW_KIND[e.kind], _KW_STATUS[e.status], e.detail])
                    continue
                text, (a, b), (ms, me) = texts[e.field], e.offsets, e.span
                assert text[a:b] == e.detail, (row, e)
                a16 = _u16(text[:a])
                enc.append([2, _KW_STATUS[e.status], _KW_FIELD[e.field], a16, a16 + _u16(e.detail),
                            _u16(e.detail[:ms]), _u16(e.detail[:me])])
            rows.append([int(row), enc])
        evidence[c] = rows
    return {
        "concepts": K.CONCEPTS, "forms": [[" ".join(f), c] for f, c in K.form_table()],
        "neg": K.NEG_WORDS, "end": K.SCOPE_END_WORDS, "any": K.ANY_WORDS, "all": K.ALL_WORDS, "stop": K.STOP_WORDS,
        "report_datasets": sorted(kw.report_datasets), "fields": list(_KW_FIELD), "evidence": evidence,
    }


def keyword_assets(cfg, out: Path) -> dict:
    """Write keywords.json for the public archive and record it in manifest.json."""
    from .index import SimiIndex

    meta = SimiIndex.load(Path(cfg["web"]["bundle_dir"]) / "index").meta
    data = keyword_data(meta)
    (out / "keywords.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"] = file_table(out)
    manifest["keywords"] = {"file": "keywords.json", "version": manifest["files"]["keywords.json"]["sha256"][:12]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest["keywords"]


def _js_query(q) -> dict:
    return {"text": q.text, "include": q.include, "exclude": q.exclude, "mode": q.mode, "unused": q.unused}


def keyword_parity(data: dict, meta: pd.DataFrame, cases: list[dict]) -> list[str]:
    """Run the browser's keyword.js in Node on `cases` ({"text", "mode", optional "mask" and "similarity"}) and
    compare every parsed query, ranked match, tier, count and evidence kind with keyword.py. Returns the
    differences (empty when both agree)."""
    import subprocess
    import tempfile

    from . import keyword as K

    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is needed to run docs/demo/keyword.js")
    meta = meta.reset_index(drop=True)
    datasets = meta["dataset"].astype(str).tolist()
    frontal = ((meta["view"].astype(str) == "frontal").astype(int).tolist() if "view" in meta
               else [0] * len(meta))
    script = Path(__file__).resolve().parents[2] / "scripts" / "keyword_parity.mjs"
    with tempfile.TemporaryDirectory() as d:
        inp = Path(d) / "cases.json"
        inp.write_text(json.dumps({"data": data, "datasets": datasets, "frontal": frontal, "cases": cases}),
                       encoding="utf-8")
        run = subprocess.run([node, str(script), str(inp)], capture_output=True, text=True, encoding="utf-8")
    if run.returncode:
        raise RuntimeError(run.stderr[-2000:])
    js = json.loads(run.stdout)
    kw = K.KeywordIndex(meta)
    diffs = []
    for c, j in zip(cases, js):
        q = K.parse_query(c["text"])
        mask = np.array(c["mask"], bool) if c.get("mask") is not None else None
        sim = np.array(c["similarity"], np.float64) if c.get("similarity") is not None else None
        r = kw.search(q, c.get("mode", "all"), mask, sim)
        py = {"query": _js_query(q), "mode": r.mode, "rows": [m.row for m in r.matches],
              "tiers": [m.tier for m in r.matches], "n": [m.n for m in r.matches], "counts": r.counts,
              "evidence": [{k: [[e.kind, e.status] for e in v] for k, v in m.evidence.items()} for m in r.matches[:20]]}
        for key, v in py.items():
            if v != j.get(key):
                diffs.append(f"{c['text']!r} ({c.get('mode', 'all')}): {key} differs: python {str(v)[:160]} / "
                             f"javascript {str(j.get(key))[:160]}")
    return diffs


def keyword_cases(meta: pd.DataFrame, emb: np.ndarray | None = None, n_image: int = 10, seed: int = 0) -> list[dict]:
    """Queries for keyword_parity: every finding alone in both modes, combinations, exclusions, French, unknown
    words, a source filter, and finding queries ranked by similarity to `n_image` archive images."""
    from . import keyword as K

    rng = np.random.default_rng(seed)
    texts = [*K.CONCEPTS, "effusion and cardiomegaly", "effusion or cardiomegaly", "pneumonia or tuberculosis or edema",
             "effusion without pneumothorax", "-pneumonia opacity", "no pneumothorax but effusion",
             "épanchement pleural sans pneumothorax", "pneumonie virale", "cardiomégalie et œdème", "pas de pneumonie",
             "small left lower lobe pneumonia", "pacemaker", "Pleural effusions", "enlarged heart", "TB", "x-ray: nodules",
             "normal chest", "atelectasis / opacity", "nodule et masse"]
    cases = [{"text": t, "mode": m} for t in texts for m in ("all", "any")]
    ds = meta["dataset"].astype(str).to_numpy()
    for src in sorted(set(ds)):
        cases.append({"text": "pneumonia or effusion or nodule", "mode": "all", "mask": (ds == src).astype(int).tolist()})
    if emb is not None:
        for i in rng.choice(len(emb), min(n_image, len(emb)), replace=False):
            sim = (emb @ emb[i]).astype(np.float32)
            for t in ("pneumonia", "effusion or cardiomegaly", "no finding"):
                cases.append({"text": t, "mode": "all", "similarity": [float(x) for x in sim]})
    return cases


def region_basis(cells: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Uncentred PCA of the archive's cell features [N, 49, 512] (eigenvectors of the second-moment matrix, largest
    first): a cell c is stored as z = U_D^T c, so a window's sum is U_D z_sum and its cosine with a query region q
    becomes (U_D^T q) . z_sum / |z_sum| (exact up to the dropped components)."""
    d = cells.shape[-1]
    m = np.zeros((d, d), np.float64)
    for s in range(0, len(cells), chunk):
        x = np.asarray(cells[s:s + chunk], np.float32).reshape(-1, d).astype(np.float64)
        m += x.T @ x
    vals, vecs = np.linalg.eigh(m)
    order = np.argsort(vals)[::-1]
    return vecs[:, order].astype(np.float32), vals[order]


def quantize_int8(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One scale per component: q = round(z / s), s = max|z| / 127."""
    s = np.maximum(np.abs(z).reshape(-1, z.shape[-1]).max(0), 1e-12) / 127.0
    return np.clip(np.round(z / s), -127, 127).astype(np.int8), s.astype(np.float32)


def compressed_region_scores(z: np.ndarray, scale: np.ndarray | None, q_d: np.ndarray, cells, grid: int = 7,
                             shift: int = 1) -> np.ndarray:
    """RegionIndex.scores on compressed features z [N, grid*grid, D] (int8 with per-component `scale`, or float):
    the best cosine over the box shifted by up to `shift` cells. What the browser computes."""
    r0, r1, c0, c1 = cells
    zz = z.reshape(len(z), grid, grid, -1)
    q = q_d * (scale if scale is not None else 1.0)       # (q . (s * zsum)) = ((q * s) . zsum)
    best = np.full(len(z), -np.inf, np.float32)
    for dr in range(-shift, shift + 1):
        for dc in range(-shift, shift + 1):
            if not (r0 + dr >= 0 and r1 + dr < grid and c0 + dc >= 0 and c1 + dc < grid):
                continue
            win = zz[:, r0 + dr:r1 + dr + 1, c0 + dc:c1 + dc + 1].astype(np.float32).sum((1, 2))
            norm = np.linalg.norm(win * (scale if scale is not None else 1.0), axis=1)
            best = np.maximum(best, (win @ q) / np.maximum(norm, 1e-12))
    return best


def region_check(cfg, bundle: Path, dims=(32, 48, 64, 96, 128), per_source: int = 100, boxes: int = 2):
    """Region search with compressed archive features vs the full float16 features the Python app uses, on random
    boxes over validation queries of the public sources: same top-1 and top-10 overlap."""
    import torch

    from .data import StoreDataset
    from .embed import get_encoder
    from .region import RegionIndex, cell_features

    full = np.load(bundle / "index" / "regions.npy")                  # [N, 49, 512] float16, in memory
    reg = RegionIndex(full)
    u, vals = region_basis(full)
    energy = np.cumsum(vals) / vals.sum()
    rng = np.random.default_rng(cfg.seed)
    images = []
    for src in cfg["deploy"]["public_sources"]:
        val = StoreDataset(cfg.path("store_dir"), src, "val")
        images += [Image.fromarray(val.get_array(int(i))) for i in rng.choice(len(val), min(per_source, len(val)), False)]
    enc = get_encoder("biomedclip", cfg)
    with torch.no_grad():
        qcells = np.concatenate([cell_features(enc, images[s:s + 32]) for s in range(0, len(images), 32)])
    searches = []
    for qc in qcells:
        for _ in range(boxes):
            h, w = rng.integers(1, 5, size=2)
            r0, c0 = rng.integers(0, 8 - h), rng.integers(0, 8 - w)
            searches.append((qc, (int(r0), int(r0 + h - 1), int(c0), int(c0 + w - 1))))
    ref_top = []
    for qc, cells in searches:
        sc, _ = reg.scores(qc, cells)
        ref_top.append(np.argsort(-sc, kind="stable")[:10])
    rows = []
    for d in dims:
        ud = u[:, :d]
        z = np.concatenate([(np.asarray(full[s:s + 1024], np.float32) @ ud) for s in range(0, len(full), 1024)])
        for kind in ("float16", "int8"):
            if kind == "int8":
                zq, scale = quantize_int8(z)
            else:
                zq, scale = z.astype(np.float16), None
            top1, overlap = [], []
            for (qc, cells), ref in zip(searches, ref_top):
                r0, r1, c0, c1 = cells
                q = qc.reshape(7, 7, -1)[r0:r1 + 1, c0:c1 + 1].mean((0, 1)).astype(np.float32)
                q /= max(float(np.linalg.norm(q)), 1e-12)
                sc = compressed_region_scores(zq, scale, q @ ud, cells)
                top = np.argsort(-sc, kind="stable")[:10]
                top1.append(top[0] == ref[0])
                overlap.append(len(set(top) & set(ref)) / 10)
            rows.append({"dims": d, "storage": kind, "energy kept": f"{energy[d - 1]:.4f}",
                         "MB": round(zq.nbytes / 1e6, 1), "same top-1": float(np.mean(top1)),
                         "top-10 overlap": float(np.mean(overlap))})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows), u, len(searches)


def dataset_card(manifest: dict, guard_md: str) -> str:
    counts = "\n".join(f"| {d} | {v['institution']} | {v['n']:,} |" for d, v in sorted(manifest["datasets"].items()))
    return f"""---
license: other
license_name: mixed-source-licences
pretty_name: SimiRad public archive (browser demo)
tags: [medical-imaging, chest-x-ray, image-retrieval, onnx]
---

# SimiRad public archive

Files of the [SimiRad browser demo](https://lawl1et-1.github.io/simirad/demo/), which runs entirely in the visitor's
browser (onnxruntime-web): {manifest['count']:,} chest X-rays from three institutions, as small thumbnails (longest side
{manifest['thumb_px']} px) and as the exact 224 px images their embeddings were computed from, with their metadata and
reports, BiomedCLIP embeddings, compressed region features, the guard calibration and the ONNX models.
Code and documentation: https://github.com/Lawl1et-1/simirad.

**Research prototype, not a medical device. Not for clinical use.**

| Source | Institution | Images |
|---|---|---|
{counts}

## Licences and attribution (each source keeps its own terms)

- **IU X-Ray** (Indiana University Chest X-ray Collection, Open-i, U.S. National Library of Medicine):
  [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Non-commercial use only; images and
  reports are shared unmodified apart from format and size. Demner-Fushman et al., JAMIA 2016.
- **NIH ChestX-ray14** (NIH Clinical Center, subset `images_001`): no restrictions on use; please cite Wang et al.,
  CVPR 2017, and acknowledge the NIH Clinical Center.
- **Kermany et al.** (Guangzhou Women and Children's Medical Center, Mendeley Data):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kermany et al., Cell 2018.
- **DermaMNIST** (MedMNIST v2, Yang et al., Scientific Data 2023; derived from HAM10000, Tschandl et al., Scientific
  Data 2018): one test image, `web/examples/unsupported_dermoscopy_example.png`, the demo's example of an image the
  guard refuses. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only.
- **BiomedCLIP** (Microsoft, MIT licence): `web/models/image_f16.onnx` and `text_f16.onnx` are exports of
  microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (weights stored as float16, arithmetic in float32).
- **RAD-DINO** (Microsoft, MIT licence): `web/models/findings_f16.onnx` is microsoft/rad-dino followed by a small
  projection head trained by SimiRad on IU X-Ray, NIH ChestX-ray14 and Kermany only (the "same findings" ranking);
  `projection.f32.bin` is the archive in that space.

The Montgomery and Shenzhen tuberculosis sets are **not** included: NLM asks not to share them outside a research
group. Full citations, checksums and known biases: [DATA.md](https://github.com/Lawl1et-1/simirad/blob/main/DATA.md).

## Layout (`web/`)

`manifest.json` (sizes, hashes, thresholds), `models/` (ONNX image and text towers, vocabulary), `embeddings.f32.bin`
(archive embeddings, float32), `meta.json`, `reports/`, `thumbs/`, `squares/`, `regions*.bin`, `prompts.json`,
`keywords.json` (the keyword search's evidence: labels, MeSH tags and report sentences per finding),
`models/findings_f16.onnx` + `projection.f32.bin` (the "same findings" ranking: RAD-DINO + projection head, and the
archive projected, float32), `examples/`.

{guard_md}
"""


def upload(cfg, staging: Path) -> str:
    """Push the staging folder (README.md + web/) to the dataset repo. The token comes from the Hugging Face login
    (HF_HOME); an HF_TOKEN environment variable, if set, takes precedence, so unset it if it is an old read-only one."""
    from huggingface_hub import HfApi

    api = HfApi()
    repo = cfg["deploy"]["dataset_repo"]
    api.create_repo(repo, repo_type="dataset", exist_ok=True)
    present = set(api.list_repo_files(repo, repo_type="dataset"))
    web = staging / "web"
    # one commit per group (a few hundred MB, at most ~1,000 files); per-image folders already there are skipped
    groups = [("top-level files, models, reports, examples",
               ["README.md", "web/*.json", "web/*.bin", "web/models/*", "web/reports/*", "web/examples/*"], False)]
    for kind in ("thumbs", "squares"):
        groups += [(f"{kind}/{d.name}", [f"web/{kind}/{d.name}/*"], True) for d in sorted((web / kind).iterdir())]
    for name, patterns, skippable in groups:
        if skippable:
            local = {p.relative_to(staging).as_posix() for pat in patterns for p in staging.glob(pat)}
            if local <= present:
                continue
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(staging), allow_patterns=patterns,
                          commit_message=f"web demo: {name}")
        print(f"[upload] {name}", flush=True)
    return f"https://huggingface.co/datasets/{repo}"


def main(argv: list[str] | None = None) -> None:
    from .config import load_config, set_seed

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--step", choices=["export", "validate", "guard", "assets", "regions", "keywords", "findings", "ui",
                                       "upload"],
                    required=True)
    ap.add_argument("--region-dims", type=int, default=None)
    ap.add_argument("--region-storage", choices=["int4", "int8", "float16"], default="int4")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    build = Path(cfg["web"]["build_dir"])
    staging = build / "upload"
    site = staging / "web"
    bundle = Path(cfg["web"]["bundle_dir"])
    results = cfg.path("results_dir")
    if args.step == "export":
        for k, p in export_models(cfg, build / "models").items():
            print(f"[web] {k}: {p.stat().st_size / 1e6:.0f} MB")
        for k in ("image", "text"):
            print(k, fp16_storage(build / "models" / f"{k}_fp32.onnx", build / "models" / f"{k}_f16.onnx"))
    elif args.step == "validate":
        md = validate_models(cfg, build / "models", bundle)
        (results / "web_models.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.step == "guard":
        web, md = guard_check(cfg, build / "models", bundle)
        (build / "guard_web.json").write_text(json.dumps(web, indent=2), encoding="utf-8")
        (results / "web_guard.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.step == "assets":
        guard = json.loads((build / "guard_web.json").read_text(encoding="utf-8"))
        m = build_assets(cfg, site, guard)
        print(f"[web] {site}: " + ", ".join(f"{k} {v['bytes'] / 1e6:.1f} MB" for k, v in m["files"].items()))
    elif args.step == "regions":
        dims = args.region_dims or int(cfg["web"]["region_dims"])
        basis = np.load(build / "check" / "region_basis.npy")
        agreement = json.loads((build / "check" / "region_agreement.json").read_text(encoding="utf-8")) \
            if (build / "check" / "region_agreement.json").exists() else {}
        print(add_regions(cfg, site, basis, dims, args.region_storage, agreement))
    elif args.step == "keywords":
        info = keyword_assets(cfg, site)
        size = (site / "keywords.json").stat().st_size
        print(f"[web] keywords.json: {size / 1e6:.2f} MB, version {info['version']}")
        from .index import SimiIndex

        index = SimiIndex.load(bundle / "index")
        meta = index.meta.reset_index(drop=True)
        emb = index.index.reconstruct_n(0, len(meta)).astype(np.float32)
        data = json.loads((site / "keywords.json").read_text(encoding="utf-8"))
        cases = keyword_cases(meta, emb)
        diffs = keyword_parity(data, meta, cases)
        print(f"[web] keyword.js against keyword.py: {len(cases)} queries, {len(diffs)} differences")
        for d in diffs[:20]:
            print("   ", d)
        if diffs:
            raise SystemExit(1)
    elif args.step == "findings":
        summ, md = findings_assets(cfg, site, build)
        (results / "web_findings.md").write_text(md, encoding="utf-8")
        print(md)
    elif args.step == "ui":
        demo = Path(__file__).resolve().parents[2] / "docs" / "demo"
        (demo / "ui.json").write_text(json.dumps(ui_data(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        (demo / "text_tables.json").write_text(json.dumps(text_tables(), ensure_ascii=False, separators=(",", ":")),
                                               encoding="utf-8")
    elif args.step == "upload":
        manifest = json.loads((site / "manifest.json").read_text(encoding="utf-8"))
        guard_md = (results / "web_guard.md").read_text(encoding="utf-8") if (results / "web_guard.md").exists() else ""
        (staging / "README.md").write_text(dataset_card(manifest, guard_md), encoding="utf-8")
        print("[web] uploaded:", upload(cfg, staging))


if __name__ == "__main__":
    main()
