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


def main(argv: list[str] | None = None) -> None:
    from .config import load_config, set_seed

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--step", choices=["export", "validate", "all"], default="all")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    out = Path(cfg["web"]["build_dir"])
    if args.step in ("export", "all") and not (out / "models" / "image_int8.onnx").exists() or args.step == "export":
        paths = export_models(cfg, out / "models")
        for k, p in paths.items():
            print(f"[web] {k}: {p.stat().st_size / 1e6:.0f} MB")
    if args.step in ("validate", "all"):
        md = validate_models(cfg, out / "models", Path(cfg["web"]["bundle_dir"]))
        (cfg.path("results_dir") / "web_models.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
