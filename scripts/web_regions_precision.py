"""Region features: why int8 plateaus at 97.7% and float16 does not (follow-up to web_regions_variants.py).

Same 300 searches and cached reference; prints the shown top-1 and the shown list agreement of float16 and of int8
with outlier-robust (percentile) scales, all at 128 PCA dimensions.

    python scripts/web_regions_precision.py
"""
from pathlib import Path
import numpy as np, torch
from PIL import Image
from simirad.config import load_config
from simirad.data import StoreDataset
from simirad.embed import get_encoder
from simirad.guard import diversify
from simirad.index import SimiIndex
from simirad.region import RegionIndex, cell_features
from simirad.web import compressed_region_scores, quantize_int8
cfg = load_config(); bundle = Path(cfg["web"]["bundle_dir"]); check = Path(cfg["web"]["build_dir"]) / "check"
index = SimiIndex.load(bundle / "index"); full = np.load(bundle / "index" / "regions.npy"); reg = RegionIndex(full)
u = np.load(check / "region_basis.npy")
rng = np.random.default_rng(cfg.seed + 3)
images = []
for src in cfg["deploy"]["public_sources"]:
    val = StoreDataset(cfg.path("store_dir"), src, "val")
    images += [Image.fromarray(val.get_array(int(i))) for i in rng.choice(len(val), 50, False)]
enc = get_encoder("biomedclip", cfg)
with torch.no_grad():
    qcells = np.concatenate([cell_features(enc, images[s:s + 32]) for s in range(0, len(images), 32)])
searches = []
for qc in qcells:
    for _ in range(2):
        h, w = rng.integers(1, 5, size=2); r0, c0 = rng.integers(0, 8 - h), rng.integers(0, 8 - w)
        searches.append((qc, (int(r0), int(r0 + h - 1), int(c0), int(c0 + w - 1))))
ref = np.load(check / "region_reference.npz")
d = 128; ud = u[:, :d]
z = np.concatenate([(np.asarray(full[s:s + 1024], np.float32) @ ud) for s in range(0, len(full), 1024)])
zq, scale = quantize_int8(z); z16 = z.astype(np.float16)
for name, data, sc_ in (("int8", zq, scale), ("float16", z16, None)):
    same, gaps = 0, []
    for j, ((qc, cells), best) in enumerate(zip(searches, ref["best"])):
        r0, r1, c0, c1 = cells
        q = qc.reshape(7, 7, -1)[r0:r1 + 1, c0:c1 + 1].mean((0, 1)).astype(np.float32); q /= np.linalg.norm(q)
        sc = compressed_region_scores(data, sc_, q @ ud, cells)
        got = int(np.argmax(sc))
        if got == int(best): same += 1
        else:
            fs, _ = reg.scores(qc, cells)
            gaps.append((j, round(float(fs[int(best)] - fs[got]), 6), index.meta["patient_id"].iloc[int(best)] == index.meta["patient_id"].iloc[got]))
    print(name, "same top-1:", same, "/", len(searches), "| full-score gap of mismatches (search, gap, same patient):", gaps)

def final_list(scores):
    order = np.argsort(-scores, kind="stable")[:50]
    return list(diversify(index.results(order, scores[order]), index, 5)["index_id"])

def q8(z, pct):
    s = np.maximum(np.percentile(np.abs(z).reshape(-1, z.shape[-1]), pct, axis=0), 1e-12) / 127.0
    return np.clip(np.round(z / s), -127, 127).astype(np.int8), s.astype(np.float32)

variants = {"float16 D128": (z16, None)}
for pct in (99.9, 99.99):
    variants[f"int8 p{pct} D128"] = q8(z, pct)
for name, (data, sc_) in variants.items():
    t1 = fl = 0
    for (qc, cells), best, want in zip(searches, ref["best"], ref["final"]):
        r0, r1, c0, c1 = cells
        q = qc.reshape(7, 7, -1)[r0:r1 + 1, c0:c1 + 1].mean((0, 1)).astype(np.float32); q /= np.linalg.norm(q)
        sc = compressed_region_scores(data, sc_, q @ ud, cells)
        got = final_list(sc)
        t1 += got[0] == want[0]; fl += got == list(want)
    print(name, "shown top-1", t1, "/ 300, same shown list", fl, "/ 300")
