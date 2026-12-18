"""Region features for the browser: how many PCA dimensions and how many bits per value are needed to reproduce the
Python app's region search? Measured on what the user sees (k = 5, one result per patient) and on the raw top-1,
over random boxes on validation queries of the public sources.

    python scripts/web_regions_variants.py     -> results/web_regions.md, D:/cache/simirad_web/check/region_basis.npy
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from simirad.config import load_config
from simirad.data import StoreDataset
from simirad.embed import get_encoder
from simirad.evaluate import to_markdown
from simirad.guard import diversify
from simirad.index import SimiIndex
from simirad.region import RegionIndex, cell_features
from simirad.web import compressed_region_scores, region_basis

cfg = load_config()
bundle = Path(cfg["web"]["bundle_dir"])
check = Path(cfg["web"]["build_dir"]) / "check"
index = SimiIndex.load(bundle / "index")
full = np.load(bundle / "index" / "regions.npy")
reg = RegionIndex(full)
u, vals = region_basis(full)
np.save(check / "region_basis.npy", u)
energy = np.cumsum(vals) / vals.sum()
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
        h, w = rng.integers(1, 5, size=2)
        r0, c0 = rng.integers(0, 8 - h), rng.integers(0, 8 - w)
        searches.append((qc, (int(r0), int(r0 + h - 1), int(c0), int(c0 + w - 1))))
K, NCAND = 5, 50
VARIANTS = [(64, 8), (96, 8), (128, 8), (160, 8), (192, 8), (256, 8), (128, 4)]


def final_list(scores):
    order = np.argsort(-scores, kind="stable")[:NCAND]
    return list(diversify(index.results(order, scores[order]), index, K)["index_id"])


cache = check / "region_reference.npz"
if cache.exists() and len(np.load(cache)["best"]) == len(searches):
    z = np.load(cache)
    ref = [(int(b), list(f)) for b, f in zip(z["best"], z["final"])]
else:
    ref = []
    for qc, cells in searches:
        sc, _ = reg.scores(qc, cells)
        ref.append((int(np.argmax(sc)), final_list(sc)))
    np.savez(cache, best=np.array([r[0] for r in ref]), final=np.array([r[1] for r in ref]))
print("reference done", flush=True)


def quantize(z, bits):
    lim = 2 ** (bits - 1) - 1
    s = np.maximum(np.abs(z).reshape(-1, z.shape[-1]).max(0), 1e-12) / lim
    return np.clip(np.round(z / s), -lim, lim).astype(np.int8), s.astype(np.float32)


rows = []
for d, bits in VARIANTS:
    ud = u[:, :d]
    z = np.concatenate([(np.asarray(full[s:s + 1024], np.float32) @ ud) for s in range(0, len(full), 1024)])
    zq, scale = quantize(z, bits)
    raw1, final, top1 = [], [], []
    for (qc, cells), (best, want) in zip(searches, ref):
        r0, r1, c0, c1 = cells
        q = qc.reshape(7, 7, -1)[r0:r1 + 1, c0:c1 + 1].mean((0, 1)).astype(np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        sc = compressed_region_scores(zq, scale, q @ ud, cells)
        got = final_list(sc)
        raw1.append(int(np.argmax(sc)) == best)
        final.append(got == want)
        top1.append(got[0] == want[0])
    rows.append({"dims": d, "bits": bits, "variance kept": f"{energy[d - 1]:.5f}",
                 "MB": round(len(full) * 49 * d * bits / 8 / 1e6, 1), "same raw top-1": float(np.mean(raw1)),
                 "same shown top-1": float(np.mean(top1)), "same shown list (k=5)": float(np.mean(final))})
    print(rows[-1], flush=True)
t = pd.DataFrame(rows)
md = ("## Region features for the browser\n\n"
      f"{len(searches)} region searches (random boxes of 1-4 x 1-4 cells on 150 validation queries of the public "
      "sources), compressed archive features vs the full float16 features the Python app uses. Compression: "
      "uncentred PCA to `dims`, then `bits` per value with one scale per component. \"Shown\": the list the app "
      "displays (k = 5, one result per patient).\n\n" + to_markdown(t.round(4)) + "\n")
(cfg.path("results_dir") / "web_regions.md").write_text(md, encoding="utf-8")
print(md)
