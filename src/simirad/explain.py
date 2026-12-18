"""Similarity heatmaps: which image regions drove the similarity between a query and a retrieved exam.

Occlusion maps. Each image (as embedded: letterboxed to a square) is split into a grid of cells (7 x 7 by default,
32 px cells at 224 px). One cell at a time is replaced by the image's mean colour, the image is re-embedded, and the
heat of the cell is how much the cosine similarity to the other image drops (negative changes count as 0). Each
query/result pair gets two maps: one on the query, one on the result. The query's masked copies are embedded once
and compared with every result, so k results cost 49 * (k + 1) extra forward passes.

Why occlusion: on a validation sample, masking the hottest 10% of patches had to lower the similarity more than
masking random patches. Grad-CAM on the last ViT block failed that test (46% of pairs, smaller drop than random),
gradient x activation passed weakly (78%), occlusion passed (94%). `simirad-explain-check` re-runs the test on a
fresh validation sample and writes results/explain_check.md.

The maps explain the model's similarity score, not the patient: a hot region is not a lesion, and a cold region is
not normal.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

NOTE = ("Heatmaps show where hiding part of an image lowers the model's similarity score most (occlusion). They "
        "explain the model, not the patient: a highlighted region is not a finding.")
SELECTION = {"Grad-CAM (last ViT block)": 0.46, "gradient x activation": 0.78, "occlusion 7x7": 0.94}  # n = 96


@dataclass
class Geometry:
    """Where an image sits inside its square letterbox (see data.letterbox)."""
    size: int
    ox: int
    oy: int
    nw: int
    nh: int

    @classmethod
    def of(cls, width: int, height: int, size: int) -> "Geometry":
        scale = size / max(width, height)
        nw, nh = max(1, round(width * scale)), max(1, round(height * scale))
        return cls(size, (size - nw) // 2, (size - nh) // 2, nw, nh)


def mask_cells(img: Image.Image, cells, grid: int) -> Image.Image:
    """Replace the given cells (flat indices into a grid x grid split) of a square image by its mean colour."""
    arr = np.asarray(img.convert("RGB")).copy()
    edges = np.linspace(0, arr.shape[0], grid + 1).round().astype(int)
    fill = arr.reshape(-1, 3).mean(0).astype(arr.dtype)
    for c in np.atleast_1d(cells):
        r, q = divmod(int(c), grid)
        arr[edges[r]:edges[r + 1], edges[q]:edges[q + 1]] = fill
    return Image.fromarray(arr)


def _normalize(maps: np.ndarray) -> np.ndarray:
    peak = maps.reshape(len(maps), -1).max(1).reshape(-1, 1, 1)
    return np.where(peak > 0, maps / np.maximum(peak, 1e-12), 0.0).astype(np.float32)


class SimilarityExplainer:
    """Occlusion heatmaps for any encoder with `encode(list_of_images) -> L2-normalized embeddings`."""

    def __init__(self, encoder, grid: int = 7):
        self.encoder, self.grid = encoder, grid

    def _occlusions(self, img: Image.Image) -> np.ndarray:
        return self.encoder.encode([mask_cells(img, c, self.grid) for c in range(self.grid * self.grid)])

    def explain(self, query: Image.Image, results: list[Image.Image], result_maps: bool = True
                ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """`query` and `results` are letterboxed square images (as embedded). Returns (query_maps, result_maps,
        scores): per pair, a grid x grid map on each side scaled to max 1, and the pair's cosine similarity."""
        g = self.grid
        eq = self.encoder.encode([query])[0]
        er = self.encoder.encode(results) if results else np.zeros((0, eq.shape[0]), np.float32)
        scores = er @ eq
        q_maps = np.maximum(scores[:, None] - er @ self._occlusions(query).T, 0).reshape(-1, g, g)
        r_maps = None
        if result_maps:
            r_maps = np.stack([np.maximum(s - self._occlusions(r) @ eq, 0).reshape(g, g)
                               for r, s in zip(results, scores)]) if results else np.zeros((0, g, g), np.float32)
            r_maps = _normalize(r_maps)
        return _normalize(q_maps), r_maps, scores.astype(np.float32)


def heat_to_image(cam: np.ndarray, width: int, height: int, size: int) -> np.ndarray:
    """Grid map over the letterboxed square -> map over the displayed image (height x width, values 0..1)."""
    g = Geometry.of(width, height, size)
    up = F.interpolate(torch.from_numpy(np.ascontiguousarray(cam, np.float32))[None, None], size=(size, size),
                       mode="bilinear", align_corners=False)[0, 0]
    crop = up[g.oy:g.oy + g.nh, g.ox:g.ox + g.nw][None, None]      # drop the letterbox padding
    out = F.interpolate(crop, size=(height, width), mode="bilinear", align_corners=False)[0, 0].numpy()
    return np.clip(out, 0.0, 1.0)


def overlay(img: Image.Image, cam: np.ndarray, size: int = 224, alpha: float = 0.6,
            cmap: str = "turbo") -> Image.Image:
    """Blend a colour-mapped heatmap over the image; cold regions stay transparent so the X-ray stays readable."""
    from matplotlib import colormaps

    base = np.asarray(img.convert("RGB"), np.float32) / 255.0
    heat = heat_to_image(cam, img.width, img.height, size)
    colour = colormaps[cmap](heat)[..., :3]
    a = (alpha * heat)[..., None]
    return Image.fromarray(np.uint8(np.clip((1 - a) * base + a * colour, 0, 1) * 255))


def deletion_check(explainer: SimilarityExplainer, pairs: list[tuple[Image.Image, Image.Image]],
                   fraction: float = 0.1, check_grid: int = 14, seed: int = 0) -> dict:
    """Mask the `fraction` hottest cells of a finer check grid (by the pair's query map) and, separately, as many
    random cells; report the mean similarity drop of each and how often the heatmap's drop is larger."""
    enc, rng = explainer.encoder, np.random.default_rng(seed)
    n = check_grid * check_grid
    m = max(1, int(round(fraction * n)))
    drops_heat, drops_rand, wins = [], [], 0
    for q, r in pairs:
        qmap, _, score = explainer.explain(q, [r], result_maps=False)
        fine = F.interpolate(torch.from_numpy(qmap)[None], size=(check_grid, check_grid), mode="nearest")[0, 0]
        hot = np.argsort(-(fine.numpy().ravel() + 1e-9 * rng.random(n)))[:m]   # random tie-break
        rand = rng.choice(n, size=m, replace=False)
        er = enc.encode([r])[0]
        s_hot, s_rand = enc.encode([mask_cells(q, hot, check_grid), mask_cells(q, rand, check_grid)]) @ er
        drops_heat.append(float(score[0] - s_hot))
        drops_rand.append(float(score[0] - s_rand))
        wins += s_hot < s_rand
    return {"pairs": len(pairs), "masked_cells": m, "check_grid": check_grid,
            "drop_heatmap": float(np.mean(drops_heat)) if pairs else float("nan"),
            "drop_random": float(np.mean(drops_rand)) if pairs else float("nan"),
            "heatmap_beats_random": wins / max(1, len(pairs))}


def main(argv: list[str] | None = None) -> None:
    """Deletion check on validation images not used to choose the method, each query paired with its most
    similar archive image. Never uses the test split."""
    from .config import load_config, set_seed
    from .data import StoreDataset
    from .embed import get_encoder
    from .index import SimiIndex, index_dir

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--per-source", type=int, default=40)
    ap.add_argument("--grid", type=int, default=7, help="occlusion grid; the CPU-only online demo uses 5")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    model = cfg["app"]["model"]
    enc = get_encoder(model, cfg)
    idx = SimiIndex.load(index_dir(cfg, model, cfg["app"].get("index_type", cfg["index"]["type"])))
    explainer = SimilarityExplainer(enc, grid=args.grid)
    rng = np.random.default_rng(cfg.seed + 1)
    selection_rng = np.random.default_rng(0)  # replays the method-selection draw (20 per source) to exclude it
    rows, everything = [], []
    for name in sorted(idx.meta["dataset"].unique()):
        try:
            val = StoreDataset(cfg.path("store_dir"), name, "val")
        except FileNotFoundError:
            continue
        used = set(selection_rng.choice(len(val), size=min(20, len(val)), replace=False).tolist())
        pool = np.array([i for i in range(len(val)) if i not in used], dtype=int)
        if not len(pool):
            print(f"{name}: every validation image was in the selection sample; skipped")
            continue
        pairs = []
        for i in rng.choice(pool, size=min(args.per_source, len(pool)), replace=False):
            q = Image.fromarray(val.get_array(int(i)))
            top = idx.search(enc.encode([q])[0], k=1).iloc[0]
            arr = np.load(cfg.path("store_dir") / f"{top['store']}.npy", mmap_mode="r")[int(top["store_row"])]
            pairs.append((q, Image.fromarray(np.asarray(arr))))
        rows.append({"source": name, **deletion_check(explainer, pairs, seed=cfg.seed + 1)})
        everything += pairs
        print(rows[-1])
    rows.append({"source": "ALL", **deletion_check(explainer, everything, seed=cfg.seed + 1)})
    r = rows[-1]
    lines = [f"## Heatmap sanity check (deletion test, validation queries, {args.grid} x {args.grid} occlusion grid)", "",
             "Each validation query is paired with its most similar archive image. Hiding the "
             f"{r['masked_cells']} hottest of {r['check_grid'] ** 2} query cells (by the pair's heatmap) should lower "
             "the similarity more than hiding as many random cells.", "",
             "| source | pairs | similarity drop, heatmap cells | similarity drop, random cells | heatmap drop larger |",
             "|---|---|---|---|---|"]
    lines += [f"| {x['source']} | {x['pairs']} | {x['drop_heatmap']:.3f} | {x['drop_random']:.3f} | "
              f"{x['heatmap_beats_random']:.0%} |" for x in rows]
    lines += ["", "Method chosen beforehand on other validation images (96 pairs; share of pairs where the "
              "heatmap's drop is larger): " + ", ".join(f"{k} {v:.0%}" for k, v in SELECTION.items()) + ". Sources "
              "whose validation images were all in that selection sample are not in this table."]
    out = cfg.path("results_dir") / ("explain_check.md" if args.grid == 7 else f"explain_check_grid{args.grid}.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
