"""Region search: compare one region of the query with the same region of every archive image.

Features. BiomedCLIP's final patch tokens (after the last block and LayerNorm) are projected by the image head
(768 -> 512, the projection of the global embedding) and averaged into a 7 x 7 grid of 32-px cells of the
letterboxed 224-px image. They are computed once per archive image and stored as float16 by
`simirad-region-index`: indexes/<model>_<type>/regions.npy (images x 49 x 512) and regions.json (fingerprint of
the index it belongs to).

Search. The box drawn on the query selects the cells whose centre lies inside it (or the one cell under a box
smaller than a cell). The region vector is the L2-normalized mean of those cells. Every archive image is scored by
the best cosine over the same window shifted by up to one cell in each direction, since patients are not
positioned identically. Chest X-rays are roughly aligned, so "the same region" is anatomically meaningful.

Region scores are not calibrated: the per-archive similarity thresholds do not apply to them. The image-type
check still runs on the whole query.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .explain import Geometry

GRID = 7
REGION_FILE, REGION_META = "regions.npy", "regions.json"
NOTE = ("Region search: only the boxed region is compared, with the same region (shifted by up to one cell) of "
        "every archive image. Region scores are not calibrated, so no similarity threshold is applied; matched "
        "regions are outlined.")


def supports(encoder) -> bool:
    """Region features need a timm ViT image tower with a projection head (BiomedCLIP)."""
    visual = getattr(encoder, "visual", None)
    trunk = getattr(visual, "trunk", None)
    return trunk is not None and hasattr(trunk, "forward_features") and hasattr(visual, "head")


@torch.inference_mode()
def cell_features(encoder, images: list[Image.Image], grid: int = GRID) -> np.ndarray:
    """(B, grid * grid, D) float32 cell features of letterboxed square images."""
    visual = encoder.visual
    x = torch.stack([encoder.preprocess(im.convert("RGB")) for im in images]).to(encoder.device)
    tokens = visual.trunk.forward_features(x)                       # (B, prefix + P, C), final LayerNorm applied
    prefix = int(getattr(visual.trunk, "num_prefix_tokens", 1))
    patches = visual.head(tokens[:, prefix:, :]).float()            # (B, P, D): same projection as the embedding
    side = int(round(patches.shape[1] ** 0.5))
    fmap = patches.transpose(1, 2).reshape(len(images), -1, side, side)
    cells = F.adaptive_avg_pool2d(fmap, grid)                       # (B, D, grid, grid)
    return cells.flatten(2).transpose(1, 2).cpu().numpy()


def box_to_cells(box, width: int, height: int, size: int = 224, grid: int = GRID) -> tuple[int, int, int, int]:
    """Box (x0, y0, x1, y1) in the query's pixels -> inclusive cell ranges (r0, r1, c0, c1) of the letterbox grid."""
    x0, x1 = sorted((float(box[0]), float(box[2])))
    y0, y1 = sorted((float(box[1]), float(box[3])))
    g = Geometry.of(width, height, size)
    s = g.nw / width
    cell = size / grid

    def span(lo: float, hi: float) -> tuple[int, int]:
        inside = [i for i in range(grid) if lo <= (i + 0.5) * cell <= hi]
        if not inside:                                  # box smaller than a cell: the cell under its centre
            c = int(min(grid - 1, max(0, ((lo + hi) / 2) // cell)))
            return c, c
        return inside[0], inside[-1]

    r0, r1 = span(g.oy + y0 * s, g.oy + y1 * s)
    c0, c1 = span(g.ox + x0 * s, g.ox + x1 * s)
    return r0, r1, c0, c1


def cells_to_box(cells: tuple[int, int, int, int], width: int, height: int, size: int = 224,
                 grid: int = GRID) -> tuple[float, float, float, float]:
    """Inclusive cell ranges -> box (x0, y0, x1, y1) in the pixels of a width x height image, clipped to it."""
    r0, r1, c0, c1 = cells
    g = Geometry.of(width, height, size)
    s, cell = g.nw / width, size / grid
    x0, x1 = (c0 * cell - g.ox) / s, ((c1 + 1) * cell - g.ox) / s
    y0, y1 = (r0 * cell - g.oy) / s, ((r1 + 1) * cell - g.oy) / s
    return max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)


def draw_box(img: Image.Image, box, colour=(20, 184, 166), width: int | None = None) -> Image.Image:
    out = img.convert("RGB").copy()
    w = width or max(2, round(max(out.size) / 160))
    ImageDraw.Draw(out).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], outline=colour, width=w)
    return out


class RegionIndex:
    """Cell features of every archive image (row i = index id i), memory-mapped."""

    def __init__(self, cells: np.ndarray, grid: int = GRID):
        self.cells, self.grid = cells, grid

    def __len__(self) -> int:
        return len(self.cells)

    @classmethod
    def load(cls, directory: str | Path, index=None) -> "RegionIndex | None":
        """None when missing, or stale (built for a different archive than `index`)."""
        from .guard import index_fingerprint

        d = Path(directory)
        if not (d / REGION_FILE).exists() or not (d / REGION_META).exists():
            return None
        info = json.loads((d / REGION_META).read_text(encoding="utf-8"))
        if index is not None and info.get("fingerprint") != index_fingerprint(index):
            return None
        return cls(np.load(d / REGION_FILE, mmap_mode="r"), int(info.get("grid", GRID)))

    def scores(self, query_cells: np.ndarray, cells: tuple[int, int, int, int], candidates: np.ndarray | None = None,
               shift: int = 1, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """Best cosine between the query's region and each candidate's region shifted by up to `shift` cells.
        Returns (scores, offsets): offsets[i] = (row shift, column shift) of the best window."""
        g = self.grid
        r0, r1, c0, c1 = cells
        q = query_cells.reshape(g, g, -1)[r0:r1 + 1, c0:c1 + 1].mean((0, 1)).astype(np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        moves = [(dr, dc) for dr in range(-shift, shift + 1) for dc in range(-shift, shift + 1)
                 if r0 + dr >= 0 and r1 + dr < g and c0 + dc >= 0 and c1 + dc < g]
        R0, R1 = max(0, r0 - shift), min(g - 1, r1 + shift)
        C0, C1 = max(0, c0 - shift), min(g - 1, c1 + shift)
        ids = np.arange(len(self)) if candidates is None else np.asarray(candidates, dtype=np.int64)
        best = np.full(len(ids), -np.inf, np.float32)
        arg = np.zeros(len(ids), np.int64)
        for s in range(0, len(ids), chunk):
            sel = ids[s:s + chunk]
            block = self.cells[sel[0]:sel[-1] + 1] if candidates is None else self.cells[sel]
            block = np.asarray(block).reshape(len(sel), g, g, -1)[:, R0:R1 + 1, C0:C1 + 1].astype(np.float32)
            for j, (dr, dc) in enumerate(moves):
                win = block[:, r0 + dr - R0:r1 + dr - R0 + 1, c0 + dc - C0:c1 + dc - C0 + 1].mean((1, 2))
                sc = (win @ q) / np.maximum(np.linalg.norm(win, axis=1), 1e-12)
                better = sc > best[s:s + chunk]
                best[s:s + chunk][better] = sc[better]
                arg[s:s + chunk][better] = j
        return best, np.array(moves, dtype=np.int64)[arg]


def build_region_index(cfg, model: str | None = None, index_type: str | None = None, batch_size: int = 64,
                       force: bool = False) -> Path:
    from tqdm import tqdm

    from .embed import get_encoder
    from .guard import index_fingerprint
    from .index import SimiIndex, index_dir

    model = model or cfg["app"]["model"]
    index_type = index_type or cfg["app"].get("index_type", cfg["index"]["type"])
    d = index_dir(cfg, model, index_type)
    idx = SimiIndex.load(d)
    if not force and RegionIndex.load(d, idx) is not None:
        print(f"[region] up to date: {d / REGION_FILE}")
        return d / REGION_FILE
    enc = get_encoder(model, cfg)
    if not supports(enc):
        raise SystemExit(f"{model} has no ViT image tower with a projection head: region search needs BiomedCLIP.")
    meta, store_dir, stores = idx.meta, cfg.path("store_dir"), {}
    tmp = d / (REGION_FILE + ".partial")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(meta), GRID * GRID, enc.dim))
    for s in tqdm(range(0, len(meta), batch_size), desc="region features"):
        rows = meta.iloc[s:s + batch_size]
        imgs = []
        for store, row in zip(rows["store"], rows["store_row"]):
            if store not in stores:
                stores[store] = np.load(store_dir / f"{store}.npy", mmap_mode="r")
            imgs.append(Image.fromarray(np.asarray(stores[store][int(row)])))
        out[s:s + len(rows)] = cell_features(enc, imgs).astype(np.float16)
    out.flush()
    del out
    tmp.replace(d / REGION_FILE)
    (d / REGION_META).write_text(json.dumps({"model": model, "grid": GRID, "dim": enc.dim, "size": len(meta),
                                             "fingerprint": index_fingerprint(idx)}, indent=2), encoding="utf-8")
    print(f"[region] {len(meta):,} images -> {d / REGION_FILE}")
    return d / REGION_FILE


def main(argv: list[str] | None = None) -> None:
    from .config import load_config, set_seed

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--index-type", default=None, choices=["flat", "hnsw"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    build_region_index(cfg, args.model, args.index_type, force=args.force)


if __name__ == "__main__":
    main()
