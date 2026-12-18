"""FAISS index + metadata table, with save/load and label/dataset filtering.

Vectors are L2-normalized, so the inner-product index scores are cosine similarities in [-1, 1].

Usage:  simirad-index [--model biomedclip] [--type flat|hnsw]
Builds indexes/<model>_<type>/ from every archive store:
  index.faiss      the FAISS index (row i <-> metadata row i)
  metadata.parquet item_id, dataset, label, report, source, store, store_row
  index.json       model, dim, type, size, hnsw params
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from .config import Config, indexed_datasets, load_config


class SimiIndex:
    def __init__(self, dim: int, index_type: str = "flat", M: int = 32, ef_construction: int = 200,
                 ef_search: int = 128, model: str = ""):
        self.dim, self.index_type, self.model = dim, index_type, model
        self.hnsw = {"M": M, "ef_construction": ef_construction, "ef_search": ef_search}
        if index_type == "flat":
            self.index = faiss.IndexFlatIP(dim)
        elif index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = ef_construction
            self.index.hnsw.efSearch = ef_search
        else:
            raise ValueError(f"index_type must be 'flat' or 'hnsw', got {index_type!r}")
        self.meta = pd.DataFrame()

    def __len__(self) -> int:
        return self.index.ntotal

    # ------------------------------------------------------------------ build
    def add(self, embeddings: np.ndarray, meta: pd.DataFrame) -> None:
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) embeddings, got {emb.shape}")
        if len(meta) != len(emb):
            raise ValueError(f"{len(emb)} embeddings but {len(meta)} metadata rows")
        norms = np.linalg.norm(emb, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError("embeddings must be L2-normalized (inner product = cosine)")
        self.index.add(emb)
        merged = pd.concat([self.meta, meta.reset_index(drop=True)], ignore_index=True)
        # datasets without reports get "" (not NaN) in report/study columns; covers object and pandas>=3 'str'
        text_cols = [c for c in merged.columns if not pd.api.types.is_numeric_dtype(merged[c])]
        merged[text_cols] = merged[text_cols].fillna("")
        self.meta = merged

    # ------------------------------------------------------------------ search
    def finding_mask(self, findings) -> np.ndarray:
        """Rows whose normalized finding_labels contain ANY of `findings` (common vocabulary)."""
        col = self.meta["finding_labels"] if "finding_labels" in self.meta else pd.Series([""] * len(self.meta))
        mask = np.zeros(len(self.meta), dtype=bool)
        for f in findings:
            mask |= col.str.contains(rf"(?:^|; ){re.escape(f)}(?:;|$)", regex=True).to_numpy()
        return mask

    def filter_mask(self, labels=None, datasets=None, findings=None) -> np.ndarray | None:
        """Boolean mask of the rows passing the filters, or None when there is no filter."""
        if not labels and not datasets and not findings:
            return None
        mask = np.ones(len(self.meta), dtype=bool)
        if labels:
            mask &= self.meta["label"].isin(list(labels)).to_numpy()
        if datasets:
            mask &= self.meta["dataset"].isin(list(datasets)).to_numpy()
        if findings:
            mask &= self.finding_mask(findings)
        return mask

    def results(self, ids: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
        """Rows `ids` (in that order) as a result table, like `search` returns."""
        res = self.meta.iloc[np.asarray(ids, dtype=np.int64)].copy()
        res.insert(0, "score", np.asarray(scores, dtype=np.float32))
        res.insert(1, "index_id", np.asarray(ids, dtype=np.int64))
        res = res.reset_index(drop=True)
        res.insert(0, "rank", np.arange(1, len(res) + 1))
        return res

    def _selector_params(self, labels=None, datasets=None, findings=None):
        mask = self.filter_mask(labels, datasets, findings)
        if mask is None:
            return None, None
        ids = np.flatnonzero(mask).astype(np.int64)
        sel = faiss.IDSelectorBatch(ids)
        if self.index_type == "hnsw":
            params = faiss.SearchParametersHNSW(sel=sel, efSearch=max(self.hnsw["ef_search"], 256))
        else:
            params = faiss.SearchParameters(sel=sel)
        return params, (sel, ids)  # keep refs alive during the search

    def search_raw(self, queries: np.ndarray, k: int, labels=None, datasets=None, findings=None) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        k = min(k, len(self))
        params, _keep = self._selector_params(labels, datasets, findings)
        if params is None:
            return self.index.search(q, k)
        return self.index.search(q, k, params=params)

    def search(self, query: np.ndarray, k: int = 5, labels=None, datasets=None,
               exclude_item_ids: set[str] | None = None, findings=None) -> pd.DataFrame:
        """Top-k for a single query vector -> DataFrame (rank, score, metadata...)."""
        extra = len(exclude_item_ids) if exclude_item_ids else 0
        scores, ids = self.search_raw(query, k + extra, labels, datasets, findings)
        scores, ids = scores[0], ids[0]
        keep = ids >= 0
        res = self.meta.iloc[ids[keep]].copy()
        res.insert(0, "score", scores[keep])
        res.insert(1, "index_id", ids[keep])
        if exclude_item_ids:
            res = res[~res["item_id"].isin(exclude_item_ids)]
        res = res.head(k).reset_index(drop=True)
        res.insert(0, "rank", np.arange(1, len(res) + 1))
        return res

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        self.meta.to_parquet(d / "metadata.parquet", index=False)
        (d / "index.json").write_text(json.dumps({
            "model": self.model, "dim": self.dim, "type": self.index_type, "size": len(self),
            "hnsw": self.hnsw}, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "SimiIndex":
        d = Path(directory)
        info = json.loads((d / "index.json").read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.dim, obj.index_type, obj.model, obj.hnsw = info["dim"], info["type"], info["model"], info["hnsw"]
        obj.index = faiss.read_index(str(d / "index.faiss"))
        if obj.index_type == "hnsw":
            obj.index.hnsw.efSearch = obj.hnsw["ef_search"]
        obj.meta = pd.read_parquet(d / "metadata.parquet")
        if len(obj.meta) != obj.index.ntotal:
            raise ValueError(f"index has {obj.index.ntotal} vectors but metadata has {len(obj.meta)} rows")
        return obj


def index_dir(cfg: Config, model: str, index_type: str) -> Path:
    return cfg.path("index_dir") / f"{model}_{index_type}"


def build_index(cfg: Config, model: str, index_type: str | None = None, role: str = "archive",
                only: list[str] | None = None) -> SimiIndex:
    """Build an index over the archive embeddings of the indexed datasets (enabled, `index` not false)."""
    from .data import store_paths
    from .embed import load_embeddings

    from .views import infer_views

    index_type = index_type or cfg["index"]["type"]
    h = cfg["index"]["hnsw"]
    infer_views(cfg, model)  # fills 'view' for sources that do not record it (IU X-Ray); no-op otherwise
    idx = None
    for ds_cfg in indexed_datasets(cfg, only):
        name = ds_cfg["name"]
        emb = load_embeddings(cfg, model, name, role)
        meta = pd.read_parquet(store_paths(cfg.path("store_dir"), name, role)[1])
        meta["store"] = f"{name}_{role}"
        meta["store_row"] = np.arange(len(meta))
        if idx is None:
            idx = SimiIndex(emb.shape[1], index_type, h["M"], h["ef_construction"], h["ef_search"], model=model)
        idx.add(emb, meta)
    if idx is None:
        raise ValueError("no datasets selected")
    return idx


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="model key (default: app.model)")
    ap.add_argument("--type", default=None, choices=["flat", "hnsw"], help="default: index.type")
    ap.add_argument("--only", nargs="*", help="dataset names to include (default: all)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    model = args.model or cfg["app"]["model"]
    index_type = args.type or cfg["index"]["type"]
    idx = build_index(cfg, model, index_type, only=args.only)
    out = idx.save(index_dir(cfg, model, index_type))
    # sanity check: reload and query with the first stored vector -> must return itself
    re = SimiIndex.load(out)
    first = np.ascontiguousarray(idx.index.reconstruct(0)).reshape(1, -1)
    top = re.search(first, k=1)
    print(f"[index] {model}/{index_type}: {len(re)} vectors, dim {re.dim}, saved to {out}")
    print(f"[index] self-query check: top-1 = {top.loc[0, 'item_id']} (score {top.loc[0, 'score']:.4f})")
    print(re.meta.groupby("dataset")["label"].nunique().rename("n_labels").to_string())


if __name__ == "__main__":
    main()
