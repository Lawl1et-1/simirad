"""Frontal vs lateral view for sources that do not record it (IU X-Ray), inferred from image embeddings.

Frontal (PA/AP) and lateral chest X-rays look very different, so their BiomedCLIP embeddings form two clear
clusters. A spherical 2-means runs on the source's own embeddings (all splits; no labels involved), and the cluster
whose centre is closer to the centre of images from sources that record a frontal view (NIH, Kermany,
Montgomery, Shenzhen) is called "frontal". Built-in check: a study with exactly two images is one frontal and one
lateral by protocol, so the two should fall in different clusters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ROLES, Config, indexed_datasets
from .data import store_paths


def spherical_2means(x: np.ndarray, ref: np.ndarray, iters: int = 100) -> np.ndarray:
    """Cluster ids (0 = closer to `ref`). Deterministic init: the normalized means of the half of the points most
    similar to `ref` and of the half least similar (seeding with single extreme points lets one outlier form its
    own cluster)."""
    sims = x @ ref
    order = np.argsort(sims)
    lo, hi = x[order[: len(x) // 2]].mean(axis=0), x[order[len(x) // 2:]].mean(axis=0)
    c = np.stack([hi / np.linalg.norm(hi), lo / np.linalg.norm(lo)])
    assign = None
    for _ in range(iters):
        new = np.argmax(x @ c.T, axis=1)
        if assign is not None and np.array_equal(new, assign):
            break
        assign = new
        for k in (0, 1):
            m = x[assign == k].mean(axis=0)
            c[k] = m / max(np.linalg.norm(m), 1e-12)
    if (c[1] @ ref) > (c[0] @ ref):  # make cluster 0 the frontal-like one
        assign = 1 - assign
    return assign


def infer_views(cfg: Config, model: str = "biomedclip") -> dict:
    """Fill 'view' = frontal/lateral in the store metadata of every indexed dataset whose views are 'unknown'."""
    from .embed import embedding_path

    store_dir = cfg.path("store_dir")
    datasets = indexed_datasets(cfg)

    def meta_of(name, role):
        p = store_paths(store_dir, name, role)[1]
        return pd.read_parquet(p) if p.exists() else None

    frontal = []
    for d in datasets:
        m = meta_of(d["name"], "archive")
        if m is not None and "view" in m and (m["view"] == "frontal").all() and embedding_path(cfg, model, d["name"], "archive").exists():
            frontal.append(np.load(embedding_path(cfg, model, d["name"], "archive")))
    report = {}
    if not frontal:
        return report
    ref = np.concatenate(frontal).mean(axis=0)
    ref /= np.linalg.norm(ref)
    for d in datasets:
        name = d["name"]
        metas = {r: meta_of(name, r) for r in ROLES}
        metas = {r: m for r, m in metas.items() if m is not None}
        if not metas or not any("view" in m and ((m["view"] == "unknown").any() or
                                                  ("view_source" in m and (m["view_source"] == "inferred").any()))
                                for m in metas.values()):
            continue
        embs = {r: np.load(embedding_path(cfg, model, name, r)) for r in metas}
        x = np.concatenate([embs[r] for r in metas])
        assign = spherical_2means(x, ref)
        views = np.where(assign == 0, "frontal", "lateral")
        allm = pd.concat([m.assign(_role=r) for r, m in metas.items()], ignore_index=True)
        allm["view"] = views
        pairs = allm.groupby("study_id")["view"].agg(["size", "nunique"])
        two = pairs[pairs["size"] == 2]
        split_ok = float((two["nunique"] == 2).mean()) if len(two) else np.nan
        report[name] = {"images": len(allm), "frontal": int((views == "frontal").sum()),
                        "lateral": int((views == "lateral").sum()), "two_image_studies": len(two),
                        "two_image_studies_split_frontal_lateral": round(split_ok, 4)}
        if len(two) and split_ok < 0.9:  # self-check failed: never write a wrong view
            print(f"[views] {name}: self-check failed ({split_ok:.2f} of two-image studies split); views left unknown")
            allm["view"] = "unknown"
        allm["view_source"] = "inferred"
        for r, m in metas.items():
            part = allm[allm["_role"] == r].drop(columns="_role")
            part.to_parquet(store_paths(store_dir, name, r)[1], index=False)
        print(f"[views] {name}: {report[name]}")
    return report
