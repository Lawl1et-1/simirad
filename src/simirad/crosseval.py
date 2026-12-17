"""Cross-institution retrieval and per-finding evaluation over the multi-source archive.

Relevance is the same for every pair of sources, because all of them are mapped onto one vocabulary (vocab.py):
a retrieved image is relevant if it shares at least one finding with the query ("no finding" counts as a
finding, so normal matches normal). Only held-out *query* splits are used as queries; archives are the archive
splits. A query with no relevant image in an archive is left out for that pair (counts are reported).

Outputs (results/crosseval.md + .csv):
  * mAP / P@10 / chance for every (query source, archive source) pair and model,
  * same vs cross institution: the same queries searched in their own archive and in another one, with a
    paired bootstrap 95% CI of the drop,
  * per-finding P@10 on the combined archive (queries having the finding; a hit = a retrieved image with it),
  * zero-shot vs fine-tuned BiomedCLIP per pair: where fine-tuning on one source helps or hurts another.

Usage:  simirad-crosseval [--models biomedclip biomedclip_ft resnet50]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import Config, indexed_datasets, load_config, set_seed
from .data import store_paths
from .embed import embedding_path, load_embeddings
from .evaluate import to_markdown
from .vocab import VOCAB, split


def multi_hot_vocab(finding_labels) -> np.ndarray:
    idx = {f: i for i, f in enumerate(VOCAB)}
    out = np.zeros((len(finding_labels), len(VOCAB)), dtype=np.float32)
    for r, s in enumerate(finding_labels):
        for f in split(s):
            out[r, idx[f]] = 1.0
    return out


def pair_metrics(q_emb, q_mh, a_emb, a_mh, k: int = 10, chunk: int = 512) -> dict:
    """Per-query AP and P@k (overlap relevance); queries without any relevant archive image are dropped."""
    aps, pks, keep_idx, fracs = [], [], [], []
    for s in range(0, len(q_emb), chunk):
        rel_all = (q_mh[s:s + chunk] @ a_mh.T) > 0
        n_rel = rel_all.sum(axis=1)
        sims = q_emb[s:s + chunk] @ a_emb.T
        order = np.argsort(-sims, axis=1, kind="stable")
        rel = np.take_along_axis(rel_all, order, axis=1)
        cum = np.cumsum(rel, axis=1)
        ap = (rel * cum / np.arange(1, rel.shape[1] + 1)).sum(axis=1) / np.maximum(n_rel, 1)
        ok = n_rel > 0
        fracs.append((n_rel / rel_all.shape[1])[ok])
        aps.append(ap[ok])
        pks.append(rel[:, :k].mean(axis=1)[ok])
        keep_idx.append(np.flatnonzero(ok) + s)
    chance = float(((q_mh @ a_mh.T) > 0).mean(axis=1)[np.concatenate(keep_idx)].mean()) if len(np.concatenate(keep_idx)) else np.nan
    return {"AP": np.concatenate(aps), "Pk": np.concatenate(pks), "idx": np.concatenate(keep_idx), "chance": chance,
            "frac": np.concatenate(fracs)}


def cluster_bootstrap(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int = 2000,
                      seed: int = 42) -> tuple[float, float, float]:
    """Mean of (a - b) with a 95% CI that resamples whole patients (clusters), not single images: several
    images of one patient (e.g. NIH follow-ups) are not independent queries."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    codes, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(codes))
    counts = np.bincount(inv, minlength=len(codes))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    boots = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def load_split(cfg: Config, model: str, name: str, role: str):
    meta = pd.read_parquet(store_paths(cfg.path("store_dir"), name, role)[1])
    return load_embeddings(cfg, model, name, role), multi_hot_vocab(meta["finding_labels"]), meta


def run(cfg: Config, models: list[str], k: int = 10) -> tuple[pd.DataFrame, str]:
    sources = [d["name"] for d in indexed_datasets(cfg)
               if all(embedding_path(cfg, m, d["name"], r).exists() for m in models for r in ("archive", "query"))]
    rows, per_query = [], {}
    for m in models:
        data = {s: (load_split(cfg, m, s, "query"), load_split(cfg, m, s, "archive")) for s in sources}
        for qs in sources:
            (q_emb, q_mh, q_meta), _ = data[qs]
            for as_ in sources:
                _, (a_emb, a_mh, _) = data[as_]
                pm = pair_metrics(q_emb, q_mh, a_emb, a_mh, k)
                per_query[(m, qs, as_)] = pm
                rows.append({"model": m, "query source": qs, "archive source": as_, "same institution": qs == as_,
                             "n queries": len(pm["idx"]), "mAP": float(pm["AP"].mean()) if len(pm["AP"]) else np.nan,
                             f"P@{k}": float(pm["Pk"].mean()) if len(pm["Pk"]) else np.nan, "chance": pm["chance"]})
    table = pd.DataFrame(rows)

    # ---- same vs cross institution, paired over the queries usable in both archives
    drops = []
    data_by_model = {}
    for m in models:
        data_by_model[m] = {s: (load_split(cfg, m, s, "query"), load_split(cfg, m, s, "archive")) for s in sources}
    for m in models:
        data = data_by_model[m]
        for qs in sources:
            same = per_query[(m, qs, qs)]
            for as_ in sources:
                if as_ == qs:
                    continue
                cross = per_query[(m, qs, as_)]
                common = np.intersect1d(same["idx"], cross["idx"])
                if len(common) < 20:
                    continue
                a = same["AP"][np.searchsorted(same["idx"], common)]
                b = cross["AP"][np.searchsorted(cross["idx"], common)]
                pids = data[qs][0][2]["patient_id"].to_numpy()[common]
                mean, lo, hi = cluster_bootstrap(a, b, pids, seed=cfg.seed)
                drops.append({"model": m, "queries from": qs, "archive": as_, "n": len(common),
                              "patients": len(np.unique(pids)),
                              "chance same": float(same["frac"][np.searchsorted(same["idx"], common)].mean()),
                              "chance cross": float(cross["frac"][np.searchsorted(cross["idx"], common)].mean()),
                              "same-institution mAP": float(a.mean()), "cross-institution mAP": float(b.mean()),
                              "drop [95% CI]": f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]", "drop": mean, "lo": lo, "hi": hi})
    drops = pd.DataFrame(drops)

    # ---- per-finding P@k on the combined archive (all sources), as in the app
    pf_rows = []
    for m in models:
        q = [load_split(cfg, m, s, "query") for s in sources]
        a = [load_split(cfg, m, s, "archive") for s in sources]
        q_emb, q_mh = np.concatenate([x[0] for x in q]), np.concatenate([x[1] for x in q])
        a_emb, a_mh = np.concatenate([x[0] for x in a]), np.concatenate([x[1] for x in a])
        q_pid = np.concatenate([x[2]["patient_id"].astype(str).to_numpy() for x in q])
        top = np.argsort(-(q_emb @ a_emb.T), axis=1)[:, :k]
        for j, f in enumerate(VOCAB):
            has = q_mh[:, j] > 0
            if has.sum() < 15:
                continue
            hits = a_mh[top[has], j].mean(axis=1)
            _, lo, hi = cluster_bootstrap(hits, np.zeros_like(hits), q_pid[has], seed=cfg.seed)
            pf_rows.append({"model": m, "finding": f, "n queries": int(has.sum()), f"P@{k}": float(hits.mean()),
                            "95% CI": f"[{lo:.3f}, {hi:.3f}]", "archive prevalence": float(a_mh[:, j].mean())})
    per_finding = pd.DataFrame(pf_rows)

    # ---- fine-tuned vs zero-shot per pair
    ft_rows = []
    if "biomedclip" in models and "biomedclip_ft" in models:
        for qs in sources:
            for as_ in sources:
                zs, ft = per_query[("biomedclip", qs, as_)], per_query[("biomedclip_ft", qs, as_)]
                common = np.intersect1d(zs["idx"], ft["idx"])
                if len(common) < 20:
                    continue
                pids = load_split(cfg, "biomedclip", qs, "query")[2]["patient_id"].to_numpy()[common]
                mean, lo, hi = cluster_bootstrap(ft["AP"][np.searchsorted(ft["idx"], common)],
                                                 zs["AP"][np.searchsorted(zs["idx"], common)], pids, seed=cfg.seed)
                ft_rows.append({"query source": qs, "archive source": as_, "n": len(common),
                                "zero-shot mAP": float(zs["AP"][np.searchsorted(zs["idx"], common)].mean()),
                                "fine-tuned mAP": float(ft["AP"][np.searchsorted(ft["idx"], common)].mean()),
                                "change [95% CI]": f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]", "change": mean, "lo": lo, "hi": hi})
    ft_cmp = pd.DataFrame(ft_rows)

    results_dir = cfg.path("results_dir")
    table.to_csv(results_dir / "crosseval_pairs.csv", index=False)
    drops.to_csv(results_dir / "crosseval_drops.csv", index=False)
    per_finding.to_csv(results_dir / "crosseval_per_finding.csv", index=False)
    if len(ft_cmp):
        ft_cmp.to_csv(results_dir / "crosseval_finetune.csv", index=False)

    def fmt(df, cols):
        d = df[cols].copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
        return to_markdown(d)

    md = ("# Cross-institution and per-finding retrieval\n\nRelevant = shares at least one common-vocabulary finding "
          "with the query ('no finding' matches 'no finding'). Queries: held-out query splits; archives: archive splits. "
          f"Sources: {', '.join(sources)}.\n\n## Same vs cross institution (paired: same queries, two archives)\n\n"
          "Drop = same-institution AP minus cross-institution AP (positive = worse in the other hospital's archive). "
          "95% CIs resample whole patients (cluster bootstrap).\n\n"
          + "Chance = share of the archive relevant to the query: when it differs a lot between the two archives, the "
            "drop mixes domain shift with a change in label prevalence. Montgomery <-> Shenzhen (same TB/normal labels, "
            "similar prevalence) and NIH <-> IU (adult findings) are the cleanest comparisons.\n\n"
          + (fmt(drops, ["model", "queries from", "archive", "n", "patients", "chance same", "chance cross",
                         "same-institution mAP", "cross-institution mAP", "drop [95% CI]"]) if len(drops) else "_no comparable pairs_")
          + "\n\n## All pairs\n\n" + fmt(table, ["model", "query source", "archive source", "n queries", "mAP",
                                                    f"P@{k}", "chance"])
          + f"\n\n## Per finding (combined archive, P@{k})\n\n" + fmt(per_finding, ["model", "finding", "n queries",
                                                                               f"P@{k}", "95% CI", "archive prevalence"]))
    if len(ft_cmp):
        md += ("\n\n## Fine-tuned minus zero-shot BiomedCLIP (paired, per pair)\n\n"
               + fmt(ft_cmp, ["query source", "archive source", "n", "zero-shot mAP", "fine-tuned mAP", "change [95% CI]"]))
    (results_dir / "crosseval.md").write_text(md + "\n", encoding="utf-8")
    return table, md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    models = args.models or [m for m in ("biomedclip", "biomedclip_ft", "resnet50") if m in cfg["embedding"]["models"]]
    _, md = run(cfg, models)
    print(md[:4000])


if __name__ == "__main__":
    main()
