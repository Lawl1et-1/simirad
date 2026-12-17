"""Retrieval evaluation: precision@k and mAP, BiomedCLIP vs ImageNet ResNet50.

Protocol (per dataset): the held-out query split is searched against that dataset's archive.
A retrieved exam is relevant iff its label equals the query's label. For multi-label ChestMNIST
the label is the full set of findings ("no finding" when empty), so relevance means an exact
match of the finding set (a strict criterion). mAP is computed over the full ranking of the
archive. "chance" is the expected precision of a random ranking given the label frequencies.

The main benchmark is radiology only (config `benchmark: main`, enabled). DermaMNIST (dermoscopy) is an
optional extra benchmark (`benchmark: extra`), evaluated only with --extra into a separate, clearly labelled
non-radiology report.

Usage:  simirad-eval [--models biomedclip resnet50] [--extra]
Writes results/results.csv, results/results.md and results/qualitative.png
(--extra: results/extra_benchmark.md + .csv; --only: results/results_only_<names>.md, main files untouched)
"""

from __future__ import annotations

import argparse
import textwrap

import numpy as np
import pandas as pd

from .config import Config, benchmark_kind, load_config, set_seed
from .data import StoreDataset, store_paths
from .embed import load_embeddings


def benchmark_datasets(cfg: Config, kind: str = "main") -> list[dict]:
    """Main benchmark: enabled datasets with `benchmark: main` (radiology). Extra: `benchmark: extra`
    (optional, non-radiology), whether enabled or not; their stores/embeddings must exist."""
    if kind == "main":
        return [d for d in cfg["datasets"] if d.get("enabled", True) and benchmark_kind(d) == "main"]
    return [d for d in cfg["datasets"] if benchmark_kind(d) == kind]


def multi_hot(labels, sep: str = " + ") -> np.ndarray:
    """Label strings like 'effusion + mass' -> multi-hot rows. 'no finding' is its own column, so two
    'no finding' exams match each other but never an exam with a finding."""
    sets = [str(l).split(sep) for l in labels]
    vocab = {name: i for i, name in enumerate(sorted({n for s in sets for n in s}))}
    out = np.zeros((len(sets), len(vocab)), dtype=np.float32)
    for r, s in enumerate(sets):
        out[r, [vocab[n] for n in s]] = 1.0
    return out


def _relevance(q_labels, a_labels, q_mh, a_mh, mode: str) -> np.ndarray:
    if mode == "exact":
        return a_labels[None, :] == q_labels[:, None]
    if mode == "overlap":  # share at least one finding (or both 'no finding')
        return (q_mh @ a_mh.T) > 0
    raise ValueError(f"unknown relevance mode {mode!r}")


def retrieval_metrics(query_emb: np.ndarray, query_labels: np.ndarray, archive_emb: np.ndarray,
                      archive_labels: np.ndarray, ks=(1, 5, 10), chunk: int = 256,
                      relevance: str = "exact", per_query: bool = False):
    """Exact (brute-force cosine) retrieval metrics. Embeddings must be L2-normalized.

    relevance="exact": same label string. relevance="overlap" (multi-label): at least one shared finding.
    """
    query_labels, archive_labels = np.asarray(query_labels), np.asarray(archive_labels)
    q_mh = a_mh = None
    if relevance == "overlap":
        both = multi_hot(np.concatenate([query_labels, archive_labels]))
        q_mh, a_mh = both[:len(query_labels)], both[len(query_labels):]
    prec = {k: [] for k in ks}
    aps = []
    for s in range(0, len(query_emb), chunk):
        sims = query_emb[s:s + chunk] @ archive_emb.T
        order = np.argsort(-sims, axis=1, kind="stable")
        rel_all = _relevance(query_labels[s:s + chunk], archive_labels,
                             None if q_mh is None else q_mh[s:s + chunk], a_mh, relevance)
        rel = np.take_along_axis(rel_all, order, axis=1)
        for k in ks:
            prec[k].append(rel[:, :k].mean(axis=1))
        cum = np.cumsum(rel, axis=1)
        ranks = np.arange(1, rel.shape[1] + 1)
        n_rel = rel_all.sum(axis=1)
        ap = (rel * cum / ranks).sum(axis=1) / np.maximum(n_rel, 1)
        aps.append(np.where(n_rel > 0, ap, 0.0))
    out = {f"P@{k}": float(np.concatenate(prec[k]).mean()) for k in ks}
    out["mAP"] = float(np.concatenate(aps).mean())
    if per_query:  # also return per-query values (for paired comparisons)
        return out, {**{f"P@{k}": np.concatenate(prec[k]) for k in ks}, "AP": np.concatenate(aps)}
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Mean of (a - b) over queries with a 95% percentile bootstrap CI (queries resampled, paired)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def chance_metrics(query_labels, archive_labels, ks=(1, 5, 10), relevance: str = "exact") -> dict[str, float]:
    """Expected P@k / AP of a random ranking: the share of the archive that is relevant to the query."""
    if relevance == "overlap":
        both = multi_hot(np.concatenate([np.asarray(query_labels), np.asarray(archive_labels)]))
        q_mh, a_mh = both[:len(query_labels)], both[len(query_labels):]
        p = float(((q_mh @ a_mh.T) > 0).mean())
    else:
        freq = pd.Series(archive_labels).value_counts(normalize=True)
        p = float(np.mean([freq.get(l, 0.0) for l in query_labels]))
    return {**{f"P@{k}": p for k in ks}, "mAP": p}


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def combined_benchmark(cfg: Config, models: list[str], k: int = 10, n_latency: int = 300) -> pd.DataFrame:
    """All datasets in ONE index (as in the app): label precision, same-archive rate, flat vs HNSW.

    * P@k (combined): relevant = same dataset AND same label, searching the merged archive.
    * same-archive@k: share of the top-k that come from the query's own dataset (modality separation).
    * latency: mean wall time of single-query searches (batch size 1, like the app), in ms.
    * HNSW recall@k: overlap of HNSW top-k with exact (flat) top-k.
    """
    import time

    from .index import SimiIndex

    store_dir = cfg.path("store_dir")
    h = cfg["index"]["hnsw"]
    rows = []
    for m in models:
        A, Q, a_ds, a_lab, q_ds, q_lab = [], [], [], [], [], []
        for ds_cfg in benchmark_datasets(cfg):
            name = ds_cfg["name"]
            A.append(load_embeddings(cfg, m, name, "archive"))
            Q.append(load_embeddings(cfg, m, name, "query"))
            a_lab.append(pd.read_parquet(store_paths(store_dir, name, "archive")[1])["label"].to_numpy())
            q_lab.append(pd.read_parquet(store_paths(store_dir, name, "query")[1])["label"].to_numpy())
            a_ds.append(np.full(len(A[-1]), name, dtype=object))
            q_ds.append(np.full(len(Q[-1]), name, dtype=object))
        A, Q = np.concatenate(A), np.concatenate(Q)
        a_ds, a_lab, q_ds, q_lab = map(np.concatenate, (a_ds, a_lab, q_ds, q_lab))
        meta = pd.DataFrame({"dataset": a_ds, "label": a_lab})
        flat = SimiIndex(A.shape[1], "flat", model=m)
        flat.add(A, meta)
        t0 = time.perf_counter()
        hnsw = SimiIndex(A.shape[1], "hnsw", h["M"], h["ef_construction"], h["ef_search"], model=m)
        hnsw.add(A, meta)
        build_s = time.perf_counter() - t0
        _, fi = flat.search_raw(Q, k)
        _, hi = hnsw.search_raw(Q, k)
        same_ds = a_ds[fi] == q_ds[:, None]
        rel = same_ds & (a_lab[fi] == q_lab[:, None])
        recall = np.mean([len(set(x) & set(y)) / k for x, y in zip(fi, hi)])
        rng = np.random.default_rng(cfg.seed)
        sample = Q[rng.choice(len(Q), size=min(n_latency, len(Q)), replace=False)]

        def latency(idx):
            idx.search_raw(sample[:1], k)  # warm-up
            t = time.perf_counter()
            for q in sample:
                idx.search_raw(q[None], k)
            return (time.perf_counter() - t) / len(sample) * 1e3

        rows.append({"model": m, "n_archive": len(A), "n_queries": len(Q), f"P@{k} (combined)": float(rel.mean()),
                     f"same-archive@{k}": float(same_ds.mean()), "flat ms/query": latency(flat),
                     "HNSW ms/query": latency(hnsw), f"HNSW recall@{k}": float(recall),
                     "HNSW build s": build_s})
        print(f"[eval] combined {m}: " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                                                   for a, b in rows[-1].items() if a != "model"))
    return pd.DataFrame(rows)


def qualitative_figure(cfg: Config, models: list[str], out_path, k: int = 5, only: list[str] | None = None) -> None:
    """One row per (dataset, model): query image, then its top-k archive neighbours."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    store_dir = cfg.path("store_dir")
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for ds_cfg in benchmark_datasets(cfg):
        name = ds_cfg["name"]
        if only and name not in only:
            continue
        q_store, a_store = StoreDataset(store_dir, name, "query"), StoreDataset(store_dir, name, "archive")
        qi = int(rng.integers(len(q_store)))  # uniformly random held-out query (no cherry-picking)
        for m in models:
            q = load_embeddings(cfg, m, name, "query")[qi]
            a = load_embeddings(cfg, m, name, "archive")
            sims = a @ q
            top = np.argsort(-sims)[:k]
            rows.append((name, m, q_store, qi, a_store, top, sims[top]))

    fig, axes = plt.subplots(len(rows), k + 1, figsize=(2.1 * (k + 1), 2.55 * len(rows)))
    axes = np.atleast_2d(axes)
    wrap = lambda s: "\n".join(textwrap.wrap(s, 22)[:2])
    for r, (name, m, q_store, qi, a_store, top, scores) in enumerate(rows):
        q_label = q_store.meta.at[qi, "label"]
        ax = axes[r, 0]
        ax.imshow(q_store.get_array(qi), cmap="gray")
        ax.set_title(f"QUERY ({name})\n{wrap(q_label)}", fontsize=7.5, fontweight="bold")
        ax.set_ylabel(m, fontsize=9, fontweight="bold")
        for j, (ai, sc) in enumerate(zip(top, scores), start=1):
            ax = axes[r, j]
            a_label = a_store.meta.at[int(ai), "label"]
            ax.imshow(a_store.get_array(int(ai)), cmap="gray")
            ok = a_label == q_label
            ax.set_title(f"#{j}  cos={sc:.3f}\n{wrap(a_label)}", fontsize=7.5, color="#1a7f37" if ok else "#c62828")
            for sp in ax.spines.values():
                sp.set_edgecolor("#1a7f37" if ok else "#c62828")
                sp.set_linewidth(3)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"SimiRad: query vs top-{k} retrieved archive exams. One random held-out query per dataset "
                 f"(seed {cfg.seed}); green = same label, red = different", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run_benchmark(cfg: Config, datasets: list[dict], models: list[str], ks: tuple[int, ...]) -> tuple[pd.DataFrame, str]:
    """Per-dataset P@k / mAP (+ chance, paired bootstrap, relaxed multi-label table). Returns (table, markdown)."""
    store_dir, results_dir = cfg.path("store_dir"), cfg.path("results_dir")
    rows, relaxed_rows, per_query = [], [], {}
    for ds_cfg in datasets:
        name = ds_cfg["name"]
        a_labels = pd.read_parquet(store_paths(store_dir, name, "archive")[1])["label"].to_numpy()
        q_labels = pd.read_parquet(store_paths(store_dir, name, "query")[1])["label"].to_numpy()
        base = {"dataset": name, "n_archive": len(a_labels), "n_queries": len(q_labels),
                "n_labels": len(set(a_labels))}
        rows.append({**base, "model": "chance", **chance_metrics(q_labels, a_labels, ks)})
        multi = any(" + " in l for l in a_labels)
        if multi:
            relaxed_rows.append({"dataset": name, "model": "chance",
                                 **chance_metrics(q_labels, a_labels, ks, relevance="overlap")})
        for m in models:
            a, q = load_embeddings(cfg, m, name, "archive"), load_embeddings(cfg, m, name, "query")
            met, pq = retrieval_metrics(q, q_labels, a, a_labels, ks, per_query=True)
            per_query[(name, m)] = pq
            rows.append({**base, "model": m, **met})
            print(f"[eval] {name:15s} {m:10s} " + "  ".join(f"{k}={v:.3f}" for k, v in met.items()))
            if multi:
                rmet = retrieval_metrics(q, q_labels, a, a_labels, ks, relevance="overlap")
                relaxed_rows.append({"dataset": name, "model": m, **rmet})
                print(f"[eval] {name:15s} {m:10s} (any shared finding) " +
                      "  ".join(f"{k}={v:.3f}" for k, v in rmet.items()))
    df = pd.DataFrame(rows)
    metric_cols = [f"P@{k}" for k in ks] + ["mAP"]
    if df["dataset"].nunique() > 1:
        mean = df.groupby("model", sort=False)[metric_cols].mean().reset_index()
        mean["dataset"] = "MEAN (macro)"
        df = pd.concat([df, mean], ignore_index=True)
    table = df[["dataset", "model"] + metric_cols]
    sizes = df.dropna(subset=["n_archive"]).drop_duplicates("dataset")[["dataset", "n_archive", "n_queries", "n_labels"]]
    sizes = sizes.astype({"n_archive": int, "n_queries": int, "n_labels": int})
    md = ("Relevant = same label as the query. Exact cosine search over the archive split; "
          "queries are the held-out test split.\n\n" + to_markdown(table) +
          "\n\n### Split sizes\n\n" + to_markdown(sizes) + "\n")
    if len(models) >= 2:
        m1, m2 = models[0], models[1]
        diff_rows = []
        for name in dict.fromkeys(n for n, _ in per_query):
            row = {"dataset": name}
            for key, col in (("P@10", "P@10 diff"), ("AP", "mAP diff")):
                if key in per_query[(name, m1)]:
                    mean, lo, hi = paired_bootstrap(per_query[(name, m1)][key], per_query[(name, m2)][key], seed=cfg.seed)
                    row[col] = f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            diff_rows.append(row)
        md += (f"\n### {m1} minus {m2} (paired bootstrap, 95% CI over queries)\n\n"
               "Positive = the first model is better. An interval that excludes 0 means the difference is "
               "unlikely to be resampling noise.\n\n" + to_markdown(pd.DataFrame(diff_rows)) + "\n")
    if relaxed_rows:
        relaxed = pd.DataFrame(relaxed_rows)
        relaxed.to_csv(results_dir / "results_multilabel_relaxed.csv", index=False)
        md += ("\n### Multi-label datasets, relaxed relevance\n\nA retrieved exam counts as relevant if it "
               "shares at least one finding with the query (two 'no finding' exams also match).\n\n"
               + to_markdown(relaxed[["dataset", "model"] + metric_cols]) + "\n")
    return df, md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", help="main-benchmark dataset names (writes a separate report)")
    ap.add_argument("--extra", action="store_true",
                    help="evaluate the optional non-radiology extra benchmark (DermaMNIST) instead")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--no-bench", action="store_true", help="skip the combined-index / HNSW benchmark")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    models = args.models or cfg["eval"]["models"]
    ks = tuple(cfg["eval"]["ks"])
    results_dir = cfg.path("results_dir")

    if args.extra:
        datasets = benchmark_datasets(cfg, "extra")
        missing = [d["name"] for d in datasets if not load_embeddings_exist(cfg, models, d["name"])]
        if missing:
            raise SystemExit(f"Prepare and embed the extra datasets first: simirad-prepare --only {' '.join(missing)} "
                             f"&& simirad-embed --only {' '.join(missing)}")
        df, md = run_benchmark(cfg, datasets, models, ks)
        md = ("# Optional extra benchmark: NON-RADIOLOGY\n\n"
              "> These datasets are **not radiology** (DermaMNIST = dermoscopy photographs of skin lesions). They are "
              "not in SimiRad's archive and not part of its main results; they only show how the same retrieval "
              "method behaves on another image type.\n\n" + md)
        df.to_csv(results_dir / "extra_benchmark.csv", index=False)
        (results_dir / "extra_benchmark.md").write_text(md, encoding="utf-8")
        print(md)
        return

    datasets = [d for d in benchmark_datasets(cfg, "main") if not args.only or d["name"] in args.only]
    df, md = run_benchmark(cfg, datasets, models, ks)
    md = "## Retrieval results (radiology benchmark)\n\n" + md
    if args.only:  # partial run: never overwrite the main report
        out = results_dir / f"results_only_{'_'.join(args.only)}.md"
        out.write_text(md, encoding="utf-8")
        print(md, f"\n[eval] partial report -> {out}")
        return
    df.to_csv(results_dir / "results.csv", index=False)
    if not args.no_bench:
        bench = combined_benchmark(cfg, models)
        bench.to_csv(results_dir / "combined_index.csv", index=False)
        bench_md = bench.drop(columns=["n_archive", "n_queries"])
        md += ("\n## Combined archive (one index over the benchmark datasets)\n\n"
               f"{int(bench['n_archive'].iloc[0]):,} archive exams, {int(bench['n_queries'].iloc[0]):,} queries. "
               "P@10 counts a hit only if dataset AND label match; same-archive@10 is the share of the top-10 "
               "drawn from the query's own dataset. Latency = single-query search on CPU (FAISS), "
               "excluding the image encoder.\n\n" + to_markdown(bench_md) + "\n")
    (results_dir / "results.md").write_text(md, encoding="utf-8")
    print(md)
    if not args.no_figure:
        qualitative_figure(cfg, models, results_dir / "qualitative.png")
        print(f"[eval] figure -> {results_dir / 'qualitative.png'}")


def load_embeddings_exist(cfg: Config, models: list[str], name: str) -> bool:
    from .embed import embedding_path

    return all(embedding_path(cfg, m, name, r).exists() for m in models for r in ("archive", "query"))


if __name__ == "__main__":
    main()
