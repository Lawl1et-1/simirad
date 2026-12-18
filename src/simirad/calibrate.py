"""Calibrate the query guard on validation splits, then measure it on held-out data.

1. Calibrate (validation splits of the archived datasets only):
   * image-type threshold = min over archives of the alpha-quantile of the k-NN type score,
   * per-archive similarity threshold = alpha-quantile of the best-match score within that archive.
   Saved as indexes/<model>_<type>/guard.json (the app refuses to start without a matching one).
2. Measure (never used for calibration):
   * genuine held-out queries (each archive's test/query split): acceptance, answered, results kept,
   * out-of-type image sets (MedMNIST test splits: dermoscopy, ultrasound, fundus, CT, OCT, microscopy):
     refusal rate and AUROC of the type score,
   * a few everyday inputs (photo, MRI slice, logo, blank, noise) as spot checks.
Writes results/guard.md, results/guard.csv and results/guard_scores.png.

Usage:  simirad-calibrate [--model biomedclip] [--index-type flat|hnsw]
Re-run it whenever the index changes (simirad-index).
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import Config, indexed_datasets, load_config, set_seed
from .data import MedMNISTDataset, StoreDataset, letterbox, store_paths
from .embed import embedding_path, get_encoder, load_embeddings
from .evaluate import to_markdown
from .guard import (GUARD_FILE, Guard, auroc, best_match_scores, conformal_threshold, index_fingerprint,
                    knn_type_scores)
from .index import SimiIndex, index_dir
from .prepare import write_store


def _ood_embeddings(cfg: Config, model: str, spec: dict, encoder_holder: dict) -> np.ndarray:
    """MedMNIST test split of an out-of-type dataset -> cached store + embeddings."""
    name, role = f"ood_{spec['name']}", "test"
    out = embedding_path(cfg, model, name, role)
    if out.exists():
        return np.load(out)
    store_dir = cfg.path("store_dir")
    img_path, meta_path = store_paths(store_dir, name, role)
    if not img_path.exists():
        # download=False: fetch these files with a verified downloader first; a missing set is skipped
        ds = MedMNISTDataset(spec["flag"], "test", cfg.cache_path("medmnist"), size=spec.get("size", 224),
                             max_samples=spec.get("max"), seed=cfg.seed, name=name, download=False)
        ds.split = role
        write_store(ds, img_path, meta_path)
    if "encoder" not in encoder_holder:
        encoder_holder["encoder"] = get_encoder(model, cfg)
    emb = encoder_holder["encoder"].encode_dataset(StoreDataset(store_dir, name, role), cfg["embedding"]["batch_size"],
                                                   desc=f"{model} {name}")
    np.save(out, emb)
    return emb


def spot_check_images() -> dict[str, Image.Image]:
    """Everyday non-archive inputs: matplotlib's bundled photo, head-MRI slice and logo, plus blank and noise."""
    import matplotlib

    d = Path(matplotlib.__file__).parent / "mpl-data" / "sample_data"
    mri = np.frombuffer(gzip.open(d / "s1045.ima.gz").read(), dtype="<u2").reshape(256, 256).astype(np.float32)
    lo, hi = np.percentile(mri, [0.5, 99.5])
    mri8 = (np.clip((mri - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)
    rng = np.random.default_rng(0)
    return {
        "photo of a person": Image.open(d / "grace_hopper.jpg").convert("RGB"),
        "brain MRI slice": Image.fromarray(mri8),
        "logo graphic": Image.open(d / "logo2.png").convert("RGB"),
        "blank grey image": Image.new("L", (512, 512), 128),
        "random noise": Image.fromarray(rng.integers(0, 256, (512, 512), dtype=np.uint8)),
    }


def _strip(ax, groups: list[tuple[str, np.ndarray, str]], threshold_lines: list[tuple[float, str]], title: str):
    rng = np.random.default_rng(0)
    for i, (label, vals, color) in enumerate(groups):
        v = np.asarray(vals)
        if len(v) > 400:
            v = rng.choice(v, 400, replace=False)
        if len(v) < 10:  # a handful of single images: big markers, no median
            ax.scatter(v, [i] * len(v), s=40, marker="x", color=color)
            continue
        ax.scatter(v, i + rng.uniform(-0.28, 0.28, len(v)), s=6, alpha=0.45, color=color, linewidths=0)
        ax.plot([np.median(vals)] * 2, [i - 0.38, i + 0.38], color="black", lw=1.2)
    for j, (x, lab) in enumerate(threshold_lines):
        ax.axvline(x, color="#c62828", lw=1.4, ls="--" if j == 0 else ":")
        ax.text(x, len(groups) - 0.45 - 0.55 * j, f" {lab}", color="#c62828", fontsize=8, va="bottom")
    ax.set_yticks(range(len(groups)), [g[0] for g in groups], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("cosine similarity", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)


def calibrate_guard(cfg: Config, index: SimiIndex, model: str, archives: list[dict], alpha: float,
                    k: int) -> tuple[Guard, dict, dict]:
    """Split-conformal thresholds from the validation splits of `archives` (never the test queries): the
    image-type threshold and one similarity threshold per archive. Returns (guard, per-archive report,
    validation scores)."""
    calib, type_thresholds, sim_thresholds, val_scores = {}, {}, {}, {}
    for d in archives:
        name = d["name"]
        if not embedding_path(cfg, model, name, "val").exists():
            print(f"[calibrate] {name}: no validation embeddings (run simirad-prepare + simirad-embed); "
                  "it will use the strictest similarity threshold")
            continue
        v = load_embeddings(cfg, model, name, "val")
        ts, bs = knn_type_scores(index, v, k), best_match_scores(index, v, name)
        val_scores[name] = (ts, bs)
        t_thr, t_eff = conformal_threshold(ts, alpha)
        s_thr, s_eff = conformal_threshold(bs, alpha)
        type_thresholds[name], sim_thresholds[name] = t_thr, s_thr
        calib[name] = {"n_val": int(len(v)), "type_threshold": round(t_thr, 4), "type_alpha_effective": round(t_eff, 4),
                       "sim_threshold": round(s_thr, 4), "sim_alpha_effective": round(s_eff, 4),
                       "val_type_score_median": round(float(np.median(ts)), 4),
                       "val_best_match_median": round(float(np.median(bs)), 4)}
        print(f"[calibrate] {name}: n_val={len(v)}  type threshold {t_thr:.4f}  similarity threshold {s_thr:.4f}")
    if not sim_thresholds:
        raise SystemExit("No validation embeddings found for any archive: run simirad-prepare and simirad-embed first.")
    guard = Guard(model=model, alpha=alpha, k=k, type_threshold=min(type_thresholds.values()),
                  sim_thresholds=sim_thresholds, modalities={d["name"]: d.get("modality", d["name"]) for d in archives},
                  fingerprint=index_fingerprint(index), calibration=calib)
    return guard, calib, val_scores


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="default: app.model")
    ap.add_argument("--index-type", default=None, choices=["flat", "hnsw"], help="default: app.index_type")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    model = args.model or cfg["app"]["model"]
    index_type = args.index_type or cfg["app"].get("index_type", cfg["index"]["type"])
    idir = index_dir(cfg, model, index_type)
    index = SimiIndex.load(idir)
    gcfg = cfg["guard"]
    alpha, k = float(gcfg["alpha"]), int(gcfg["type_check_k"])
    archives = [d for d in indexed_datasets(cfg) if d["name"] in set(index.meta["dataset"])]
    results_dir = cfg.path("results_dir")

    # ---------------------------------------------------------------- 1. calibrate on validation splits
    guard, calib, val_scores = calibrate_guard(cfg, index, model, archives, alpha, k)
    guard.save(idir / GUARD_FILE)
    print(f"[calibrate] image-type threshold {guard.type_threshold:.4f} -> {idir / GUARD_FILE}")

    # ---------------------------------------------------------------- 2a. genuine held-out queries
    rows, in_type_test = [], []
    for d in archives:
        name = d["name"]
        q = load_embeddings(cfg, model, name, "query")
        ts = knn_type_scores(index, q, k)
        in_type_test.append(ts)
        top, _ = index.search_raw(q, 5, datasets=[name])
        kept = (top >= guard.sim_threshold(name)) & (ts >= guard.type_threshold)[:, None]
        rows.append({"set": f"{name} test queries", "kind": "genuine (in-type)", "n": len(q),
                     "type check passed": float(np.mean(ts >= guard.type_threshold)),
                     "answered (>=1 result)": float(np.mean(kept.any(axis=1))),
                     "results kept of top-5": float(kept.sum(axis=1).mean()), "AUROC": np.nan})
        val_scores.setdefault(name, (np.array([]), np.array([])))
        val_scores[name] = (*val_scores[name], ts, top[:, 0])
    in_type_test = np.concatenate(in_type_test)

    # ---------------------------------------------------------------- 2b. out-of-type image sets
    holder, ood = {}, {}
    iu = next((d["name"] for d in archives if d["type"] == "iu_xray"), None)
    for spec in gcfg.get("ood_sets", []):
        try:
            emb = _ood_embeddings(cfg, model, spec, holder)
        except FileNotFoundError as e:
            print(f"[calibrate] {spec['name']}: skipped, file not downloaded yet ({Path(str(e)).name})")
            continue
        except RuntimeError as e:  # publisher MD5 mismatch: never measure on a corrupt file
            print(f"[calibrate] {spec['name']}: skipped, {e}")
            continue
        ts = knn_type_scores(index, emb, k)
        ood[spec["name"]] = ts
        row = {"set": f"{spec['name'].replace('_', ' ')} ({spec['flag']} {spec.get('size', 224)} px)",
               "kind": "out-of-type", "n": len(emb), "type check passed": float(np.mean(ts >= guard.type_threshold)),
               "answered (>=1 result)": np.nan, "results kept of top-5": np.nan, "AUROC": auroc(in_type_test, ts)}
        if iu:  # the reported failure: such an image searched against IU X-Ray only
            bs = best_match_scores(index, emb, iu)
            row["refused by IU similarity threshold alone"] = float(np.mean(bs < guard.sim_threshold(iu)))
            if spec["name"] == "dermoscopy":
                ood["dermoscopy -> best IU match"] = bs
        rows.append(row)
        print(f"[calibrate] {spec['name']}: type check passed {row['type check passed']:.3f}, AUROC {row['AUROC']:.4f}")

    # ---------------------------------------------------------------- 2c. spot checks
    if "encoder" not in holder:
        holder["encoder"] = get_encoder(model, cfg)
    size = cfg["embedding"]["image_size"]
    spots = []
    for label, img in spot_check_images().items():
        e = holder["encoder"].encode([letterbox(img, size)])
        ts = float(knn_type_scores(index, e, k)[0])
        spots.append({"input": label, "type score": round(ts, 3),
                      "decision": "accepted" if ts >= guard.type_threshold else "refused: unsupported image type"})

    # ---------------------------------------------------------------- report
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "guard.csv", index=False)
    show = table.copy()
    for c in show.columns:
        if c not in ("set", "kind", "n"):
            show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    thr_rows = [{"archive": n, "modality": guard.modalities[n], "validation images": c["n_val"],
                 "type threshold (this archive)": f"{c['type_threshold']:.4f}",
                 "similarity threshold": f"{c['sim_threshold']:.4f}",
                 "effective alpha": f"{max(c['type_alpha_effective'], c['sim_alpha_effective']):.4f}"}
                for n, c in calib.items()]
    md = (f"# Query guard calibration\n\nModel `{model}`, index `{index_type}` ({len(index):,} images). "
          f"alpha = {alpha} (split-conformal quantile on the validation splits), k = {k}.\n\n"
          f"**Image-type threshold: {guard.type_threshold:.4f}** (the lowest per-archive value, so every archive "
          "keeps at least 1 - alpha of its validation images).\n\n" + to_markdown(pd.DataFrame(thr_rows)) +
          "\n\n## Held-out evaluation (never used for calibration)\n\n" + to_markdown(show) +
          "\n\n`type check passed` is the share accepted as a supported image (want ~1 for genuine queries, ~0 "
          "for out-of-type images). `answered` and `results kept` use the app's default top-5 with the archive "
          "filter set to the query's own archive. AUROC compares type scores of all genuine test queries with "
          "each out-of-type set (1 = perfectly separated).\n\n## Spot checks (single images)\n\n" +
          to_markdown(pd.DataFrame(spots)) + "\n")
    (results_dir / "guard.md").write_text(md, encoding="utf-8")
    print(md)
    _figure(guard, archives, val_scores, ood, spots, results_dir / "guard_scores.png")
    print(f"[calibrate] figure -> {results_dir / 'guard_scores.png'}")


def _figure(guard: Guard, archives, val_scores, ood, spots, out_path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    green, blue, red = "#1a7f37", "#1f6feb", "#c62828"
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
    groups = []
    for d in archives:
        sc = val_scores.get(d["name"])
        if sc and len(sc[0]):
            groups.append((f"{d['name']} validation (calibration)", sc[0], blue))
        if sc and len(sc) > 2:
            groups.append((f"{d['name']} test", sc[2], green))
    groups += [(f"{n.replace('_', ' ')} (out-of-type)", v, red) for n, v in ood.items() if "->" not in n]
    groups.append((f"spot checks ({len(spots)} single images)", [s["type score"] for s in spots], "black"))
    _strip(axes[0], groups, [(guard.type_threshold, f"type threshold {guard.type_threshold:.3f}")],
           f"Image-type check: mean cosine to the {guard.k} nearest archive images")
    groups_b, lines = [], []
    for d in archives:
        sc = val_scores.get(d["name"])
        if sc and len(sc[1]):
            groups_b.append((f"{d['name']} validation", sc[1], blue))
        if sc and len(sc) > 3:
            groups_b.append((f"{d['name']} test", sc[3], green))
        if d["name"] in guard.sim_thresholds:
            lines.append((guard.sim_thresholds[d["name"]], f"{d['name']} {guard.sim_thresholds[d['name']]:.3f}"))
    if "dermoscopy -> best IU match" in ood:
        groups_b.append(("dermoscopy searched in iu_xray", ood["dermoscopy -> best IU match"], red))
    _strip(axes[1], groups_b, lines, "Similarity threshold: best match within the archive")
    fig.suptitle("SimiRad query guard: blue = validation (sets the thresholds), green = held-out test, "
                 "red = images the archive does not support, black x = spot checks", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
