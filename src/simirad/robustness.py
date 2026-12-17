"""Robustness of retrieval on the multi-source archive.

1. Augmented queries. A seeded sample of held-out query images from every source is perturbed: rotation (5, 10,
   15 degrees), contrast (x0.7, x1.3), gamma (0.7, 1.5), JPEG (quality 50, 20, 10) and resolution (down to 112 or
   64 px and back up). Per perturbation and model: overlap@10 with the unperturbed top-10, share of queries whose
   top-1 is unchanged, and the change of P@10 (overlap relevance, common vocabulary).
2. Same-patient flooding. Top-10 in the combined archive: how many results are a second image of a patient
   already in the list (NIH follow-ups, IU frontal + lateral)? Diversified ranking (best image per patient, then
   near-duplicate suppression) and its effect on P@10.
3. Near-duplicates. Archive images whose nearest other archive image has cosine >= 0.995, split into same-patient
   and different-patient pairs (the latter would be data-quality problems).

Usage:  simirad-robustness [--models biomedclip biomedclip_ft resnet50] [--per-source 120]
Writes results/robustness.md and .csv.
"""

from __future__ import annotations

import argparse
import io

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from .config import Config, indexed_datasets, load_config, set_seed
from .crosseval import multi_hot_vocab
from .data import StoreDataset, store_paths
from .embed import embedding_path, get_encoder
from .evaluate import to_markdown

DUP_THRESHOLD = 0.995


def _rotate(img: Image.Image, deg: float) -> Image.Image:
    return img.rotate(deg, resample=Image.BICUBIC, fillcolor=(0, 0, 0))


def _gamma(img: Image.Image, g: float) -> Image.Image:
    a = np.asarray(img).astype(np.float32) / 255.0
    return Image.fromarray((np.clip(a ** g, 0, 1) * 255 + 0.5).astype(np.uint8))


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _rescale(img: Image.Image, px: int) -> Image.Image:
    w, h = img.size
    return img.resize((px, px), Image.BILINEAR).resize((w, h), Image.BILINEAR)


PERTURBATIONS = {
    "rotate 5 deg": lambda im: _rotate(im, 5), "rotate 10 deg": lambda im: _rotate(im, 10),
    "rotate 15 deg": lambda im: _rotate(im, 15),
    "contrast x0.7": lambda im: ImageEnhance.Contrast(im).enhance(0.7),
    "contrast x1.3": lambda im: ImageEnhance.Contrast(im).enhance(1.3),
    "gamma 0.7": lambda im: _gamma(im, 0.7), "gamma 1.5": lambda im: _gamma(im, 1.5),
    "JPEG q50": lambda im: _jpeg(im, 50), "JPEG q20": lambda im: _jpeg(im, 20), "JPEG q10": lambda im: _jpeg(im, 10),
    "resolution 112 px": lambda im: _rescale(im, 112), "resolution 64 px": lambda im: _rescale(im, 64),
}


def diversify_ids(order: np.ndarray, groups: np.ndarray, emb: np.ndarray, k: int,
                  dup_threshold: float = DUP_THRESHOLD) -> list[int]:
    """First k archive rows of `order` keeping one image per group (patient/study) and no near-duplicates."""
    kept, seen = [], set()
    for i in order:
        g = groups[i]
        if g in seen:
            continue
        if kept and float(np.max(emb[kept] @ emb[i])) >= dup_threshold:
            continue
        kept.append(int(i))
        seen.add(g)
        if len(kept) == k:
            break
    return kept


def _archive(cfg: Config, model: str, sources: list[str]):
    embs, metas = [], []
    for s in sources:
        embs.append(np.load(embedding_path(cfg, model, s, "archive")))
        metas.append(pd.read_parquet(store_paths(cfg.path("store_dir"), s, "archive")[1]))
    meta = pd.concat(metas, ignore_index=True)
    return np.concatenate(embs), meta, multi_hot_vocab(meta["finding_labels"])


def run(cfg: Config, models: list[str], per_source: int = 120, k: int = 10) -> str:
    store_dir, results_dir = cfg.path("store_dir"), cfg.path("results_dir")
    sources = [d["name"] for d in indexed_datasets(cfg)]
    rng = np.random.default_rng(cfg.seed)
    sample = []  # (source, row)
    for s in sources:
        n = len(pd.read_parquet(store_paths(store_dir, s, "query")[1]))
        sample += [(s, int(i)) for i in np.sort(rng.choice(n, size=min(per_source, n), replace=False))]
    stores = {s: StoreDataset(store_dir, s, "query") for s in sources}
    base_imgs = [Image.fromarray(stores[s].get_array(i)).convert("RGB") for s, i in sample]
    q_mh = multi_hot_vocab([stores[s].meta.iloc[i]["finding_labels"] for s, i in sample])

    rows = []
    for m in models:
        a_emb, a_meta, a_mh = _archive(cfg, m, sources)
        enc = get_encoder(m, cfg)
        base = enc.encode(base_imgs, cfg["embedding"]["batch_size"])
        top0 = np.argsort(-(base @ a_emb.T), axis=1)[:, :k]
        p0 = ((q_mh[:, None, :] * a_mh[top0]).sum(-1) > 0).mean(axis=1)
        for name, fn in PERTURBATIONS.items():
            aug = enc.encode([fn(im) for im in base_imgs], cfg["embedding"]["batch_size"])
            top = np.argsort(-(aug @ a_emb.T), axis=1)[:, :k]
            overlap = np.array([len(set(a) & set(b)) / k for a, b in zip(top0, top)])
            p = ((q_mh[:, None, :] * a_mh[top]).sum(-1) > 0).mean(axis=1)
            rows.append({"model": m, "perturbation": name, "overlap@10": float(overlap.mean()),
                         "top-1 unchanged": float((top0[:, 0] == top[:, 0]).mean()),
                         "P@10 change": float((p - p0).mean())})
        print(f"[robustness] {m}: done ({len(sample)} queries x {len(PERTURBATIONS)} perturbations)")
        del enc
    aug_df = pd.DataFrame(rows)

    # ---- same-patient flooding + diversification (zero-shot BiomedCLIP and every other model)
    flood_rows = []
    for m in models:
        a_emb, a_meta, a_mh = _archive(cfg, m, sources)
        groups = a_meta["patient_id"].astype(str).to_numpy()
        for s in sources:
            q_emb = np.load(embedding_path(cfg, m, s, "query"))
            qm = multi_hot_vocab(pd.read_parquet(store_paths(store_dir, s, "query")[1])["finding_labels"])
            order = np.argsort(-(q_emb @ a_emb.T), axis=1)[:, :200]
            plain, div = order[:, :k], np.array([diversify_ids(o, groups, a_emb, k) for o in order])
            distinct = np.array([len(set(groups[r])) for r in plain])
            p_plain = ((qm[:, None, :] * a_mh[plain]).sum(-1) > 0).mean(axis=1)
            p_div = ((qm[:, None, :] * a_mh[div]).sum(-1) > 0).mean(axis=1)
            flood_rows.append({"model": m, "query source": s, "queries": len(q_emb),
                               "repeat-patient results in top-10": float((k - distinct).mean()),
                               "queries with >= 1 repeat": float((distinct < k).mean()),
                               "P@10 plain": float(p_plain.mean()), "P@10 diversified": float(p_div.mean())})
    flood_df = pd.DataFrame(flood_rows)

    # ---- near-duplicates in the archive (first model)
    a_emb, a_meta, _ = _archive(cfg, models[0], sources)
    sims = a_emb @ a_emb.T
    np.fill_diagonal(sims, -1)
    nn = sims.argmax(axis=1)
    nn_sim = sims[np.arange(len(sims)), nn]
    dup = nn_sim >= DUP_THRESHOLD
    same_patient = a_meta["patient_id"].to_numpy()[nn] == a_meta["patient_id"].to_numpy()
    dup_rows = [{"archive images": len(a_emb), f"nearest neighbour cos >= {DUP_THRESHOLD}": int(dup.sum()),
                 "of which same patient": int((dup & same_patient).sum()),
                 "of which different patient": int((dup & ~same_patient).sum()),
                 "cross-source": int((dup & (a_meta["dataset"].to_numpy()[nn] != a_meta["dataset"].to_numpy())).sum())}]
    dup_df = pd.DataFrame(dup_rows)
    examples = a_meta.loc[dup & ~same_patient, ["dataset", "item_id"]].assign(
        nearest=a_meta["item_id"].to_numpy()[nn][dup & ~same_patient], cos=nn_sim[dup & ~same_patient]).head(10)

    aug_df.to_csv(results_dir / "robustness_augmentation.csv", index=False)
    flood_df.to_csv(results_dir / "robustness_patients.csv", index=False)

    def fmt(df):
        d = df.copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda x: f"{x:+.3f}" if "change" in c else f"{x:.3f}")
        return to_markdown(d)

    piv = aug_df.pivot(index="perturbation", columns="model", values="overlap@10").reindex(PERTURBATIONS)
    md = (f"# Robustness\n\n## Augmented queries\n\n{len(sample)} held-out queries (up to {per_source} per source, "
          f"seeded), combined archive. overlap@10 = share of the unperturbed top-10 still in the top-10.\n\n"
          + to_markdown(piv.reset_index().round(3)) + "\n\n### Detail\n\n" + fmt(aug_df)
          + "\n\n## Same-patient flooding and diversification\n\nRepeat-patient results = top-10 entries whose patient "
          "(IU: study) already appears higher in the list. Diversified = best image per patient, then no "
          f"near-duplicates (cos >= {DUP_THRESHOLD}).\n\n" + fmt(flood_df)
          + f"\n\n## Near-duplicates in the archive ({models[0]})\n\n" + to_markdown(dup_df)
          + ("\n\nDifferent-patient near-duplicate examples:\n\n" + to_markdown(examples.round(4)) if len(examples) else "")
          + "\n")
    (results_dir / "robustness.md").write_text(md, encoding="utf-8")
    return md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--per-source", type=int, default=120)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    models = args.models or [m for m in ("biomedclip", "biomedclip_ft", "resnet50") if m in cfg["embedding"]["models"]]
    print(run(cfg, models, args.per_source)[:3000])


if __name__ == "__main__":
    main()
