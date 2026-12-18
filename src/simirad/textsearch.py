"""Text search: find archive images from a short text description (BiomedCLIP's text tower), alone or combined
with an image query.

Text-only search ranks archive images by the cosine between their image embedding and the text embedding. A bare
finding ("pleural effusion") is wrapped in the fixed prompt "a chest X-ray showing {}" (chosen beforehand, not
tuned); longer text is used as typed. A combined query z-scores the image similarities and the text similarities
over the candidate images and adds them: (1 - w) * z_image + w * z_text.

Neither score is calibrated: the per-archive similarity thresholds only apply to image-only searches. The
image-type check still runs on the image of a combined query.

`simirad-text-eval` measures text search on the validation splits (never the test queries):
  * text -> image: for each finding with >= 5 validation images, AP and P@10 of the finding's prompt over all
    validation images (pooled), and the mean AP within each source that has >= 5 positives and >= 5 negatives,
    each against chance (the prevalence). The within-source number cannot be inflated by recognising a hospital.
  * steering: each validation image with a finding is used as a query, alone and combined with the finding's
    prompt (w = 0.5), against the archive; P@10 = share of the top 10 that have the finding.
Writes results/text_search.md and results/text_search.csv; the app reads the CSV to tell users how weak or strong
text search is.
"""

from __future__ import annotations

import argparse
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
PROMPT, NORMAL_PROMPT = "a chest X-ray showing {}", "a normal chest X-ray"
DEFAULT_WEIGHT = 0.5
NOTE = ("Text and combined scores are not calibrated, so no similarity threshold is applied to them.")


def prompt_for(text: str) -> str:
    t = " ".join(str(text).split())
    low = t.lower()
    if low in ("no finding", "normal", "no findings"):
        return NORMAL_PROMPT
    if len(t.split()) <= 4 and not re.search(r"x-?ray|radiograph|\bcxr\b|\bfilm\b", low):
        return PROMPT.format(t)
    return t


class TextEncoder:
    """BiomedCLIP text tower + tokenizer; L2-normalized float32 embeddings in the image embedding space."""

    def __init__(self, model_name: str = BIOMEDCLIP, device: str = "cpu"):
        import open_clip

        model, _ = open_clip.create_model_from_pretrained(model_name)
        model.visual = torch.nn.Identity()           # the image tower lives in the image encoder
        self.model = model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.device = device

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer([prompt_for(t) for t in texts]).to(self.device)
        return F.normalize(self.model.encode_text(tokens).float(), dim=-1).cpu().numpy()


class LazyTextEncoder:
    """Loads the text tower on first use (keeps app start-up fast)."""

    def __init__(self, device: str = "cpu"):
        self.device, self._enc, self._lock = device, None, threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._enc is None:
                self._enc = TextEncoder(device=self.device)
        return self._enc.encode(texts)


def zscore(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float32)
    return (s - s.mean()) / max(float(s.std()), 1e-6)


def fuse(image_scores: np.ndarray, text_scores: np.ndarray, weight: float = DEFAULT_WEIGHT) -> np.ndarray:
    """Combined score over the same candidates: (1 - w) * z(image) + w * z(text)."""
    return (1.0 - weight) * zscore(image_scores) + weight * zscore(text_scores)


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    relevant = np.asarray(relevant, bool)
    if not relevant.any():
        return float("nan")
    hits = relevant[np.argsort(-np.asarray(scores), kind="stable")]
    return float((np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)).mean())


def precision_at(scores: np.ndarray, relevant: np.ndarray, k: int = 10) -> float:
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(np.asarray(relevant, bool)[top].mean())


def text_to_image_table(val_emb: np.ndarray, val_meta: pd.DataFrame, text_emb: dict[str, np.ndarray],
                        min_pos: int = 5) -> pd.DataFrame:
    """Per finding: pooled AP / P@10 vs chance, and mean within-source AP vs chance (sources with >= min_pos
    positives and >= min_pos negatives)."""
    from .vocab import split

    labels = val_meta["finding_labels"].map(lambda s: set(split(s)))
    rows = []
    for f, t in text_emb.items():
        rel = labels.map(lambda fs: f in fs).to_numpy()
        if rel.sum() < min_pos:
            continue
        s = val_emb @ t
        within, within_chance, used = [], [], []
        for src, m in val_meta.groupby("dataset").indices.items():
            r = rel[m]
            if r.sum() >= min_pos and (~r).sum() >= min_pos:
                within.append(average_precision(s[m], r))
                within_chance.append(float(r.mean()))
                used.append(src)
        rows.append({"finding": f, "positives": int(rel.sum()), "AP": average_precision(s, rel),
                     "P@10": precision_at(s, rel), "chance": float(rel.mean()),
                     "AP within source": float(np.mean(within)) if within else float("nan"),
                     "chance within source": float(np.mean(within_chance)) if within else float("nan"),
                     "sources": ", ".join(used)})
    return pd.DataFrame(rows)


def steering_table(val_emb: np.ndarray, val_meta: pd.DataFrame, archive_emb: np.ndarray,
                   archive_meta: pd.DataFrame, text_emb: dict[str, np.ndarray], weight: float = DEFAULT_WEIGHT,
                   min_queries: int = 5, k: int = 10) -> pd.DataFrame:
    """Per finding: P@10 (share of the top 10 archive images with the finding) for each validation image with the
    finding used as a query, image alone vs image + the finding's prompt."""
    from .vocab import NO_FINDING, split

    q_labels = val_meta["finding_labels"].map(lambda s: set(split(s)))
    a_labels = archive_meta["finding_labels"].map(lambda s: set(split(s)))
    rows = []
    for f, t in text_emb.items():
        if f == NO_FINDING:
            continue
        qs = np.flatnonzero(q_labels.map(lambda fs: f in fs).to_numpy())
        if len(qs) < min_queries:
            continue
        rel = a_labels.map(lambda fs: f in fs).to_numpy()
        txt = archive_emb @ t
        img_only, combined = [], []
        for qi in qs:
            img = archive_emb @ val_emb[qi]
            img_only.append(precision_at(img, rel, k))
            combined.append(precision_at(fuse(img, txt, weight), rel, k))
        rows.append({"finding": f, "queries": len(qs), "P@10 image": float(np.mean(img_only)),
                     "P@10 image + text": float(np.mean(combined)), "archive prevalence": float(rel.mean())})
    return pd.DataFrame(rows)


def quality_note(csv_path: Path, short: bool = False) -> str:
    """One sentence for the UI, from results/text_search.csv (or a warning when it is missing). `short`: the
    reminder shown with text results."""
    if not Path(csv_path).exists():
        return "Experimental: text search has not been evaluated for this archive (run simirad-text-eval)."
    t = pd.read_csv(csv_path)
    t = t[t["table"] == "text"]
    w = t.dropna(subset=["AP within source"])
    lift = float((w["AP within source"] - w["chance within source"]).mean()) if len(w) else float("nan")
    better = int((w["AP within source"] > w["chance within source"]).sum())
    verdict = "weak: use it as a rough filter, not a finder" if not lift >= 0.1 else "moderate"
    if short:
        return (f"Text search is {verdict.split(':')[0]} on validation images (mean AP "
                f"{w['AP within source'].mean():.2f} vs {w['chance within source'].mean():.2f} by chance).")
    return (f"Experimental, {verdict}. On validation images, within one source, text search ranks the named finding "
            f"above chance for {better} of {len(w)} findings (mean AP {w['AP within source'].mean():.2f} vs "
            f"{w['chance within source'].mean():.2f} by chance).")


def main(argv: list[str] | None = None) -> None:
    from .config import indexed_datasets, load_config, resolve_device, set_seed
    from .data import StoreDataset
    from .embed import embedding_path
    from .index import SimiIndex, index_dir
    from .vocab import VOCAB

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    model = cfg["app"]["model"]
    embs, metas = [], []
    for name in [d["name"] for d in indexed_datasets(cfg)]:
        try:
            meta = StoreDataset(cfg.path("store_dir"), name, "val").meta.assign(dataset=name)
            emb = np.load(embedding_path(cfg, model, name, "val"))
        except FileNotFoundError:
            continue
        embs.append(emb)
        metas.append(meta.reset_index(drop=True))
    val_emb, val_meta = np.concatenate(embs), pd.concat(metas, ignore_index=True)
    enc = TextEncoder(device=resolve_device(cfg["embedding"].get("device", "auto")))
    texts = {f: enc.encode([f])[0] for f in VOCAB}
    t2i = text_to_image_table(val_emb, val_meta, texts)
    idx = SimiIndex.load(index_dir(cfg, model, cfg["app"].get("index_type", cfg["index"]["type"])))
    archive_emb = idx.index.reconstruct_n(0, len(idx))
    steer = steering_table(val_emb, val_meta, archive_emb, idx.meta, texts)

    out = cfg.path("results_dir")
    pd.concat([t2i.assign(table="text"), steer.assign(table="steering")], ignore_index=True).to_csv(
        out / "text_search.csv", index=False)
    w = t2i.dropna(subset=["AP within source"])
    lines = [
        "## Text search (validation splits)", "",
        f"{len(val_emb):,} validation images from {val_meta['dataset'].nunique()} sources. Prompt: "
        f"\"{PROMPT.format('<finding>')}\" (\"{NORMAL_PROMPT}\" for no finding), fixed beforehand. Chance = prevalence.",
        "", "### Text -> image", "",
        "| finding | positives | AP | chance | P@10 | AP within source | chance within source | sources |",
        "|---|---|---|---|---|---|---|---|"]
    for _, r in t2i.iterrows():
        within = "" if pd.isna(r["AP within source"]) else f"{r['AP within source']:.3f}"
        wchance = "" if pd.isna(r["chance within source"]) else f"{r['chance within source']:.3f}"
        lines.append(f"| {r['finding']} | {r['positives']} | {r['AP']:.3f} | {r['chance']:.3f} | {r['P@10']:.1f} | "
                     f"{within} | {wchance} | {r['sources']} |")
    lines += ["", f"Mean over the {len(t2i)} findings: pooled AP {t2i['AP'].mean():.3f} vs chance "
              f"{t2i['chance'].mean():.3f}. Within one source ({len(w)} findings): AP "
              f"{w['AP within source'].mean():.3f} vs chance {w['chance within source'].mean():.3f}; above chance for "
              f"{int((w['AP within source'] > w['chance within source']).sum())} of {len(w)}.", "",
              "### Steering an image query with text (image + finding prompt, w = 0.5)", "",
              "| finding | queries | P@10 image | P@10 image + text | archive prevalence |", "|---|---|---|---|---|"]
    for _, r in steer.iterrows():
        lines.append(f"| {r['finding']} | {r['queries']} | {r['P@10 image']:.3f} | {r['P@10 image + text']:.3f} | "
                     f"{r['archive prevalence']:.3f} |")
    if len(steer):
        lines += ["", f"Mean over {len(steer)} findings: P@10 {steer['P@10 image'].mean():.3f} with the image alone, "
                  f"{steer['P@10 image + text'].mean():.3f} with the text added."]
    (out / "text_search.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "text_search.md").read_text(encoding="utf-8"))
    print(quality_note(out / "text_search.csv"))


if __name__ == "__main__":
    main()
