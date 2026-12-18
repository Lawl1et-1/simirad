"""The default ranking: archived exams that show the same findings as the query (results/findings.md).

RAD-DINO (microsoft/rad-dino, MIT) embeds the query from its original image letterboxed to 518 px; a projection head
trained on the archive splits for findings (findings.py, selected on validation) maps that embedding to 256
dimensions, and archived exams are ranked by cosine in that space. BiomedCLIP still runs for every query: the
image-type check and the per-archive similarity threshold are unchanged (guard.py), so an image the archive does not
cover is refused as before, and an exam that does not look similar enough to the query is hidden as before.

Two heads exist. The local app uses the one trained on all five sources (data/models/findings/raddino_projection.pt).
The public demo (hosted bundle, browser demo) uses the one trained on the public sources only
(data/models/findings/public/), so nothing learnt from the NLM TB sets is published.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import Config
from .guard import Guard, Outcome, diversify, knn_type_scores, left_out_message, type_refusal

ENCODER = "raddino"
LOCAL_HEAD = Path("data") / "models" / "findings" / f"{ENCODER}_projection.pt"
PUBLIC_HEAD = Path("data") / "models" / "findings" / "public" / f"{ENCODER}_projection.pt"
RANKINGS = ("findings", "appearance")      # app.ranking: the default "Rank by" choice
# test P@10 for the query's findings, app today -> projected RAD-DINO (results/findings.md, results/findings_public.md)
RANK_P10 = {"local": (0.440, 0.502), "public": (0.427, 0.475)}


def project(head, emb: np.ndarray) -> np.ndarray:
    """Encoder embeddings [n, d] -> unit vectors in the projection space [n, 256]."""
    from .findings import head_outputs, unit

    return unit(head_outputs(head, np.atleast_2d(emb).astype(np.float32))[1]).astype(np.float32)


def archive_projection(cfg: Config, meta, head) -> np.ndarray:
    """The projected RAD-DINO embedding of every index row (rows `store_row` of data/embeddings/raddino/<store>.npy)."""
    from .embed import embedding_path

    out = np.zeros((len(meta), head.hidden or len(head.mean)), np.float32)
    for store, rows in meta.groupby("store").groups.items():
        name, role = str(store).rsplit("_", 1)
        emb = np.load(embedding_path(cfg, ENCODER, name, role), mmap_mode="r")
        pos = np.asarray(list(rows))
        out[pos] = project(head, np.asarray(emb[meta["store_row"].to_numpy()[pos].astype(np.int64)]))
    return out


class ProjectedRanking:
    """RAD-DINO + projection head, and the projected archive."""

    def __init__(self, encoder, head, archive: np.ndarray, public: bool):
        self.encoder, self.head, self.archive, self.public = encoder, head, archive, public
        self._cache: tuple | None = None

    def encode(self, image: Image.Image) -> np.ndarray:
        """The query's unit vector in the projection space (the last query is kept)."""
        if self._cache is not None and self._cache[0] is image:
            return self._cache[1]
        q = project(self.head, self.encoder.encode([image]))[0]
        self._cache = (image, q)
        return q


def load_ranking(cfg: Config, meta, public: bool = False, archive: np.ndarray | None = None,
                 head_path: str | Path | None = None, encoder=None) -> ProjectedRanking | None:
    """The projected ranking for an index, or None when its head or RAD-DINO embeddings are missing."""
    from .embed import get_encoder
    from .findings import load_head

    path = Path(head_path) if head_path is not None else cfg.root / (PUBLIC_HEAD if public else LOCAL_HEAD)
    if not path.exists():
        return None
    head = load_head(path)
    if archive is None:
        try:
            archive = archive_projection(cfg, meta, head)
        except FileNotFoundError:
            return None
    if len(archive) != len(meta):
        raise SystemExit(f"The projected archive has {len(archive)} rows, the index {len(meta)}.")
    return ProjectedRanking(encoder or get_encoder(ENCODER, cfg), head, archive, public)


def projected_search(index, guard: Guard | None, ranking: ProjectedRanking, visual_archive: np.ndarray,
                     q_visual: np.ndarray, q_proj: np.ndarray, k: int = 5, datasets=None, labels=None, findings=None,
                     diversified: bool = False, lang: str = "en") -> Outcome:
    """guard.guarded_search with the ranking in the projection space. The image-type check (BiomedCLIP) runs first.
    The similarity threshold is applied as it was calibrated (guard.py): per archive, on the query's BEST visual
    match in it (under the filters). An archive whose closest exam is below its threshold has no similar exam and
    shows nothing; when no archive passes, "no similar exam found", exactly as with the visual ranking. The exams
    of the archives that pass are ranked by projected cosine (the score shown), then one result per patient."""
    from .i18n import tr

    ts = float("nan")
    if guard is not None:
        refusal = type_refusal(index, guard, q_visual, lang)
        if refusal is not None:
            return refusal
        ts = float(knn_type_scores(index, q_visual, guard.k)[0])
    empty = index.meta.iloc[0:0]
    mask = index.filter_mask(labels or None, datasets or None, findings or None)
    cand = np.arange(len(ranking.archive)) if mask is None else np.flatnonzero(mask)
    if not len(cand):
        return Outcome("no_match", empty, ts, None, 0, tr("no_match_filters", lang))
    gated = []
    if guard is not None:
        visual = visual_archive[cand] @ q_visual
        ds = index.meta["dataset"].to_numpy()[cand]
        best = pd.Series(visual).groupby(ds).max()
        passed = [d for d, b in best.items() if b >= guard.sim_threshold(d)]
        gated = [d for d in best.index if d not in passed]
        if not passed:
            top = best.idxmax()
            msg = tr("no_match_threshold", lang, s=float(best[top]), thr=guard.sim_threshold(top), ds=top)
            return Outcome("no_match", empty, ts, float(best[top]), 0, msg)
        if gated:    # mentioned only when they change the list: one of their exams would rank in the top k
            all_scores = ranking.archive[cand] @ q_proj
            top_ds = set(ds[np.argsort(-all_scores, kind="stable")[:k]])
            gated = [d for d in gated if d in top_ds]
        cand = cand[np.isin(ds, passed)]
    scores = ranking.archive[cand] @ q_proj
    n_cand = min(len(cand), max(5 * k, 50) if diversified else k)
    order = np.argsort(-scores, kind="stable")[:n_cand]
    res = index.results(cand[order], scores[order])
    plain = res.head(k)
    keep = diversify(res, index, k) if diversified else plain
    left_out = len(set(plain.index) - set(keep.index))
    continued = len(set(keep.index) - set(plain.index))
    keep = keep.reset_index(drop=True)
    keep["rank"] = np.arange(1, len(keep) + 1)
    parts = []
    if gated:
        names = ", ".join(dataset_label(d, lang) for d in gated)
        parts.append(tr("gated_one" if len(gated) == 1 else "gated_many", lang, s=names))
    if left_out:
        parts.append(left_out_message(left_out, len(plain), continued, lang))
    return Outcome("ok", keep, ts, float(res.iloc[0]["score"]), 0, " ".join(parts), left_out)


def dataset_label(ds: str, lang: str) -> str:
    from .app import dataset_name

    return dataset_name(ds, lang)
