"""Query guard: answer "unsupported image type" or "no similar exam found" instead of showing irrelevant results.

Two checks on the BiomedCLIP image embedding of the query, both calibrated on held-out *validation* splits
by `simirad-calibrate` and stored next to the index (guard.json):

1. Image-type check (out-of-distribution test). type_score(q) = mean cosine similarity of the query to its
   k nearest images in the WHOLE archive. An image of the kind the archive holds (here: chest X-rays) has many
   close neighbours; a dermoscopy photo, a CT slice or a selfie does not. This is k-nearest-neighbour
   out-of-distribution detection (Sun et al., "Out-of-distribution detection with deep nearest neighbors",
   ICML 2022). The threshold accepts (1 - alpha) of every archive's validation images.

2. Similarity threshold, one per archive. For validation queries of archive A, s1 = cosine of the best match in
   A. tau_A is the alpha-quantile of s1: results from A below tau_A are hidden, and when nothing is left the
   answer is "no similar exam found". A genuine query from A loses its best match with probability <= alpha.

Thresholds use the split-conformal quantile: with n exchangeable calibration scores, the k-th smallest with
k = floor(alpha * (n + 1)) is a threshold that a new genuine score falls below with probability <= alpha.
The guarantee only holds for queries that resemble the validation data (same sources and acquisition).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

GUARD_FILE = "guard.json"


def conformal_threshold(scores, alpha: float) -> tuple[float, float]:
    """(threshold, effective alpha). Rejecting scores < threshold wrongly rejects a new exchangeable genuine
    score with probability k / (n + 1) <= alpha. With too few scores (k < 1) the minimum is used and the
    effective alpha, 1 / (n + 1), is larger than requested."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    if len(s) == 0:
        raise ValueError("no calibration scores")
    k = max(1, int(np.floor(alpha * (len(s) + 1))))
    return float(s[k - 1]), k / (len(s) + 1)


def knn_type_scores(index, queries: np.ndarray, k: int) -> np.ndarray:
    """Mean cosine to the k nearest archive images (whole index, no filter)."""
    scores, _ = index.search_raw(np.atleast_2d(queries), k)
    return scores.mean(axis=1)


def best_match_scores(index, queries: np.ndarray, dataset: str) -> np.ndarray:
    """Cosine of the best match inside one archive."""
    scores, _ = index.search_raw(np.atleast_2d(queries), 1, datasets=[dataset])
    return scores[:, 0]


def index_fingerprint(index) -> dict:
    counts = index.meta["dataset"].value_counts().sort_index()
    return {"model": index.model, "size": int(len(index)), "datasets": {k: int(v) for k, v in counts.items()}}


def auroc(positives, negatives) -> float:
    """P(score of a positive > score of a negative), ties count 1/2 (Mann-Whitney U / n_pos n_neg)."""
    neg = np.sort(np.asarray(negatives, dtype=np.float64))
    pos = np.asarray(positives, dtype=np.float64)
    lo, hi = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float(np.mean(lo + 0.5 * (hi - lo)) / len(neg))


@dataclass
class Guard:
    model: str
    alpha: float
    k: int
    type_threshold: float
    sim_thresholds: dict[str, float]
    modalities: dict[str, str]
    fingerprint: dict
    calibration: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Guard":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def matches(self, index) -> bool:
        """The thresholds are only valid for the archive they were calibrated on."""
        return self.fingerprint == index_fingerprint(index)

    def sim_threshold(self, dataset: str) -> float:
        # an archive without its own calibration gets the strictest known threshold (refuse rather than mislead)
        return self.sim_thresholds.get(dataset, max(self.sim_thresholds.values()))

    def supported_types(self) -> str:
        return ", ".join(sorted(set(self.modalities.values()))) or "the archive's image types"


@dataclass
class Outcome:
    status: str                 # "ok" | "unsupported" | "no_match"
    results: pd.DataFrame       # results kept (empty unless status == "ok")
    type_score: float
    best_score: float | None
    dropped: int                # of the k most similar images: below their archive's threshold, hidden
    message: str
    left_out: int = 0           # of the k most similar images: above threshold, left out as repeats (diversified)


def diversify(res: pd.DataFrame, index, k: int, dup_threshold: float = 0.995) -> pd.DataFrame:
    """Keep the best result per patient (else study, else image) and drop near-duplicates (cosine >= threshold
    to an already kept result), so one patient's follow-ups or frontal+lateral pair do not fill the top-k."""
    kept, seen, vecs = [], set(), []
    for i, r in res.iterrows():
        g = next((str(r[c]) for c in ("patient_id", "study_id", "item_id") if c in r and str(r[c])), str(i))
        if g in seen:
            continue
        v = index.index.reconstruct(int(r["index_id"]))
        if vecs and max(float(v @ u) for u in vecs) >= dup_threshold:
            continue
        kept.append(i)
        seen.add(g)
        vecs.append(v)
        if len(kept) == k:
            break
    return res.loc[kept]


def left_out_message(left_out: int, n: int, continued: bool) -> str:
    """Sentence for results left out by diversification, counted against the n best-ranked images."""
    return (f"{left_out} of the {n} most similar images "
            + ("is another image of a patient already in the list (or a near-duplicate) and was"
               if left_out == 1 else
               "are other images of patients already in the list (or near-duplicates) and were")
            + " left out (one result per patient)"
            + ("; the list continues with the next most similar exams." if continued else "."))


def type_refusal(index, guard: Guard, query: np.ndarray) -> Outcome | None:
    """The image-type check alone: an 'unsupported' Outcome, or None when the image looks like the archive's."""
    ts = float(knn_type_scores(index, query, guard.k)[0])
    if ts >= guard.type_threshold:
        return None
    msg = (f"**Unsupported image type.** SimiRad's archive contains {guard.supported_types()} images, and this "
           f"image does not look like one: its mean similarity to the {guard.k} closest archive images is "
           f"{ts:.3f}, below the calibrated minimum of {guard.type_threshold:.3f}. No results are shown.")
    return Outcome("unsupported", index.meta.iloc[0:0], ts, None, 0, msg)


def guarded_search(index, guard: Guard, query: np.ndarray, k: int = 5, datasets=None, labels=None,
                   findings=None, diversified: bool = False) -> Outcome:
    """Image-type check, then search, then the per-archive similarity threshold (then one result per patient)."""
    refusal = type_refusal(index, guard, query)
    if refusal is not None:
        return refusal
    ts = float(knn_type_scores(index, query, guard.k)[0])
    empty = index.meta.iloc[0:0]
    n_cand = min(len(index), max(5 * k, 50)) if diversified else k
    res = index.search(query, k=n_cand, labels=labels or None, datasets=datasets or None, findings=findings or None)
    if res.empty:
        return Outcome("no_match", empty, ts, None, 0, "**No similar exam found.** No archived exam matches these filters.")
    thr = res["dataset"].map(guard.sim_threshold).astype(float)
    above = res["score"].astype(float).to_numpy() >= thr.to_numpy()
    keep = res[above].copy()
    if keep.empty:
        top = res.iloc[0]
        msg = (f"**No similar exam found.** The closest exam in the selected archive scores {float(top['score']):.3f}, "
               f"below the calibrated similarity threshold of {guard.sim_threshold(top['dataset']):.3f} for "
               f"{top['dataset']}. No results are shown.")
        return Outcome("no_match", empty, ts, float(top["score"]), len(res), msg)
    # Accounting against the plain top-k (the k most similar images, before threshold and diversification):
    # each of them is shown, hidden (below its archive's threshold) or left out (a repeat of a patient shown).
    plain = res.head(k)
    plain_above = set(plain.index[above[:len(plain)]])
    hidden = len(plain) - len(plain_above)
    keep = diversify(keep, index, k) if diversified else keep.head(k)
    left_out = len(plain_above - set(keep.index))        # diversify examines every above-threshold top-k row
    continued = len(set(keep.index) - set(plain.index))  # shown results ranked below the plain top-k
    keep["rank"] = np.arange(1, len(keep) + 1)
    n = len(plain)
    parts = []
    if hidden:
        parts.append(f"{hidden} of the {n} most similar images {'is' if hidden == 1 else 'are'} below the similarity "
                     f"threshold of {'its' if hidden == 1 else 'their'} archive and hidden.")
    if left_out:
        parts.append(left_out_message(left_out, n, continued))
    msg = " ".join(parts)
    return Outcome("ok", keep.reset_index(drop=True), ts, float(res.iloc[0]["score"]), hidden, msg, left_out)
