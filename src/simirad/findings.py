"""Finding-based retrieval: archived exams that show the *same finding* as the query, not only exams that look alike.

For each encoder compared (BiomedCLIP, the app's; RAD-DINO; torchxrayvision's CheXpert DenseNet121), heads are
trained on frozen embeddings of the ARCHIVE splits (the train set) of the five sources, selected on their VALIDATION
splits, and evaluated once on the held-out QUERY splits (the test queries, never used before the final numbers):

  * a multi-label finding classifier (one linear layer, or a 256-unit hidden layer), trained with a masked loss: a
    source only teaches the findings it labels (Kermany: pneumonia / normal; the TB sets: tuberculosis / normal;
    NIH: its 14 labels; IU X-Ray: every finding, from its MeSH tags);
  * a projection head: the hidden layer of the best 256-unit model, L2-normalized, used as a retrieval embedding.

Retrieval modes compared on the test queries:
  visual           cosine of the encoder's embedding (visual BiomedCLIP is the app today);
  projected        cosine in the projection head's space;
  match            the app's "Match the predicted findings": the query's confident findings (probability above a
                   per-finding threshold chosen on validation, at most two) are looked up with the app's keyword engine
                   (keyword.py: labels, IU MeSH tags and report sentences); exams with definite evidence first, those
                   with more of the findings first, then those with only possible evidence, each group ordered by the
                   app's visual similarity (BiomedCLIP); with no confident finding, plain visual similarity;
  soft match       visual similarity plus a weight times the cosine between the query's predicted probabilities and
                   each archived exam's labels (no threshold).

Metrics per finding f: test queries labelled f, against the archive images of the sources that label f (an exam
from a source that never labels f is neither a hit nor a miss); P@10, AP and nDCG@10; 95% CIs and paired differences
resample whole patients (cluster bootstrap). Also: the overall "shares a finding" relevance on the whole archive,
cross-institution pairs and random qualitative examples (public sources only).

Usage:  simirad-findings [--encoders biomedclip raddino xrv_chex]  -> results/findings.md, data/models/findings/
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import Config, load_config, set_seed
from .crosseval import cluster_bootstrap, multi_hot_vocab
from .data import store_paths
from .embed import embedding_path, load_embeddings
from .evaluate import to_markdown
from .guard import auroc
from .vocab import VOCAB

SOURCES = ["iu_xray", "nih_cxr14", "kermany", "montgomery", "shenzhen"]
PUBLIC = ["iu_xray", "nih_cxr14", "kermany"]
NIH_FINDINGS = {"no finding", "atelectasis", "cardiomegaly", "consolidation", "edema", "effusion", "emphysema",
                "fibrosis", "hernia", "infiltration", "mass", "nodule", "pleural thickening", "pneumonia",
                "pneumothorax"}
SOURCE_FINDINGS = {                       # the findings each source LABELS (present or absent), in the vocabulary
    "iu_xray": set(VOCAB),                # MeSH tags, coded by hand from every report
    "nih_cxr14": NIH_FINDINGS,            # the 14 ChestX-ray14 labels + "No Finding"
    "kermany": {"no finding", "pneumonia"},
    "montgomery": {"no finding", "tuberculosis"},   # other findings only appear when a note mentions them
    "shenzhen": {"no finding", "tuberculosis"},
    "mimic_cxr": set(VOCAB) - {"tuberculosis", "granuloma", "emphysema", "fibrosis", "hernia", "infiltration", "mass",
                               "nodule", "pleural thickening"},   # CheXpert labels mapped onto the vocabulary
}
K = len(VOCAB)
TOPN = 10
MAX_MATCH = 2                            # at most this many predicted findings are matched
CLEAR_GAIN = 0.02                        # a default changes only if the test micro P@10 gain's 95% CI starts here
MIN_CONFIDENT = 0.5                      # a confident finding is at least more likely than not (calibrated classifier)
NO_FINDING = VOCAB.index("no finding")
PRECISIONS = (0.6, 0.7, 0.8, 0.9)        # candidate validation precision targets for the confidence thresholds


# ------------------------------------------------------------------------------------------------------------ data

@dataclass
class Split:
    role: str
    emb: dict[str, np.ndarray]
    y: np.ndarray            # [n, K] labels (0 where the source does not label the finding)
    mask: np.ndarray         # [n, K] 1 where the source labels the finding
    source: np.ndarray       # [n]
    patient: np.ndarray      # [n], prefixed with the source
    row: np.ndarray          # [n] row in its source's store
    meta: pd.DataFrame = field(repr=False)

    def __len__(self) -> int:
        return len(self.y)


def source_mask(sources) -> np.ndarray:
    return np.array([[f in SOURCE_FINDINGS[s] for f in VOCAB] for s in sources], dtype=np.float32)


def load_role(cfg: Config, role: str, encoders: list[str], sources: list[str] = SOURCES) -> Split:
    metas, embs = [], {e: [] for e in encoders}
    for s in sources:
        m = pd.read_parquet(store_paths(cfg.path("store_dir"), s, role)[1]).reset_index(drop=True)
        m["source_name"], m["store_row"] = s, np.arange(len(m))
        metas.append(m)
        for e in encoders:
            embs[e].append(load_embeddings(cfg, e, s, role))
    meta = pd.concat(metas, ignore_index=True)
    src = meta["source_name"].to_numpy()
    mask = source_mask(src)
    y = multi_hot_vocab(meta["finding_labels"]) * mask
    pid = (meta["source_name"] + ":" + meta["patient_id"].astype(str)).to_numpy()
    return Split(role, {e: np.concatenate(v).astype(np.float32) for e, v in embs.items()}, y, mask, src, pid,
                 meta["store_row"].to_numpy(), meta)


# ----------------------------------------------------------------------------------------------------------- heads

class Head(torch.nn.Module):
    """Standardization + (optional 256-unit hidden layer) + one logit per finding."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, hidden: int = 0, dropout: float = 0.2):
        super().__init__()
        d = len(mean)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.hidden = hidden
        self.body = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout)) \
            if hidden else torch.nn.Identity()
        self.out = torch.nn.Linear(hidden or d, K)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body((x - self.mean) / self.std)
        return self.out(h), h


def masked_bce(logits, y, mask, pos_weight):
    loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def train_head(tr: Split, va: Split, enc: str, hidden: int, wd: float, balance: bool = False, epochs: int = 100,
               lr: float = 1e-3, batch: int = 512, patience: int = 10, seed: int = 42,
               device: str = "cpu") -> tuple[Head, dict]:
    """Mini-batch AdamW on the archive embeddings; the epoch with the best validation macro AUROC is kept (the
    selection metric itself: the masked loss rises early while the ranking still improves)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(tr.emb[enc], device=device)
    y, m = torch.as_tensor(tr.y, device=device), torch.as_tensor(tr.mask, device=device)
    pos = (y * m).sum(0)
    neg = ((1 - y) * m).sum(0)
    # balance: up-weight positives (better ranking of rare findings, but inflated probabilities); without it the
    # probabilities follow the archive's frequencies (what the app shows as a model estimate)
    pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 50.0) if balance else torch.ones_like(pos)
    mean, std = tr.emb[enc].mean(0), tr.emb[enc].std(0) + 1e-6
    head = Head(mean, std, hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    best, best_state, since, best_ep = -1.0, None, 0, 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(x), generator=gen).to(device)
        for s in range(0, len(x), batch):
            b = perm[s:s + batch]
            opt.zero_grad()
            masked_bce(head(x[b])[0], y[b], m[b], pos_weight).backward()
            opt.step()
        head.eval()
        auc, _ = macro_auroc(head_outputs(head, va.emb[enc], device)[0], va)
        if auc > best + 1e-4:
            best, best_state, since, best_ep = auc, {k: v.detach().clone() for k, v in head.state_dict().items()}, 0, ep
        else:
            since += 1
            if since >= patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    return head.cpu(), {"val_auc": best, "epochs": best_ep + 1}


def unit(x: np.ndarray) -> np.ndarray:
    """L2-normalized rows (a zero row stays zero)."""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@torch.no_grad()
def head_outputs(head: Head, emb: np.ndarray, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    dev = device or next(head.parameters()).device
    logits, h = head(torch.as_tensor(emb, device=dev))
    return torch.sigmoid(logits).cpu().numpy(), F.normalize(h, dim=-1).cpu().numpy()


def macro_auroc(prob: np.ndarray, sp: Split, min_pos: int = 3) -> tuple[float, dict]:
    per = {}
    for j, f in enumerate(VOCAB):
        lab = sp.mask[:, j] > 0
        pos, neg = prob[lab & (sp.y[:, j] > 0), j], prob[lab & (sp.y[:, j] == 0), j]
        if len(pos) >= min_pos and len(neg) >= min_pos:
            per[f] = auroc(pos, neg)
    return float(np.mean(list(per.values()))), per


def confidence_thresholds(prob: np.ndarray, sp: Split, precision: float, min_tp: int = 3) -> np.ndarray:
    """Per finding, the lowest probability at which the validation precision reaches `precision` with at least
    `min_tp` true positives, and never below MIN_CONFIDENT: the precision of a group of predictions says little
    about its weakest member (Kermany's validation exams are mostly pneumonia, so all predictions down to 0.15 are
    precise as a group, yet an exam at 0.15 is about 15% likely to show it). Findings that never reach the precision
    get an infinite threshold (never 'confident')."""
    th = np.full(K, np.inf, dtype=np.float32)
    for j in range(K):
        lab = sp.mask[:, j] > 0
        p, t = prob[lab, j], sp.y[lab, j] > 0
        if t.sum() < min_tp:
            continue
        order = np.argsort(-p, kind="stable")
        tp = np.cumsum(t[order])
        prec = tp / np.arange(1, len(order) + 1)
        ok = np.flatnonzero((prec >= precision) & (tp >= min_tp))
        if len(ok):
            th[j] = max(float(p[order][ok.max()]), MIN_CONFIDENT)
    return th


def predicted_findings(prob: np.ndarray, th: np.ndarray, max_match: int = MAX_MATCH) -> list[list[int]]:
    """The confident findings of each query (probability at or over its threshold), most probable first, at most
    `max_match`. 'No finding' excludes the others: when both are confident, the more probable side is kept."""
    out = []
    for p in prob:
        ok = np.flatnonzero(p >= th)
        ok = ok[np.argsort(-p[ok], kind="stable")]
        if NO_FINDING in ok and len(ok) > 1:
            ok = ok[:1] if ok[0] == NO_FINDING else ok[ok != NO_FINDING]
        out.append([int(j) for j in ok[:max_match]])
    return out


# ------------------------------------------------------------------------------------------------------- retrieval

@dataclass
class ArchiveEvidence:
    """What the app's keyword engine (keyword.py) knows of each archived exam, per finding of VOCAB: any evidence,
    and definite evidence (a label, a MeSH tag or a report sentence stating the finding)."""
    has: np.ndarray                     # [K, archive] bool
    definite: np.ndarray                # [K, archive] bool

    @classmethod
    def of(cls, meta: pd.DataFrame) -> "ArchiveEvidence":
        from .keyword import KeywordIndex

        kx = KeywordIndex(meta)
        has, definite = np.zeros((K, len(meta)), bool), np.zeros((K, len(meta)), bool)
        for j, f in enumerate(VOCAB):
            for row, evs in kx.evidence(f).items():
                has[j, row] = True
                definite[j, row] = any(e.tier == "definite" for e in evs)
        return cls(has, definite)


def match_scores(visual: np.ndarray, preds: list[list[int]], ev: ArchiveEvidence) -> np.ndarray:
    """The order of the app's 'Match the predicted findings' (app.SimiRadService.run_predicted, i.e. keyword search
    in 'any' mode ranked by similarity): exams with definite evidence of the query's predicted findings first, those
    with more of them first, then exams with only possible evidence, each group by visual similarity (a cosine, so
    group offsets 3 apart keep the groups apart); then the exams with no evidence, which the app does not show.
    A query with no confident finding keeps the plain visual order, as in the app."""
    out = visual.astype(np.float32, copy=True)
    for i, fs in enumerate(preds):
        if fs:
            n = ev.has[fs].sum(0)
            out[i] += np.where(n > 0, 3.0 * (3 * ev.definite[fs].any(0) + n), 0.0).astype(np.float32)
    return out


def per_query_metrics(scores: np.ndarray, q: Split, a: Split, finding: int, k: int = TOPN) -> dict:
    """P@k, AP and nDCG@k for the test queries labelled `finding`, ranking only the archive images whose source
    labels it."""
    qi = np.flatnonzero((q.y[:, finding] > 0) & (q.mask[:, finding] > 0))
    keep = np.flatnonzero(a.mask[:, finding] > 0)
    rel_all = a.y[keep, finding] > 0
    n_rel = int(rel_all.sum())
    out = {"idx": qi, "P": [], "AP": [], "nDCG": []}
    if not len(qi) or not n_rel:
        return {kk: np.asarray(v) for kk, v in out.items()}
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = disc[:min(k, n_rel)].sum()
    sub = scores[np.ix_(qi, keep)]
    order = np.argsort(-sub, axis=1, kind="stable")
    rel = rel_all[order]
    cum = np.cumsum(rel, axis=1)
    ap = (rel * cum / np.arange(1, rel.shape[1] + 1)).sum(1) / n_rel
    out["P"] = rel[:, :k].mean(1)
    out["AP"] = ap
    out["nDCG"] = (rel[:, :k] * disc).sum(1) / idcg
    return {kk: np.asarray(v) for kk, v in out.items()}


def overall_metrics(scores: np.ndarray, q: Split, a: Split, k: int = TOPN) -> dict:
    """The earlier benchmark's relevance on the whole archive: a hit shares at least one finding with the query."""
    rel_all = (q.y @ a.y.T) > 0
    n_rel = rel_all.sum(1)
    ok = n_rel > 0
    order = np.argsort(-scores[ok], axis=1, kind="stable")
    rel = np.take_along_axis(rel_all[ok], order, axis=1)
    cum = np.cumsum(rel, axis=1)
    ap = (rel * cum / np.arange(1, rel.shape[1] + 1)).sum(1) / n_rel[ok]
    return {"idx": np.flatnonzero(ok), "P": rel[:, :k].mean(1), "AP": ap}


def ci(values: np.ndarray, groups: np.ndarray, seed: int) -> tuple[float, float, float]:
    return cluster_bootstrap(values, np.zeros_like(values), groups, seed=seed)


def fmt(m, lo, hi, digits=3) -> str:
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# ------------------------------------------------------------------------------------------------------- pipeline

SOFT_WEIGHTS = (0.05, 0.1, 0.2, 0.3, 0.5)
BLEND_WEIGHTS = (0.25, 0.5, 0.75)


def soft_scores(visual: np.ndarray, prob: np.ndarray, archive_y: np.ndarray, weight: float) -> np.ndarray:
    """Visual similarity plus `weight` x the cosine between the query's predicted finding profile and the exam's
    labels. (A plain sum of probabilities over the exam's findings would favour exams with many labels: they would
    match every rare finding at once.)"""
    pn = prob / np.maximum(np.linalg.norm(prob, axis=1, keepdims=True), 1e-12)
    yn = archive_y / np.maximum(np.linalg.norm(archive_y, axis=1, keepdims=True), 1e-12)
    return visual + weight * (pn @ yn.T)


def val_macro_p(scores: np.ndarray, va: Split, tr: Split, min_q: int = 3) -> float:
    ps = [per_query_metrics(scores, va, tr, j)["P"] for j in range(K)]
    return float(np.mean([x.mean() for x in ps if len(x) >= min_q]))


def build_modes(q: Split, tr: Split, sel: dict, encoders: list[str], params: dict,
                ev: ArchiveEvidence) -> dict[str, np.ndarray]:
    """The score matrices [queries x archive] of every retrieval mode, for one query split."""
    vis_bm = q.emb["biomedclip"] @ tr.emb["biomedclip"].T
    modes = {"visual BiomedCLIP (app today)": vis_bm}
    for enc in encoders:
        if enc != "biomedclip":
            modes[f"visual {enc}"] = q.emb[enc] @ tr.emb[enc].T
        ph = sel[enc]["projection"]["head"]
        proj = unit(head_outputs(ph, q.emb[enc])[1]) @ unit(head_outputs(ph, tr.emb[enc])[1]).T
        modes[f"projected {enc}"] = proj
        w = params[enc]["blend"]
        modes[f"blend visual + projected {enc} ({w:g})"] = (1 - w) * vis_bm + w * proj
        prob = head_outputs(sel[enc]["classifier"]["head"], q.emb[enc])[0]
        modes[f"match ({enc} classifier)"] = match_scores(vis_bm, predicted_findings(prob, sel[enc]["thresholds"]), ev)
        modes[f"soft match ({enc} classifier, {params[enc]['soft']:g})"] = soft_scores(vis_bm, prob, tr.y,
                                                                                       params[enc]["soft"])
    return modes


def select_heads(cfg: Config, tr: Split, va: Split, enc: str, device: str, ev: ArchiveEvidence) -> dict:
    """Grid on validation: the classifier with the best macro AUROC; the projection (256 units) with the best
    validation per-finding mAP; the confidence precision with the best validation P@10 of 'match'."""
    grid = [(h, wd, b) for h in (0, 256) for wd in (1e-4, 1e-2) for b in (False, True)]
    runs = []
    for h, wd, b in grid:
        t = time.time()
        head, info = train_head(tr, va, enc, h, wd, balance=b, seed=cfg.seed, device=device)
        prob, proj = head_outputs(head, va.emb[enc])
        auc, _ = macro_auroc(prob, va)
        runs.append({"hidden": h, "wd": wd, "balance": b, "head": head, "auc": auc, **info, "s": time.time() - t})
        print(f"[findings] {enc} hidden={h} wd={wd:g} balance={b}: val macro AUROC {auc:.4f} ({info['epochs']} epochs)",
              flush=True)
    # the classifier's probabilities are shown and used as weights: only the unbalanced (calibrated) runs qualify
    cls = max((r for r in runs if not r["balance"]), key=lambda r: r["auc"])
    # projection: validation retrieval with the hidden layer
    proj_scores = []
    for r in [r for r in runs if r["hidden"]]:
        pv, pa = unit(head_outputs(r["head"], va.emb[enc])[1]), unit(head_outputs(r["head"], tr.emb[enc])[1])
        s = pv @ pa.T
        aps = [per_query_metrics(s, va, tr, j)["AP"] for j in range(K)]
        val_map = float(np.mean([a.mean() for a in aps if len(a)]))
        proj_scores.append((val_map, r))
        print(f"[findings] {enc} projection wd={r['wd']:g}: val per-finding mAP {val_map:.4f}", flush=True)
    proj = max(proj_scores, key=lambda t: t[0])[1]
    # confidence thresholds: precision target chosen by validation P@10 of 'match' (visual = BiomedCLIP)
    prob_va = head_outputs(cls["head"], va.emb[enc])[0]
    vis_bm = va.emb["biomedclip"] @ tr.emb["biomedclip"].T
    best_t = None
    for prec in PRECISIONS:
        th = confidence_thresholds(prob_va, va, prec)
        s = match_scores(vis_bm, predicted_findings(prob_va, th), ev)
        ps = [per_query_metrics(s, va, tr, j)["P"] for j in range(K)]
        val_p = float(np.mean([x.mean() for x in ps if len(x)]))
        print(f"[findings] {enc} match, precision target {prec}: val per-finding P@10 {val_p:.4f}", flush=True)
        if best_t is None or val_p > best_t[0]:
            best_t = (val_p, prec, th)
    return {"classifier": cls, "projection": proj, "precision": best_t[1], "thresholds": best_t[2],
            "val": {"classifier_auc": cls["auc"], "match_P10": best_t[0],
                    "grid": [{k: v for k, v in r.items() if k != "head"} for r in runs]}}


def save_heads(cfg: Config, enc: str, sel: dict) -> Path:
    d = cfg.root / "data" / "models" / "findings"
    d.mkdir(parents=True, exist_ok=True)
    for kind in ("classifier", "projection"):
        r = sel[kind]
        torch.save({"state": r["head"].state_dict(), "hidden": r["hidden"], "dim": len(r["head"].mean),
                    "vocab": VOCAB}, d / f"{enc}_{kind}.pt")
    meta = {"encoder": enc, "classifier": {k: sel["classifier"][k] for k in ("hidden", "wd", "balance", "auc", "epochs")},
            "projection": {k: sel["projection"][k] for k in ("hidden", "wd", "balance", "auc", "epochs")},
            "precision_target": sel["precision"], "max_match": MAX_MATCH,
            "thresholds": {f: (None if not np.isfinite(t) else float(t)) for f, t in zip(VOCAB, sel["thresholds"])},
            "val": sel["val"]}
    (d / f"{enc}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return d


def load_head(path: Path) -> Head:
    ck = torch.load(path, map_location="cpu")
    head = Head(np.zeros(ck["dim"]), np.ones(ck["dim"]), ck["hidden"])
    head.load_state_dict(ck["state"])
    return head.eval()


class FindingPredictor:
    """The selected classifier of one encoder: probabilities per finding and the confident ones (app use)."""

    def __init__(self, cfg: Config, encoder: str = "biomedclip", directory: str | Path | None = None):
        d = Path(directory) if directory is not None else cfg.root / "data" / "models" / "findings"
        self.encoder = encoder
        self.head = load_head(d / f"{encoder}_classifier.pt")
        self.dim = len(self.head.mean)
        meta = json.loads((d / f"{encoder}.json").read_text(encoding="utf-8"))
        self.thresholds = np.array([np.inf if meta["thresholds"][f] is None else max(meta["thresholds"][f], MIN_CONFIDENT)
                                    for f in VOCAB], dtype=np.float32)
        self.meta = meta

    def predict(self, emb: np.ndarray) -> np.ndarray:
        return head_outputs(self.head, np.atleast_2d(emb).astype(np.float32))[0]

    def confident(self, prob: np.ndarray) -> list[str]:
        return [VOCAB[j] for j in predicted_findings(np.atleast_2d(prob), self.thresholds)[0]]


def run(cfg: Config, encoders: list[str], device: str) -> tuple[str, dict]:
    t0 = time.time()
    tr, va, te = (load_role(cfg, r, encoders) for r in ("archive", "val", "query"))
    print(f"[findings] archive {len(tr)}, validation {len(va)}, test queries {len(te)}", flush=True)
    ev = ArchiveEvidence.of(tr.meta)     # what the app's keyword engine knows of each archived exam
    sel = {}
    for enc in encoders:
        sel[enc] = select_heads(cfg, tr, va, enc, device, ev)
        save_heads(cfg, enc, sel[enc])

    base = "visual BiomedCLIP (app today)"
    # ---- validation: the soft-match and blend weights, and which mode to recommend (macro P@10 per finding)
    params, val_rows = {}, []
    for enc in encoders:
        pv = head_outputs(sel[enc]["classifier"]["head"], va.emb[enc])[0]
        vis = va.emb["biomedclip"] @ tr.emb["biomedclip"].T
        projv = unit(head_outputs(sel[enc]["projection"]["head"], va.emb[enc])[1]) @ \
            unit(head_outputs(sel[enc]["projection"]["head"], tr.emb[enc])[1]).T
        params[enc] = {"soft": max(SOFT_WEIGHTS, key=lambda w: val_macro_p(soft_scores(vis, pv, tr.y, w), va, tr)),
                       "blend": max(BLEND_WEIGHTS, key=lambda w: val_macro_p((1 - w) * vis + w * projv, va, tr))}
    val_modes = build_modes(va, tr, sel, encoders, params, ev)
    val_score = {name: val_macro_p(sc, va, tr) for name, sc in val_modes.items()}
    for name, v in val_score.items():
        val_rows.append({"mode": name, "validation macro P@10": f"{v:.3f}"})
    recommended = max((n for n in val_modes if n != base), key=lambda n: val_score[n])
    del val_modes
    print(f"[findings] recommended on validation: {recommended} ({val_score[recommended]:.4f} vs "
          f"{val_score[base]:.4f})", flush=True)

    # ---- the test queries: once, with everything selected above
    modes = build_modes(te, tr, sel, encoders, params, ev)
    probs = {enc: head_outputs(sel[enc]["classifier"]["head"], te.emb[enc])[0] for enc in encoders}
    per = {name: {j: per_query_metrics(s, te, tr, j) for j in range(K)} for name, s in modes.items()}

    # summary: macro over findings with >= 5 test queries, and micro over all (query, finding) pairs
    findings_eval = [j for j in range(K) if len(per[base][j]["idx"]) >= 5]
    rows = []
    for name in modes:
        for metric in ("P", "AP", "nDCG"):
            vals = np.concatenate([per[name][j][metric] for j in findings_eval])
            bvals = np.concatenate([per[base][j][metric] for j in findings_eval])
            groups = np.concatenate([te.patient[per[name][j]["idx"]] for j in findings_eval])
            m, lo, hi = ci(vals, groups, cfg.seed)
            d, dlo, dhi = cluster_bootstrap(vals, bvals, groups, seed=cfg.seed)
            rows.append({"mode": name, "metric": {"P": "P@10", "AP": "AP", "nDCG": "nDCG@10"}[metric],
                         "macro over findings": f"{np.mean([per[name][j][metric].mean() for j in findings_eval]):.3f}",
                         "micro (query, finding) [95% CI]": fmt(m, lo, hi),
                         "difference vs app today [95% CI]": "" if name == base else fmt(d, dlo, dhi)})
    summary = pd.DataFrame(rows)

    # the decision rule, written down before the final run: a clear gain = the recommended mode's micro P@10
    # difference vs the app has the lower end of its 95% interval at +0.02 or more
    def micro(name: str, metric: str = "P") -> tuple[float, float, float]:
        vals = np.concatenate([per[name][j][metric] for j in findings_eval])
        bvals = np.concatenate([per[base][j][metric] for j in findings_eval])
        groups = np.concatenate([te.patient[per[name][j]["idx"]] for j in findings_eval])
        return cluster_bootstrap(vals, bvals, groups, seed=cfg.seed)

    d, lo, hi = micro(recommended)
    decision = {"mode": recommended, "diff": (d, lo, hi), "switch": bool(lo >= CLEAR_GAIN)}

    # per finding: app today vs the mode recommended on validation, and vs the app's option ('match', BiomedCLIP)
    best = recommended
    option = "match (biomedclip classifier)"

    def per_finding_table(name: str) -> pd.DataFrame:
        pf_rows = []
        for j in findings_eval:
            b, n = per[base][j], per[name][j]
            g = te.patient[b["idx"]]
            row = {"finding": VOCAB[j], "queries": len(b["idx"]), "patients": len(np.unique(g)),
                   "archive images with it": int(tr.y[:, j].sum())}
            for metric, label in (("P", "P@10"), ("AP", "AP"), ("nDCG", "nDCG@10")):
                row[f"{label} app"] = fmt(*ci(b[metric], g, cfg.seed), digits=2)
                row[f"{label} new"] = fmt(*ci(n[metric], g, cfg.seed), digits=2)
                d, dlo, dhi = cluster_bootstrap(n[metric], b[metric], g, seed=cfg.seed)
                row[f"{label} diff"] = fmt(d, dlo, dhi, digits=2)
            pf_rows.append(row)
        return pd.DataFrame(pf_rows)

    per_finding = {name: per_finding_table(name) for name in dict.fromkeys([best, option]) if name in modes}

    # by query source: micro P@10 (difference vs the app); RAD-DINO saw every NIH image in pretraining
    src_groups = {"IU X-Ray": ["iu_xray"], "NIH ChestX-ray14": ["nih_cxr14"], "Kermany": ["kermany"],
                  "TB sets": ["montgomery", "shenzhen"]}
    src_rows = []
    for name in modes:
        row = {"mode": name}
        for label, srcs in src_groups.items():
            v = np.concatenate([per[name][j]["P"][np.isin(te.source[per[name][j]["idx"]], srcs)] for j in findings_eval])
            b = np.concatenate([per[base][j]["P"][np.isin(te.source[per[base][j]["idx"]], srcs)] for j in findings_eval])
            n_pairs = len(b)
            key = f"{label} ({n_pairs} pairs)"
            if not n_pairs:
                row[key] = ""
                continue
            mark = " \u2020" if "raddino" in name and "nih_cxr14" in srcs else ""
            row[key] = f"{v.mean():.3f}" + ("" if name == base else f" ({v.mean() - b.mean():+.3f})") + mark
        src_rows.append(row)
    by_source = pd.DataFrame(src_rows)

    # overall "shares a finding" relevance (the earlier benchmark's), whole archive
    ov_rows = []
    ob = overall_metrics(modes[base], te, tr)
    for name in modes:
        o = overall_metrics(modes[name], te, tr)
        g = te.patient[o["idx"]]
        ov_rows.append({"mode": name, "queries": len(o["idx"]), "P@10": fmt(*ci(o["P"], g, cfg.seed)),
                        "mAP": fmt(*ci(o["AP"], g, cfg.seed)),
                        "P@10 diff vs app": "" if name == base else fmt(*cluster_bootstrap(o["P"], ob["P"], g, seed=cfg.seed))})
    overall = pd.DataFrame(ov_rows)

    # cross-institution: queries of one source, archive of another (findings both label)
    cross_rows = []
    for qs, as_ in (("nih_cxr14", "iu_xray"), ("iu_xray", "nih_cxr14"), ("kermany", "nih_cxr14"), ("kermany", "iu_xray")):
        qsel, asel = te.source == qs, tr.source == as_
        qsub = Split("q", {}, te.y[qsel], te.mask[qsel], te.source[qsel], te.patient[qsel], te.row[qsel], te.meta[qsel])
        asub = Split("a", {}, tr.y[asel], tr.mask[asel], tr.source[asel], tr.patient[asel], tr.row[asel], tr.meta[asel])
        shared = [j for j in range(K) if VOCAB[j] in SOURCE_FINDINGS[qs] & SOURCE_FINDINGS[as_] and VOCAB[j] != "no finding"]
        for name in (base, best):
            s = modes[name][np.ix_(qsel, asel)]
            pq = [per_query_metrics(s, qsub, asub, j) for j in shared]
            vals = np.concatenate([p["P"] for p in pq if len(p["P"])]) if pq else np.zeros(0)
            aps = np.concatenate([p["AP"] for p in pq if len(p["AP"])]) if pq else np.zeros(0)
            g = np.concatenate([qsub.patient[p["idx"]] for p in pq if len(p["P"])]) if pq else np.zeros(0)
            if not len(vals):
                continue
            cross_rows.append({"queries from": qs, "archive": as_, "mode": name, "(query, finding) pairs": len(vals),
                               "P@10": fmt(*ci(vals, g, cfg.seed)), "AP": fmt(*ci(aps, g, cfg.seed))})
    cross = pd.DataFrame(cross_rows)

    # classifier quality on the test queries (per finding AUROC) for the record
    cls_rows = []
    for enc in encoders:
        auc, perf = macro_auroc(probs[enc], te)
        th = sel[enc]["thresholds"]
        preds = predicted_findings(probs[enc], th)
        n_conf = sum(1 for p in preds if p)
        hit = sum(1 for i, p in enumerate(preds) if p and all(te.y[i, j] > 0 for j in p))
        cls_rows.append({"encoder": enc, "test macro AUROC": f"{auc:.3f}",
                         "val macro AUROC (selection)": f"{sel[enc]['val']['classifier_auc']:.3f}",
                         "head": f"{'linear' if not sel[enc]['classifier']['hidden'] else '256 hidden'}, wd {sel[enc]['classifier']['wd']:g}",
                         "best val AUROC with class balancing": f"{max(r['auc'] for r in sel[enc]['val']['grid'] if r['balance']):.3f}",
                         "queries with a confident finding": f"{n_conf} / {len(te)}",
                         "all confident findings correct": f"{hit} / {n_conf}" if n_conf else "",
                         "precision target (val)": sel[enc]["precision"]})
    classif = pd.DataFrame(cls_rows)
    per_auc = pd.DataFrame({enc: macro_auroc(probs[enc], te)[1] for enc in encoders}).round(3)

    state = {"tr": tr, "te": te, "modes": modes, "per": per, "best": best, "base": base, "sel": sel, "probs": probs,
             "findings_eval": findings_eval, "params": params, "val": pd.DataFrame(val_rows), "by_source": by_source,
             "option": option, "val_score": val_score, "decision": decision}
    md = report(cfg, encoders, summary, per_finding, overall, cross, classif, per_auc, best, state, time.time() - t0)
    return md, state


def qualitative_examples(cfg: Config, state: dict, out_path: Path, n: int = 5, k: int = 5) -> list[dict]:
    """n random held-out test queries of the public sources (one of them a pneumonia query, drawn first), each with
    the app's top k and the recommended mode's top k, ranked within the public archive only (the TB sets never
    appear in a published figure). Green: the exam shares a finding with the query; red: it does not."""
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .data import StoreDataset

    tr, te, modes, base, best = state["tr"], state["te"], state["modes"], state["base"], state["best"]
    rng = np.random.default_rng(cfg.seed)
    public_q = np.flatnonzero(np.isin(te.source, PUBLIC))
    pneu = public_q[te.y[public_q, VOCAB.index("pneumonia")] > 0]
    picks = [int(rng.choice(pneu))]
    rest = np.setdiff1d(public_q, picks)
    picks += [int(i) for i in rng.choice(rest, n - 1, replace=False)]
    public_a = np.flatnonzero(np.isin(tr.source, PUBLIC))
    enc = best.split("(")[-1].split(" ")[0] if "(" in best else "biomedclip"
    enc = enc if enc in state["probs"] else "biomedclip"
    stores = {}

    def img(split: Split, i: int, role: str):
        s = split.source[i]
        if (s, role) not in stores:
            stores[(s, role)] = StoreDataset(cfg.path("store_dir"), s, role)
        return stores[(s, role)].get_array(int(split.row[i]))

    names = lambda y: [VOCAB[j] for j in np.flatnonzero(y)]  # noqa: E731
    rows, info = [], []
    for qi in picks:
        q_f = set(names(te.y[qi]))
        prob = state["probs"][enc][qi]
        top_pred = [f"{VOCAB[j]} {prob[j]:.2f}" for j in np.argsort(-prob)[:2]]
        rec = {"query": te.meta["item_id"].iloc[qi], "findings": sorted(q_f), "predicted (model estimate)": top_pred}
        for name in (base, best):
            sc = modes[name][qi, public_a]
            top = public_a[np.argsort(-sc, kind="stable")[:k]]
            rows.append((qi, name, top))
            rec[name] = [sorted(set(names(tr.y[a]))) for a in top]
        info.append(rec)
    fig, axes = plt.subplots(len(rows), k + 1, figsize=(2.0 * (k + 1), 2.45 * len(rows)))
    wrap = lambda s: "\n".join(textwrap.wrap(s, 24)[:2])  # noqa: E731
    for r, (qi, name, top) in enumerate(rows):
        q_f = set(names(te.y[qi]))
        ax = axes[r, 0]
        ax.imshow(img(te, qi, "query"), cmap="gray")
        prob = state["probs"][enc][qi]
        pred = ", ".join(f"{VOCAB[j]} {prob[j]:.2f}" for j in np.argsort(-prob)[:2])
        ax.set_title(f"QUERY ({te.source[qi]})\n{wrap('; '.join(sorted(q_f)))}", fontsize=7, fontweight="bold")
        ax.set_ylabel(("app today" if name == base else "recommended") + f"\nmodel estimate: {pred}", fontsize=6.5)
        for j, a in enumerate(top, start=1):
            a_f = set(names(tr.y[a]))
            ok = bool(q_f & a_f)
            ax = axes[r, j]
            ax.imshow(img(tr, a, "archive"), cmap="gray")
            ax.set_title(f"#{j} {tr.source[a]}\n{wrap('; '.join(sorted(a_f)) or '(no vocabulary finding)')}",
                         fontsize=6.5, color="#1a7f37" if ok else "#c62828")
            for sp in ax.spines.values():
                sp.set_edgecolor("#1a7f37" if ok else "#c62828")
                sp.set_linewidth(3)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Same finding as the query? {n} random held-out queries (seed {cfg.seed}; the first drawn among "
                 f"pneumonia queries), public archive only. Rows: app today, then {best}. Green = shares a finding.",
                 fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.985))   # room for the title above the first row
    fig.savefig(out_path, dpi=105)
    plt.close(fig)
    return info


def decision_text(dec: dict) -> str:
    d, lo, hi = dec["diff"]
    return (f"**Decision rule** (written down before the final run): the app's default changes only if the mode "
            f"recommended on validation gains at least {CLEAR_GAIN} in micro P@10 on the test queries, at the lower end "
            f"of its 95% interval, with the image-type check unchanged. {dec['mode']}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], "
            + ("so the default would change.\n" if dec["switch"] else "so the default stays visual similarity.\n"))


def report(cfg, encoders, summary, per_finding, overall, cross, classif, per_auc, best, state, seconds) -> str:
    te = state["te"]
    nih_note = ("RAD-DINO saw every NIH ChestX-ray14 image used here (archive, validation and test) during its "
                "self-supervised pretraining (images only, no labels); its NIH numbers may be optimistic.")
    md = ["## Finding-based retrieval: the same finding as the query\n",
          f"Heads trained on {len(state['tr']):,} archive (train) images of the five sources, selected on their validation "
          f"splits, evaluated once on {len(te):,} held-out test queries. Per finding: the test queries labelled with it, "
          "against the archive images of the sources that label it (a source that never labels a finding cannot "
          "count as a hit or a miss). Intervals: 95%, resampling whole patients. Run time "
          f"{seconds / 60:.0f} min.\n",
          "Every mode ranks with the app's display options off (one image per patient, reports first). "
          "'match' ranks exactly as the app's option 'Match the predicted findings' does.\n",
          "### Selection on validation\n", "Every weight and the recommended mode were chosen on the validation splits "
          "(macro P@10 over findings with at least 3 validation queries), before the final test run.\n",
          "Development note, for honesty: earlier versions of this evaluation were scored on the test queries, and "
          "four things changed after that. (1) The blend and soft-match modes were added. (2) The classifier became "
          "unweighted, so that its probabilities are calibrated (an earlier soft match rewarded exams with many "
          "labels: it raised the metric while returning exams without the query's finding). (3) 'match' now ranks "
          "as the app does, with the keyword engine's evidence (labels, MeSH tags, report sentences) instead of the "
          "dataset labels. (4) A finding counts as confident only at a probability of at least 0.5, and 'no finding' "
          "is never matched together with a finding: on an example query in the app, a pneumonia probability of "
          "0.15 had passed its threshold (a threshold set for the precision of a group of predictions). None of "
          "these changes was chosen by its effect on a test number, and the choice among the final modes uses "
          "validation only.\n",
          to_markdown(state["val"]),
          "\n### Summary on the test queries (findings with at least 5 test queries)\n", to_markdown(summary),
          "\n" + decision_text(state["decision"]),
          "\n### By query source: micro P@10 over (query, finding) pairs (difference vs the app today)\n",
          to_markdown(state["by_source"]),
          "\n\u2020 RAD-DINO saw these images (archive, validation and test) in its self-supervised pretraining.\n",
          *[f"\n### Per finding: the app today vs {name}"
            f"{' (recommended on validation)' if name == best else ''}"
            f"{' (the app' + chr(39) + 's option)' if name == state['option'] else ''}\n\n" + to_markdown(t)
            for name, t in per_finding.items()],
          "\n### The earlier benchmark's relevance (a hit shares any finding with the query), whole archive\n",
          to_markdown(overall),
          "\n### Cross-institution (queries of one source, archive of another, findings both label)\n", to_markdown(cross),
          "\n### The finding classifiers\n", to_markdown(classif),
          "\nTest AUROC per finding (findings with at least 3 positive and 3 negative test queries):\n",
          to_markdown(per_auc.reset_index().rename(columns={"index": "finding"})),
          f"\n{nih_note}\n"]
    return "\n".join(md)


# ------------------------------------------------------------------------------------------------------- costs

def _time(fn, n: int = 7, warm: int = 2) -> float:
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def measure_costs(cfg: Config, encoders: list[str], workdir: Path) -> str:
    """Per encoder: parameters, fp32 weight size, end-to-end time for one image (preprocessing included) on CPU and
    GPU, and whether the image model exports to ONNX (opset 17) with the same output (ONNX Runtime, CPU). Also the
    size of the finding classifier. Markdown."""
    import onnxruntime as ort
    from PIL import Image

    from .data import load_image_file
    from .embed import get_encoder

    meta = pd.read_parquet(store_paths(cfg.path("store_dir"), "iu_xray", "query")[1])
    img, _ = load_image_file(meta["image_path"].iloc[0])     # one public held-out image, as the app gets it
    img = img.convert("RGB") if isinstance(img, Image.Image) else img
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for enc_name in encoders:
        cpu = get_encoder(enc_name, cfg, device="cpu")
        net = getattr(cpu, "visual", None) or getattr(cpu, "model", None) or cpu.net
        n_params = sum(p.numel() for p in net.parameters())
        x = torch.stack([cpu.preprocess(img)])
        t_cpu = _time(lambda: cpu.encode([img]), n=5)
        t_gpu = None
        if torch.cuda.is_available():
            gpu = get_encoder(enc_name, cfg, device="cuda")
            t_gpu = _time(lambda: gpu.encode([img]), n=10)
            del gpu
            torch.cuda.empty_cache()

        class Wrapped(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net

            def forward(self, pixels):
                return cpu._forward(pixels)

        path = workdir / f"{enc_name}.onnx"
        onnx_note, t_ort, mb = "", None, None
        try:
            with torch.inference_mode():
                ref = cpu._forward(x).float().numpy()
            torch.onnx.export(Wrapped().eval(), (x,), str(path), opset_version=17, input_names=["pixels"],
                              output_names=["features"], dynamic_axes={"pixels": {0: "batch"}, "features": {0: "batch"}},
                              dynamo=False)
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            out = sess.run(None, {"pixels": x.numpy()})[0]
            o, r = out.ravel(), ref.ravel()
            cos = float(o @ r / (np.linalg.norm(o) * np.linalg.norm(r)))
            t_ort = _time(lambda: sess.run(None, {"pixels": x.numpy()}), n=5)
            mb = sum(f.stat().st_size for f in workdir.glob(f"{enc_name}.onnx*")) / 1e6
            onnx_note = f"yes (cosine to PyTorch {cos:.6f})"
        except Exception as e:  # noqa: BLE001 - reported, not hidden
            onnx_note = f"no: {type(e).__name__}: {str(e).splitlines()[0][:120]}"
        head_path = cfg.root / "data" / "models" / "findings" / f"{enc_name}_classifier.pt"
        head_params = sum(v.numel() for k, v in torch.load(head_path, map_location="cpu")["state"].items()
                          if k not in ("mean", "std")) if head_path.exists() else None
        rows.append({"encoder": enc_name, "input": f"{x.shape[-1]} px", "embedding": cpu.dim,
                     "parameters": f"{n_params / 1e6:.1f} M", "fp32 weights": f"{n_params * 4 / 1e6:.0f} MB",
                     "CPU, 1 image": f"{t_cpu * 1000:.0f} ms", "GPU, 1 image": f"{t_gpu * 1000:.0f} ms" if t_gpu else "",
                     "ONNX export": onnx_note, "ONNX file": f"{mb:.0f} MB" if mb else "",
                     "ONNX Runtime CPU": f"{t_ort * 1000:.0f} ms" if t_ort else "",
                     "classifier head": f"{head_params:,} parameters" if head_params else ""})
        del cpu, net
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    import platform
    return ("## Cost of each encoder\n\n"
            f"One image, preprocessing included, median of 5-10 runs after 2 warm-up runs. CPU: {platform.processor() or 'x86-64'}"
            f" ({torch.get_num_threads()} threads); GPU: {dev}. The ONNX files were written to a scratch folder and "
            "checked with ONNX Runtime on CPU; nothing was ported to the browser demo.\n\n"
            + to_markdown(pd.DataFrame(rows)) + "\n")


# ------------------------------------------------------------------------------------------ the public projection

PUBLIC_DIR = Path("data") / "models" / "findings" / "public"


def train_public_projection(cfg: Config, device: str, enc: str = "raddino") -> tuple[str, Head]:
    """The projection the public demo ships: the same grid and selection rule as select_heads (256 hidden units,
    weight decay and class balancing chosen by validation per-finding mAP), but trained and selected on the PUBLIC
    sources only (IU X-Ray, NIH, Kermany): nothing learnt from the NLM TB sets is published. Scored once on the public
    test queries against the public archive, with the app's visual ranking as the baseline."""
    t0 = time.time()
    tr, va, te = (load_role(cfg, r, ["biomedclip", enc], PUBLIC) for r in ("archive", "val", "query"))
    runs = []
    for wd in (1e-4, 1e-2):
        for b in (False, True):
            head, info = train_head(tr, va, enc, 256, wd, balance=b, seed=cfg.seed, device=device)
            s = unit(head_outputs(head, va.emb[enc])[1]) @ unit(head_outputs(head, tr.emb[enc])[1]).T
            val_map = float(np.mean([a.mean() for a in (per_query_metrics(s, va, tr, j)["AP"] for j in range(K)) if len(a)]))
            runs.append({"wd": wd, "balance": b, "head": head, "val_map": val_map, **info})
            print(f"[public] {enc} wd={wd:g} balance={b}: val per-finding mAP {val_map:.4f} ({info['epochs']} epochs)",
                  flush=True)
    best = max(runs, key=lambda r: r["val_map"])
    d = cfg.root / PUBLIC_DIR
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best["head"].state_dict(), "hidden": 256, "dim": len(best["head"].mean), "vocab": VOCAB,
                "sources": PUBLIC}, d / f"{enc}_projection.pt")
    (d / f"{enc}.json").write_text(json.dumps({"encoder": enc, "sources": PUBLIC, "hidden": 256, "wd": best["wd"],
                                               "balance": best["balance"], "val_map": best["val_map"],
                                               "epochs": best["epochs"],
                                               "grid": [{k: v for k, v in r.items() if k != "head"} for r in runs]},
                                              indent=1), encoding="utf-8")

    # the test queries, once: per finding (>= 5 queries) and micro over (query, finding) pairs
    base = te.emb["biomedclip"] @ tr.emb["biomedclip"].T
    new = unit(head_outputs(best["head"], te.emb[enc])[1]) @ unit(head_outputs(best["head"], tr.emb[enc])[1]).T
    pb = {j: per_query_metrics(base, te, tr, j) for j in range(K)}
    pn = {j: per_query_metrics(new, te, tr, j) for j in range(K)}
    fe = [j for j in range(K) if len(pb[j]["idx"]) >= 5]
    groups = np.concatenate([te.patient[pb[j]["idx"]] for j in fe])
    rows = []
    for metric, label in (("P", "P@10"), ("AP", "AP"), ("nDCG", "nDCG@10")):
        b, n = (np.concatenate([x[j][metric] for j in fe]) for x in (pb, pn))
        rows.append({"metric": label, "app today (visual BiomedCLIP)": fmt(*ci(b, groups, cfg.seed)),
                     f"projected {enc} (public)": fmt(*ci(n, groups, cfg.seed)),
                     "difference [95% CI]": fmt(*cluster_bootstrap(n, b, groups, seed=cfg.seed))})
    pf = []
    for j in fe:
        g = te.patient[pb[j]["idx"]]
        pf.append({"finding": VOCAB[j], "queries": len(g), "P@10 app": f"{pb[j]['P'].mean():.2f}",
                   "P@10 new": f"{pn[j]['P'].mean():.2f}",
                   "P@10 diff": fmt(*cluster_bootstrap(pn[j]["P"], pb[j]["P"], g, seed=cfg.seed), digits=2)})
    src = []
    for s_ in PUBLIC:
        sel = [np.isin(te.source[pb[j]["idx"]], [s_]) for j in fe]
        b = np.concatenate([pb[j]["P"][m] for j, m in zip(fe, sel)])
        n = np.concatenate([pn[j]["P"][m] for j, m in zip(fe, sel)])
        g = np.concatenate([te.patient[pb[j]["idx"]][m] for j, m in zip(fe, sel)])
        if len(b):
            src.append({"query source": s_, "(query, finding) pairs": len(b), "P@10 app": f"{b.mean():.3f}",
                        "P@10 new": f"{n.mean():.3f}", "diff [95% CI]": fmt(*cluster_bootstrap(n, b, g, seed=cfg.seed))})
    md = (f"## Projected {enc} for the public demo (public sources only)\n\n"
          f"The projection shipped with the public demo is trained on the archive splits of IU X-Ray, NIH ChestX-ray14 and "
          f"Kermany only, selected on their validation splits (grid: weight decay 1e-4 / 1e-2, with and without class "
          f"balancing; chosen: weight decay {best['wd']:g}, balancing {best['balance']}, validation per-finding mAP "
          f"{best['val_map']:.4f}), and scored once on their {len(te)} test queries against the public archive "
          f"({len(tr)} images). Ranking: cosine in the projection space. 95% intervals resample whole patients. "
          f"RAD-DINO saw every NIH image in its self-supervised pretraining (no labels).\n\n"
          + to_markdown(pd.DataFrame(rows)) + "\n\nBy query source (P@10, micro):\n\n" + to_markdown(pd.DataFrame(src))
          + "\n\nPer finding (P@10):\n\n" + to_markdown(pd.DataFrame(pf))
          + f"\n\n({time.time() - t0:.0f} s)\n")
    return md, best["head"]


def deployed_check(cfg: Config, sources: list[str], head_path: Path, guard_path: Path, enc: str = "raddino") -> str:
    """The app's image search as deployed, on the test queries: the image-type check (refused queries count as no
    hit), then the similarity threshold per archive on the query's best visual match (an archive below it shows
    nothing), then the ranking: visual BiomedCLIP (same appearance) or projected RAD-DINO (same findings). P@10 for the
    query's findings, micro over (query, finding) pairs, with 95% patient-clustered intervals."""
    from .guard import Guard

    guard = Guard.load(guard_path)
    tr, te = (load_role(cfg, r, ["biomedclip", enc], sources) for r in ("archive", "query"))
    head = load_head(head_path)
    vis = te.emb["biomedclip"] @ tr.emb["biomedclip"].T
    proj = unit(head_outputs(head, te.emb[enc])[1]) @ unit(head_outputs(head, tr.emb[enc])[1]).T
    type_ok = np.sort(vis, axis=1)[:, -guard.k:].mean(1) >= guard.type_threshold
    gate = np.zeros_like(vis, dtype=bool)
    for s_ in np.unique(tr.source):
        cols = tr.source == s_
        ok = vis[:, cols].max(1) >= guard.sim_threshold(s_)
        gate[np.ix_(ok, cols)] = True
    gate &= type_ok[:, None]
    gated_q = int(((~gate) & type_ok[:, None]).any(1).sum())
    modes = {"same appearance (visual BiomedCLIP)": vis, f"same findings (projected {enc})": proj}
    per = {}
    for name, sc in modes.items():
        sc = np.where(gate, sc, -np.inf)
        per[name] = {j: per_query_metrics(sc, te, tr, j) for j in range(K)}
    names = list(modes)
    fe = [j for j in range(K) if len(per[names[0]][j]["idx"]) >= 5]
    g = np.concatenate([te.patient[per[names[0]][j]["idx"]] for j in fe])
    b, n = (np.concatenate([per[m][j]["P"] for j in fe]) for m in names)
    rows = [{"ranking": names[0], "P@10 (guard applied)": fmt(*ci(b, g, cfg.seed)), "difference": ""},
            {"ranking": names[1], "P@10 (guard applied)": fmt(*ci(n, g, cfg.seed)),
             "difference": fmt(*cluster_bootstrap(n, b, g, seed=cfg.seed))}]
    return (f"Test queries: {len(te)}; refused by the image-type check: {int((~type_ok).sum())}; with at least one "
            f"archive gated by its similarity threshold: {gated_q}. The archive gate is the same for both rankings.\n\n"
            + to_markdown(pd.DataFrame(rows)) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--encoders", nargs="+", default=["biomedclip", "raddino", "xrv_chex"])
    ap.add_argument("--deployed", action="store_true",
                    help="only check the app's image search as deployed (guard + ranking) -> results/findings_deployed.md")
    ap.add_argument("--public", action="store_true",
                    help="only train the public demo's projection (public sources) -> results/findings_public.md")
    ap.add_argument("--costs", action="store_true",
                    help="only measure each encoder's size, speed and ONNX export -> results/findings_costs.md")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    if args.deployed:
        from .index import index_dir

        g = index_dir(cfg, "biomedclip", cfg["app"].get("index_type", "flat")) / "guard.json"
        md = ("## The app's image search as deployed\n\n" + " ".join(deployed_check.__doc__.split())
              + "\n\n### Local app (all five sources, head trained on all five)\n\n"
              + deployed_check(cfg, SOURCES, cfg.root / "data/models/findings/raddino_projection.pt", g))
        pg = Path(cfg["web"]["bundle_dir"]) / "index" / "guard.json"
        if pg.exists():
            md += ("\n### Public demo (IU X-Ray, NIH, Kermany; head trained on them only; the public guard)\n\n"
                   + deployed_check(cfg, PUBLIC, cfg.root / PUBLIC_DIR / "raddino_projection.pt", pg))
        (cfg.path("results_dir") / "findings_deployed.md").write_text(md, encoding="utf-8")
        print(md)
        return
    if args.public:
        md, _ = train_public_projection(cfg, "cuda" if torch.cuda.is_available() else "cpu")
        (cfg.path("results_dir") / "findings_public.md").write_text(md, encoding="utf-8")
        print(md)
        return
    if args.costs:
        md = measure_costs(cfg, args.encoders, Path(cfg["cache"].get("tmp", "D:/cache/tmp")) / "onnx_check")
        (cfg.path("results_dir") / "findings_costs.md").write_text(md, encoding="utf-8")
        print(md)
        return
    encoders = [e for e in args.encoders if all(embedding_path(cfg, e, s, r).exists()
                                                 for s in SOURCES for r in ("archive", "val", "query"))]
    if "biomedclip" not in encoders:
        raise SystemExit("BiomedCLIP embeddings are needed (the app's visual similarity)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    md, state = run(cfg, encoders, device)
    fig = cfg.path("results_dir") / "findings_examples.png"
    examples = qualitative_examples(cfg, state, fig)
    md += ("\n### Five random held-out queries (public sources)\n\n"
           f"![Queries with the app's top 5 and the recommended mode's top 5]({fig.name})\n\n"
           + "\n".join(f"- **{e['query']}** ({'; '.join(e['findings'])}; model estimate, not a diagnosis: "
                       f"{', '.join(e['predicted (model estimate)'])}): app today "
                       f"{sum(bool(set(e['findings']) & set(x)) for x in e[state['base']])}/5 share a finding, "
                       f"recommended {sum(bool(set(e['findings']) & set(x)) for x in e[state['best']])}/5"
                       for e in examples) + "\n")
    out = cfg.path("results_dir") / "findings.md"
    out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
