"""Finding-based retrieval (findings.py) and its use in the app ('Match predicted findings')."""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from simirad.findings import (K, SOURCE_FINDINGS, ArchiveEvidence, Split, confidence_thresholds, masked_bce, match_scores,
                              per_query_metrics, predicted_findings, soft_scores, source_mask)
from simirad.vocab import VOCAB

EFF, PNEU, NORMAL = VOCAB.index("effusion"), VOCAB.index("pneumonia"), VOCAB.index("no finding")


def _split(y, sources, emb=None):
    y = np.asarray(y, np.float32)
    n = len(y)
    mask = source_mask(sources)
    return Split("t", {"e": emb if emb is not None else np.zeros((n, 2), np.float32)}, y * mask, mask,
                 np.asarray(sources), np.array([f"p{i}" for i in range(n)]), np.arange(n), pd.DataFrame(index=range(n)))


def _y(*findings):
    v = np.zeros(K, np.float32)
    for f in findings:
        v[f] = 1
    return v


def test_a_source_only_teaches_the_findings_it_labels():
    assert source_mask(["kermany"])[0, EFF] == 0 and source_mask(["kermany"])[0, PNEU] == 1
    assert SOURCE_FINDINGS["nih_cxr14"] >= {"effusion", "pneumonia"} and "opacity" not in SOURCE_FINDINGS["nih_cxr14"]
    logits = torch.zeros(1, K)
    y = torch.zeros(1, K)
    m = torch.zeros(1, K)
    m[0, PNEU] = 1
    full = masked_bce(logits + 5.0 * (torch.arange(K) == EFF), y, m, torch.ones(K))  # a wrong guess on a masked finding
    assert torch.isclose(full, masked_bce(logits, y, m, torch.ones(K)))                 # costs nothing


def test_confidence_thresholds_reach_the_precision_or_stay_off():
    va = _split([_y(PNEU)] * 6 + [_y(NORMAL)] * 4, ["kermany"] * 10)
    prob = np.zeros((10, K), np.float32)
    prob[:, PNEU] = [0.9, 0.85, 0.8, 0.75, 0.7, 0.3, 0.6, 0.2, 0.1, 0.05]   # one negative at 0.6
    # the group of predictions down to 0.3 is 6/7 precise, but an exam at 0.3 is not "confident": floor at 0.5
    th = confidence_thresholds(prob, va, 0.8)
    assert np.isclose(th[PNEU], 0.5)
    assert np.isclose(confidence_thresholds(prob, va, 0.6)[PNEU], 0.5)
    prob[:, PNEU] = [0.99, 0.98, 0.97, 0.96, 0.95, 0.9, 0.93, 0.2, 0.1, 0.05]
    assert np.isclose(confidence_thresholds(prob, va, 0.8)[PNEU], 0.9)   # 6/7 down to 0.9
    assert np.isinf(th[EFF])                                            # never labelled here: never confident
    preds = predicted_findings(prob, th)
    assert preds[0] == [PNEU] and preds[7] == []


def test_no_finding_is_never_matched_together_with_a_finding():
    th = np.full(K, 0.5, np.float32)
    p = np.full((3, K), 0.01, np.float32)
    p[0, [NORMAL, PNEU, EFF]] = [0.8, 0.6, 0.55]                         # normal more probable: normal alone
    p[1, [NORMAL, PNEU, EFF]] = [0.6, 0.9, 0.7]                          # a finding more probable: the findings
    p[2, [PNEU, EFF]] = [0.7, 0.95]
    assert predicted_findings(p, th) == [[NORMAL], [PNEU, EFF], [EFF, PNEU]]


def test_match_ranks_like_the_app_keyword_engine():
    """Definite evidence first (more of the predicted findings first), then possible only, then none; by
    similarity within each group."""
    has = np.zeros((K, 6), bool)
    definite = np.zeros((K, 6), bool)
    has[EFF, [1, 2, 4]] = True
    has[PNEU, [2, 3, 5]] = True
    definite[EFF, [1, 2]] = True                  # exam 4: effusion only "possible" (e.g. "small effusion not excluded")
    definite[PNEU, [2, 3]] = True                 # exam 5: pneumonia only possible
    ev = ArchiveEvidence(has, definite)
    visual = np.array([[0.99, 0.5, -0.9, 0.95, 0.97, 0.98]])
    order = np.argsort(-match_scores(visual, [[EFF, PNEU]], ev)[0])
    assert list(order) == [2, 3, 1, 5, 4, 0]
    assert list(np.argsort(-match_scores(visual, [[]], ev)[0])) == [0, 5, 4, 3, 1, 2]   # no confident finding


def test_archive_evidence_reads_labels_mesh_and_reports():
    meta = pd.DataFrame({"dataset": ["nih_cxr14", "iu_xray", "iu_xray", "kermany"],
                         "label": ["Effusion|Infiltration", "", "", "bacterial pneumonia"],
                         "mesh": ["", "Cardiomegaly/borderline", "normal", ""],
                         "findings": ["", "", "Small right pleural effusion.", ""],
                         "impression": ["", "", "", ""], "report": ["", "", "", ""], "view": "frontal"})
    ev = ArchiveEvidence.of(meta)
    car = VOCAB.index("cardiomegaly")
    assert ev.definite[EFF, 0] and ev.has[VOCAB.index("infiltration"), 0]
    assert ev.has[car, 1] and not ev.definite[car, 1]                    # "/borderline": possible
    assert ev.definite[EFF, 2]                                           # from the report sentence
    assert ev.definite[PNEU, 3] and not ev.has[EFF, 3]


def test_soft_match_does_not_favour_exams_with_many_labels():
    archive_y = np.stack([_y(PNEU), _y(*range(1, K))])                   # one pneumonia exam, one with everything
    prob = np.full((1, K), 0.1, np.float32)
    prob[0, PNEU] = 0.95
    s = soft_scores(np.zeros((1, 2)), prob, archive_y, 1.0)
    assert s[0, 0] > s[0, 1]


def test_per_query_metrics_counts_only_sources_that_label_the_finding():
    q = _split([_y(EFF)], ["nih_cxr14"])
    a = _split([_y(EFF), _y(NORMAL), _y(PNEU), _y(EFF)], ["nih_cxr14", "nih_cxr14", "kermany", "iu_xray"])
    scores = np.array([[0.9, 0.8, 0.95, 0.1]])                          # the Kermany exam is left out for effusion
    m = per_query_metrics(scores, q, a, EFF, k=2)
    assert np.isclose(m["P"][0], 0.5)                                    # top 2 among labelled: [eff, normal]
    assert np.isclose(m["AP"][0], (1 / 1 + 2 / 3) / 2)
    disc = 1 / np.log2(np.arange(2, 4))
    assert np.isclose(m["nDCG"][0], disc[0] / disc.sum())


def _toy_service(tmp_path):
    from conftest import make_toy_images

    import simirad.app as app
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.index import SimiIndex

    enc = ToyEncoder(size=16)
    images, labels = make_toy_images(n_per_class=10, size=32, seed=0)
    paths = [str(tmp_path / f"{i}.png") for i in range(len(images))]
    for im, path in zip(images, paths):
        Image.fromarray(im).save(path)
    finding = {"vertical": "Effusion", "horizontal": "No Finding", "blob": "Pneumonia"}
    meta = pd.DataFrame({"item_id": [f"t{i}" for i in range(len(images))], "dataset": "nih_cxr14",
                         "label": [finding[lab] for lab in labels], "report": "", "source": "", "image_path": paths,
                         "store": "", "store_row": 0, "patient_id": [f"p{i}" for i in range(len(images))]})
    idx = SimiIndex(enc.dim, model="toy")
    idx.add(enc.encode(images), meta)
    service = app.SimiRadService(load_config(), idx, enc, guard=None)
    service.image_size = 32
    return app, service, images


class FakePredictor:
    def __init__(self, confident):
        self.conf = confident

    def predict(self, emb):
        p = np.full((1, K), 0.02, np.float32)
        p[0, EFF] = 0.91
        p[0, PNEU] = 0.12
        return p

    def confident(self, prob):
        return list(self.conf)


def test_app_matches_predicted_findings_and_says_so(tmp_path):
    app, service, images = _toy_service(tmp_path)
    blob = Image.fromarray(images[25])                                  # looks like the pneumonia exams
    plain = app.search_view(service, blob, 5, diversified=False)
    assert plain.mode == "image" and "Model estimate" not in plain.summary   # no classifier: nothing shown
    service.finding_model = FakePredictor(["effusion"])
    plain = app.search_view(service, blob, 5, diversified=False)
    assert "Model estimate of this X-ray's findings (not a diagnosis): **effusion** 0.91" in plain.summary
    matched = app.search_view(service, blob, 5, diversified=False, match_findings=True)
    assert matched.mode == "keyword_image"
    assert set(matched.results["label"]) == {"Effusion"}                 # exams with the predicted finding only
    assert "Matched the findings the model predicts confidently" in matched.summary
    service.finding_model = FakePredictor([])                                 # not confident: plain visual similarity
    fallback = app.search_view(service, blob, 5, diversified=False, match_findings=True)
    assert fallback.mode == "image" and "predicts no finding with confidence" in fallback.summary
    fr = app.search_view(service, blob, 5, diversified=False, lang="fr")
    assert "pas un diagnostic" in fr.summary and "0,91" in fr.summary


def test_a_refused_image_gets_the_refusal_only(tmp_path, monkeypatch):
    """The image-type check still runs with the option on, and a refused image gets no finding estimate."""
    from simirad.guard import Outcome

    app, service, images = _toy_service(tmp_path)
    service.finding_model = FakePredictor(["effusion"])
    service.guard = object()                                            # any guard: the check below refuses
    monkeypatch.setattr(app, "type_refusal", lambda index, guard, q, lang: Outcome(
        "unsupported", service.index.meta.iloc[0:0], 0.5, None, 0, "Unsupported image type."))
    view = app.search_view(service, Image.fromarray(images[0]), 5, match_findings=True)
    assert view.summary == "Unsupported image type." and view.results.empty


def test_the_match_option_shows_only_with_a_classifier(tmp_path):
    app, service, _ = _toy_service(tmp_path)
    ui = app.build_ui(service)
    assert not next(c for c in ui.blocks.values() if getattr(c, "elem_id", None) == "sr-match").visible
    service.finding_model = FakePredictor(["effusion"])
    ui = app.build_ui(service)
    assert next(c for c in ui.blocks.values() if getattr(c, "elem_id", None) == "sr-match").visible


def test_the_app_uses_a_saved_classifier_only_for_its_own_encoder(tmp_path):
    import json

    from simirad.app import attach_findings
    from simirad.findings import Head

    app, service, images = _toy_service(tmp_path)
    for dim, name in ((service.encoder.dim, "same"), (4, "other")):
        head = Head(np.zeros(dim), np.ones(dim))
        torch.save({"state": head.state_dict(), "hidden": 0, "dim": dim, "vocab": VOCAB}, tmp_path / f"{name}_classifier.pt")
        (tmp_path / f"{name}.json").write_text(json.dumps({"thresholds": {f: (0.5 if f == "effusion" else None)
                                                                          for f in VOCAB}}), encoding="utf-8")
    attach_findings(service.cfg, service, "other", tmp_path)            # trained on another model's embeddings
    assert service.finding_model is None
    attach_findings(service.cfg, service, "missing", tmp_path)          # never trained
    assert service.finding_model is None
    attach_findings(service.cfg, service, "same", tmp_path)
    prob = service.finding_model.predict(service.encode_query(Image.fromarray(images[0])))[0]
    assert prob.shape == (K,) and np.all((prob > 0) & (prob < 1))
    assert service.finding_model.confident(prob) in ([], ["effusion"])


def _synthetic_split(role: str, n: int, rng, dims: dict) -> Split:
    """Exams of the five sources with findings their source labels, and embeddings that carry the findings."""
    from simirad.findings import SOURCES

    names = {f: f.title() for f in VOCAB}
    names["no finding"] = "No Finding"
    src = rng.choice(SOURCES, n, p=[0.35, 0.3, 0.25, 0.04, 0.06])
    labels = []
    for s in src:
        own = sorted(SOURCE_FINDINGS[s] - {"no finding"})
        n_f = min(len(own), 1 + int(rng.random() < 0.3))
        labels.append(["no finding"] if rng.random() < 0.4 else list(rng.choice(own, n_f, replace=False)))
    y = np.zeros((n, K), np.float32)
    for i, fs in enumerate(labels):
        y[i, [VOCAB.index(f) for f in fs]] = 1
    emb = {}
    for enc, d in dims.items():
        proto = np.random.default_rng(d).normal(size=(K, d))
        e = y @ proto + rng.normal(scale=1.5, size=(n, d))
        emb[enc] = (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)
    meta = pd.DataFrame({"item_id": [f"{role}{i}" for i in range(n)], "dataset": src,
                         "label": ["|".join(names[f] for f in fs) for fs in labels], "mesh": "", "findings": "",
                         "impression": "", "report": "", "view": "frontal",
                         "finding_labels": [";".join(fs) for fs in labels]})
    mask = source_mask(src)
    return Split(role, emb, y * mask, mask, src, np.array([f"{s}:p{role}{i // 2}" for i, s in enumerate(src)]),
                 np.arange(n), meta)


def test_the_whole_evaluation_runs_and_reports(monkeypatch):
    """run() end to end on synthetic splits: selection on validation, the test summary, the decision rule, the
    tables by source and per finding, and the report (no real data, nothing saved)."""
    import simirad.findings as fd
    from simirad.config import load_config

    rng = np.random.default_rng(0)
    dims = {"biomedclip": 24, "raddino": 16}
    splits = {r: _synthetic_split(r, n, rng, dims) for r, n in (("archive", 500), ("val", 220), ("query", 220))}
    monkeypatch.setattr(fd, "load_role", lambda cfg, role, encoders, sources=fd.SOURCES: splits[role])
    monkeypatch.setattr(fd, "save_heads", lambda *a, **k: None)
    md, state = fd.run(load_config(), ["biomedclip", "raddino"], "cpu")
    assert state["option"] in state["modes"] and "visual BiomedCLIP (app today)" in state["modes"]
    assert "Decision rule" in md and ("default stays" in md or "default would change" in md)
    assert "\u2020" in state["by_source"].to_string()                   # RAD-DINO's NIH cells are marked
    assert "the app's option" in md and "Development note" in md
    assert len(state["by_source"]) == len(state["modes"])
