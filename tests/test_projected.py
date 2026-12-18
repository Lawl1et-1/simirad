"""The 'same findings' ranking (projected.py) and how the app uses it."""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from test_findings import _toy_service


class Gate:
    """A guard that accepts every image type and has one similarity threshold per archive."""
    k = 1
    type_threshold = -1.0

    def __init__(self, thresholds):
        self.thr = thresholds

    def sim_threshold(self, ds):
        return self.thr[ds]


def _ranking(service, seed=0):
    from simirad.findings import Head
    from simirad.projected import ProjectedRanking, project

    torch.manual_seed(seed)
    d = service.encoder.dim
    head = Head(np.zeros(d), np.ones(d), hidden=8).eval()
    archive = project(head, service.archive_embeddings())
    return ProjectedRanking(service.encoder, head, archive, public=False)


def _two_archives(service):
    meta = service.index.meta
    meta["dataset"] = ["nih_cxr14" if i % 2 else "iu_xray" for i in range(len(meta))]
    service.index.meta = meta
    return meta


def test_ranks_by_cosine_in_the_projection_space(tmp_path):
    from simirad.projected import projected_search

    app, service, images = _toy_service(tmp_path)
    ranking = _ranking(service)
    img = Image.fromarray(images[3])
    qv, qp = service.encode_query(img), ranking.encode(img)
    assert np.isclose(np.linalg.norm(qp), 1.0)
    out = projected_search(service.index, None, ranking, service.archive_embeddings(), qv, qp, k=5)
    want = np.argsort(-(ranking.archive @ qp), kind="stable")[:5]
    assert out.status == "ok" and list(out.results["index_id"]) == list(want)
    assert np.allclose(out.results["score"], (ranking.archive @ qp)[want], atol=1e-6)
    assert list(out.results["rank"]) == [1, 2, 3, 4, 5]


def test_the_similarity_threshold_gates_whole_archives_as_calibrated(tmp_path):
    """An archive whose closest exam is below its threshold shows nothing; the others are ranked by findings, and
    no exam of a passing archive is hidden for looking less alike."""
    from simirad.projected import projected_search

    app, service, images = _toy_service(tmp_path)
    meta = _two_archives(service)
    ranking = _ranking(service)
    img = Image.fromarray(images[3])
    qv, qp = service.encode_query(img), ranking.encode(img)
    vis = service.archive_embeddings() @ qv
    best = pd.Series(vis).groupby(meta["dataset"].to_numpy()).max()
    # iu_xray passes (threshold at its best match), nih_cxr14 does not
    guard = Gate({"iu_xray": float(best["iu_xray"]), "nih_cxr14": float(best["nih_cxr14"]) + 1e-3})
    out = projected_search(service.index, guard, ranking, service.archive_embeddings(), qv, qp, k=5)
    assert out.status == "ok" and set(out.results["dataset"]) == {"iu_xray"} and out.dropped == 0
    iu = np.flatnonzero(meta["dataset"].to_numpy() == "iu_xray")
    want = iu[np.argsort(-(ranking.archive[iu] @ qp), kind="stable")[:5]]
    assert list(out.results["index_id"]) == list(want)
    all_top = set(meta["dataset"].to_numpy()[np.argsort(-(ranking.archive @ qp), kind="stable")[:5]])
    assert ("NIH" in out.message) == ("nih_cxr14" in all_top)       # mentioned only when it changes the list
    # no archive passes: "no similar exam found", as with the visual ranking
    guard = Gate({ds: float(b) + 1e-3 for ds, b in best.items()})
    out = projected_search(service.index, guard, ranking, service.archive_embeddings(), qv, qp, k=5)
    assert out.status == "no_match" and "No similar exam found" in out.message


def test_a_refused_image_never_reaches_rad_dino(tmp_path, monkeypatch):
    from simirad.guard import Outcome

    app, service, images = _toy_service(tmp_path)
    service.ranking = _ranking(service)
    service.guard = Gate({"nih_cxr14": 0.0})
    monkeypatch.setattr(app, "type_refusal", lambda index, guard, q, lang: Outcome(
        "unsupported", service.index.meta.iloc[0:0], 0.5, None, 0, "Unsupported image type."))
    calls = []
    monkeypatch.setattr(service.ranking, "encode", lambda img: calls.append(img))
    view = app.search_view(service, Image.fromarray(images[0]), 5)
    assert view.summary == "Unsupported image type." and view.results.empty and not calls


def test_the_app_ranks_by_findings_by_default_and_says_so(tmp_path):
    app, service, images = _toy_service(tmp_path)
    img = Image.fromarray(images[3])
    assert app.search_view(service, img, 5).mode == "image"            # no projection: the visual ranking
    service.ranking = _ranking(service)
    v = app.search_view(service, img, 5, diversified=False)
    assert v.mode == "findings" and v.score_label == "finding similarity"
    assert "most similar findings" in v.summary and "RAD-DINO" in v.summary
    summary = app.view_outputs(service, v, heatmaps=True)[0]
    assert "Same appearance" in summary                                  # heatmaps explain BiomedCLIP only
    a = app.search_view(service, img, 5, diversified=False, rank_by="appearance")
    assert a.mode == "image" and "RAD-DINO" not in a.summary
    service.rank_default = "appearance"
    assert app.search_view(service, img, 5).mode == "image"
    fr = app.search_view(service, img, 5, lang="fr", rank_by="findings")
    assert "similarité d'anomalies" in fr.summary


def test_the_rank_choice_shows_only_with_a_projection(tmp_path):
    app, service, _ = _toy_service(tmp_path)
    rank = lambda ui: next(c for c in ui.blocks.values() if getattr(c, "elem_id", None) == "sr-rank")  # noqa: E731
    assert not rank(app.build_ui(service)).visible
    service.ranking = _ranking(service)
    service.rank_p10 = (0.44, 0.50)
    r = rank(app.build_ui(service))
    assert r.visible and r.value == "findings"


def test_archive_projection_reads_each_store_row(tmp_path, monkeypatch):
    import simirad.embed as embed
    from simirad.findings import Head
    from simirad.projected import archive_projection, project

    rng = np.random.default_rng(0)
    emb = {"a_archive": rng.normal(size=(6, 4)).astype(np.float32), "b_archive": rng.normal(size=(3, 4)).astype(np.float32)}
    for name, x in emb.items():
        np.save(tmp_path / f"{name}.npy", x)
    monkeypatch.setattr(embed, "embedding_path", lambda cfg, model, name, role: tmp_path / f"{name}_{role}.npy")
    meta = pd.DataFrame({"store": ["b_archive", "a_archive", "a_archive", "b_archive"], "store_row": [2, 5, 0, 0]})
    torch.manual_seed(0)
    head = Head(np.zeros(4), np.ones(4), hidden=8).eval()
    got = archive_projection(None, meta, head)
    want = project(head, np.stack([emb["b_archive"][2], emb["a_archive"][5], emb["a_archive"][0], emb["b_archive"][0]]))
    assert np.allclose(got, want, atol=1e-6)
