import numpy as np
import pytest

from conftest import make_toy_images
from simirad.evaluate import chance_metrics, retrieval_metrics
from simirad.index import SimiIndex


@pytest.fixture()
def toy_index(toy_archive):
    _, emb, meta = toy_archive
    idx = SimiIndex(emb.shape[1], "flat")
    idx.add(emb, meta)
    return idx


def test_self_query_returns_itself_with_score_one(toy_index, toy_archive):
    _, emb, meta = toy_archive
    for i in (0, 7, 15):
        res = toy_index.search(emb[i], k=1)
        assert res.loc[0, "item_id"] == meta.loc[i, "item_id"]
        assert res.loc[0, "score"] == pytest.approx(1.0, abs=1e-5)


def test_flat_search_matches_brute_force(toy_index, toy_archive):
    _, emb, _ = toy_archive
    scores, ids = toy_index.search_raw(emb, 5)
    sims = emb @ emb.T
    expected = np.sort(sims, axis=1)[:, ::-1][:, :5]
    np.testing.assert_allclose(scores, expected, atol=1e-5)
    assert (np.diff(scores, axis=1) <= 1e-6).all()  # sorted by decreasing similarity


def test_new_queries_retrieve_their_own_class(toy_index, toy_encoder):
    images, labels = make_toy_images(n_per_class=2, seed=123)  # unseen noise
    q = toy_encoder.encode(images)
    for qi, label in zip(q, labels):
        res = toy_index.search(qi, k=5)
        assert len(res) == 5
        assert (res["label"] == label).all(), res[["label", "score"]]
        assert list(res["rank"]) == [1, 2, 3, 4, 5]


def test_label_and_dataset_filters(toy_index, toy_archive):
    _, emb, _ = toy_archive
    res = toy_index.search(emb[0], k=4, labels=["blob"])  # query is "vertical"
    assert len(res) == 4 and (res["label"] == "blob").all()
    assert toy_index.search(emb[0], k=3, datasets=["other"]).empty
    assert len(toy_index.search(emb[0], k=50)) == len(emb)  # k is capped at the archive size


def test_hnsw_filtered_search(toy_archive):
    _, emb, meta = toy_archive
    idx = SimiIndex(emb.shape[1], "hnsw", M=8, ef_construction=40, ef_search=32)
    idx.add(emb, meta)
    res = idx.search(emb[0], k=3, labels=["horizontal"])
    assert len(res) == 3 and (res["label"] == "horizontal").all()


def test_exclude_item_ids(toy_index, toy_archive):
    _, emb, meta = toy_archive
    res = toy_index.search(emb[0], k=3, exclude_item_ids={meta.loc[0, "item_id"]})
    assert meta.loc[0, "item_id"] not in set(res["item_id"]) and len(res) == 3


def test_retrieval_metrics_hand_computed():
    # archive: 2 x "a" along e1, 2 x "b" along e2; one query near e1 with label "a"
    archive = np.array([[1, 0], [0.9, 0.436], [0, 1], [0.3, 0.954]], np.float32)
    archive /= np.linalg.norm(archive, axis=1, keepdims=True)
    labels = np.array(["a", "a", "b", "b"])
    q = np.array([[1.0, 0.0]], np.float32)
    # ranking by cosine: idx0 (a, 1.0), idx1 (a, .9), idx3 (b, .3), idx2 (b, 0)
    m = retrieval_metrics(q, np.array(["a"]), archive, labels, ks=(1, 2, 4))
    assert m["P@1"] == pytest.approx(1.0)
    assert m["P@2"] == pytest.approx(1.0)
    assert m["P@4"] == pytest.approx(0.5)
    assert m["mAP"] == pytest.approx(1.0)
    # label "b" query on the same ranking: relevant at ranks 3 and 4 -> AP = (1/3 + 2/4) / 2
    m = retrieval_metrics(q, np.array(["b"]), archive, labels, ks=(1,))
    assert m["P@1"] == 0.0
    assert m["mAP"] == pytest.approx((1 / 3 + 2 / 4) / 2)


def test_chance_metrics():
    m = chance_metrics(["a", "b"], ["a", "a", "a", "b"], ks=(1,))
    assert m["P@1"] == pytest.approx((0.75 + 0.25) / 2)


def test_relaxed_multilabel_relevance():
    from simirad.evaluate import multi_hot

    mh = multi_hot(["effusion + mass", "mass", "no finding", "effusion"])
    assert mh.shape == (4, 3)  # effusion, mass, no finding
    archive = np.eye(4, dtype=np.float32)
    a_labels = np.array(["mass", "no finding", "effusion + nodule", "nodule"])
    q = archive[[0]]  # ranking: idx0, then ties (stable order) idx1, idx2, idx3
    q_label = np.array(["effusion + mass"])
    exact = retrieval_metrics(q, q_label, archive, a_labels, ks=(1, 4))
    relaxed = retrieval_metrics(q, q_label, archive, a_labels, ks=(1, 4), relevance="overlap")
    assert exact["P@1"] == 0.0 and exact["mAP"] == 0.0
    # relevant under overlap: idx0 (mass) and idx2 (effusion) at ranks 1 and 3 -> AP = (1 + 2/3) / 2
    assert relaxed["P@1"] == 1.0
    assert relaxed["P@4"] == pytest.approx(0.5)
    assert relaxed["mAP"] == pytest.approx((1 + 2 / 3) / 2)
    # 'no finding' matches only 'no finding'
    nf = retrieval_metrics(archive[[1]], np.array(["no finding"]), archive, a_labels, ks=(1,), relevance="overlap")
    assert nf["P@1"] == 1.0 and nf["mAP"] == 1.0
    assert chance_metrics(q_label, a_labels, ks=(1,), relevance="overlap")["P@1"] == pytest.approx(0.5)


def test_paired_bootstrap():
    from simirad.evaluate import paired_bootstrap

    a, b = np.full(200, 0.8), np.full(200, 0.5)
    mean, lo, hi = paired_bootstrap(a, b)
    assert mean == pytest.approx(0.3) and lo == pytest.approx(0.3) and hi == pytest.approx(0.3)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 500)
    mean, lo, hi = paired_bootstrap(noise, np.zeros(500))
    assert lo < 0 < hi  # pure noise: the CI covers 0


def test_cluster_bootstrap_widens_ci_for_correlated_queries():
    from simirad.crosseval import cluster_bootstrap

    rng = np.random.default_rng(0)
    patient_effect = np.repeat(rng.normal(0, 1, 20), 50)            # 20 patients x 50 near-identical images
    d = patient_effect + rng.normal(0, 0.1, 1000)
    _, lo_i, hi_i = cluster_bootstrap(d, np.zeros(1000), np.arange(1000))           # treats images as independent
    _, lo_c, hi_c = cluster_bootstrap(d, np.zeros(1000), np.repeat(np.arange(20), 50))
    assert (hi_c - lo_c) > 4 * (hi_i - lo_i)
