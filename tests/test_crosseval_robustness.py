import numpy as np
import pytest
from PIL import Image

from simirad.crosseval import multi_hot_vocab, pair_metrics
from simirad.robustness import PERTURBATIONS, diversify_ids


def test_pair_metrics_hand_computed_and_skips_queries_without_relevant_items():
    a_emb = np.eye(4, dtype=np.float32)
    a_mh = multi_hot_vocab(["effusion", "no finding", "effusion; nodule", "tuberculosis"])
    q_emb = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]], dtype=np.float32)
    q_mh = multi_hot_vocab(["nodule", "tuberculosis", "pneumonia"])  # 'pneumonia' has no relevant archive item
    pm = pair_metrics(q_emb, q_mh, a_emb, a_mh, k=2)
    assert list(pm["idx"]) == [0, 1]                    # third query dropped (nothing relevant in this archive)
    # query 0 ('nodule'): ranking idx0, then ties idx1, idx2, idx3 -> only idx2 relevant at rank 3 -> AP 1/3
    assert pm["AP"][0] == pytest.approx(1 / 3) and pm["AP"][1] == pytest.approx(1.0)
    assert pm["Pk"][0] == 0.0 and pm["Pk"][1] == 0.5
    assert pm["chance"] == pytest.approx(0.25)


def test_diversify_ids_one_per_patient_and_no_near_duplicates():
    emb = np.eye(6, dtype=np.float32)
    emb[5] = emb[4]                                     # exact duplicate image under another patient id
    groups = np.array(["p1", "p1", "p2", "p3", "p4", "p5"])
    kept = diversify_ids(np.arange(6), groups, emb, k=10)
    assert kept == [0, 2, 3, 4]                         # p1 once; image 5 dropped as a near-duplicate of 4


@pytest.mark.parametrize("name", list(PERTURBATIONS))
def test_perturbations_keep_size_and_mode(name):
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    out = PERTURBATIONS[name](img)
    assert out.size == (224, 224) and out.mode == "RGB"
