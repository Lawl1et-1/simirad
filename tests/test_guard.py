import numpy as np
import pandas as pd
import pytest

from simirad.guard import (Guard, auroc, best_match_scores, conformal_threshold, guarded_search, index_fingerprint,
                           knn_type_scores)
from simirad.index import SimiIndex


def _unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def _cluster(center, n, spread, rng):
    return _unit(center + spread * rng.normal(size=(n, len(center))))


@pytest.fixture()
def world():
    """Two archives ('a', 'b') of the supported type, plus centres for an unsupported type."""
    rng = np.random.default_rng(0)
    dim = 32
    ca, cb, cood = (_unit(rng.normal(size=dim)) for _ in range(3))
    cb = _unit(ca + cb)  # same kind of image (cos(ca, cb) ~ 0.7, far above the unsupported centre), but distinct
    arch_a, arch_b = _cluster(ca, 200, 0.12, rng), _cluster(cb, 200, 0.12, rng)
    meta = pd.DataFrame({"item_id": [f"a{i}" for i in range(200)] + [f"b{i}" for i in range(200)],
                         "dataset": ["a"] * 200 + ["b"] * 200, "label": ["x"] * 400, "report": [""] * 400,
                         "source": [""] * 400})
    idx = SimiIndex(dim, "flat", model="toy")
    idx.add(np.vstack([arch_a, arch_b]), meta)
    val_a, val_b = _cluster(ca, 300, 0.12, rng), _cluster(cb, 300, 0.12, rng)
    t_a = conformal_threshold(knn_type_scores(idx, val_a, 10), 0.01)[0]
    t_b = conformal_threshold(knn_type_scores(idx, val_b, 10), 0.01)[0]
    guard = Guard(model="toy", alpha=0.01, k=10, type_threshold=min(t_a, t_b),
                  sim_thresholds={"a": conformal_threshold(best_match_scores(idx, val_a, "a"), 0.01)[0],
                                  "b": conformal_threshold(best_match_scores(idx, val_b, "b"), 0.01)[0]},
                  modalities={"a": "chest X-ray", "b": "chest X-ray"}, fingerprint=index_fingerprint(idx))
    return idx, guard, (ca, cb, cood), rng


def test_conformal_threshold_index_and_effective_alpha():
    assert conformal_threshold(np.arange(1, 100), 0.01) == (1.0, 0.01)        # n=99 -> k=1 -> the minimum
    thr, eff = conformal_threshold(np.arange(999)[::-1], 0.01)                # n=999 -> k=10 -> 10th smallest
    assert thr == 9.0 and eff == pytest.approx(0.01)
    thr, eff = conformal_threshold(np.arange(20), 0.01)                       # too few: minimum, larger alpha
    assert thr == 0.0 and eff == pytest.approx(1 / 21)
    with pytest.raises(ValueError):
        conformal_threshold([], 0.01)


def test_conformal_threshold_rejects_at_most_alpha_of_fresh_genuine_scores():
    rng = np.random.default_rng(1)
    rates = []
    for _ in range(40):
        thr, _ = conformal_threshold(rng.normal(size=500), 0.05)
        rates.append(np.mean(rng.normal(size=4000) < thr))
    assert np.mean(rates) <= 0.05 + 0.005


def test_auroc():
    assert auroc([2, 3, 4], [0, 1]) == 1.0
    assert auroc([0, 1], [2, 3]) == 0.0
    assert auroc([1, 1], [1, 1]) == 0.5
    rng = np.random.default_rng(0)
    assert abs(auroc(rng.normal(size=3000), rng.normal(size=3000)) - 0.5) < 0.03


def test_genuine_query_is_answered(world):
    idx, guard, (ca, cb, cood), rng = world
    out = guarded_search(idx, guard, _cluster(ca, 1, 0.12, rng)[0], k=5)
    assert out.status == "ok" and len(out.results) >= 1
    assert (out.results["score"] >= out.results["dataset"].map(guard.sim_threshold)).all()
    assert list(out.results["rank"]) == list(range(1, len(out.results) + 1))
    assert out.type_score >= guard.type_threshold


def test_unsupported_image_type_is_refused(world):
    idx, guard, (ca, cb, cood), rng = world
    out = guarded_search(idx, guard, _cluster(cood, 1, 0.12, rng)[0], k=16)  # e.g. a dermoscopy photo
    assert out.status == "unsupported" and out.results.empty
    assert "Unsupported image type" in out.message and "chest X-ray" in out.message


def test_no_similar_exam_in_the_selected_archive(world):
    idx, guard, (ca, cb, cood), rng = world
    q = _cluster(ca, 1, 0.12, rng)[0]  # a supported image, but only archive 'b' is selected
    out = guarded_search(idx, guard, q, k=5, datasets=["b"])
    assert out.status == "no_match" and out.results.empty
    assert "No similar exam found" in out.message and out.best_score < guard.sim_threshold("b")
    assert guarded_search(idx, guard, q, k=5, labels=["missing"]).status == "no_match"


def test_weaker_matches_are_hidden(world):
    idx, guard, (ca, cb, cood), rng = world
    q = _cluster(ca, 1, 0.12, rng)[0]
    full = idx.search(q, k=40)
    third_best_a = float(full[full["dataset"] == "a"]["score"].iloc[2])
    strict = Guard(**{**guard.__dict__, "sim_thresholds": {"a": third_best_a, "b": 2.0}})  # nothing from b passes
    out = guarded_search(idx, strict, q, k=40)
    assert out.status == "ok" and len(out.results) == 3 and out.dropped == 37
    assert list(out.results["rank"]) == [1, 2, 3] and "hidden" in out.message


def test_guard_file_round_trip_and_stale_index(world, tmp_path):
    idx, guard, (ca, cb, cood), rng = world
    loaded = Guard.load(guard.save(tmp_path / "guard.json"))
    assert loaded == guard and loaded.matches(idx)
    idx.add(_cluster(ca, 1, 0.1, rng), idx.meta.iloc[:1].assign(item_id="new"))
    assert not loaded.matches(idx)                      # archive changed -> calibration no longer valid
    assert guard.sim_threshold("unknown") == max(guard.sim_thresholds.values())  # strictest fallback


def test_diversify_keeps_one_result_per_patient(world):
    idx, guard, (ca, cb, cood), rng = world
    idx.meta["patient_id"] = [f"p{i // 4}" for i in range(len(idx.meta))]  # 4 images per patient
    q = _cluster(ca, 1, 0.12, rng)[0]
    lenient = Guard(**{**guard.__dict__, "sim_thresholds": {"a": -1.0, "b": -1.0}})  # isolate diversification
    plain = guarded_search(idx, lenient, q, k=8)
    div = guarded_search(idx, lenient, q, k=8, diversified=True)
    assert div.status == "ok" and len(div.results) == 8
    assert div.results["patient_id"].nunique() == 8                         # one image per patient
    assert plain.results["patient_id"].nunique() < 8                        # without it, patients repeat
    assert list(div.results["rank"]) == list(range(1, 9)) and "one result per patient" in div.message


def _plain_accounting(idx, guard, q, k, out):
    """Classify each of the k most similar images (plain search) as shown / hidden / left out."""
    plain = idx.search(q, k=k)
    shown = set(out.results["item_id"])
    below = plain["score"].to_numpy() < plain["dataset"].map(guard.sim_threshold).to_numpy()
    hidden = int(below.sum())
    left_out = int(sum(1 for b, it in zip(below, plain["item_id"]) if not b and it not in shown))
    return plain, hidden, left_out, shown


def test_diversified_counts_are_exact(world):
    idx, guard, (ca, cb, cood), rng = world
    idx.meta["patient_id"] = [f"p{i // 4}" for i in range(len(idx.meta))]  # 4 images per patient
    q = _cluster(ca, 1, 0.12, rng)[0]
    lenient = Guard(**{**guard.__dict__, "sim_thresholds": {"a": -1.0, "b": -1.0}})
    out = guarded_search(idx, lenient, q, k=8, diversified=True)
    plain, hidden, left_out, shown = _plain_accounting(idx, lenient, q, 8, out)
    assert hidden == 0 and out.dropped == 0 and left_out > 0
    assert out.left_out == left_out                                    # exact, not an estimate
    assert len(shown & set(plain["item_id"])) + left_out == 8          # every top-8 image accounted for
    assert f"{left_out} of the 8 most similar images" in out.message and "left out" in out.message
    assert "replaced" not in out.message and "continues with the next most similar exams" in out.message


def test_hidden_and_left_out_counted_separately(world):
    idx, guard, (ca, cb, cood), rng = world
    idx.meta["patient_id"] = [f"p{i // 4}" for i in range(len(idx.meta))]
    q = _cluster(ca, 1, 0.12, rng)[0]
    plain = idx.search(q, k=10)
    cut = float(plain["score"].iloc[5])                                 # ranks 7..10 fall below the threshold
    mixed = Guard(**{**guard.__dict__, "sim_thresholds": {"a": cut, "b": cut}})
    out = guarded_search(idx, mixed, q, k=10, diversified=True)
    _, hidden, left_out, shown = _plain_accounting(idx, mixed, q, 10, out)
    assert out.dropped == hidden == 4 and out.left_out == left_out
    assert len(shown) + hidden + left_out == 10                        # nothing below the threshold is shown
    assert "4 of the 10 most similar images are below the similarity threshold" in out.message
    no_div = guarded_search(idx, mixed, q, k=10)
    assert no_div.left_out == 0 and no_div.dropped == 4 and len(no_div.results) == 6
