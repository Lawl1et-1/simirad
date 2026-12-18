import numpy as np
import pandas as pd

from simirad.textsearch import (NORMAL_PROMPT, average_precision, fuse, precision_at, prompt_for, quality_note,
                                steering_table, text_to_image_table)


def test_prompt_wraps_bare_findings_only():
    assert prompt_for("pleural effusion") == "a chest X-ray showing pleural effusion"
    assert prompt_for("No finding") == NORMAL_PROMPT
    assert prompt_for("chest x-ray with large effusion") == "chest x-ray with large effusion"     # already a caption
    assert prompt_for("small left apical pneumothorax after line placement") == \
        "small left apical pneumothorax after line placement"                                     # long text as typed


def test_fuse_is_scale_free():
    img, txt = np.array([0.90, 0.95, 0.99]), np.array([0.35, 0.30, 0.25])
    assert np.argmax(fuse(img, txt, 0.0)) == 2 and np.argmax(fuse(img, txt, 1.0)) == 0
    np.testing.assert_allclose(fuse(img, txt, 0.3), fuse(img * 10 + 3, txt * 0.1 - 1, 0.3), atol=1e-5)


def test_average_precision_and_precision_at():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert average_precision(scores, [1, 0, 1, 0]) == (1 + 2 / 3) / 2
    assert np.isnan(average_precision(scores, [0, 0, 0, 0]))
    assert precision_at(scores, [1, 0, 1, 0], k=2) == 0.5


def _toy_val(n=60, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    t_eff = np.eye(dim)[0]
    emb = rng.normal(size=(n, dim)) * 0.3
    labels = np.where(np.arange(n) % 3 == 0, "effusion", "no finding")
    emb[labels == "effusion"] += t_eff                              # effusion images point to the text vector
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    meta = pd.DataFrame({"finding_labels": labels, "dataset": np.where(np.arange(n) < n // 2, "a", "b")})
    return emb.astype(np.float32), meta, {"effusion": t_eff.astype(np.float32),
                                          "no finding": -t_eff.astype(np.float32)}


def test_text_to_image_and_steering_tables():
    emb, meta, texts = _toy_val()
    t2i = text_to_image_table(emb, meta, texts).set_index("finding")
    assert t2i.loc["effusion", "AP"] > 0.9 > t2i.loc["effusion", "chance"]
    assert t2i.loc["effusion", "sources"] == "a, b"                 # both sources have >= 5 of each
    steer = steering_table(emb, meta, emb, meta, texts).set_index("finding")
    assert "no finding" not in steer.index                          # steering is for findings only
    assert steer.loc["effusion", "P@10 image + text"] >= steer.loc["effusion", "P@10 image"]


def test_quality_note_says_weak_when_the_lift_is_small(tmp_path):
    rows = pd.DataFrame({"table": "text", "finding": ["a", "b"], "AP within source": [0.20, 0.30],
                         "chance within source": [0.15, 0.25]})
    rows.to_csv(tmp_path / "t.csv", index=False)
    note = quality_note(tmp_path / "t.csv")
    assert "weak" in note and "2 of 2" in note
    assert quality_note(tmp_path / "t.csv", short=True).startswith("Text search is weak on validation images")
    assert "not been evaluated" in quality_note(tmp_path / "missing.csv")
