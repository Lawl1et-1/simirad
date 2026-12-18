import numpy as np
import pandas as pd

from simirad.deploy import dataset_card, public_rows, stage_space, subset_index


def _index():
    from simirad.index import SimiIndex

    rng = np.random.default_rng(0)
    emb = rng.normal(size=(6, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    meta = pd.DataFrame({"item_id": list("abcdef"), "label": "x",
                         "dataset": ["iu_xray", "montgomery", "nih_cxr14", "shenzhen", "kermany", "iu_xray"],
                         "image_path": [f"D:/data/{c}.png" for c in "abcdef"], "store": "s", "store_row": range(6)})
    idx = SimiIndex(8, model="toy")
    idx.add(emb, meta)
    return idx, emb


def test_only_public_sources_are_published_without_local_paths():
    idx, emb = _index()
    rows = public_rows(idx.meta, ["iu_xray", "nih_cxr14", "kermany"])
    assert list(rows) == [0, 2, 4, 5]                                     # NLM TB sets never leave the machine
    pub = subset_index(idx, rows)
    assert list(pub.meta["item_id"]) == ["a", "c", "e", "f"] and len(pub) == 4
    assert not {"image_path", "store", "store_row"} & set(pub.meta.columns)
    np.testing.assert_allclose(pub.index.reconstruct_n(0, 4), emb[rows], atol=1e-6)


def test_space_staging_has_the_app_and_the_package(tmp_path):
    out = stage_space(tmp_path / "space")
    for f in ("app.py", "requirements.txt", "config.yaml", "README.md", "src/simirad/app.py", "src/simirad/i18n.py"):
        assert (out / f).exists(), f
    assert not list(out.rglob("__pycache__"))
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in readme and "app_file: app.py" in readme and "not a medical device" in readme
    assert "torch==2.6.0+cpu" in (out / "requirements.txt").read_text(encoding="utf-8")


def test_dataset_card_states_licences_and_exclusions():
    card = dataset_card({"iu_xray": 6732, "nih_cxr14": 3691, "kermany": 4156}, "guard table")
    assert "14,579" in card and "CC BY-NC-ND 4.0" in card and "CC BY 4.0" in card
    assert "Montgomery and Shenzhen" in card and "not" in card and "guard table" in card
    assert "Not for clinical use" in card
