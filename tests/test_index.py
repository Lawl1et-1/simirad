import numpy as np
import pandas as pd
import pytest

from simirad.index import SimiIndex


@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_round_trip(tmp_path, toy_archive, index_type):
    _, emb, meta = toy_archive
    idx = SimiIndex(emb.shape[1], index_type, M=8, ef_construction=40, ef_search=32, model="toy")
    idx.add(emb, meta)
    idx.save(tmp_path / "idx")
    re = SimiIndex.load(tmp_path / "idx")
    assert len(re) == len(idx) == len(emb)
    assert (re.dim, re.index_type, re.model) == (idx.dim, index_type, "toy")
    pd.testing.assert_frame_equal(re.meta, idx.meta)
    s1, i1 = idx.search_raw(emb, 5)
    s2, i2 = re.search_raw(emb, 5)
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_allclose(s1, s2, atol=1e-6)


def test_add_validates_inputs(toy_archive):
    _, emb, meta = toy_archive
    idx = SimiIndex(emb.shape[1])
    with pytest.raises(ValueError, match="normalized"):
        idx.add(emb * 2, meta)
    with pytest.raises(ValueError, match="metadata"):
        idx.add(emb, meta.iloc[:3])
    with pytest.raises(ValueError):
        idx.add(emb[:, :5], meta)
    with pytest.raises(ValueError):
        SimiIndex(8, "ivf")


def test_load_detects_metadata_mismatch(tmp_path, toy_archive):
    _, emb, meta = toy_archive
    idx = SimiIndex(emb.shape[1])
    idx.add(emb, meta)
    d = idx.save(tmp_path / "idx")
    meta.iloc[:2].to_parquet(d / "metadata.parquet", index=False)
    with pytest.raises(ValueError, match="metadata"):
        SimiIndex.load(d)
