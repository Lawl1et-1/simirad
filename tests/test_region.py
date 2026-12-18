import json

import numpy as np
from PIL import Image

from simirad.region import GRID, RegionIndex, box_to_cells, cells_to_box, draw_box


def test_box_to_cells_on_a_square_image():
    assert box_to_cells((0, 0, 224, 224), 224, 224) == (0, 6, 0, 6)          # whole image: every cell
    assert box_to_cells((64, 96, 128, 160), 224, 224) == (3, 4, 2, 3)        # centres 112, 144 / 80, 112
    assert box_to_cells((10, 10, 12, 12), 224, 224) == (0, 0, 0, 0)          # tiny box: the cell under it


def test_box_to_cells_follows_the_letterbox_of_a_wide_image():
    # 600 x 300 -> scale 224/600, height 112 centred at rows 56-168 (cells 1.75-5.25): a full-height box
    # only covers cell rows whose centre is inside, 2..4
    assert box_to_cells((0, 0, 600, 300), 600, 300)[:2] == (2, 4)
    r0, r1, c0, c1 = box_to_cells((310, 0, 600, 300), 600, 300)              # right of the midline
    assert (c0, c1) == (4, 6)


def test_cells_to_box_round_trip_and_clipping():
    box = cells_to_box((3, 4, 2, 3), 448, 448)                               # 2x image: 64 px cells
    assert box == (128.0, 192.0, 256.0, 320.0)
    assert box_to_cells(box, 448, 448) == (3, 4, 2, 3)
    x0, y0, x1, y1 = cells_to_box((0, 6, 0, 6), 600, 300)                    # padding rows are clipped away
    assert (x0, y0, x1, y1) == (0.0, 0.0, 600.0, 300.0)


def _features(n, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, GRID * GRID, dim)).astype(np.float32)


def test_region_scores_find_the_matching_region_even_when_shifted():
    cells = _features(50)
    query = _features(1, seed=1)[0]
    patch = query.reshape(GRID, GRID, -1)[2:4, 1:3]                           # the query's region (2x2 cells)
    a = cells[7].reshape(GRID, GRID, -1)
    a[2:4, 1:3] = patch                                                       # image 7: same region, same place
    b = cells[20].reshape(GRID, GRID, -1)
    b[3:5, 2:4] = patch                                                       # image 20: same region, 1 cell off
    c = cells[33].reshape(GRID, GRID, -1)
    c[5:7, 4:6] = patch                                                       # image 33: 3 cells off (too far)
    idx = RegionIndex(cells)
    scores, offsets = idx.scores(query, (2, 3, 1, 2))
    top = list(np.argsort(-scores)[:2])
    assert sorted(top) == [7, 20] and np.isclose(scores[7], 1.0) and np.isclose(scores[20], 1.0)
    assert tuple(offsets[7]) == (0, 0) and tuple(offsets[20]) == (1, 1)
    assert scores[33] < 0.9
    no_shift, _ = idx.scores(query, (2, 3, 1, 2), shift=0)
    assert np.isclose(no_shift[7], 1.0) and no_shift[20] < 0.9
    sub, _ = idx.scores(query, (2, 3, 1, 2), candidates=np.array([20, 33]), chunk=1)   # candidate subset
    np.testing.assert_allclose(sub, scores[[20, 33]], rtol=1e-5)


def test_region_index_load_rejects_a_stale_index(tmp_path, monkeypatch):
    import simirad.guard as guard

    np.save(tmp_path / "regions.npy", _features(3).astype(np.float16))
    (tmp_path / "regions.json").write_text(json.dumps({"grid": GRID, "fingerprint": "abc"}), encoding="utf-8")
    monkeypatch.setattr(guard, "index_fingerprint", lambda index: index)
    assert len(RegionIndex.load(tmp_path, "abc")) == 3
    assert RegionIndex.load(tmp_path, "changed") is None                     # archive changed: rebuild needed
    assert RegionIndex.load(tmp_path / "missing") is None


def test_draw_box_outlines_without_filling():
    img = Image.new("RGB", (100, 80), (10, 10, 10))
    out = np.asarray(draw_box(img, (20, 20, 60, 50), width=2))
    assert tuple(out[20, 30]) == (20, 184, 166) and tuple(out[35, 40]) == (10, 10, 10)   # teal outline
