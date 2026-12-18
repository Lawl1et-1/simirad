import numpy as np
from PIL import Image

from simirad.data import letterbox
from simirad.embed import ToyEncoder
from simirad.explain import Geometry, SimilarityExplainer, deletion_check, heat_to_image, mask_cells, overlay


def _scene(squares, size=56, cell=8):
    """Grey square image with bright squares in the given (row, col) cells of a 7 x 7 grid."""
    arr = np.full((size, size), 100, np.uint8)
    for r, c in squares:
        arr[r * cell + 1:(r + 1) * cell - 1, c * cell + 1:(c + 1) * cell - 1] = 255
    return Image.fromarray(arr).convert("RGB")


def test_geometry_matches_letterbox():
    img = Image.new("L", (300, 200), 255)
    box = np.argwhere(np.asarray(letterbox(img, 32).convert("L")) > 0)
    g = Geometry.of(300, 200, 32)
    assert (box[:, 0].min(), box[:, 1].min()) == (g.oy, g.ox)
    assert (box[:, 0].max() + 1 - g.oy, box[:, 1].max() + 1 - g.ox) == (g.nh, g.nw)


def test_mask_cells_fills_only_the_given_cells():
    img = _scene([(1, 1)])
    out = np.asarray(mask_cells(img, [8], 7))            # cell 8 = row 1, col 1
    fill = np.asarray(img).reshape(-1, 3).mean(0).astype(np.uint8)
    assert (out[8:16, 8:16] == fill).all()
    assert (out[:8] == np.asarray(img)[:8]).all() and (out[16:] == np.asarray(img)[16:]).all()


def test_occlusion_map_points_at_what_the_images_share():
    enc = ToyEncoder(size=28)
    query, result = _scene([(1, 1), (5, 5)]), _scene([(1, 1)])   # only the (1, 1) square is shared
    q_maps, r_maps, scores = SimilarityExplainer(enc).explain(query, [result])
    assert q_maps.shape == r_maps.shape == (1, 7, 7) and 0.0 <= q_maps.min() and q_maps.max() == 1.0
    assert np.unravel_index(q_maps[0].argmax(), (7, 7)) == (1, 1)   # hiding the shared square costs the most
    assert q_maps[0, 5, 5] == 0.0                                   # hiding the extra square raises similarity
    assert np.unravel_index(r_maps[0].argmax(), (7, 7)) == (1, 1)
    np.testing.assert_allclose(scores, enc.encode([result]) @ enc.encode([query])[0], atol=1e-6)


def test_heatmap_drops_letterbox_padding_and_overlay_keeps_cold_pixels():
    cam = np.zeros((7, 7), np.float32)
    assert heat_to_image(np.ones((7, 7)), 300, 200, 224).shape == (200, 300)
    pad = cam.copy()
    pad[6, 6] = 1.0                    # a 300 x 200 image fills letterbox rows 37-186: row 6 (192-224) is padding
    assert heat_to_image(pad, 300, 200, 224).max() < 0.35            # only interpolation spill-over remains
    cam[3, 6] = 1.0                    # rows 96-128, right edge: centre maps to display (y ~ 101, x ~ 279)
    heat = heat_to_image(cam, 300, 200, 224)
    assert heat[101, 279] > 0.9 and heat[:60, :150].max() == 0.0
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8))
    out = np.asarray(overlay(img, cam))
    assert out.shape == (200, 300, 3) and (out[:60, :150] == np.asarray(img)[:60, :150]).all()


def test_deletion_check_reports_heatmap_vs_random():
    enc = ToyEncoder(size=28)
    pairs = [(_scene([(1, 1), (5, 5)]), _scene([(1, 1)])), (_scene([(2, 4), (6, 0)]), _scene([(2, 4)]))]
    res = deletion_check(SimilarityExplainer(enc), pairs, fraction=0.05, check_grid=7)
    assert res["pairs"] == 2 and res["masked_cells"] == 2
    assert res["drop_heatmap"] > res["drop_random"] and res["heatmap_beats_random"] == 1.0
