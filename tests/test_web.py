"""Browser demo helpers (web.py, webtest.py): what can be checked without a browser or the archive."""

import io
import json
import re
import shutil
import urllib.request

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from simirad.region import RegionIndex
from simirad.web import (WEB_STRINGS, compressed_region_scores, quantize_int8, text_tables, ui_data)
from simirad.webtest import StaticServer, png_bytes, python_view


def test_png_writer_round_trips_through_pillow():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 256, (37, 29), dtype=np.uint8)
    for depth in (1, 2, 4):
        v = g >> (8 - depth)
        for interlace in (False, True):
            im = Image.open(io.BytesIO(png_bytes(v, 0, depth, interlace)))
            got = np.asarray(im.convert("L"), dtype=np.int64)
            scale = 255 // ((1 << depth) - 1)
            assert np.array_equal(got, v.astype(np.int64) * scale), (depth, interlace)
    rgb = rng.integers(0, 256, (21, 19, 3), dtype=np.uint8)
    im = Image.open(io.BytesIO(png_bytes(rgb, 2, 8, interlace=True)))
    assert np.array_equal(np.asarray(im.convert("RGB")), rgb)


def test_python_view_matches_gradio_conversions():
    a16 = np.array([[0, 100, 255, 256, 4095]], dtype=np.uint16)
    im = python_view(png_bytes(a16, 0, 16))
    assert np.asarray(im)[0, :, 0].tolist() == [0, 100, 255, 255, 255]          # Pillow clips 16-bit grey
    rgb16 = np.array([[[0x1234, 0xFF00, 0x00FF]]], dtype=np.uint16)
    assert np.asarray(python_view(png_bytes(rgb16, 2, 16)))[0, 0].tolist() == [0x12, 0xFF, 0x00]   # high byte


def test_compressed_scores_equal_full_scores_without_compression():
    rng = np.random.default_rng(1)
    cells = rng.normal(size=(40, 49, 16)).astype(np.float32) + 2.0
    q = rng.normal(size=(49, 16)).astype(np.float32) + 2.0
    box = (2, 3, 1, 4)
    full, _ = RegionIndex(cells).scores(q, box)
    r0, r1, c0, c1 = box
    qv = q.reshape(7, 7, -1)[r0:r1 + 1, c0:c1 + 1].mean((0, 1))
    qv /= np.linalg.norm(qv)
    same = compressed_region_scores(cells, None, qv, box)        # identity "basis", no quantization
    assert np.allclose(same, full, atol=1e-5)
    zq, scale = quantize_int8(cells)
    approx = compressed_region_scores(zq, scale, qv, box)
    assert np.abs(approx - full).max() < 2e-3


def test_text_tables_have_what_the_tokenizer_needs():
    t = text_tables()
    assert {"space", "ligatures", "width", "control", "c1", "ftfy_entities", "html5", "invalid_charrefs",
            "invalid_codepoints"} <= set(t)
    assert 32 in t["space"] and 0x1C in t["space"] and 0x200B not in t["space"]    # Python's str.split set
    assert t["ftfy_entities"]["&EACUTE;"] == "\u00c9" and t["html5"]["amp;"] == "&"
    assert t["c1"][str(0x80)] == "\u20ac"


def test_web_strings_exist_in_both_languages_with_the_same_placeholders():
    data = ui_data()
    assert len(data["turbo"]) == 256
    for key, entry in WEB_STRINGS.items():
        assert entry["en"] and entry["fr"], key
        ph = lambda s: sorted(re.findall(r"\{(\w+)", s))  # noqa: E731
        assert ph(entry["en"]) == ph(entry["fr"]), key
    assert set(WEB_STRINGS) <= set(data["strings"])


def test_static_server_types_and_cors(tmp_path):
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "app.js").write_text("export const x = 1;", encoding="utf-8")
    (tmp_path / "m.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
    with StaticServer({"": tmp_path}) as srv:
        with urllib.request.urlopen(srv.url + "/demo/app.js") as r:
            assert r.headers["Content-Type"].startswith("text/javascript")
            assert r.headers["Access-Control-Allow-Origin"] == "*"
        with urllib.request.urlopen(srv.url + "/m.json") as r:
            assert json.loads(r.read()) == {"a": 1}


def test_teal_accent_in_the_python_app():
    from simirad.app import THEME
    from simirad.region import draw_box

    assert THEME.primary_500 == "#14b8a6"                       # Gradio's teal-500
    img = draw_box(Image.new("RGB", (64, 64)), (8, 8, 56, 56))
    assert img.getpixel((8, 30)) == (20, 184, 166)


@pytest.mark.parametrize("name", ["decode.js", "preprocess.js", "tokenizer.js", "engine.js", "app.js", "worker.js"])
def test_demo_modules_exist(name):
    from simirad.webtest import DOCS

    src = (DOCS / "demo" / name).read_text(encoding="utf-8")
    assert "eval(" not in src and "innerHTML = location" not in src


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_keyword_search_matches_python():
    """docs/demo/keyword.js (run in Node) finds, ranks and counts exactly what keyword.py does."""
    from simirad.web import keyword_cases, keyword_data, keyword_parity

    rows = [  # dataset, label, mesh, findings, impression, view
        ("iu_xray", "x", "Pleural Effusion/right", "Small right pleural effusion.", "Mild cardiomegaly.", "frontal"),
        ("iu_xray", "x", "normal", "No effusion. No pneumonia.", "Normal chest.", "lateral"),
        ("iu_xray", "x", "Opacity/lung", "Blunting which could represent a small effusion.", "", "frontal"),
        ("iu_xray", "x", "Cardiomegaly/borderline", "😀 Heart size borderline enlarged. Pneumonia is likely.", "", "frontal"),
        ("nih_cxr14", "Effusion|Cardiomegaly", "", "", "", "frontal"),
        ("nih_cxr14", "Effusion|Pneumothorax", "", "", "", "frontal"),
        ("nih_cxr14", "No Finding", "", "", "", "frontal"),
        ("kermany", "viral pneumonia", "", "", "", ""),
        ("kermany", "bacterial pneumonia", "", "", "", ""),
        ("kermany", "normal", "", "", "", ""),
    ]
    meta = pd.DataFrame([{"dataset": d, "label": lab, "mesh": m, "findings": f, "impression": i, "indication": "",
                          "report": "", "view": v} for d, lab, m, f, i, v in rows])
    data = keyword_data(meta)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(meta), 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    assert keyword_parity(data, meta, keyword_cases(meta, emb, n_image=4)) == []
    # report offsets count UTF-16 units, as JavaScript slices the text it receives
    [(row, [item])] = [r for r in data["evidence"]["pneumonia"] if r[0] == 3]
    kind, status, fld, a, b, s, e = item
    units = meta.loc[3, data["fields"][fld]].encode("utf-16-le")
    clause = units[2 * a:2 * b].decode("utf-16-le")
    assert (kind, status, clause) == (2, 1, "Pneumonia is likely")
    assert clause.encode("utf-16-le")[2 * s:2 * e].decode("utf-16-le") == "Pneumonia"
