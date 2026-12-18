import numpy as np
import pandas as pd
from PIL import Image

from simirad.app import render_cards


def _rows():
    return pd.DataFrame([
        {"rank": 1, "score": 0.91234, "dataset": "iu_xray", "label": "abnormal", "study_id": "CXR12",
         "indication": "Cough", "comparison": "None.", "findings": "Mild cardiomegaly <script>alert(1)</script>",
         "impression": "Cardiomegaly & small effusion.", "mesh": "Cardiomegaly/mild", "report": "x"},
        {"rank": 2, "score": 0.8, "dataset": "pneumoniamnist", "label": "pneumonia", "study_id": "",
         "indication": "", "comparison": "", "findings": "", "impression": "", "mesh": "", "report": ""},
        {"rank": 3, "score": 0.7, "dataset": "local", "label": "nodule", "study_id": "", "indication": "",
         "comparison": "", "findings": "", "impression": "", "mesh": "", "report": "Line one\nLine <two>"},
    ])


def test_cards_show_report_next_to_image_and_escape_text():
    imgs = [Image.fromarray(np.zeros((40, 30), np.uint8))] * 3
    html = render_cards(_rows(), imgs)
    assert html.count("<img src='data:image/jpeg;base64,") == 3
    assert "<script>" not in html and "&lt;script&gt;" in html          # report text is escaped
    assert "Cardiomegaly &amp; small effusion." in html
    assert "<b>Findings:</b>" in html and "<b>Impression:</b>" in html and "<b>Indication:</b>" in html
    assert "a different patient" in html                                  # never confused with the query
    assert "study CXR12" in html and "0.912" in html and "IU X-Ray" in html
    assert "No report in this source" in html                             # MedMNIST row: label only
    assert html.index("Report of this archived exam") < html.index("sr-labels")  # report first, then labels
    assert "Line one<br>Line &lt;two&gt;" in html                         # generic free-text report
    assert "MeSH: Cardiomegaly/mild" in html
    assert "alt='Retrieved exam 1, chest X-ray, IU X-Ray (Open-i)" in html  # descriptive alt text
    assert "opacity" not in html                                          # muted text via theme colours, not opacity


def test_respond_answers_refuses_and_reports(tmp_path):
    from conftest import make_toy_images

    import simirad  # noqa: F401
    from simirad.app import SimiRadService, respond
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.guard import Guard, best_match_scores, conformal_threshold, index_fingerprint, knn_type_scores
    from simirad.index import SimiIndex

    enc = ToyEncoder(size=16)
    images, labels = make_toy_images(n_per_class=30, size=32, seed=0)
    paths = []
    for i, im in enumerate(images):
        paths.append(str(tmp_path / f"{i}.png"))
        Image.fromarray(im).save(paths[-1])
    meta = pd.DataFrame({"item_id": [f"t{i}" for i in range(len(images))], "dataset": "iu_xray", "label": labels,
                         "report": "r", "source": "", "findings": "Clear lungs.", "impression": "Normal.",
                         "image_path": paths, "store": "", "store_row": 0})
    idx = SimiIndex(enc.dim, model="toy")
    idx.add(enc.encode(images), meta)
    val = enc.encode(make_toy_images(n_per_class=40, size=32, seed=7)[0])
    guard = Guard(model="toy", alpha=0.01, k=5,
                  type_threshold=conformal_threshold(knn_type_scores(idx, val, 5), 0.01)[0],
                  sim_thresholds={"iu_xray": conformal_threshold(best_match_scores(idx, val, "iu_xray"), 0.01)[0]},
                  modalities={"iu_xray": "chest X-ray"}, fingerprint=index_fingerprint(idx))
    service = SimiRadService(load_config(), idx, enc, guard)
    service.image_size = 32

    query = Image.fromarray(make_toy_images(n_per_class=1, size=32, seed=99)[0][0])
    summary, cards, gallery, table = respond(service, query, 5, ["iu_xray"], [])
    assert summary.startswith("**Top-") and "Clear lungs." in cards and len(gallery) == len(table) >= 1

    summary, cards, gallery, table = respond(service, query, 3, ["iu_xray"], [], heatmaps=True)
    assert cards.count("with similarity heatmap") == 2 * len(table) == 6  # each card: exam + query, with heatmaps
    assert "not a finding" in cards and cards.count("<img") == 2 * len(table)

    noise = Image.fromarray(np.random.default_rng(5).integers(0, 256, (32, 32), dtype=np.uint8))
    summary, cards, gallery, table = respond(service, noise, 16, ["iu_xray"], [])
    assert "Unsupported image type" in summary and cards == "" and gallery == [] and table.empty


def test_reports_first_keeps_similarity_order_within_groups():
    from simirad.app import reports_first_order

    res = _rows().iloc[[1, 0, 2]].reset_index(drop=True)   # ranks 2 (no report), 1 (report), 3 (free text)
    out, changed = reports_first_order(res)
    assert changed and list(out["rank"]) == [1, 3, 2]       # reports first; ranks are kept, not renumbered
    same, changed = reports_first_order(out)
    assert not changed and list(same["rank"]) == [1, 3, 2]


def test_english_ui_middleware_pins_browser_language():
    import asyncio

    from simirad.app import LOCALE_PIN, EnglishUI

    async def page(scope, receive, send):
        ctype = b"text/html; charset=utf-8" if scope["path"] == "/" else b"application/json"
        body = b"<html><head><title>x</title></head></html>" if scope["path"] == "/" else b'{"a": "<head>"}'
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", ctype), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body[:10], "more_body": True})
        await send({"type": "http.response.body", "body": body[10:]})

    def get(path):
        sent = []

        async def send(m):
            sent.append(m)

        async def receive():
            return {"type": "http.request"}

        asyncio.run(EnglishUI(page)({"type": "http", "method": "GET", "path": path}, receive, send))
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        length = dict(sent[0]["headers"])[b"content-length"]
        return body, int(length)

    html, n = get("/")
    assert html.startswith(b"<html><head>" + LOCALE_PIN) and n == len(html)   # pinned before any other script
    other, n = get("/config")
    assert other == b'{"a": "<head>"}' and n == len(other)                  # non-HTML responses untouched


def test_region_mode_ranks_by_the_boxed_region(tmp_path, monkeypatch):
    from conftest import make_toy_images

    import simirad.app as app
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.index import SimiIndex
    from simirad.region import GRID, RegionIndex

    enc = ToyEncoder(size=16)
    images, labels = make_toy_images(n_per_class=10, size=32, seed=0)
    paths = [str(tmp_path / f"{i}.png") for i in range(len(images))]
    for im, path in zip(images, paths):
        Image.fromarray(im).save(path)
    meta = pd.DataFrame({"item_id": [f"t{i}" for i in range(len(images))], "dataset": "iu_xray", "label": labels,
                         "report": "", "source": "", "image_path": paths, "store": "", "store_row": 0})
    idx = SimiIndex(enc.dim, model="toy")
    idx.add(enc.encode(images), meta)
    service = app.SimiRadService(load_config(), idx, enc, guard=None)
    service.image_size = 32
    cells = np.random.default_rng(0).normal(size=(len(idx), GRID * GRID, 8)).astype(np.float32)
    service.regions = RegionIndex(cells)
    target = 17
    monkeypatch.setattr(app, "cell_features", lambda encoder, imgs, grid=GRID: cells[[target]])
    query = Image.fromarray(images[3])
    view = app.search_view(service, query, 3, ["iu_xray"], box=(0, 0, 16, 16), diversified=False)
    assert view.mode == "region" and view.score_label == "region similarity"
    assert int(view.results.iloc[0]["index_id"]) == target and np.isclose(view.results.iloc[0]["score"], 1.0)
    assert "Region search" in view.summary and "not calibrated" in view.summary
    summary, cards, _, _ = app.view_outputs(service, view, heatmaps=True)   # heatmaps: whole-image only
    assert "region similarity 1.000" in cards and "matched region is outlined" in summary
    whole = app.search_view(service, query, 3, ["iu_xray"])                 # no box: image search
    assert whole.mode == "image" and int(whole.results.iloc[0]["index_id"]) == 3


def test_text_and_combined_modes(tmp_path):
    from conftest import make_toy_images

    import simirad.app as app
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.index import SimiIndex

    enc = ToyEncoder(size=16)
    images, labels = make_toy_images(n_per_class=10, size=32, seed=0)
    paths = [str(tmp_path / f"{i}.png") for i in range(len(images))]
    for im, path in zip(images, paths):
        Image.fromarray(im).save(path)
    meta = pd.DataFrame({"item_id": [f"t{i}" for i in range(len(images))], "dataset": "iu_xray", "label": labels,
                         "report": "", "source": "", "image_path": paths, "store": "", "store_row": 0})
    idx = SimiIndex(enc.dim, model="toy")
    emb = enc.encode(images)
    idx.add(emb, meta)
    service = app.SimiRadService(load_config(), idx, enc, guard=None)
    service.image_size = 32

    class FakeText:
        def encode(self, texts):
            return emb[[25]]                       # the text "means" archive image 25 (a blob)

    service.text_encoder, service.text_note, service.text_short = FakeText(), "Experimental, weak.", "Weak."
    view = app.search_view(service, None, 3, text="a blob", diversified=False)
    assert view.mode == "text" and view.score_label == "text match"
    assert int(view.results.iloc[0]["index_id"]) == 25 and "not calibrated" in view.summary
    assert "Weak." in view.summary and "\u201ca blob\u201d" in view.summary
    stripes = Image.fromarray(images[2])           # a vertical-stripes image + the blob text
    image_only = app.search_view(service, stripes, 5, diversified=False)
    both = app.search_view(service, stripes, 5, text="a blob", weight=0.7, diversified=False)
    assert both.mode == "combined" and both.score_label == "combined score"
    assert (both.results["label"] == "blob").sum() > (image_only.results["label"] == "blob").sum()
    service.text_encoder = None                    # no text tower (e.g. ResNet50): text is ignored
    assert app.search_view(service, stripes, 3, text="a blob").mode == "image"


def test_ui_wiring_examples_load_the_query_and_the_picker_takes_clicks(tmp_path):
    """Regression: the example strip and the region picker each have their own select handler."""
    import simirad.app as app
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.index import SimiIndex
    from simirad.region import GRID, RegionIndex

    from conftest import make_toy_images

    enc = ToyEncoder(size=8)
    idx = SimiIndex(enc.dim, model="toy")
    imgs = make_toy_images(n_per_class=1, size=16, seed=0)[0]
    idx.add(enc.encode(imgs), pd.DataFrame({"item_id": ["a", "b", "c"], "dataset": "iu_xray", "label": "x",
                                            "finding_labels": "no finding", "institution": "", "store": "",
                                            "store_row": 0}))
    service = app.SimiRadService(load_config(), idx, enc, guard=None)
    service.regions = RegionIndex(np.zeros((3, GRID * GRID, 4), np.float32))
    ex = tmp_path / "ex.png"
    Image.fromarray(imgs[0]).save(ex)
    demo = app.build_ui(service, 5, [(str(ex), "Example")])
    comps = {c["id"]: c for c in demo.config["components"]}
    by_elem = {c["props"].get("elem_id"): i for i, c in comps.items() if c.get("props", {}).get("elem_id")}
    query_id = next(i for i, c in comps.items() if c["props"].get("label") == "Query image (PNG or JPG)")
    selects = {d["targets"][0][0]: d for d in demo.config["dependencies"] if d["targets"][0][1] == "select"}
    assert query_id in selects[by_elem["sr-examples"]]["outputs"]        # picking an example loads the query
    assert by_elem["sr-picker"] in selects[by_elem["sr-picker"]]["outputs"]   # corner clicks redraw the picker
    picker_selects = [d for d in demo.config["dependencies"] if tuple(d["targets"][0]) == (by_elem["sr-picker"], "select")]
    assert len(picker_selects) == 1                                           # no second handler on the picker
