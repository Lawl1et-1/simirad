import io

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

    from simirad.app import LOCALE_PIN, PageSetup, page_script

    async def page(scope, receive, send):
        ctype = b"text/html; charset=utf-8" if scope["path"] == "/" else b"application/json"
        body = b"<html><head><title>x</title></head></html>" if scope["path"] == "/" else b'{"a": "<head>"}'
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", ctype), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body[:10], "more_body": True})
        await send({"type": "http.response.body", "body": body[10:]})

    def get(path, query=b""):
        sent = []

        async def send(m):
            sent.append(m)

        async def receive():
            return {"type": "http.request"}

        asyncio.run(PageSetup(page)({"type": "http", "method": "GET", "path": path, "query_string": query},
                                    receive, send))
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        length = dict(sent[0]["headers"])[b"content-length"]
        return body, int(length)

    html, n = get("/")
    assert html.startswith(b"<html><head>" + LOCALE_PIN) and n == len(html)   # pinned before any other script
    other, n = get("/config")
    assert other == b'{"a": "<head>"}' and n == len(other)                  # non-HTML responses untouched
    fr, n = get("/", b"lang=fr&__theme=dark")
    assert fr.startswith(b"<html><head>" + page_script("fr")) and n == len(fr)
    assert b"'fr-FR'" in page_script("fr") and b"data-lang','fr'" in page_script("fr")
    assert page_script("xx") == LOCALE_PIN                                  # unknown language: English
    assert b"simirad:theme" in LOCALE_PIN and b"lawl1et-1.github.io" in LOCALE_PIN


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
    view = app.search_view(service, None, 3, text="a blob", diversified=False, use_model=True)
    assert view.mode == "text" and view.score_label == "text match"
    assert int(view.results.iloc[0]["index_id"]) == 25 and "not calibrated" in view.summary
    assert "Weak." in view.summary and "\u201ca blob\u201d" in view.summary
    stripes = Image.fromarray(images[2])           # a vertical-stripes image + the blob text
    image_only = app.search_view(service, stripes, 5, diversified=False)
    both = app.search_view(service, stripes, 5, text="a blob", weight=0.7, diversified=False, use_model=True)
    assert both.mode == "combined" and both.score_label == "combined score"
    assert (both.results["label"] == "blob").sum() > (image_only.results["label"] == "blob").sum()
    keyword = app.search_view(service, stripes, 3, text="a blob")    # default: keyword search, no model
    assert keyword.mode == "keyword_image" and "No finding recognised" in keyword.summary
    assert "model-based text search" in keyword.summary              # offered when the text tower exists
    service.text_encoder = None                    # no text tower (e.g. ResNet50): the model option is not offered
    v = app.search_view(service, stripes, 3, text="a blob", use_model=True)
    assert v.mode == "keyword_image" and "model-based" not in v.summary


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
    query_id = by_elem["sr-query"]
    selects = {d["targets"][0][0]: d for d in demo.config["dependencies"] if d["targets"][0][1] == "select"}
    assert query_id in selects[by_elem["sr-examples"]]["outputs"]        # picking an example loads the query
    assert by_elem["sr-picker"] in selects[by_elem["sr-picker"]]["outputs"]   # corner clicks redraw the picker
    picker_selects = [d for d in demo.config["dependencies"] if tuple(d["targets"][0]) == (by_elem["sr-picker"], "select")]
    assert len(picker_selects) == 1                                           # no second handler on the picker


def test_cards_and_messages_in_french():
    from simirad.app import render_cards

    imgs = [Image.fromarray(np.zeros((40, 30), np.uint8))] * 3
    rows = _rows().assign(finding_labels=["effusion; mass", "", ""], view=["frontal", "", ""])
    html = render_cards(rows, imgs, lang="fr")
    assert "Pas de compte rendu dans cette source" in html and "<b>Constatations:</b>" in html
    assert "Anomalies : épanchement pleural; masse" in html and "vue de face" in html
    assert "alt='Examen retrouvé 1, radiographie thoracique de face, IU X-Ray (Open-i)" in html
    assert "Mild cardiomegaly" in html and "similarité 0,912" in html     # reports stay as written; decimal comma


def test_every_string_exists_in_both_languages_with_the_same_placeholders():
    import string

    from simirad.i18n import LANGS, STRINGS

    fields = lambda t: sorted(f for _, f, _, _ in string.Formatter().parse(t) if f)  # noqa: E731
    for key, entry in STRINGS.items():
        assert set(entry) == set(LANGS), key
        assert all(entry[lang].strip() for lang in LANGS), key
        assert fields(entry["en"]) == fields(entry["fr"]), key


def test_guard_answers_in_french(tmp_path):
    from conftest import make_toy_images

    import simirad  # noqa: F401
    from simirad.app import SimiRadService, respond
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.guard import Guard, best_match_scores, conformal_threshold, index_fingerprint, knn_type_scores
    from simirad.index import SimiIndex

    enc = ToyEncoder(size=16)
    images, labels = make_toy_images(n_per_class=30, size=32, seed=0)
    meta = pd.DataFrame({"item_id": [f"t{i}" for i in range(len(images))], "dataset": "iu_xray", "label": labels,
                         "report": "", "store": "", "store_row": 0})
    idx = SimiIndex(enc.dim, model="toy")
    idx.add(enc.encode(images), meta)
    val = enc.encode(make_toy_images(n_per_class=40, size=32, seed=7)[0])
    guard = Guard(model="toy", alpha=0.01, k=5,
                  type_threshold=conformal_threshold(knn_type_scores(idx, val, 5), 0.01)[0],
                  sim_thresholds={"iu_xray": conformal_threshold(best_match_scores(idx, val, "iu_xray"), 0.01)[0]},
                  modalities={"iu_xray": "chest X-ray"}, fingerprint=index_fingerprint(idx))
    service = SimiRadService(load_config(), idx, enc, guard)
    service.image_size = 32
    noise = Image.fromarray(np.random.default_rng(5).integers(0, 256, (32, 32), dtype=np.uint8))
    summary, cards, _, _ = respond(service, noise, 5, ["iu_xray"], [], lang="fr")
    assert summary.startswith("**Type d'image non pris en charge.**") and "radiographie thoracique" in summary
    assert "Garde-fou" in service.describe("fr") and "Établissement" in service.describe("fr")


def test_hosted_bundle_loads_without_dataset_files(tmp_path, monkeypatch):
    """The online demo reads everything from the bundle: index, guard, display JPEGs, examples."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    from conftest import make_toy_images

    import simirad.app as app
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.guard import Guard, index_fingerprint
    from simirad.index import SimiIndex

    enc = ToyEncoder(size=16)
    monkeypatch.setattr(app, "get_encoder", lambda model, cfg: enc)
    images, labels = make_toy_images(n_per_class=4, size=32, seed=0)
    idx = SimiIndex(enc.dim, model="toy")
    idx.add(enc.encode(images), pd.DataFrame({"item_id": [f"t{i}" for i in range(len(images))], "dataset": "iu_xray",
                                              "label": labels, "report": ""}))
    d = tmp_path / "index"
    idx.save(d)
    Guard(model="toy", alpha=0.01, k=3, type_threshold=-1.0, sim_thresholds={"iu_xray": -1.0},
          modalities={"iu_xray": "chest X-ray"}, fingerprint=index_fingerprint(idx)).save(d / "guard.json")
    jpegs = []
    for im in images:
        buf = io.BytesIO()
        Image.fromarray(im).convert("RGB").save(buf, "JPEG")
        jpegs.append(buf.getvalue())
    (tmp_path / "images").mkdir()
    pq.write_table(pa.table({"index_id": list(range(len(images))), "jpeg": jpegs}), tmp_path / "images" / "0.parquet")
    (tmp_path / "examples").mkdir()
    Image.fromarray(images[0]).save(tmp_path / "examples" / "a.png")
    (tmp_path / "examples" / "examples.json").write_text(json.dumps([{"file": "a.png", "caption": {"en": "A",
                                                                                                    "fr": "B"}}]))
    cfg = load_config()
    service = app.load_hosted_service(cfg, tmp_path)
    assert service.hosted and len(service.images_bytes) == len(images)
    view = app.search_view(service, Image.fromarray(images[1]), 3, diversified=False)
    assert len(view.images) == 3 and view.images[0].size == (32, 32)
    assert "Online demo" in service.describe("en") and "Montgomery" in service.describe("en")
    assert app.hosted_examples(tmp_path) == [(str(tmp_path / "examples" / "a.png"), {"en": "A", "fr": "B"})]
    assert "not been evaluated" in app._in_lang(service.text_note, "en")


def test_french_number_typography():
    from simirad.i18n import count, dec, tr

    assert dec(0.9123, 3, "fr") == "0,912" and dec(0.9123, 3, "en") == "0.912"
    assert count(14579, "fr") == "14\u202f579" and count(14579, "en") == "14,579"
    msg = tr("unsupported", "fr", k=10, ts=0.5773, thr=0.8595, types="radiographie thoracique")
    assert "0,577" in msg and "0,860" in msg and "0.577" not in msg


def _keyword_service(tmp_path):
    """A toy archive with IU-style reports and MeSH tags, NIH-style labels and Kermany-style folders."""
    from conftest import make_toy_images

    import simirad.app as app
    from simirad.config import load_config
    from simirad.embed import ToyEncoder
    from simirad.index import SimiIndex

    enc = ToyEncoder(size=16)
    images, _ = make_toy_images(n_per_class=2, size=32, seed=0)
    images = images[:6]
    paths = [str(tmp_path / f"{i}.png") for i in range(len(images))]
    for im, path in zip(images, paths):
        Image.fromarray(im).save(path)
    rows = [  # dataset, label, mesh, indication, findings, impression
        ("iu_xray", "pneumonia", "Pneumonia/lung/lower lobe/right", "Fever.", "Right lower lobe consolidation.",
         "Right lower lobe pneumonia."),
        ("iu_xray", "normal", "normal", "Rule out pneumonia.", "The lungs are clear.",
         "No evidence of pneumonia."),                                       # negated + indication: no match
        ("iu_xray", "opacity", "Opacity/lung/base/left", "Cough.", "Patchy left basilar opacity.",
         "This may represent pneumonia."),                                   # uncertain: possible
        ("nih_cxr14", "Pneumonia|Effusion", "", "", "", ""),
        ("kermany", "viral pneumonia", "", "", "", ""),
        ("kermany", "normal", "", "", "", ""),
    ]
    meta = pd.DataFrame([{"item_id": f"t{i}", "dataset": d, "label": lab, "mesh": mesh, "indication": ind,
                          "findings": fin, "impression": imp, "report": "", "patient_id": f"p{i}", "study_id": f"s{i}",
                          "image_path": paths[i], "store": "", "store_row": 0}
                         for i, (d, lab, mesh, ind, fin, imp) in enumerate(rows)])
    idx = SimiIndex(enc.dim, model="toy")
    idx.add(enc.encode(images), meta)
    service = app.SimiRadService(load_config(), idx, enc, guard=None)
    service.image_size = 32
    return app, service, images


def test_keyword_mode_finds_labels_and_reports_and_explains_why(tmp_path):
    app, service, images = _keyword_service(tmp_path)
    view = app.search_view(service, None, 10, text="pneumonia", diversified=False)
    assert view.mode == "keyword"
    ids = view.results["item_id"].tolist()
    assert set(ids) == {"t0", "t2", "t3", "t4"}                 # t1: negated in the report, indication not read
    assert ids[-1] == "t2" and set(view.results["tier"][:3]) == {"definite"}   # possible after definite
    assert "4 archived images match" in view.summary and "3 definite, 1 possible" in view.summary
    assert "Kermany pediatric 1" in view.summary and "match on their labels only" in view.summary
    summary, cards, _, _ = app.view_outputs(service, view)
    assert "Why it matched" in cards and "<mark>pneumonia</mark>" in cards
    assert "NIH ChestX-ray14 label" in cards and "MeSH tag" in cards and "uncertain wording" in cards
    assert cards.count("No report in this source") == 2           # NIH and Kermany, shown as information
    fr = app.search_view(service, None, 10, text="pneumonie virale", diversified=False, lang="fr")
    assert fr.results["item_id"].tolist() == ["t4"] and "certaine" in app.view_outputs(service, fr)[1]


def test_keyword_mode_with_an_image_ranks_by_similarity_within_each_group(tmp_path):
    app, service, images = _keyword_service(tmp_path)
    query = Image.fromarray(images[4])                            # looks like t4 (Kermany, viral pneumonia)
    view = app.search_view(service, query, 10, text="pneumonia", diversified=False, reports_first=False)
    assert view.mode == "keyword_image"
    definite = view.results[view.results["tier"] == "definite"]
    assert definite["item_id"].iloc[0] == "t4"
    assert list(definite["score"]) == sorted(definite["score"], reverse=True)
    assert view.results["tier"].iloc[-1] == "possible"
    none = app.search_view(service, None, 10, text="effusion without pneumonia", diversified=False)
    assert none.results.empty and "No archived image matches" in none.summary
    both = app.search_view(service, None, 10, text="pneumonia and effusion", diversified=False)
    assert both.results["item_id"].tolist() == ["t3"]
    either = app.search_view(service, None, 10, text="effusion or viral pneumonia", diversified=False)
    assert set(either.results["item_id"]) == {"t3", "t4"}
