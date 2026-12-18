"""SimiRad Gradio app: upload an image (or a DICOM, anonymized on read) -> top-k similar archived exams,
each shown next to its report when the archive has one (IU X-Ray, or a center's own image + report export).

Usage:  simirad-app [--model biomedclip] [--index-type flat|hnsw] [--port 7860]
Requires `simirad-prepare`, `simirad-embed` and `simirad-index` to have been run.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
from dataclasses import dataclass
from html import escape
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry from a medical demo

import gradio as gr
from starlette.middleware import Middleware
import numpy as np
import pandas as pd
from PIL import Image

from .config import Config, load_config, set_seed
from .data import StoreDataset, letterbox, load_image_file, store_paths
from .embed import Encoder, get_encoder
from .explain import NOTE as HEATMAP_NOTE
from .explain import SimilarityExplainer, overlay
from .guard import GUARD_FILE, Guard, Outcome, guarded_search
from .index import SimiIndex, index_dir

DISCLAIMER = (
    "**Research prototype, not a medical device.** SimiRad retrieves visually similar archived exams to assist a "
    "radiologist; it does not diagnose. Retrieved reports and labels describe other patients, not the query. Do not "
    "upload identifiable patient data; using a real archive requires ethics approval and anonymization."
)
TAGLINE = "Find similar past chest X-ray exams in a multi-institution archive, shown with their reports."
DATASET_NAMES = {"iu_xray": "IU X-Ray (Open-i)", "nih_cxr14": "NIH ChestX-ray14", "kermany": "Kermany pediatric",
                 "montgomery": "Montgomery TB", "shenzhen": "Shenzhen TB",
                 "chestmnist": "ChestMNIST", "pneumoniamnist": "PneumoniaMNIST",
                 "dermamnist": "DermaMNIST"}
EXAMPLE_NAMES = {"iu_xray": "IU X-Ray", "kermany": "Kermany (pediatric)"}  # short captions for the example strip
REPORT_FIELDS = (("indication", "Indication"), ("comparison", "Comparison"), ("findings", "Findings"),
                 ("impression", "Impression"))
TABLE_COLUMNS = ["rank", "score", "dataset", "institution", "view", "finding_labels", "label", "patient_id",
                 "study_id", "item_id"]
DISPLAY_SIZE = 512  # longest side of result images
EMPTY_STATE = ("Upload a chest X-ray or pick an example, then press <strong>Find similar exams</strong>. The most similar "
               "archived exams appear here, each next to its report when the source has one.")
LOCALE_PIN = (b"<script>(function(){try{var g=function(v){return{get:function(){return v},configurable:true}};"
              b"Object.defineProperty(navigator,'language',g('en-US'));"
              b"Object.defineProperty(navigator,'languages',g(['en-US','en']));}catch(e){}})();</script>")


class EnglishUI:
    """ASGI middleware: the UI is English only. Gradio localizes its built-in labels ("Drop Image Here", "Clear",
    ...) from navigator.language when it starts, and its own `head=` HTML is injected later from JavaScript, too
    late to change that. So the served HTML page gets a tiny script at the top of <head> that pins the browser
    language to en-US before Gradio's scripts run. Other responses pass through untouched."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "GET":
            return await self.app(scope, receive, send)
        state = {"start": None, "html": False, "body": []}

        async def wrapped(message):
            if message["type"] == "http.response.start":
                headers = {k.lower(): v for k, v in message.get("headers", [])}
                state["html"] = (headers.get(b"content-type", b"").startswith(b"text/html")
                                 and b"content-encoding" not in headers)
                if not state["html"]:
                    return await send(message)
                state["start"] = message
                return None
            if not state["html"]:
                return await send(message)
            state["body"].append(message.get("body", b""))
            if message.get("more_body"):
                return None
            body = b"".join(state["body"]).replace(b"<head>", b"<head>" + LOCALE_PIN, 1)
            start = state["start"]
            headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": body, "more_body": False})

        return await self.app(scope, receive, wrapped)


CSS = """
:root { --sr-muted: #4b5563; }           /* 7.6:1 on white */
.dark { --sr-muted: #c9ced6; }           /* 10:1 on Gradio's dark background */
.gradio-container { max-width: 1480px !important; padding-bottom: 76px !important; }
#sr-header h1 { font-size: 1.55rem; line-height: 1.2; margin: 0; }
#sr-header p { margin: .2rem 0 0; color: var(--sr-muted); }
#sr-footer { position: fixed; left: 0; right: 0; bottom: 0; z-index: 60; margin: 0; padding: 7px 24px;
  font-size: .78rem; line-height: 1.4; text-align: center; color: var(--sr-muted);
  background: var(--background-fill-primary); border-top: 1px solid var(--border-color-primary); }
#sr-footer strong { color: var(--body-text-color); }
#sr-search button, button#sr-search { font-size: 1.05rem; }
#sr-examples, #sr-examples .gallery-container, #sr-examples .grid-wrap { height: auto !important;
  min-height: 0 !important; max-height: none !important; overflow: visible !important; }
#sr-examples .grid-container { grid-template-columns: repeat(var(--grid-cols), minmax(0, 1fr)) !important;
  gap: 8px !important; padding-top: 34px !important; align-items: stretch; }
#sr-examples .gallery-item { height: 100% !important; }
#sr-examples .thumbnail-item { display: flex; flex-direction: column; justify-content: flex-start;
  height: 100% !important; aspect-ratio: auto !important; overflow: hidden; }
#sr-examples .thumbnail-item img { width: 100%; height: auto; aspect-ratio: 1 / 1; object-fit: cover; }
#sr-examples .caption-label { position: static !important; transform: none !important; max-width: none !important;
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important; margin: 0 !important;
  padding: 4px 2px !important; font-size: .74rem; line-height: 1.25; text-align: center; background: none !important;
  border: none !important; box-shadow: none !important; color: var(--body-text-color) !important; }
.sr-empty { color: var(--sr-muted); padding: 14px 2px; max-width: 46em; }
.sr-card { display: flex; gap: 16px; align-items: flex-start; padding: 12px; margin: 0 0 12px;
  border: 1px solid var(--border-color-primary); border-radius: var(--radius-lg); background: var(--background-fill-primary); }
.sr-media { flex: none; width: 240px; max-width: 38%; display: flex; flex-direction: column; gap: 6px; }
.sr-media img { width: 100%; height: auto; border-radius: var(--radius-md); background: #000; display: block; }
.sr-media.sr-heat { width: 400px; max-width: 52%; }
.sr-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.sr-pair figure { margin: 0; }
.sr-pair figcaption { font-size: .75rem; color: var(--sr-muted); margin: 0 0 2px; }
.sr-body { flex: 1; min-width: 0; line-height: 1.45; }
.sr-head { font-weight: 600; }
.sr-meta, .sr-labels { font-size: .85rem; color: var(--sr-muted); margin-top: 3px; }
.sr-labels { margin-top: 10px; }
.sr-note { font-size: .8rem; color: var(--sr-muted); margin: 10px 0 2px; }
.sr-report p { margin: 4px 0; }
.sr-noreport { margin: 10px 0 0; color: var(--sr-muted); font-style: italic; }
.sr-pill { display: inline-block; padding: 0 8px; margin-right: 6px; border-radius: 999px; font-size: .8rem;
  border: 1px solid var(--border-color-primary); color: var(--body-text-color); }
:focus-visible { outline: 2px solid var(--color-accent); outline-offset: 2px; }
.info-text { color: var(--sr-muted) !important; }   /* Gradio's default info grey is ~1.9:1 on white */
"""


def _text(row, key: str) -> str:
    v = row.get(key, "")
    return "" if v is None or (np.ndim(v) == 0 and pd.isna(v)) else str(v).strip()


def image_data_uri(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _alt(r) -> str:
    """Screen-reader description of a retrieved exam."""
    ds = _text(r, "dataset")
    view = _text(r, "view")
    bits = [f"Retrieved exam {int(r['rank'])}", f"{view} chest X-ray" if view not in ("", "unknown") else "chest X-ray",
            DATASET_NAMES.get(ds, ds)]
    if _text(r, "finding_labels"):
        bits.append(f"findings: {_text(r, 'finding_labels')}")
    return ", ".join(bits)


def render_cards(results: pd.DataFrame, images: list[Image.Image], overlays: list | None = None) -> str:
    """One card per retrieved exam: image on the left; on the right the report first (when the source has one),
    then source, view, demographics and labels. All text is HTML-escaped: reports are data, never markup.
    `overlays`: optional (result_heatmap_image, query_heatmap_image) per card."""
    cards = []
    for i, ((_, r), img) in enumerate(zip(results.iterrows(), images)):
        ds = _text(r, "dataset")
        head = (f"#{int(r['rank'])} &middot; similarity {float(r['score']):.3f} &middot; "
                f"{escape(DATASET_NAMES.get(ds, ds))}")
        meta_bits = [b for b in (_text(r, "institution") + (f", {_text(r, 'country')}" if _text(r, "country") else ""),
                                 f"{_text(r, 'view')} view" if _text(r, "view") not in ("", "unknown") else "",
                                 f"{_text(r, 'sex')} {_text(r, 'age')}".strip(),
                                 f"study {_text(r, 'study_id')}" if _text(r, "study_id") else "") if b]
        sections = [f"<p><b>{title}:</b> {escape(_text(r, key))}</p>" for key, title in REPORT_FIELDS if _text(r, key)]
        if not sections and _text(r, "report"):  # generic archive or clinical note: free text
            sections = ["<p>" + escape(_text(r, "report")).replace("\n", "<br>") + "</p>"]
        if sections:
            report = ("<div class='sr-note'>Report of this archived exam (a different patient), not a report of your "
                      "query.</div><div class='sr-report'>" + "".join(sections) + "</div>")
        else:
            report = "<p class='sr-noreport'>No report in this source</p>"
        labels = f"<span class='sr-pill'>{escape(_text(r, 'label'))}</span>" if _text(r, "label") else ""
        if _text(r, "finding_labels"):
            labels += f"Findings: {escape(_text(r, 'finding_labels'))}"
        if _text(r, "mesh"):
            labels += f" &middot; MeSH: {escape(_text(r, 'mesh'))}"
        media_class = "sr-media"
        media = f"<img src='{image_data_uri(img)}' alt='{escape(_alt(r), quote=True)}'>"
        if overlays and overlays[i] is not None:
            res_heat, q_heat = overlays[i]
            media_class = "sr-media sr-heat"
            media = (f"<div class='sr-pair'><figure><figcaption>This exam</figcaption><img src='{image_data_uri(res_heat)}' "
                     f"alt='{escape(_alt(r), quote=True)}, with similarity heatmap'></figure>"
                     f"<figure><figcaption>Your query</figcaption><img src='{image_data_uri(q_heat)}' alt='Query image "
                     f"with similarity heatmap for match {int(r['rank'])}'></figure></div>"
                     "<div class='sr-meta'>Warm colours: hiding that region lowers the similarity most. This explains "
                     "the model, not a finding.</div>")
        cards.append(f"<article class='sr-card' aria-label='Result {int(r['rank'])}'><div class='{media_class}'>{media}</div>"
                     f"<div class='sr-body'><div class='sr-head'>{head}</div>"
                     f"<div class='sr-meta'>{escape(' · '.join(meta_bits))}</div>{report}"
                     f"<div class='sr-labels'>{labels}</div></div></article>")
    return "<div class='sr-results'>" + "".join(cards) + "</div>"


class SimiRadService:
    """Loads the index + encoder once and answers queries."""

    def __init__(self, cfg: Config, index: SimiIndex, encoder: Encoder, guard: Guard | None = None):
        self.cfg, self.index, self.encoder, self.guard = cfg, index, encoder, guard
        self.store_dir = cfg.path("store_dir")
        self.image_size = cfg["embedding"]["image_size"]
        self._stores: dict[str, np.ndarray] = {}
        self.explainer = SimilarityExplainer(encoder)
        meta = index.meta
        self.datasets = sorted(meta["dataset"].unique())
        self.label_counts = meta.groupby(["dataset", "label"]).size().rename("n").reset_index()

    def store_image(self, store: str, row: int) -> np.ndarray:
        if store not in self._stores:
            self._stores[store] = np.load(self.store_dir / f"{store}.npy", mmap_mode="r")
        return np.asarray(self._stores[store][row])

    def display_image(self, row) -> Image.Image:
        """Original file at up to DISPLAY_SIZE px when available (IU X-Ray, local archives), else the store."""
        path = _text(row, "image_path")
        if path and Path(path).exists():
            img, _ = load_image_file(path)
            img = img.convert("RGB")
            img.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.BICUBIC)
            return img
        return Image.fromarray(self.store_image(row["store"], int(row["store_row"])))

    def embedded_image(self, row, shown: Image.Image) -> Image.Image:
        """The letterboxed square that was embedded for an archive row (the store), else the shown image."""
        if _text(row, "store") and str(row.get("store_row", "")) != "":
            return Image.fromarray(self.store_image(row["store"], int(row["store_row"])))
        return letterbox(shown, self.image_size)

    def overlays(self, view: "ResultView") -> list[tuple[Image.Image, Image.Image]]:
        """(result with heatmap, query with heatmap) per card; computed once per search, then cached."""
        if view.overlays is None:
            rows = [r for _, r in view.results.iterrows()]
            squares = [self.embedded_image(r, img) for r, img in zip(rows, view.images)]
            q_maps, r_maps, _ = self.explainer.explain(letterbox(view.query, self.image_size), squares)
            shown_query = view.query.convert("RGB").copy()
            shown_query.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.BICUBIC)
            view.overlays = [(overlay(img, r_maps[i], self.image_size), overlay(shown_query, q_maps[i], self.image_size))
                             for i, img in enumerate(view.images)]
        return view.overlays

    def source_choices(self) -> list[tuple[str, str]]:
        meta = self.index.meta
        inst = meta.groupby("dataset")["institution"].first() if "institution" in meta else {}
        return [(f"{DATASET_NAMES.get(d, d)}" + (f" - {inst[d]}" if d in inst and inst[d] else ""), d)
                for d in self.datasets]

    def finding_choices(self, datasets: list[str] | None) -> list[tuple[str, str]]:
        from .vocab import VOCAB, split as split_findings

        meta = self.index.meta
        if "finding_labels" not in meta:
            return []
        if datasets:
            meta = meta[meta["dataset"].isin(datasets)]
        counts = pd.Series([f for s in meta["finding_labels"] for f in split_findings(s)]).value_counts()
        return [(f"{f} ({counts[f]:,})", f) for f in VOCAB if f in counts]

    def label_choices(self, datasets: list[str] | None) -> list[str]:
        lc = self.label_counts
        if datasets:
            lc = lc[lc["dataset"].isin(datasets)]
        lc = lc.groupby("label")["n"].sum().sort_values(ascending=False)
        return list(lc.index)

    def encode_query(self, image: Image.Image) -> np.ndarray:
        # same preprocessing as the archive: aspect-preserving letterbox to a square, then the encoder
        return self.encoder.encode([letterbox(image, self.image_size)])[0]

    def run(self, image: Image.Image, k: int = 5, datasets=None, labels=None, findings=None,
            diversified: bool = True) -> Outcome:
        """Encode, then (unless the guard is off) image-type check + search + similarity threshold."""
        q = self.encode_query(image)
        if self.guard is not None:
            return guarded_search(self.index, self.guard, q, int(k), datasets or None, labels or None, findings or None,
                                  diversified)
        res = self.index.search(q, k=int(k), labels=labels or None, datasets=datasets or None, findings=findings or None)
        if res.empty:
            return Outcome("no_match", res, float("nan"), None, 0,
                           "**No similar exam found.** No archived exam matches these filters.")
        return Outcome("ok", res, float("nan"), float(res["score"].max()), 0, "")

    def search(self, image: Image.Image, k: int = 5, datasets=None, labels=None) -> pd.DataFrame:
        return self.run(image, k, datasets, labels).results

    def describe(self) -> str:
        """Markdown for the 'About this archive' accordion: archive, guard and model details."""
        meta = self.index.meta
        counts = meta["dataset"].value_counts()
        inst = meta.groupby("dataset")["institution"].first() if "institution" in meta else {}
        n_reports = int((meta.get("report", pd.Series(dtype=str)).astype(str).str.len() > 0).sum())
        rows = "\n".join(f"| {DATASET_NAMES.get(d, d)} | {inst[d] if d in inst else ''} | {n:,} |" for d, n in counts.items())
        md = (f"**Archive.** {len(self.index):,} images from {len(counts)} sources, {n_reports:,} with a report or "
              f"clinical note.\n\n| Source | Institution | Images |\n|---|---|---|\n{rows}\n\n")
        if self.guard is None:
            md += "**Guard disabled (--no-guard): irrelevant or unsupported results can be shown.**\n\n"
        else:
            sims = ", ".join(f"{DATASET_NAMES.get(d, d)} {t:.3f}" for d, t in sorted(self.guard.sim_thresholds.items()))
            md += (f"**Guard.** Only {self.guard.supported_types()} images are accepted (image-type threshold "
                   f"{self.guard.type_threshold:.3f}: mean cosine to the {self.guard.k} nearest archive images). Matches "
                   f"below their archive's similarity threshold are hidden ({sims}). Thresholds were calibrated on "
                   f"held-out validation images (alpha = {self.guard.alpha}).\n\n")
        md += (f"**Model.** Encoder {self.encoder.name} ({self.encoder.dim}-d, L2-normalized embeddings), FAISS "
               f"{self.index.index_type} index, similarity = cosine. Research prototype: see README.md and DATA.md for "
               "evaluation, data sources and licences.")
        return md


def _read_query(image, dicom_file) -> Image.Image | None:
    if dicom_file is not None:
        path = dicom_file if isinstance(dicom_file, str) else getattr(dicom_file, "name", None)
        img, _meta = load_image_file(path)  # DICOM: anonymized before pixels are read
        return img
    if image is None:
        return None
    return image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))


def has_report(row) -> bool:
    return bool(_text(row, "report")) or any(_text(row, key) for key, _ in REPORT_FIELDS)


def reports_first_order(res: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Stable reorder: exams with a report first, similarity order kept within each group. Returns the
    reordered results and whether the order changed."""
    with_report = res.apply(has_report, axis=1).to_numpy(bool) if len(res) else np.zeros(0, bool)
    order = np.argsort(~with_report, kind="stable")
    return res.iloc[order], bool((order != np.arange(len(res))).any())


@dataclass
class ResultView:
    """One search: what the results panel shows, kept so the heatmap toggle can redraw without searching."""
    summary: str
    results: pd.DataFrame
    images: list
    query: Image.Image | None
    overlays: list | None = None


def search_view(service: SimiRadService, query: Image.Image, k: int, datasets=None, labels=None, findings=None,
                diversified: bool = True, reports_first: bool = True) -> ResultView:
    """Run one search. With `reports_first`, exams that have a report are listed before those without one;
    each keeps its similarity rank (#n)."""
    out = service.run(query, k=k, datasets=datasets, labels=labels, findings=findings, diversified=diversified)
    if out.status != "ok":
        return ResultView(out.message, pd.DataFrame(columns=TABLE_COLUMNS), [], query)  # refusal or no match
    res, reordered = reports_first_order(out.results) if reports_first else (out.results, False)
    images = [service.display_image(r) for _, r in res.iterrows()]
    dist = res["label"].value_counts()
    text = (f"**Top-{len(res)} most similar archived exams** · similarity {res['score'].max():.3f} to "
            f"{res['score'].min():.3f}  \nLabels of the retrieved exams (context for the reader, *not a "
            "diagnosis*): " + ", ".join(f"{lab} x{n}" for lab, n in dist.items()))
    if reordered:
        text += "  \nExams with a report are listed first; #n is the similarity rank."
    if out.message:
        text += f"  \n_{out.message}_"
    return ResultView(text, res, images, query)


def view_outputs(service: SimiRadService, view: ResultView, heatmaps: bool = False):
    """(summary markdown, cards html, gallery items, metadata table) for a search."""
    res = view.results
    if res.empty:
        return view.summary, "", [], pd.DataFrame(columns=TABLE_COLUMNS)
    cards = render_cards(res, view.images, service.overlays(view) if heatmaps else None)
    gallery_items = [(im, f"#{r['rank']} {r['score']:.3f} · {r['label']}") for im, (_, r) in zip(view.images, res.iterrows())]
    tab = res.assign(score=res["score"].astype("float64").round(4)).reindex(columns=TABLE_COLUMNS, fill_value="")
    return view.summary, cards, gallery_items, tab


def respond(service: SimiRadService, query: Image.Image, k: int, datasets=None, labels=None, findings=None,
            diversified: bool = True, reports_first: bool = True, heatmaps: bool = False):
    """(summary markdown, cards html, gallery items, metadata table) for one query."""
    view = search_view(service, query, k, datasets, labels, findings, diversified, reports_first)
    return view_outputs(service, view, heatmaps)


def build_ui(service: SimiRadService, default_k: int = 5, examples: list[tuple[str, str]] | None = None,
             default_datasets: list[str] | None = None) -> gr.Blocks:
    """Header, then the working area: query (examples, image, search, filters) on the left, results on the right.
    Secondary information sits in a closed 'About this archive' accordion; the disclaimer is a fixed footer."""
    default_datasets = [d for d in (default_datasets or []) if d in service.datasets]
    examples = examples or []
    with gr.Blocks(title="SimiRad", analytics_enabled=False) as demo:
        gr.HTML(f"<h1>SimiRad</h1><p>{escape(TAGLINE)}</p>", elem_id="sr-header")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=380):
                if examples:
                    picker = gr.Gallery(value=[(p, lab) for p, lab in examples], columns=min(6, len(examples)),
                                        rows=1, height="auto", allow_preview=False, object_fit="cover", buttons=[],
                                        interactive=False, elem_id="sr-examples",
                                        label="Example queries: held-out exams, not in the archive (select one)")
                image = gr.Image(type="pil", label="Query image (PNG or JPG)", height=280,
                                 sources=["upload", "clipboard"])
                btn = gr.Button("Find similar exams", variant="primary", size="lg", elem_id="sr-search")
                gr.Markdown("**Filters** (optional, empty = everything)")
                with gr.Row(elem_id="sr-filters"):
                    datasets = gr.Dropdown(service.source_choices(), value=default_datasets, multiselect=True,
                                           label="Source / institution", min_width=150)
                    labels = gr.Dropdown(service.finding_choices(default_datasets), value=[], multiselect=True,
                                         label="Finding", min_width=130)
                    k = gr.Number(value=default_k, minimum=1, maximum=20, step=1, precision=0, label="Top-k",
                                  min_width=80)
                diverse = gr.Checkbox(value=True, label="One result per patient (follow-ups and near-duplicates of a "
                                                        "patient already shown are left out)")
                reports_first = gr.Checkbox(value=True, label="Exams with a report first (each keeps its similarity "
                                                              "rank)")
                heat = gr.Checkbox(value=False, label="Show similarity heatmaps", info=HEATMAP_NOTE)
                with gr.Accordion("Use a DICOM file instead (anonymized on read)", open=False):
                    dicom = gr.File(label="DICOM file", file_types=[".dcm", ".dicom"], type="filepath")
            with gr.Column(scale=6, min_width=480):
                summary = gr.Markdown(f"<div class='sr-empty'>{EMPTY_STATE}</div>")
                cards = gr.HTML()
                with gr.Accordion("Image viewer (select an image to enlarge)", open=False, visible=False) as viewer:
                    gallery = gr.Gallery(columns=5, height=300, object_fit="contain", allow_preview=True,
                                         show_label=False)
                with gr.Accordion("Metadata table", open=False, visible=False) as table_box:
                    table = gr.Dataframe(headers=TABLE_COLUMNS, interactive=False, wrap=True)
        view_state = gr.State(None)
        with gr.Accordion("About this archive", open=False):
            gr.Markdown(service.describe())
        gr.HTML(f"<footer>{DISCLAIMER.replace('**', '<strong>', 1).replace('**', '</strong>', 1)}</footer>",
                elem_id="sr-footer")

        def on_datasets(ds):
            return gr.Dropdown(choices=service.finding_choices(ds), value=[])

        def on_example(evt: gr.SelectData):
            return Image.open(examples[evt.index][0]), None

        def on_search(img, dcm, ds, lb, topk, div, first, show_heat):
            query = _read_query(img, dcm)
            if query is None:
                raise gr.Error("Upload a query image or a DICOM file first.")
            topk = int(min(20, max(1, topk or 5)))
            view = search_view(service, query, topk, ds, None, lb, div, first)
            text, html, items, tab = view_outputs(service, view, show_heat)
            shown = bool(html)
            return text, html, items, tab, gr.Accordion(visible=shown), gr.Accordion(visible=shown), view

        def on_heat(view, show_heat):
            if view is None or view.results.empty:
                return gr.HTML()
            return view_outputs(service, view, show_heat)[1]

        if examples:
            picker.select(on_example, None, [image, dicom])
        datasets.change(on_datasets, inputs=datasets, outputs=labels)
        btn.click(on_search, inputs=[image, dicom, datasets, labels, k, diverse, reports_first, heat],
                  outputs=[summary, cards, gallery, table, viewer, table_box, view_state])
        heat.change(on_heat, inputs=[view_state, heat], outputs=cards)
    return demo


def write_examples(cfg: Config, service: SimiRadService) -> list[tuple[str, str]]:
    """Held-out query images as labelled examples (PNG in the temp dir; never committed: dataset licences).
    Sources listed in app.example_datasets only (no Montgomery/Shenzhen: NLM terms forbid redistribution, and
    screenshots of the app get published). For archives with studies, all images of one held-out study are used
    (e.g. frontal + lateral). The last example is a dermoscopy photo that the guard must refuse."""
    out_dir = Path(os.environ.get("TMP", cfg.root)) / "simirad_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    wanted = cfg["app"].get("example_datasets") or service.datasets
    examples = []
    for name in [d for d in wanted if d in service.datasets]:
        try:
            q = StoreDataset(cfg.path("store_dir"), name, "query")
        except FileNotFoundError:
            continue
        if "study_id" in q.meta and (q.meta["study_id"].astype(str) != "").all():
            studies = q.meta["study_id"].unique()
            study = studies[rng.integers(len(studies))]
            rows = list(np.flatnonzero((q.meta["study_id"] == study).to_numpy()))[:2]
        else:
            rows = [int(rng.integers(len(q)))]
        for i in rows:
            p = out_dir / f"{name}_query_{int(i)}.png"
            if not p.exists():
                src = _text(q.meta.iloc[int(i)], "image_path")
                img = load_image_file(src)[0] if src and Path(src).exists() else Image.fromarray(q.get_array(int(i)))
                img.save(p)
            view = _text(q.meta.iloc[int(i)], "view")
            label = EXAMPLE_NAMES.get(name, DATASET_NAMES.get(name, name)) + (
                f", {view}" if view not in ("", "unknown") and len(rows) > 1 else "")
            examples.append((str(p), label))
    ood_img, _ = store_paths(cfg.path("store_dir"), "ood_dermoscopy", "test")
    if service.guard is not None and ood_img.exists():  # demonstrates the "unsupported image type" answer
        p = out_dir / "unsupported_dermoscopy_example.png"
        if not p.exists():
            Image.fromarray(np.load(ood_img, mmap_mode="r")[0]).save(p)
        examples.append((str(p), "Unsupported image (guard demo)"))
    return examples


def load_service(cfg: Config, model: str | None = None, index_type: str | None = None,
                 use_guard: bool = True) -> SimiRadService:
    model = model or cfg["app"]["model"]
    index_type = index_type or cfg["app"].get("index_type", cfg["index"]["type"])
    d = index_dir(cfg, model, index_type)
    if not (d / "index.faiss").exists():
        raise SystemExit(f"No index at {d}. Run: simirad-prepare, simirad-embed, simirad-index --model {model} --type {index_type}")
    index, guard = SimiIndex.load(d), None
    if use_guard:
        if not (d / GUARD_FILE).exists():
            raise SystemExit(f"No guard calibration at {d / GUARD_FILE}. Run: simirad-calibrate --model {model} "
                             f"--index-type {index_type}  (or start with --no-guard to show unchecked results)")
        guard = Guard.load(d / GUARD_FILE)
        if not guard.matches(index):
            raise SystemExit(f"{d / GUARD_FILE} was calibrated for a different archive than the current index. "
                             "Re-run simirad-calibrate after simirad-index.")
    return SimiRadService(cfg, index, get_encoder(model, cfg), guard)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--index-type", default=None, choices=["flat", "hnsw"])
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--share", action="store_true", help="create a public Gradio link (off by default)")
    ap.add_argument("--no-guard", action="store_true",
                    help="disable the image-type check and similarity threshold (shows unchecked results)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    demo = make_demo(cfg, args.model, args.index_type, use_guard=not args.no_guard)
    launch(demo, cfg, port=args.port, share=args.share)


def make_demo(cfg: Config, model: str | None = None, index_type: str | None = None,
              use_guard: bool = True) -> gr.Blocks:
    set_seed(cfg.seed)
    service = load_service(cfg, model, index_type, use_guard=use_guard)
    return build_ui(service, cfg["app"]["top_k"], write_examples(cfg, service), cfg["app"].get("default_datasets"))


def launch(demo: gr.Blocks, cfg: Config, port: int | None = None, share: bool = False, **kwargs):
    """Launch with the app's CSS and the English-only middleware (also used by scripts/screenshots.py)."""
    return demo.launch(server_name=cfg["app"]["server_name"], server_port=port or cfg["app"]["server_port"],
                       share=share, css=CSS, app_kwargs={"middleware": [Middleware(EnglishUI)]}, **kwargs)


if __name__ == "__main__":
    main()
