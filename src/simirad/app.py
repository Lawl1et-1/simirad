"""SimiRad Gradio app: upload an image (or a DICOM, anonymized on read) -> top-k similar archived exams,
each shown next to its report when the archive has one (IU X-Ray, or a center's own image + report export).

The UI is in English or French (`?lang=fr`), light or dark (Gradio's `?__theme=dark`); a page that embeds the app
can switch the theme without reloading it (postMessage {type: "simirad:theme", theme: "dark" | "light"}).

Usage:  simirad-app [--model biomedclip] [--index-type flat|hnsw] [--port 7860]
Requires `simirad-prepare`, `simirad-embed` and `simirad-index` to have been run.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from dataclasses import dataclass
from html import escape
from pathlib import Path
from urllib.parse import parse_qs

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry from a medical demo

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image
from starlette.middleware import Middleware

from .config import Config, load_config, set_seed
from .data import StoreDataset, letterbox, load_image_file, store_paths
from .embed import Encoder, get_encoder
from .explain import SimilarityExplainer, overlay
from .guard import (GUARD_FILE, Guard, Outcome, diversify, guarded_search, knn_type_scores, left_out_message,
                    type_refusal)
from .i18n import LANGS, STRINGS, DATASET_NAMES_FR, count, dec, findings as tr_findings, finding as tr_finding, normalize, tr
from .index import SimiIndex, index_dir
from .keyword import CONCEPTS, Evidence, KeywordIndex, KeywordResult, Query, parse_query
from .projected import RANK_P10, RANKINGS, load_ranking, projected_search
from .region import RegionIndex, box_to_cells, cell_features, cells_to_box, draw_box
from .region import supports as region_supported
from .textsearch import DEFAULT_WEIGHT, LazyTextEncoder, fuse, quality_note
from .vocab import VOCAB

DATASET_NAMES = {"iu_xray": "IU X-Ray (Open-i)", "nih_cxr14": "NIH ChestX-ray14", "kermany": "Kermany pediatric",
                 "montgomery": "Montgomery TB", "shenzhen": "Shenzhen TB",
                 "chestmnist": "ChestMNIST", "pneumoniamnist": "PneumoniaMNIST",
                 "dermamnist": "DermaMNIST"}
EXAMPLE_NAMES = {"iu_xray": "IU X-Ray", "kermany": "Kermany (pediatric)"}  # short captions for the example strip
REPORT_FIELDS = (("indication", "sec_indication"), ("comparison", "sec_comparison"), ("findings", "sec_findings"),
                 ("impression", "sec_impression"))
TABLE_COLUMNS = ["rank", "score", "dataset", "institution", "view", "finding_labels", "label", "patient_id",
                 "study_id", "item_id"]
DISPLAY_SIZE = 512  # longest side of result images
# Same teal accent as the project page and the browser demo. Gradio's default primary button (white on teal-500) is
# only 2.5:1, so buttons use teal-700/800 (white text >= 4.5:1) and the accent of checkboxes and sliders teal-600
# (>= 3:1 on white); scripts/contrast.py checks these pairs.
THEME = gr.themes.Default(primary_hue="teal").set(
    button_primary_background_fill="*primary_700", button_primary_background_fill_dark="*primary_700",
    button_primary_background_fill_hover="*primary_800", button_primary_background_fill_hover_dark="*primary_800",
    button_primary_border_color="*primary_700", button_primary_border_color_dark="*primary_700",
    button_primary_border_color_hover="*primary_800", button_primary_border_color_hover_dark="*primary_800",
    button_primary_text_color="white", button_primary_text_color_dark="white",
    color_accent="*primary_600")
EMBED_ORIGINS = ("https://lawl1et-1.github.io",)  # pages allowed to switch the theme of an embedded app


def both(key: str, **values) -> str:
    """Static HTML in both languages; the page shows the one in <html data-lang> (see page_script). Markdown bold
    (**x**) in a string is rendered, since this HTML is not parsed as markdown."""
    import re

    def html(lang: str) -> str:
        return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", tr(key, lang, **values))

    return f"<span class='l-en'>{html('en')}</span><span class='l-fr' lang='fr'>{html('fr')}</span>"


def dataset_name(ds: str, lang: str = "en") -> str:
    if normalize(lang) == "fr" and ds in DATASET_NAMES_FR:
        return DATASET_NAMES_FR[ds]
    return DATASET_NAMES.get(ds, ds)


def _in_lang(value, lang: str) -> str:
    """A per-language dict, or a plain string used for every language."""
    if isinstance(value, dict):
        return value.get(normalize(lang)) or value.get("en", "")
    return value or ""


def page_script(lang: str = "en", origins=EMBED_ORIGINS) -> bytes:
    """Script put at the top of <head>: pins the browser language (Gradio localizes its built-in labels from it
    when it starts), marks <html> with the language, and lets an embedding page switch light/dark."""
    lang = normalize(lang)
    locale = "fr-FR" if lang == "fr" else "en-US"
    js = ("<script>(function(){try{var g=function(v){return{get:function(){return v},configurable:true}};"
          "Object.defineProperty(navigator,'language',g('" + locale + "'));"
          "Object.defineProperty(navigator,'languages',g(['" + locale + "','" + lang + "']));"
          "var h=document.documentElement;h.lang='" + lang + "';h.setAttribute('data-lang','" + lang + "');}"
          "catch(e){}var ok=" + json.dumps(list(origins)) + ";"
          "window.addEventListener('message',function(e){var d=e.data||{};"
          "if(ok.indexOf(e.origin)<0&&!/^https?:\\/\\/(localhost|127\\.0\\.0\\.1)(:\\d+)?$/.test(e.origin))return;"
          "if(d.type==='simirad:theme'&&(d.theme==='dark'||d.theme==='light')&&document.body)"
          "{document.body.classList.toggle('dark',d.theme==='dark');}});})();</script>")
    return js.encode()


LOCALE_PIN = page_script("en")


class PageSetup:
    """ASGI middleware: puts page_script() at the top of <head> of the served HTML page, in the language of the
    request's `?lang=` (English by default). Gradio's own `head=` HTML is injected later from JavaScript, too late
    to pin the language. Other responses pass through untouched."""

    def __init__(self, app, origins=EMBED_ORIGINS):
        self.app, self.origins = app, tuple(origins)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "GET":
            return await self.app(scope, receive, send)
        query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
        script = page_script((query.get("lang") or ["en"])[0], self.origins)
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
            body = b"".join(state["body"]).replace(b"<head>", b"<head>" + script, 1)
            start = state["start"]
            headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": body, "more_body": False})

        return await self.app(scope, receive, wrapped)


EnglishUI = PageSetup  # former name


CSS = """
html { scroll-padding-bottom: 84px; }   /* focused controls scroll into view above the fixed footer */
html[data-lang="fr"] .l-en, html:not([data-lang="fr"]) .l-fr { display: none !important; }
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
  border: none !important; box-shadow: none !important; color: var(--body-text-color) !important;
  opacity: 1 !important; }                 /* Gradio fades the selected caption to 50%: keep it readable */
.sr-empty { color: var(--sr-muted); padding: 14px 2px; max-width: 46em; }
.sr-filters-title { font-size: var(--text-md); margin: 4px 0 -4px; }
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
/* keyword search: why an exam matched (scripts/contrast.py checks these colours) */
.sr-why { margin: 10px 0 4px; padding: 7px 10px; border-left: 3px solid #0d9488; border-radius: var(--radius-md);
  background: var(--background-fill-secondary); font-size: .9rem; }
.sr-why-title { font-weight: 600; margin-bottom: 2px; }
.sr-why ul { margin: 0; padding-left: 1.1em; }
.sr-why li { margin: 3px 0; }
.sr-why mark { background: #ccfbf1; color: #134e4a; padding: 0 2px; border-radius: 3px; }
.dark .sr-why mark { background: #134e4a; color: #ccfbf1; }
.sr-tier { display: inline-block; padding: 0 7px; border-radius: 999px; font-size: .75rem; font-weight: 600;
  border: 1px solid currentColor; }
.sr-tier-definite { color: #0f766e; }
.dark .sr-tier-definite { color: #5eead4; }
.sr-tier-possible { color: #92400e; }
.dark .sr-tier-possible { color: #fcd34d; }
/* Accessibility: a focus ring that shows on white and around the teal button (Gradio's is white), and readable
   hints (Gradio's info, placeholder and upload greys are ~1.9:1 on white) */
.gradio-container button:focus-visible, .gradio-container [role="button"]:focus-visible,
.gradio-container input:focus-visible, .gradio-container textarea:focus-visible,
.gradio-container summary:focus-visible { outline: 3px solid #1f2937 !important; outline-offset: 2px !important; }
.dark .gradio-container button:focus-visible, .dark .gradio-container [role="button"]:focus-visible,
.dark .gradio-container input:focus-visible, .dark .gradio-container textarea:focus-visible,
.dark .gradio-container summary:focus-visible { outline-color: #e5e7eb !important; }
.info-text, .gradio-container .or { color: var(--sr-muted) !important; }
.gradio-container textarea::placeholder, .gradio-container input::placeholder { color: #6b7280 !important;
  opacity: 1 !important; }
.dark .gradio-container textarea::placeholder, .dark .gradio-container input::placeholder { color: #a1a1aa !important; }
"""


def _text(row, key: str) -> str:
    v = row.get(key, "")
    return "" if v is None or (np.ndim(v) == 0 and pd.isna(v)) else str(v).strip()


def image_data_uri(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _view(r, lang: str) -> str:
    v = _text(r, "view")
    return tr(f"view_{v}", lang) if v in ("frontal", "lateral") else ""


def _alt(r, lang: str = "en") -> str:
    """Screen-reader description of a retrieved exam."""
    v = _text(r, "view")
    view = tr(f"alt_view_{v}", lang) if v in ("frontal", "lateral") else ""
    alt = tr("alt_exam", lang, n=int(r["rank"]), view=view, ds=dataset_name(_text(r, "dataset"), lang))
    if _text(r, "finding_labels"):
        alt += tr("alt_findings", lang, f=tr_findings(_text(r, "finding_labels"), lang))
    return alt


def render_cards(results: pd.DataFrame, images: list[Image.Image], overlays: list | None = None,
                 score_label: str | None = None, lang: str = "en") -> str:
    """One card per retrieved exam: image on the left; on the right the report first (when the source has one),
    then source, view, demographics and labels. All text is HTML-escaped: reports are data, never markup, and are
    shown as written (in English). `overlays`: optional (result_heatmap_image, query_heatmap_image) per card."""
    score_label = score_label or tr("score_image", lang)
    cards = []
    for i, ((_, r), img) in enumerate(zip(results.iterrows(), images)):
        ds = _text(r, "dataset")
        bits = [f"#{int(r['rank'])}"]
        if _text(r, "tier"):        # keyword search: definite / possible
            bits.append(f"<span class='sr-tier sr-tier-{r['tier']}'>{escape(tr('kw_' + r['tier'], lang))}</span>")
        if not pd.isna(r["score"]):
            bits.append(f"{escape(score_label)} {dec(r['score'], 3, lang)}")
        head = " &middot; ".join(bits + [escape(dataset_name(ds, lang))])
        meta_bits = [b for b in (_text(r, "institution") + (f", {_text(r, 'country')}" if _text(r, "country") else ""),
                                 _view(r, lang), f"{_text(r, 'sex')} {_text(r, 'age')}".strip(),
                                 tr("study", lang, id=_text(r, "study_id")) if _text(r, "study_id") else "") if b]
        sections = [f"<p><b>{tr(title, lang)}:</b> {escape(_text(r, key))}</p>"
                    for key, title in REPORT_FIELDS if _text(r, key)]
        if not sections and _text(r, "report"):  # generic archive or clinical note: free text
            sections = ["<p>" + escape(_text(r, "report")).replace("\n", "<br>") + "</p>"]
        if sections:
            report = (f"<div class='sr-note'>{tr('report_note', lang)}</div><div class='sr-report' lang='en'>"
                      + "".join(sections) + "</div>")
        else:
            report = f"<p class='sr-noreport'>{tr('no_report', lang)}</p>"
        labels = f"<span class='sr-pill'>{escape(_text(r, 'label'))}</span>" if _text(r, "label") else ""
        if _text(r, "finding_labels"):
            labels += escape(tr("card_findings", lang, f=tr_findings(_text(r, "finding_labels"), lang)))
        if _text(r, "mesh"):
            labels += f" &middot; MeSH: {escape(_text(r, 'mesh'))}"
        alt = escape(_alt(r, lang), quote=True)
        media_class = "sr-media"
        media = f"<img src='{image_data_uri(img)}' alt='{alt}'>"
        if overlays and i < len(overlays) and overlays[i] is not None:
            res_heat, q_heat = overlays[i]
            media_class = "sr-media sr-heat"
            q_alt = escape(tr("alt_query_heat", lang, n=int(r["rank"])), quote=True)
            media = (f"<div class='sr-pair'><figure><figcaption>{tr('this_exam', lang)}</figcaption>"
                     f"<img src='{image_data_uri(res_heat)}' alt='{alt}{escape(tr('alt_heat', lang), quote=True)}'>"
                     f"</figure><figure><figcaption>{tr('your_query', lang)}</figcaption>"
                     f"<img src='{image_data_uri(q_heat)}' alt='{q_alt}'></figure></div>"
                     f"<div class='sr-meta'>{tr('heat_caption', lang)}</div>")
        why = evidence_html(r["evidence"], ds, lang) if "evidence" in r else ""
        cards.append(f"<article class='sr-card' aria-label='{escape(tr('result_aria', lang, n=int(r['rank'])), quote=True)}'>"
                     f"<div class='{media_class}'>{media}</div>"
                     f"<div class='sr-body'><div class='sr-head'>{head}</div>"
                     f"<div class='sr-meta'>{escape(' · '.join(meta_bits))}</div>{why}{report}"
                     f"<div class='sr-labels'>{labels}</div></div></article>")
    return "<div class='sr-results'>" + "".join(cards) + "</div>"


def evidence_text(e: Evidence, ds: str, lang: str = "en") -> str:
    """One piece of keyword-search evidence as HTML: the label, the MeSH tag, or the report clause with the
    mention marked (reports stay in English, as written)."""
    if e.kind == "report":
        a, b = e.span
        x = (f"<span lang='en'>{escape(e.detail[:a])}<mark>{escape(e.detail[a:b])}</mark>"
             f"{escape(e.detail[b:])}</span>")
        sec = tr(f"sec_{e.field}", lang).lower() if e.field in ("findings", "impression") else tr("kw_sec_report", lang)
        out = tr("kw_ev_report", lang, sec=sec, x=x)
    elif e.kind == "mesh":
        out = tr("kw_ev_mesh", lang, x=f"<span lang='en'>{escape(e.detail)}</span>")
    else:
        out = tr("kw_ev_label", lang, src=escape(dataset_name(ds, lang)), x=f"<span lang='en'>{escape(e.detail)}</span>")
    if e.status != "positive":
        out += f" ({tr('kw_borderline' if e.kind == 'mesh' else 'kw_status_' + e.status, lang)})"
    return out


def evidence_html(evidence, ds: str, lang: str = "en", per_finding: int = 2) -> str:
    """'Why it matched': up to `per_finding` pieces of evidence for each matched finding."""
    if not isinstance(evidence, dict) or not evidence:
        return ""
    items = "".join(f"<li><span class='sr-tier sr-tier-{e.tier}'>{escape(tr('kw_' + e.tier, lang))}</span> "
                    f"<b>{escape(tr_finding(c, lang))}</b>: {evidence_text(e, ds, lang)}</li>"
                    for c, evs in evidence.items() for e in evs[:per_finding])
    return f"<div class='sr-why'><div class='sr-why-title'>{tr('kw_why', lang)}</div><ul>{items}</ul></div>"


class SimiRadService:
    """Loads the index + encoder once and answers queries."""

    def __init__(self, cfg: Config, index: SimiIndex, encoder: Encoder, guard: Guard | None = None):
        self.cfg, self.index, self.encoder, self.guard = cfg, index, encoder, guard
        self.store_dir = cfg.path("store_dir")
        self.image_size = cfg["embedding"]["image_size"]
        self._stores: dict[str, np.ndarray] = {}
        app_cfg = cfg.get("app") or {}
        self.explainer = SimilarityExplainer(encoder, grid=int(app_cfg.get("heatmap_grid", 7)))
        self.heat_max = int(app_cfg.get("heatmap_max_results", 0))     # 0 = heatmaps for every result
        self.heat_seconds = int(app_cfg.get("heatmap_seconds_hint", 30))
        self.regions: RegionIndex | None = None   # set by load_service when region features exist
        self.text_encoder = None                   # set by load_service for BiomedCLIP (shared text/image space)
        self.finding_model = None                  # finding classifier (findings.FindingPredictor), when trained
        self.ranking = None                        # projected RAD-DINO (projected.py): the "same findings" ranking
        self.rank_default = (app_cfg.get("ranking") or "findings") if (app_cfg.get("ranking") or "findings") in RANKINGS \
            else "findings"
        self.rank_p10: tuple[float, float] | None = None   # test P@10, app today -> same findings (rank_info)
        self._q_cache: tuple | None = None         # (image id, embedding) of the last query
        self.text_note: dict | str = ""            # per-language quality note (see textsearch.quality_note)
        self.text_short: dict | str = ""
        self.images_bytes: dict[int, bytes] | None = None   # hosted mode: display JPEGs by index id
        self.hosted = False
        self._archive_emb = None
        meta = index.meta
        self.keywords = KeywordIndex(meta)       # keyword search on labels and reports (built on first use)
        self.datasets = sorted(meta["dataset"].unique())
        self.label_counts = meta.groupby(["dataset", "label"]).size().rename("n").reset_index()

    def store_image(self, store: str, row: int) -> np.ndarray:
        if store not in self._stores:
            self._stores[store] = np.load(self.store_dir / f"{store}.npy", mmap_mode="r")
        return np.asarray(self._stores[store][row])

    def display_image(self, row) -> Image.Image:
        """Original file at up to DISPLAY_SIZE px when available (IU X-Ray, local archives), else the store; in
        hosted mode, the published display JPEG."""
        if self.images_bytes is not None:
            return Image.open(io.BytesIO(self.images_bytes[int(row["index_id"])])).convert("RGB")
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
            n = len(view.images) if self.heat_max <= 0 else min(self.heat_max, len(view.images))
            rows = [r for _, r in view.results.iterrows()][:n]
            squares = [self.embedded_image(r, img) for r, img in zip(rows, view.images)]
            q_maps, r_maps, _ = self.explainer.explain(letterbox(view.query, self.image_size), squares)
            shown_query = view.query.convert("RGB").copy()
            shown_query.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.BICUBIC)
            view.overlays = [(overlay(img, r_maps[i], self.image_size), overlay(shown_query, q_maps[i], self.image_size))
                             for i, img in enumerate(view.images[:n])] + [None] * (len(view.images) - n)
        return view.overlays

    def source_choices(self, lang: str = "en") -> list[tuple[str, str]]:
        meta = self.index.meta
        inst = meta.groupby("dataset")["institution"].first() if "institution" in meta else {}
        return [(dataset_name(d, lang) + (f" - {inst[d]}" if d in inst and inst[d] else ""), d)
                for d in self.datasets]

    def finding_choices(self, datasets: list[str] | None, lang: str = "en") -> list[tuple[str, str]]:
        from .vocab import VOCAB, split as split_findings

        meta = self.index.meta
        if "finding_labels" not in meta:
            return []
        if datasets:
            meta = meta[meta["dataset"].isin(datasets)]
        counts = pd.Series([f for s in meta["finding_labels"] for f in split_findings(s)]).value_counts()
        return [(f"{tr_finding(f, lang)} ({count(counts[f], lang)})", f) for f in VOCAB if f in counts]

    def label_choices(self, datasets: list[str] | None) -> list[str]:
        lc = self.label_counts
        if datasets:
            lc = lc[lc["dataset"].isin(datasets)]
        lc = lc.groupby("label")["n"].sum().sort_values(ascending=False)
        return list(lc.index)

    def encode_query(self, image: Image.Image) -> np.ndarray:
        # same preprocessing as the archive: aspect-preserving letterbox to a square, then the encoder; the last
        # query is kept, so the search and the finding estimate of one image share one pass of the model
        if self._q_cache is not None and self._q_cache[0] is image:
            return self._q_cache[1]
        q = self.encoder.encode([letterbox(image, self.image_size)])[0]
        self._q_cache = (image, q)
        return q

    def predicted_findings(self, image: Image.Image) -> tuple[np.ndarray, list[str]] | None:
        """The finding classifier's probabilities for the query and its confident findings (None without one)."""
        if self.finding_model is None:
            return None
        prob = self.finding_model.predict(self.encode_query(image))[0]
        return prob, self.finding_model.confident(prob)

    def run_predicted(self, image: Image.Image, k: int = 5, datasets=None, findings=None, diversified: bool = True,
                      lang: str = "en") -> tuple[Outcome, KeywordResult | None, list[str]]:
        """'Match predicted findings': the archived exams labelled with the findings the classifier predicts
        confidently for the query (keyword evidence: labels, MeSH tags, report sentences), ranked by similarity to
        it; with no confident finding, the plain image search (third value empty)."""
        pred = self.predicted_findings(image)
        confident = pred[1] if pred else []
        if not confident:   # the evaluated fallback: plain visual similarity
            return self.run(image, k, datasets, None, findings, diversified, lang, "appearance"), None, []
        query = Query(", ".join(confident), include=list(confident), mode="any")
        out, kres = self.run_keyword("", image, k, datasets, findings, "any", diversified, lang, parsed=query)
        return out, kres, confident

    def ranks_by_findings(self, rank_by: str | None = None) -> bool:
        return self.ranking is not None and (rank_by or self.rank_default) == "findings"

    def run(self, image: Image.Image, k: int = 5, datasets=None, labels=None, findings=None,
            diversified: bool = True, lang: str = "en", rank_by: str | None = None) -> Outcome:
        """Encode, then (unless the guard is off) image-type check + search + similarity threshold. Ranked by
        finding similarity (projected RAD-DINO) when available and chosen, else by BiomedCLIP's visual similarity."""
        q = self.encode_query(image)
        if self.ranks_by_findings(rank_by):
            refusal = type_refusal(self.index, self.guard, q, lang) if self.guard is not None else None
            if refusal is not None:      # no RAD-DINO pass for an image the archive does not cover
                return refusal
            return projected_search(self.index, self.guard, self.ranking, self.archive_embeddings(), q,
                                    self.ranking.encode(image), int(k), datasets or None, labels or None,
                                    findings or None, diversified, lang)
        if self.guard is not None:
            return guarded_search(self.index, self.guard, q, int(k), datasets or None, labels or None, findings or None,
                                  diversified, lang)
        res = self.index.search(q, k=int(k), labels=labels or None, datasets=datasets or None, findings=findings or None)
        if res.empty:
            return Outcome("no_match", res, float("nan"), None, 0, tr("no_match_filters", lang))
        return Outcome("ok", res, float("nan"), float(res["score"].max()), 0, "")

    def run_region(self, image: Image.Image, box, k: int = 5, datasets=None, findings=None,
                   diversified: bool = True, lang: str = "en") -> tuple[Outcome, dict]:
        """Region search (see region.py). Returns the outcome and, per result index_id, the matched cells."""
        q = self.encode_query(image)
        if self.guard is not None:
            refusal = type_refusal(self.index, self.guard, q, lang)
            if refusal is not None:
                return refusal, {}
        ts = float(knn_type_scores(self.index, q, self.guard.k)[0]) if self.guard is not None else float("nan")
        cells = box_to_cells(box, image.width, image.height, self.image_size, self.regions.grid)
        q_cells = cell_features(self.encoder, [letterbox(image, self.image_size)], self.regions.grid)[0]
        mask = self.index.filter_mask(None, datasets or None, findings or None)
        cand = None if mask is None else np.flatnonzero(mask)
        if cand is not None and not len(cand):
            return Outcome("no_match", self.index.meta.iloc[0:0], ts, None, 0, tr("no_match_filters", lang)), {}
        scores, moves = self.regions.scores(q_cells, cells, cand)
        n = min(len(scores), max(5 * k, 50) if diversified else k)
        order = np.argsort(-scores, kind="stable")[:n]
        ids = order if cand is None else cand[order]
        res = self.index.results(ids, scores[order])
        plain = res.head(k)
        res = diversify(res, self.index, k) if diversified else plain
        left_out = len(set(plain.index) - set(res.index))
        res = res.reset_index(drop=True)
        res["rank"] = np.arange(1, len(res) + 1)
        r0, r1, c0, c1 = cells
        windows = {int(i): (r0 + dr, r1 + dr, c0 + dc, c1 + dc) for i, (dr, dc) in zip(ids, moves[order])}
        msg = tr("region_note", lang)
        if left_out:
            continued = bool(len(set(res["index_id"]) - set(plain["index_id"])))
            msg += " " + left_out_message(left_out, len(plain), continued, lang)
        return Outcome("ok", res, ts, float(res["score"].max()), 0, msg, left_out), windows

    def archive_embeddings(self) -> np.ndarray:
        if self._archive_emb is None:
            self._archive_emb = self.index.index.reconstruct_n(0, len(self.index))
        return self._archive_emb

    def run_text(self, text: str, image: Image.Image | None = None, weight: float = DEFAULT_WEIGHT, k: int = 5,
                 datasets=None, findings=None, diversified: bool = True, lang: str = "en") -> Outcome:
        """Text-only search, or image + text (z-scored sum, see textsearch.py). Scores are not calibrated."""
        emb, ts = self.archive_embeddings(), float("nan")
        mask = self.index.filter_mask(None, datasets or None, findings or None)
        cand = np.arange(len(emb)) if mask is None else np.flatnonzero(mask)
        if not len(cand):
            return Outcome("no_match", self.index.meta.iloc[0:0], ts, None, 0, tr("no_match_filters", lang))
        text_scores = emb[cand] @ self.text_encoder.encode([text])[0]
        if image is None:
            scores = text_scores
        else:
            q = self.encode_query(image)
            if self.guard is not None:
                refusal = type_refusal(self.index, self.guard, q, lang)
                if refusal is not None:
                    return refusal
                ts = float(knn_type_scores(self.index, q, self.guard.k)[0])
            scores = fuse(emb[cand] @ q, text_scores, float(weight))
        n = min(len(cand), max(5 * k, 50) if diversified else k)
        order = np.argsort(-scores, kind="stable")[:n]
        res = self.index.results(cand[order], scores[order])
        plain = res.head(k)
        res = diversify(res, self.index, k) if diversified else plain
        left_out = len(set(plain.index) - set(res.index))
        res = res.reset_index(drop=True)
        res["rank"] = np.arange(1, len(res) + 1)
        msg = tr("text_note", lang)
        if left_out:
            continued = bool(len(set(res["index_id"]) - set(plain["index_id"])))
            msg += " " + left_out_message(left_out, len(plain), continued, lang)
        return Outcome("ok", res, ts, float(res["score"].max()), 0, msg, left_out)

    def run_keyword(self, text: str, image: Image.Image | None = None, k: int = 5, datasets=None, findings=None,
                    mode: str = "all", diversified: bool = True, lang: str = "en",
                    parsed: Query | None = None) -> tuple[Outcome, KeywordResult]:
        """Keyword search (keyword.py): archived exams whose labels or report name the query's findings. With an
        image, the image-type check runs and the matches are ranked by similarity to it within each evidence group
        (no similarity threshold: the keywords decide what matches)."""
        query = parsed or parse_query(text)
        ts, sim, empty = float("nan"), None, self.index.meta.iloc[0:0]
        if not query.include:
            return Outcome("no_concept", empty, ts, None, 0, ""), KeywordResult(query, mode, [], {})
        if image is not None:
            q = self.encode_query(image)
            if self.guard is not None:
                refusal = type_refusal(self.index, self.guard, q, lang)
                if refusal is not None:
                    return refusal, KeywordResult(query, mode, [], {})
                ts = float(knn_type_scores(self.index, q, self.guard.k)[0])
            sim = self.archive_embeddings() @ q
        mask = self.index.filter_mask(None, datasets or None, findings or None)
        kres = self.keywords.search(query, mode, mask, sim)
        if not kres.matches:
            return Outcome("no_match", empty, ts, None, 0, ""), kres
        top = kres.matches[:min(len(kres.matches), max(5 * k, 50) if diversified else k)]
        ids = np.array([m.row for m in top], dtype=np.int64)
        res = self.index.results(ids, sim[ids] if sim is not None else np.full(len(ids), np.nan, np.float32))
        res["tier"] = [m.tier for m in top]
        res["matched"] = [m.n for m in top]
        res["evidence"] = [m.evidence for m in top]
        plain = res.head(k)
        res = diversify(res, self.index, k) if diversified else plain
        left_out = len(set(plain.index) - set(res.index))
        res = res.reset_index(drop=True)
        res["rank"] = np.arange(1, len(res) + 1)
        msg = tr("kw_left_out_one" if left_out == 1 else "kw_left_out_many", lang, m=left_out) if left_out else ""
        best = float(np.nanmax(res["score"])) if sim is not None else None
        return Outcome("ok", res, ts, best, 0, msg, left_out), kres

    def search(self, image: Image.Image, k: int = 5, datasets=None, labels=None) -> pd.DataFrame:
        return self.run(image, k, datasets, labels).results

    def describe(self, lang: str = "en") -> str:
        """Markdown for the 'About this archive' accordion: archive, guard and model details."""
        meta = self.index.meta
        counts = meta["dataset"].value_counts()
        inst = meta.groupby("dataset")["institution"].first() if "institution" in meta else {}
        n_reports = int((meta.get("report", pd.Series(dtype=str)).astype(str).str.len() > 0).sum())
        num = lambda n: count(n, lang)  # noqa: E731
        rows = "\n".join(f"| {dataset_name(d, lang)} | {inst[d] if d in inst else ''} | {num(n)} |"
                         for d, n in counts.items())
        md = (tr("about_archive", lang, n=num(len(self.index)), s=len(counts), r=num(n_reports)) + "\n\n"
              + tr("about_table", lang) + "\n|---|---|---|\n" + rows + "\n\n")
        if self.guard is None:
            md += tr("about_guard_off", lang) + "\n\n"
        else:
            sims = ", ".join(f"{dataset_name(d, lang)} {dec(t, 3, lang)}" for d, t in sorted(self.guard.sim_thresholds.items()))
            md += tr("about_guard", lang, types=self.guard.supported_types(lang), thr=self.guard.type_threshold,
                     k=self.guard.k, sims=sims, alpha=self.guard.alpha) + "\n\n"
        md += tr("about_model", lang, name=self.encoder.name, dim=self.encoder.dim, itype=self.index.index_type)
        if self.hosted:
            md += "\n\n" + tr("about_hosted", lang)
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
    mode: str = "image"                 # "image" | "region" | "text" | "combined"
    score_label: str = "similarity"
    lang: str = "en"


def search_view(service: SimiRadService, query: Image.Image | None, k: int, datasets=None, labels=None,
                findings=None, diversified: bool = True, reports_first: bool = True, box=None, text: str | None = None,
                weight: float = DEFAULT_WEIGHT, lang: str = "en", kw_mode: str = "all",
                use_model: bool = False, match_findings: bool = False, rank_by: str | None = None) -> ResultView:
    """Run one search: region search when `box` is given (and region features exist); keyword search when `text`
    is given (alone or with the image), or the model-based text search instead when `use_model` (and the text
    encoder exists); else image search. With `reports_first`, exams that have a report are listed before those
    without one; each keeps its rank (#n)."""
    lang = normalize(lang)
    windows, mode, extra = {}, "image", ""
    text = (text or "").strip()
    if query is not None and box is not None and service.regions is not None:
        out, windows = service.run_region(query, box, k, datasets, findings, diversified, lang)
        mode = "region"
        if text:
            extra = " " + tr("text_unused", lang)
    elif text and use_model and service.text_encoder is not None:
        out = service.run_text(text, query, weight, k, datasets, findings, diversified, lang)
        mode = "text" if query is None else "combined"
        extra = " " + _in_lang(service.text_short, lang)
    elif text:
        out, kres = service.run_keyword(text, query, k, datasets, findings, kw_mode, diversified, lang)
        return keyword_view(service, out, kres, query, bool(datasets or findings), reports_first, lang)
    elif match_findings and service.finding_model is not None:
        out, kres, confident = service.run_predicted(query, k, datasets, findings, diversified, lang)
        if kres is not None:
            return keyword_view(service, out, kres, query, bool(datasets or findings), reports_first, lang,
                                extra_note=tr("pf_matched", lang, f=_names(confident, lang)))
        extra = " " + tr("pf_fallback", lang)
    else:
        out = service.run(query, k=k, datasets=datasets, labels=labels, findings=findings, diversified=diversified,
                          lang=lang, rank_by=rank_by)
        if service.ranks_by_findings(rank_by):
            mode = "findings"
            extra = " " + tr("rank_note", lang)
    label = tr(f"score_{mode}", lang)
    if out.status != "ok":
        return ResultView(out.message, pd.DataFrame(columns=TABLE_COLUMNS), [], query, lang=lang)  # refusal / none
    res, reordered = reports_first_order(out.results) if reports_first else (out.results, False)
    images = [service.display_image(r) for _, r in res.iterrows()]
    if mode == "region":   # outline the matched region of each exam
        images = [draw_box(im, cells_to_box(windows[int(r["index_id"])], im.width, im.height, service.image_size,
                                            service.regions.grid)) for im, (_, r) in zip(images, res.iterrows())]
    dist = res["label"].value_counts()
    what = tr(f"what_{mode}", lang, q=escape(text)) if mode in ("text", "combined") else tr(f"what_{mode}", lang)
    summary = (tr("summary", lang, n=len(res), what=what, label=label, hi=float(res["score"].max()),
                  lo=float(res["score"].min()))
               + "  \n" + tr("labels_line", lang) + ", ".join(f"{lab} x{n}" for lab, n in dist.items()))
    if reordered:
        summary += "  \n" + tr("reordered", lang)
    if mode in ("image", "findings"):
        summary += predicted_line(service, query, lang)
    if out.message or extra:
        summary += f"  \n_{(out.message + extra).strip()}_"
    return ResultView(summary, res, images, query, mode=mode, score_label=label, lang=lang)


def predicted_line(service: SimiRadService, query: Image.Image | None, lang: str) -> str:
    """'  \nModel estimate of this X-ray's findings (not a diagnosis): **pneumonia** 0.98 · opacity 0.19' (markdown);
    the three most probable findings, those the model is confident about in bold."""
    pred = service.predicted_findings(query) if query is not None else None
    if pred is None:
        return ""
    prob, confident = pred
    top = [j for j in np.argsort(-prob)[:3] if prob[j] >= 0.05]
    if not top:
        return ""
    def shown(p: float) -> str:   # two decimals; never "1.00": the model is never certain
        return f"> {dec(0.99, 2, lang)}" if p >= 0.995 else dec(p, 2, lang)

    names = [(f"**{escape(tr_finding(VOCAB[j], lang))}**" if VOCAB[j] in confident else escape(tr_finding(VOCAB[j], lang)))
             + f" {shown(float(prob[j]))}" for j in top]
    return "  \n" + tr("pf_line", lang, f=" · ".join(names))


def _names(concepts, lang: str) -> str:
    return ", ".join(f"**{escape(tr_finding(c, lang))}**" for c in concepts)


def keyword_what(kres: KeywordResult, lang: str) -> str:
    """'**pneumonia**', 'all of **effusion**, **cardiomegaly** without **pneumothorax**' (markdown)."""
    q = kres.query
    what = _names(q.include, lang) if len(q.include) == 1 else \
        tr("kw_what_any" if kres.mode == "any" else "kw_what_all", lang, a=_names(q.include, lang))
    return what + (tr("kw_without", lang, a=_names(q.exclude, lang)) if q.exclude else "")


def keyword_reports_first(res: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Exams with a report first within each evidence group (tier, matched findings); the group order is kept."""
    if res.empty:
        return res, False
    with_report = res.apply(has_report, axis=1).to_numpy(bool)
    keys = list(zip(res["tier"].map({"definite": 0, "possible": 1}), -res["matched"], ~with_report))
    order = sorted(range(len(res)), key=lambda i: keys[i])
    return res.iloc[order], order != list(range(len(res)))


def keyword_view(service: SimiRadService, out: Outcome, kres: KeywordResult, query: Image.Image | None,
                 filtered: bool, reports_first: bool, lang: str, extra_note: str = "") -> ResultView:
    """Summary and results of a keyword search (see SimiRadService.run_keyword)."""
    mode = "keyword" if query is None else "keyword_image"
    q = kres.query
    notes = [tr("kw_unused", lang, w=", ".join(q.unused))] if q.unused else []
    if extra_note:
        notes.insert(0, extra_note)
    if out.status == "no_concept":
        msg = tr("kw_only_exclude", lang, q=escape(q.text)) if q.exclude else tr(
            "kw_no_concept", lang, q=escape(q.text), vocab=", ".join(tr_finding(c, lang) for c in CONCEPTS))
        if service.text_encoder is not None and not q.exclude:
            msg += " " + tr("kw_try_model", lang, label=tr("kw_model_label", lang))
        return ResultView(msg, pd.DataFrame(columns=TABLE_COLUMNS), [], query, mode=mode, lang=lang)
    if out.status == "unsupported":      # the image-type check refused the image: nothing else applies to it
        return ResultView(out.message, pd.DataFrame(columns=TABLE_COLUMNS), [], query, mode=mode, lang=lang)
    if out.status != "ok":
        msg = tr("kw_no_match_filters" if filtered else "kw_no_match", lang, what=keyword_what(kres, lang))
        if notes:
            msg += "  \n_" + " ".join(notes) + "_"
        return ResultView(msg, pd.DataFrame(columns=TABLE_COLUMNS), [], query, mode=mode, lang=lang)
    res, reordered = keyword_reports_first(out.results) if reports_first else (out.results, False)
    images = [service.display_image(r) for _, r in res.iterrows()]
    d = sum(c["definite"] for c in kres.counts.values())
    p = sum(c["possible"] for c in kres.counts.values())
    parts = []
    for ds in sorted(kres.counts, key=lambda x: -sum(kres.counts[x].values())):
        c = kres.counts[ds]
        name = dataset_name(ds, lang)
        parts.append(tr("kw_source_split", lang, name=name, n=c["definite"] + c["possible"], d=c["definite"],
                        p=c["possible"]) if c["possible"] else f"{name} {count(c['definite'], lang)}")
    lines = [tr("kw_summary", lang, n=kres.total, what=keyword_what(kres, lang), d=d, p=p),
             tr("kw_by_source", lang, s=" · ".join(parts)),
             tr("kw_order_image" if query is not None else "kw_order_plain", lang)
             + (" " + tr("kw_order_any", lang) if kres.mode == "any" and len(q.include) > 1 else "")]
    no_report = [dataset_name(ds, lang) for ds in sorted(kres.counts) if ds not in service.keywords.report_datasets]
    if no_report:
        notes.append(tr("kw_no_report", lang, s=", ".join(no_report)))
    if reordered:
        notes.append(tr("kw_reordered", lang))
    if out.message:
        notes.append(out.message)
    notes.append(tr("kw_definitions", lang))
    summary = "  \n".join(lines) + (predicted_line(service, query, lang) if extra_note else "") \
        + "  \n_" + " ".join(notes) + "_"
    return ResultView(summary, res, images, query, mode=mode, score_label=tr("score_image", lang), lang=lang)


def view_outputs(service: SimiRadService, view: ResultView, heatmaps: bool = False):
    """(summary markdown, cards html, gallery items, metadata table) for a search."""
    res, lang = view.results, view.lang
    if res.empty:
        return view.summary, "", [], pd.DataFrame(columns=TABLE_COLUMNS)
    summary = view.summary
    if heatmaps and view.mode not in ("image", "keyword_image"):
        why = {"region": "heat_not_region", "findings": "heat_not_findings"}.get(view.mode, "heat_not_text")
        summary += "  \n_" + tr(why, lang) + "_"
        heatmaps = False
    elif heatmaps and 0 < service.heat_max < len(res):
        summary += "  \n_" + tr("heat_limited", lang, n=service.heat_max) + "_"
    cards = render_cards(res, view.images, service.overlays(view) if heatmaps else None, view.score_label, lang)
    gallery_items = [(im, f"#{r['rank']} " + (tr(f"kw_{r['tier']}", lang) if "tier" in r and pd.isna(r["score"])
                                              else dec(r["score"], 3, lang)) + f" · {r['label']}")
                     for im, (_, r) in zip(view.images, res.iterrows())]
    tab = res.assign(score=res["score"].astype("float64").round(4)).reindex(columns=TABLE_COLUMNS, fill_value="")
    return summary, cards, gallery_items, tab


def respond(service: SimiRadService, query: Image.Image, k: int, datasets=None, labels=None, findings=None,
            diversified: bool = True, reports_first: bool = True, heatmaps: bool = False, lang: str = "en"):
    """(summary markdown, cards html, gallery items, metadata table) for one query."""
    view = search_view(service, query, k, datasets, labels, findings, diversified, reports_first, lang=lang)
    return view_outputs(service, view, heatmaps)


def caption(label, lang: str) -> str:
    """Example caption: a plain string, or {"en": ..., "fr": ...}."""
    return _in_lang(label, lang)


def build_ui(service: SimiRadService, default_k: int = 5, examples: list | None = None,
             default_datasets: list[str] | None = None) -> gr.Blocks:
    """Header, then the working area: query (examples, image, search, filters) on the left, results on the right.
    Secondary information sits in a closed 'About this archive' accordion; the disclaimer is a fixed footer.
    Labels are translated in the browser (gr.I18n, language from `?lang=`); generated text uses the language read
    from the page URL when it loads."""
    default_datasets = [d for d in (default_datasets or []) if d in service.datasets]
    examples = examples or []
    heat_info = {lang: tr("heat_note", lang) + (tr("heat_note_cpu", lang, n=service.heat_max, s=service.heat_seconds)
                                                if service.heat_max > 0 else "") for lang in LANGS}
    model_info = {lang: _in_lang(service.text_note, lang) for lang in LANGS}
    p10 = service.rank_p10 or (float("nan"), float("nan"))
    rank_info = {lang: tr("rank_info", lang, old=p10[0], new=p10[1]) for lang in LANGS}
    keys = ["examples_label", "query_label", "search", "text_label", "text_placeholder", "text_info", "pf_match_label",
            "pf_match_info",
            "kw_mode_label", "kw_model_label", "region_accordion", "region_picker", "clear_region", "source_label",
            "finding_label", "topk_label", "diverse_label", "reports_first_label", "heat_label", "dicom_accordion",
            "dicom_label", "viewer_accordion", "table_accordion", "about_accordion"]
    keys.append("rank_label")
    i18n = gr.I18n(**{lang: {**{k: STRINGS[k][lang] for k in keys}, "heat_info": heat_info[lang],
                             "model_info": model_info[lang], "rank_info": rank_info[lang]} for lang in LANGS})
    rank_choices = lambda lang: [(tr("rank_findings", lang), "findings"), (tr("rank_appearance", lang), "appearance")]  # noqa: E731
    kw_choices = lambda lang: [(tr("kw_all", lang), "all"), (tr("kw_any", lang), "any")]  # noqa: E731
    with gr.Blocks(title="SimiRad", analytics_enabled=False) as demo:
        lang_state = gr.State("en")
        gr.HTML(f"<h1>SimiRad</h1><p>{both('tagline')}</p>", elem_id="sr-header")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=380):
                if examples:
                    example_strip = gr.Gallery(value=[(p, caption(lab, "en")) for p, lab in examples],
                                               columns=min(6, len(examples)), rows=1, height="auto",
                                               allow_preview=False, object_fit="cover", buttons=[], interactive=False,
                                               elem_id="sr-examples", label=i18n("examples_label"))
                image = gr.Image(type="pil", label=i18n("query_label"), height=280, sources=["upload", "clipboard"],
                                 alt_text=tr("query_alt", "en"), elem_id="sr-query")
                btn = gr.Button(i18n("search"), variant="primary", size="lg", elem_id="sr-search")
                rank_by = gr.Radio(rank_choices("en"), value=service.rank_default, label=i18n("rank_label"),
                                   info=i18n("rank_info"), visible=service.ranking is not None, elem_id="sr-rank")
                text_q = gr.Textbox(label=i18n("text_label"), lines=1, max_lines=3,
                                    placeholder=i18n("text_placeholder"), info=i18n("text_info"), elem_id="sr-text")
                kw_mode = gr.Radio(kw_choices("en"), value="all", label=i18n("kw_mode_label"), visible=False,
                                   elem_id="sr-kw-mode")
                use_model = gr.Checkbox(value=False, label=i18n("kw_model_label"), info=i18n("model_info"),
                                        visible=False, elem_id="sr-use-model")
                with gr.Accordion(i18n("region_accordion"), open=False, visible=service.regions is not None,
                                  elem_id="sr-region"):
                    region_picker = gr.Image(type="pil", interactive=False, height=260, buttons=[], elem_id="sr-picker",
                                             alt_text=tr("region_picker_alt", "en"), label=i18n("region_picker"))
                    region_status = gr.Markdown(both("region_idle"))
                    clear_region = gr.Button(i18n("clear_region"), size="sm", variant="secondary")
                gr.HTML(f"<div class='sr-filters-title'>{both('filters')}</div>")
                with gr.Row(elem_id="sr-filters"):
                    datasets = gr.Dropdown(service.source_choices("en"), value=default_datasets, multiselect=True,
                                           label=i18n("source_label"), min_width=150)
                    labels = gr.Dropdown(service.finding_choices(default_datasets, "en"), value=[], multiselect=True,
                                         label=i18n("finding_label"), min_width=130)
                    k = gr.Number(value=default_k, minimum=1, maximum=20, step=1, precision=0,
                                  label=i18n("topk_label"), min_width=80)
                diverse = gr.Checkbox(value=True, label=i18n("diverse_label"))
                reports_first = gr.Checkbox(value=True, label=i18n("reports_first_label"))
                match_pf = gr.Checkbox(value=False, label=i18n("pf_match_label"), info=i18n("pf_match_info"),
                                       visible=service.finding_model is not None, elem_id="sr-match")
                heat = gr.Checkbox(value=False, label=i18n("heat_label"), info=i18n("heat_info"), elem_id="sr-heat")
                with gr.Accordion(i18n("dicom_accordion"), open=False):
                    dicom = gr.File(label=i18n("dicom_label"), file_types=[".dcm", ".dicom"], type="filepath")
            with gr.Column(scale=6, min_width=480):
                summary = gr.Markdown(f"<div class='sr-empty'>{both('empty_state')}</div>")
                cards = gr.HTML()
                with gr.Accordion(i18n("viewer_accordion"), open=False, visible=False) as viewer:
                    gallery = gr.Gallery(columns=5, height=300, object_fit="contain", allow_preview=True,
                                         show_label=False)
                with gr.Accordion(i18n("table_accordion"), open=False, visible=False) as table_box:
                    table = gr.Dataframe(headers=TABLE_COLUMNS, interactive=False, wrap=True)
        view_state = gr.State(None)
        box_state = gr.State(None)
        with gr.Accordion(i18n("about_accordion"), open=False):
            gr.Markdown(service.describe("en"), elem_classes=["l-en"])
            gr.Markdown(service.describe("fr"), elem_classes=["l-fr"])
        gr.HTML(f"<footer>{both('disclaimer')}</footer>", elem_id="sr-footer")

        def on_load(request: gr.Request):
            lang = normalize((request.query_params.get("lang") if request is not None else None) or "en")
            updates = [lang]
            if examples:
                updates.append(gr.Gallery(value=[(p, caption(lab, lang)) for p, lab in examples]))
            updates += [gr.Dropdown(choices=service.source_choices(lang)),
                        gr.Dropdown(choices=service.finding_choices(default_datasets, lang)), tr("region_idle", lang),
                        gr.Radio(choices=kw_choices(lang)), gr.Radio(choices=rank_choices(lang))]
            return updates

        def on_datasets(ds, lang):
            return gr.Dropdown(choices=service.finding_choices(ds, lang), value=[])

        def on_example(evt: gr.SelectData):
            return Image.open(examples[evt.index][0]), None

        def picker_view(img, box_state):
            """The query copy shown in the region picker, with the first corner or the snapped region drawn."""
            if img is None:
                return None
            shown = img.convert("RGB").copy()
            shown.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.BICUBIC)
            f = shown.width / img.width
            if box_state and box_state.get("box"):
                cells = box_to_cells(box_state["box"], img.width, img.height, service.image_size)
                x0, y0, x1, y1 = cells_to_box(cells, img.width, img.height, service.image_size)
                shown = draw_box(shown, (x0 * f, y0 * f, x1 * f, y1 * f))
            elif box_state and box_state.get("first"):
                x, y = box_state["first"]
                r = max(4, round(shown.width / 60))
                shown = draw_box(shown, (x * f - r, y * f - r, x * f + r, y * f + r))
            return shown

        def on_query(img, lang):
            return picker_view(img, None), None, tr("region_idle", lang)

        def on_pick(img, box_state, lang, evt: gr.SelectData):
            if img is None:
                return None, None, tr("region_idle", lang)
            scale = img.width / picker_view(img, None).width
            x, y = evt.index[0] * scale, evt.index[1] * scale
            if not box_state or box_state.get("box") or not box_state.get("first"):
                state = {"first": (x, y)}
                return picker_view(img, state), state, tr("region_first", lang)
            (x0, y0) = box_state["first"]
            state = {"box": (min(x0, x), min(y0, y), max(x0, x), max(y0, y))}
            r0, r1, c0, c1 = box_to_cells(state["box"], img.width, img.height, service.image_size)
            status = tr("region_selected", lang, r0=r0 + 1, r1=r1 + 1, c0=c0 + 1, c1=c1 + 1)
            return picker_view(img, state), state, status

        def on_clear(img, lang):
            return picker_view(img, None), None, tr("region_idle", lang)

        def on_search(img, dcm, ds, lb, topk, div, first, show_heat, box_state, text, mode, model, match, rank, lang):
            query = _read_query(img, dcm)
            text = (text or "").strip()
            if query is None and not text:
                raise gr.Error(tr("missing_query", lang))
            topk = int(min(20, max(1, topk or 5)))
            box = box_state.get("box") if (box_state and dcm is None) else None
            view = search_view(service, query, topk, ds, None, lb, div, first, box, text, DEFAULT_WEIGHT, lang,
                               mode or "all", bool(model), bool(match), rank or None)
            text, html, items, tab = view_outputs(service, view, show_heat)
            shown = bool(html)
            return text, html, items, tab, gr.Accordion(visible=shown), gr.Accordion(visible=shown), view

        def on_heat(view, show_heat):
            if view is None or view.results.empty:
                return gr.HTML(), gr.Markdown()
            summary_md, html = view_outputs(service, view, show_heat)[:2]
            return html, summary_md

        load_outputs = [lang_state] + ([example_strip] if examples else []) + [datasets, labels, region_status,
                                                                                kw_mode, rank_by]
        demo.load(on_load, inputs=None, outputs=load_outputs)
        if examples:
            example_strip.select(on_example, None, [image, dicom])
        datasets.change(on_datasets, inputs=[datasets, lang_state], outputs=labels)
        search_inputs = [image, dicom, datasets, labels, k, diverse, reports_first, heat, box_state, text_q, kw_mode,
                         use_model, match_pf, rank_by, lang_state]
        search_outputs = [summary, cards, gallery, table, viewer, table_box, view_state]
        btn.click(on_search, inputs=search_inputs, outputs=search_outputs)
        text_q.submit(on_search, inputs=search_inputs, outputs=search_outputs)
        text_q.change(lambda t: (gr.Radio(visible=bool((t or "").strip())),
                                 gr.Checkbox(visible=bool((t or "").strip()) and service.text_encoder is not None)),
                      inputs=text_q, outputs=[kw_mode, use_model])
        image.change(on_query, inputs=[image, lang_state], outputs=[region_picker, box_state, region_status])
        region_picker.select(on_pick, inputs=[image, box_state, lang_state],
                             outputs=[region_picker, box_state, region_status])
        clear_region.click(on_clear, inputs=[image, lang_state], outputs=[region_picker, box_state, region_status])
        heat.change(on_heat, inputs=[view_state, heat], outputs=[cards, summary])
    demo.sr_i18n = i18n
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
            examples.append((str(p), example_caption(name, view if len(rows) > 1 else "")))
    ood_img, _ = store_paths(cfg.path("store_dir"), "ood_dermoscopy", "test")
    if service.guard is not None and ood_img.exists():  # demonstrates the "unsupported image type" answer
        p = out_dir / "unsupported_dermoscopy_example.png"
        if not p.exists():
            Image.fromarray(np.load(ood_img, mmap_mode="r")[0]).save(p)
        examples.append((str(p), {lang: tr("ex_unsupported", lang) for lang in LANGS}))
    return examples


def example_caption(name: str, view: str = "") -> dict[str, str]:
    """Caption of an example query in each language, e.g. 'IU X-Ray, frontal' / 'IU X-Ray, de face'."""
    out = {}
    for lang in LANGS:
        short = ("Kermany (pédiatrique)" if lang == "fr" and name == "kermany"
                 else EXAMPLE_NAMES.get(name, DATASET_NAMES.get(name, name)))
        out[lang] = tr(f"ex_{view}", lang, name=short) if view in ("frontal", "lateral") else short
    return out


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
    service = SimiRadService(cfg, index, get_encoder(model, cfg), guard)
    if region_supported(service.encoder):
        service.regions = RegionIndex.load(d, index)   # None until `simirad-region-index` has been run
    if model == "biomedclip":                          # the zero-shot image tower shares BiomedCLIP's text space
        service.text_encoder = LazyTextEncoder(service.encoder.device)
        csv = cfg.path("results_dir") / "text_search.csv"
        service.text_note = {lang: quality_note(csv, False, lang) for lang in LANGS}
        service.text_short = {lang: quality_note(csv, True, lang) for lang in LANGS}
    attach_findings(cfg, service, model)
    if model == "biomedclip" and (cfg["app"].get("ranking") or "findings") in RANKINGS:
        service.ranking = load_ranking(cfg, index.meta)            # all five sources (local only)
        service.rank_p10 = RANK_P10["local"]
    return service


def attach_findings(cfg: Config, service: SimiRadService, model: str | None = None,
                    directory: str | os.PathLike | None = None) -> None:
    """The finding classifier trained on the app's own embeddings (simirad-findings), when it exists for the app's
    encoder (same model, same dimension): the app shows its estimate for every image query and offers 'Match
    predicted findings'. It reads the encoder's embedding, so no second model runs. A hosted bundle uses only the
    classifier shipped in it (`directory`)."""
    from .findings import FindingPredictor

    service.finding_model = None
    try:
        pred = FindingPredictor(cfg, model or cfg["app"]["model"], directory)
    except FileNotFoundError:
        return
    if pred.dim == service.encoder.dim:
        service.finding_model = pred


def load_hosted_service(cfg: Config, bundle: str | os.PathLike) -> SimiRadService:
    """The online demo: index, guard, region features, display JPEGs and examples from a bundle written by
    `simirad-build-space` (no local dataset files needed)."""
    import pyarrow.parquet as pq
    import torch

    threads = int(cfg["app"].get("cpu_threads") or 0)
    if threads:
        torch.set_num_threads(threads)
    bundle = Path(bundle)
    d = bundle / "index"
    index = SimiIndex.load(d)
    guard = Guard.load(d / GUARD_FILE)
    if not guard.matches(index):
        raise SystemExit("The bundle's guard was calibrated for a different archive than its index.")
    service = SimiRadService(cfg, index, get_encoder(cfg["app"]["model"], cfg), guard)
    service.hosted = True
    service.images_bytes = {}
    for f in sorted((bundle / "images").glob("*.parquet")):
        t = pq.read_table(f)
        service.images_bytes.update(zip(t.column("index_id").to_pylist(), t.column("jpeg").to_pylist()))
    missing = len(index) - len(service.images_bytes)
    if missing:
        raise SystemExit(f"The bundle has no display image for {missing} archive images.")
    if region_supported(service.encoder):
        service.regions = RegionIndex.load(d, index)
    service.text_encoder = LazyTextEncoder(service.encoder.device)
    csv = bundle / "text_search.csv"
    service.text_note = {lang: quality_note(csv, False, lang) for lang in LANGS}
    service.text_short = {lang: quality_note(csv, True, lang) for lang in LANGS}
    attach_findings(cfg, service, directory=bundle / "findings")
    proj = bundle / "findings" / "projection.npy"                  # public sources only (projected.py)
    if proj.exists():
        service.ranking = load_ranking(cfg, index.meta, public=True, archive=np.load(proj),
                                       head_path=bundle / "findings" / "raddino_projection.pt")
        service.rank_p10 = RANK_P10["public"]
    return service


def hosted_examples(bundle: str | os.PathLike) -> list:
    bundle = Path(bundle)
    spec = json.loads((bundle / "examples" / "examples.json").read_text(encoding="utf-8"))
    return [(str(bundle / "examples" / e["file"]), e["caption"]) for e in spec]


def make_hosted_demo(cfg: Config, bundle: str | os.PathLike) -> gr.Blocks:
    set_seed(cfg.seed)
    service = load_hosted_service(cfg, bundle)
    demo = build_ui(service, cfg["app"]["top_k"], hosted_examples(bundle), cfg["app"].get("default_datasets"))
    demo.sr_allowed_paths = [str(Path(bundle) / "examples")]   # Gradio serves files only from allowed folders
    return demo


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
    """Launch with the app's CSS, translations and page middleware (also used by scripts/screenshots.py and the
    online demo)."""
    origins = tuple(cfg["app"].get("embed_origins") or EMBED_ORIGINS)
    return demo.launch(server_name=cfg["app"]["server_name"], server_port=port or cfg["app"]["server_port"],
                       share=share, css=CSS, theme=THEME, i18n=getattr(demo, "sr_i18n", None), ssr_mode=False,
                       allowed_paths=getattr(demo, "sr_allowed_paths", None),
                       app_kwargs={"middleware": [Middleware(PageSetup, origins=origins)]}, **kwargs)


if __name__ == "__main__":
    main()
