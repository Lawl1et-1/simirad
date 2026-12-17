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
from html import escape
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry from a medical demo

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from .config import Config, load_config, set_seed
from .data import StoreDataset, letterbox, load_image_file, store_paths
from .embed import Encoder, get_encoder
from .guard import GUARD_FILE, Guard, Outcome, guarded_search
from .index import SimiIndex, index_dir

DISCLAIMER = (
    "**Research prototype - not a medical device.** SimiRad retrieves visually similar archived exams to "
    "assist a radiologist. It does not diagnose. Retrieved reports and labels describe *other patients* and "
    "are not a report or a prediction for the query. Do not upload identifiable patient data; using a real "
    "archive requires ethics approval and anonymization."
)
DATASET_NAMES = {"iu_xray": "IU X-Ray (Open-i)", "nih_cxr14": "NIH ChestX-ray14", "kermany": "Kermany pediatric",
                 "montgomery": "Montgomery TB", "shenzhen": "Shenzhen TB",
                 "chestmnist": "ChestMNIST", "pneumoniamnist": "PneumoniaMNIST",
                 "dermamnist": "DermaMNIST"}
REPORT_FIELDS = (("indication", "Indication"), ("comparison", "Comparison"), ("findings", "Findings"),
                 ("impression", "Impression"))
TABLE_COLUMNS = ["rank", "score", "dataset", "institution", "view", "finding_labels", "label", "patient_id",
                 "study_id", "item_id"]
DISPLAY_SIZE = 512  # longest side of result images


def _text(row, key: str) -> str:
    v = row.get(key, "")
    return "" if v is None or (np.ndim(v) == 0 and pd.isna(v)) else str(v).strip()


def image_data_uri(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_cards(results: pd.DataFrame, images: list[Image.Image]) -> str:
    """One card per retrieved exam: image on the left, its report on the right. All text is HTML-escaped
    (reports are data, never markup)."""
    pill = ("display:inline-block;padding:1px 8px;border-radius:999px;font-size:.85em;"
            "border:1px solid rgba(128,128,128,.5)")
    cards = []
    for (_, r), img in zip(results.iterrows(), images):
        ds = _text(r, "dataset")
        head = (f"<b>#{int(r['rank'])}</b> &middot; similarity <b>{float(r['score']):.3f}</b> &middot; "
                f"{escape(DATASET_NAMES.get(ds, ds))}")
        if _text(r, "study_id"):
            head += f" &middot; study {escape(_text(r, 'study_id'))}"
        head += f" &middot; <span style='{pill}'>{escape(_text(r, 'label'))}</span>"
        meta_bits = [b for b in (_text(r, "institution") + (f", {_text(r, 'country')}" if _text(r, "country") else ""),
                                 f"{_text(r, 'view')} view" if _text(r, "view") not in ("", "unknown") else "",
                                 f"{_text(r, 'sex')} {_text(r, 'age')}".strip()) if b]
        if meta_bits:
            head += ("<div style='font-size:.85em;opacity:.75;margin-top:.15em'>"
                     + " &middot; ".join(escape(b) for b in meta_bits) + "</div>")
        sections = [f"<p style='margin:.3em 0'><b>{title}:</b> {escape(_text(r, key))}</p>"
                    for key, title in REPORT_FIELDS if _text(r, key)]
        if not sections and _text(r, "report"):  # generic archive: free-text report
            sections = ["<p style='margin:.3em 0'>" + escape(_text(r, "report")).replace("\n", "<br>") + "</p>"]
        if sections:
            body = ("<div style='font-size:.8em;opacity:.7;margin:.35em 0 .2em'>Report of this archived exam "
                    "(a different patient), not a report of your query.</div>" + "".join(sections))
        else:
            body = ("<p style='margin:.5em 0;opacity:.8'><i>No report in this archive</i> "
                    f"(label only: {escape(_text(r, 'label'))}).</p>")
        if _text(r, "finding_labels"):
            body += (f"<p style='margin:.3em 0;font-size:.85em;opacity:.8'><b>Findings (common vocabulary):</b> "
                     f"{escape(_text(r, 'finding_labels'))}</p>")
        if _text(r, "mesh"):
            body += f"<p style='margin:.3em 0;font-size:.85em;opacity:.8'><b>MeSH:</b> {escape(_text(r, 'mesh'))}</p>"
        cards.append(
            "<div style='display:flex;gap:16px;align-items:flex-start;padding:12px;margin:0 0 12px;"
            "border:1px solid rgba(128,128,128,.35);border-radius:10px'>"
            f"<img src='{image_data_uri(img)}' alt='retrieved exam {int(r['rank'])}' "
            "style='width:260px;max-width:40%;height:auto;border-radius:6px;flex:none;background:#000'>"
            f"<div style='flex:1;min-width:0;line-height:1.45'>{head}{body}</div></div>")
    return "<div>" + "".join(cards) + "</div>"


class SimiRadService:
    """Loads the index + encoder once and answers queries."""

    def __init__(self, cfg: Config, index: SimiIndex, encoder: Encoder, guard: Guard | None = None):
        self.cfg, self.index, self.encoder, self.guard = cfg, index, encoder, guard
        self.store_dir = cfg.path("store_dir")
        self.image_size = cfg["embedding"]["image_size"]
        self._stores: dict[str, np.ndarray] = {}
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
        counts = self.index.meta["dataset"].value_counts()
        parts = " · ".join(f"{DATASET_NAMES.get(d, d)} {n:,}" for d, n in counts.items())
        n_reports = int((self.index.meta.get("report", pd.Series(dtype=str)).astype(str).str.len() > 0).sum())
        text = (f"Archive: **{len(self.index):,} images** ({parts}), **{n_reports:,} with a report** · "
                f"encoder **{self.encoder.name}** ({self.encoder.dim}-d, L2-normalized) · FAISS "
                f"**{self.index.index_type}** · similarity = cosine")
        if self.guard is None:
            return text + "  \n**Guard disabled (--no-guard): irrelevant or unsupported results can be shown.**"
        sims = ", ".join(f"{DATASET_NAMES.get(d, d)} {t:.3f}" for d, t in sorted(self.guard.sim_thresholds.items()))
        return (text + f"  \nGuard: only **{self.guard.supported_types()}** images are accepted (image-type threshold "
                f"{self.guard.type_threshold:.3f}), and matches below the similarity threshold of their archive "
                f"({sims}) are hidden. Thresholds calibrated on held-out validation images (alpha = {self.guard.alpha}).")


def _read_query(image, dicom_file) -> Image.Image | None:
    if dicom_file is not None:
        path = dicom_file if isinstance(dicom_file, str) else getattr(dicom_file, "name", None)
        img, _meta = load_image_file(path)  # DICOM: anonymized before pixels are read
        return img
    if image is None:
        return None
    return image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))


def respond(service: SimiRadService, query: Image.Image, k: int, datasets=None, labels=None, findings=None,
            diversified: bool = True):
    """(summary markdown, cards html, gallery items, metadata table) for one query."""
    out = service.run(query, k=k, datasets=datasets, labels=labels, findings=findings, diversified=diversified)
    if out.status != "ok":
        return out.message, "", [], pd.DataFrame(columns=TABLE_COLUMNS)
    res = out.results
    images = [service.display_image(r) for _, r in res.iterrows()]
    dist = res["label"].value_counts()
    text = (f"**Top-{len(res)} most similar archived exams** · similarity {res['score'].max():.3f} to "
            f"{res['score'].min():.3f}  \nLabels of the retrieved exams (context for the reader, *not a "
            "diagnosis*): " + ", ".join(f"{lab} x{n}" for lab, n in dist.items()))
    if out.message:
        text += f"  \n_{out.message}_"
    gallery_items = [(im, f"#{r['rank']} {r['score']:.3f} · {r['label']}") for im, (_, r) in zip(images, res.iterrows())]
    tab = res.assign(score=res["score"].astype("float64").round(4)).reindex(columns=TABLE_COLUMNS, fill_value="")
    return text, render_cards(res, images), gallery_items, tab


def build_ui(service: SimiRadService, default_k: int = 5, examples: list[str] | None = None,
             default_datasets: list[str] | None = None) -> gr.Blocks:
    default_datasets = [d for d in (default_datasets or []) if d in service.datasets]
    with gr.Blocks(title="SimiRad", analytics_enabled=False) as demo:
        gr.Markdown("# SimiRad\n### Find similar past exams")
        gr.Markdown(DISCLAIMER)
        gr.Markdown(service.describe())
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                image = gr.Image(type="pil", label="Query image (PNG/JPG)", height=300)
                dicom = gr.File(label="...or a DICOM file (anonymized on read)", file_types=[".dcm", ".dicom"],
                                type="filepath")
                datasets = gr.Dropdown(service.source_choices(), value=default_datasets, multiselect=True,
                                       label="Source / institution (optional, empty = all)")
                labels = gr.Dropdown(service.finding_choices(default_datasets), value=[], multiselect=True,
                                     label="Finding (optional, empty = all; results having any selected finding)")
                k = gr.Slider(1, 20, value=default_k, step=1, label="Top-k")
                diverse = gr.Checkbox(value=True, label="One result per patient (no follow-ups or near-duplicates "
                                                        "of the same patient filling the list)")
                btn = gr.Button("Find similar exams", variant="primary")
                if examples:
                    gr.Examples(examples=[[p] for p in examples], inputs=[image],
                                label="Example queries: held-out exams (not in the archive); the last one is a "
                                      "dermoscopy photo, to show the guard refusing an unsupported image")
            with gr.Column(scale=2):
                summary = gr.Markdown()
                cards = gr.HTML()
                with gr.Accordion("Image viewer (click an image to enlarge)", open=False):
                    gallery = gr.Gallery(columns=5, height=300, object_fit="contain", allow_preview=True,
                                         show_label=False)
                with gr.Accordion("Metadata table", open=False):
                    table = gr.Dataframe(headers=TABLE_COLUMNS, interactive=False, wrap=True)

        def on_datasets(ds):
            return gr.Dropdown(choices=service.finding_choices(ds), value=[])

        def on_search(img, dcm, ds, lb, topk, div):
            query = _read_query(img, dcm)
            if query is None:
                raise gr.Error("Upload a query image or a DICOM file first.")
            return respond(service, query, topk, ds, None, lb, div)

        datasets.change(on_datasets, inputs=datasets, outputs=labels)
        btn.click(on_search, inputs=[image, dicom, datasets, labels, k, diverse], outputs=[summary, cards, gallery, table])
    return demo


def write_examples(cfg: Config, service: SimiRadService, per_dataset: int = 1) -> list[str]:
    """Save a few held-out query images as PNG examples in the temp dir (not committed: dataset licences).
    For archives with studies, all images of one held-out study are used (e.g. frontal + lateral)."""
    out_dir = Path(os.environ.get("TMP", cfg.root)) / "simirad_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    order = sorted(service.datasets, key=lambda d: (d not in (cfg["app"].get("default_datasets") or []), d))
    paths = []
    for name in order:
        try:
            q = StoreDataset(cfg.path("store_dir"), name, "query")
        except FileNotFoundError:
            continue
        if "study_id" in q.meta and (q.meta["study_id"].astype(str) != "").all():
            studies = q.meta["study_id"].unique()
            study = studies[rng.integers(len(studies))]
            rows = list(np.flatnonzero((q.meta["study_id"] == study).to_numpy()))[:3]
        else:
            rows = [int(i) for i in rng.choice(len(q), size=min(per_dataset, len(q)), replace=False)]
        for i in rows:
            p = out_dir / f"{name}_query_{int(i)}.png"
            if not p.exists():
                src = _text(q.meta.iloc[int(i)], "image_path")
                img = load_image_file(src)[0] if src and Path(src).exists() else Image.fromarray(q.get_array(int(i)))
                img.save(p)
            paths.append(str(p))
    ood_img, ood_meta = store_paths(cfg.path("store_dir"), "ood_dermoscopy", "test")
    if service.guard is not None and ood_img.exists():  # demonstrates the "unsupported image type" answer
        p = out_dir / "unsupported_dermoscopy_example.png"
        if not p.exists():
            Image.fromarray(np.load(ood_img, mmap_mode="r")[0]).save(p)
        paths.append(str(p))
    return paths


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
    set_seed(cfg.seed)
    service = load_service(cfg, args.model, args.index_type, use_guard=not args.no_guard)
    demo = build_ui(service, cfg["app"]["top_k"], write_examples(cfg, service), cfg["app"].get("default_datasets"))
    demo.launch(server_name=cfg["app"]["server_name"], server_port=args.port or cfg["app"]["server_port"],
                share=args.share)


if __name__ == "__main__":
    main()
