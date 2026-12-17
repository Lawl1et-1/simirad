"""SimiRad Gradio app: upload an image (or a DICOM, anonymized on read) -> top-k similar archive exams.

Usage:  simirad-app [--model biomedclip] [--index-type flat|hnsw] [--port 7860]
Requires `simirad-prepare`, `simirad-embed` and `simirad-index` to have been run.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry from a medical demo

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from .config import Config, load_config, set_seed
from .data import StoreDataset, load_image_file
from .embed import Encoder, get_encoder
from .index import SimiIndex, index_dir

DISCLAIMER = (
    "**Research prototype - not a medical device.** SimiRad retrieves visually similar archived "
    "images to assist a radiologist. It does not diagnose, and the labels of retrieved exams are not "
    "a prediction for the query. Do not upload identifiable patient data; using a real archive "
    "requires ethics approval and anonymization."
)
RESULT_COLUMNS = ["rank", "score", "dataset", "label", "report", "item_id", "source"]


class SimiRadService:
    """Loads the index + encoder once and answers queries."""

    def __init__(self, cfg: Config, index: SimiIndex, encoder: Encoder):
        self.cfg, self.index, self.encoder = cfg, index, encoder
        self.store_dir = cfg.path("store_dir")
        self._stores: dict[str, np.ndarray] = {}
        meta = index.meta
        self.datasets = sorted(meta["dataset"].unique())
        self.label_counts = meta.groupby(["dataset", "label"]).size().rename("n").reset_index()

    def store_image(self, store: str, row: int) -> np.ndarray:
        if store not in self._stores:
            self._stores[store] = np.load(self.store_dir / f"{store}.npy", mmap_mode="r")
        return np.asarray(self._stores[store][row])

    def label_choices(self, datasets: list[str] | None) -> list[str]:
        lc = self.label_counts
        if datasets:
            lc = lc[lc["dataset"].isin(datasets)]
        lc = lc.groupby("label")["n"].sum().sort_values(ascending=False)
        return list(lc.index)

    def search(self, image: Image.Image, k: int = 5, datasets=None, labels=None) -> pd.DataFrame:
        q = self.encoder.encode([image])[0]
        return self.index.search(q, k=int(k), labels=labels or None, datasets=datasets or None)

    def describe(self) -> str:
        counts = self.index.meta["dataset"].value_counts()
        parts = " · ".join(f"{d} {n:,}" for d, n in counts.items())
        return (f"Archive: **{len(self.index):,} exams** ({parts}) · encoder **{self.encoder.name}** "
                f"({self.encoder.dim}-d, L2-normalized) · FAISS **{self.index.index_type}** · score = cosine similarity")


def _read_query(image, dicom_file) -> Image.Image | None:
    if dicom_file is not None:
        path = dicom_file if isinstance(dicom_file, str) else getattr(dicom_file, "name", None)
        img, _meta = load_image_file(path)  # DICOM: anonymized before pixels are read
        return img
    if image is None:
        return None
    return image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))


def build_ui(service: SimiRadService, default_k: int = 5, examples: list[str] | None = None) -> gr.Blocks:
    with gr.Blocks(title="SimiRad", analytics_enabled=False) as demo:
        gr.Markdown("# SimiRad\n### Find similar past exams")
        gr.Markdown(DISCLAIMER)
        gr.Markdown(service.describe())
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                image = gr.Image(type="pil", label="Query image (PNG/JPG)", height=300)
                dicom = gr.File(label="...or a DICOM file (anonymized on read)", file_types=[".dcm", ".dicom"],
                                type="filepath")
                datasets = gr.Dropdown(service.datasets, value=[], multiselect=True,
                                       label="Filter by archive / modality (empty = all)")
                labels = gr.Dropdown(service.label_choices(None), value=[], multiselect=True,
                                     label="Filter by label (empty = all)")
                k = gr.Slider(1, 20, value=default_k, step=1, label="Top-k")
                btn = gr.Button("Find similar exams", variant="primary")
                if examples:
                    gr.Examples(examples=[[p] for p in examples], inputs=[image], label="Example queries (held-out test images)")
            with gr.Column(scale=2):
                summary = gr.Markdown()
                gallery = gr.Gallery(label="Most similar archived exams (click to enlarge)", columns=5, height=300,
                                     object_fit="contain", allow_preview=True)
                table = gr.Dataframe(headers=RESULT_COLUMNS, interactive=False, wrap=True,
                                     label="Results with metadata")

        def on_datasets(ds):
            return gr.Dropdown(choices=service.label_choices(ds), value=[])

        def on_search(img, dcm, ds, lb, topk):
            query = _read_query(img, dcm)
            if query is None:
                raise gr.Error("Upload a query image or a DICOM file first.")
            res = service.search(query, k=topk, datasets=ds, labels=lb)
            if res.empty:
                return [], pd.DataFrame(columns=RESULT_COLUMNS), "No archived exam matches these filters."
            items = [(service.store_image(r.store, int(r.store_row)),
                      f"#{r.rank} {r.score:.3f} · {r.label}") for r in res.itertuples()]
            res = res.assign(report=res["report"].replace("", "(no report in this archive)"),
                             score=res["score"].astype("float64").round(4))
            dist = res["label"].value_counts()
            text = (f"**Top-{len(res)} neighbours** · cosine {res['score'].max():.3f} - {res['score'].min():.3f}  \n"
                    "Labels of the retrieved exams (context for the reader, *not a diagnosis*): "
                    + ", ".join(f"{lab} x{n}" for lab, n in dist.items()))
            return items, res[RESULT_COLUMNS], text

        datasets.change(on_datasets, inputs=datasets, outputs=labels)
        btn.click(on_search, inputs=[image, dicom, datasets, labels, k], outputs=[gallery, table, summary])
    return demo


def write_examples(cfg: Config, service: SimiRadService, per_dataset: int = 1) -> list[str]:
    """Save a few held-out query images as PNG examples in the temp dir (not committed: dataset licences)."""
    out_dir = Path(os.environ.get("TMP", cfg.root)) / "simirad_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    paths = []
    for name in service.datasets:
        try:
            q = StoreDataset(cfg.path("store_dir"), name, "query")
        except FileNotFoundError:
            continue
        for i in rng.choice(len(q), size=min(per_dataset, len(q)), replace=False):
            p = out_dir / f"{name}_query_{int(i)}.png"
            if not p.exists():
                Image.fromarray(q.get_array(int(i))).save(p)
            paths.append(str(p))
    return paths


def load_service(cfg: Config, model: str | None = None, index_type: str | None = None) -> SimiRadService:
    model = model or cfg["app"]["model"]
    index_type = index_type or cfg["app"].get("index_type", cfg["index"]["type"])
    d = index_dir(cfg, model, index_type)
    if not (d / "index.faiss").exists():
        raise SystemExit(f"No index at {d}. Run: simirad-prepare, simirad-embed, simirad-index --model {model} --type {index_type}")
    return SimiRadService(cfg, SimiIndex.load(d), get_encoder(model, cfg))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--index-type", default=None, choices=["flat", "hnsw"])
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--share", action="store_true", help="create a public Gradio link (off by default)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    service = load_service(cfg, args.model, args.index_type)
    demo = build_ui(service, cfg["app"]["top_k"], write_examples(cfg, service))
    demo.launch(server_name=cfg["app"]["server_name"], server_port=args.port or cfg["app"]["server_port"],
                share=args.share)


if __name__ == "__main__":
    main()
