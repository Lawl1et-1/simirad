"""Build and publish the online demo: a public Hugging Face Space serving the public part of the archive.

    simirad-build-space            write the bundle to deploy.bundle_dir
    simirad-build-space --upload   ... then push it to deploy.dataset_repo and the app to deploy.space_repo

Only the sources in `deploy.public_sources` are published: their licences allow a public, non-commercial demo
with attribution (IU X-Ray CC BY-NC-ND 4.0, NIH ChestX-ray14, Kermany CC BY 4.0). The NLM tuberculosis sets
(Montgomery, Shenzhen) ask not to share the data outside a research group, so they never leave this machine.

The bundle holds:
  index/      FAISS index + metadata of the public archive (no local file paths), its own guard recalibrated
              on the public sources' validation splits, and their region features
  images/     display JPEGs (deploy.display_size px, longest side) in parquet shards, keyed by index id
  examples/   the example queries (held-out exams + the dermoscopy guard demo) with EN/FR captions
  text_search.csv, guard_public.md, README.md (dataset card: sources, licences, citations)
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

DROP_COLUMNS = ("image_path", "store", "store_row")      # point at local files: not part of the bundle
SHARD_ROWS = 2000
SPACE_DIR = Path(__file__).resolve().parents[2] / "deploy" / "space"


def public_rows(meta: pd.DataFrame, sources: list[str]) -> np.ndarray:
    return np.flatnonzero(meta["dataset"].isin(list(sources)).to_numpy())


def subset_index(index, rows: np.ndarray):
    """A new exact index with only `rows` (in order) and their metadata, local paths removed."""
    from .index import SimiIndex

    emb = index.index.reconstruct_n(0, len(index))[rows]
    meta = index.meta.iloc[rows].drop(columns=[c for c in DROP_COLUMNS if c in index.meta]).reset_index(drop=True)
    out = SimiIndex(index.dim, index_type="flat", model=index.model)
    out.add(emb, meta)
    return out


def display_jpeg(service, row, size: int, quality: int) -> bytes:
    img = service.display_image(row)
    img.thumbnail((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)   # no EXIF written
    return buf.getvalue()


def write_images(service, meta: pd.DataFrame, out_dir: Path, size: int, quality: int) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for s in tqdm(range(0, len(meta), SHARD_ROWS), desc="display images"):
        part = meta.iloc[s:s + SHARD_ROWS]
        jpegs = [display_jpeg(service, r, size, quality) for _, r in part.iterrows()]
        pq.write_table(pa.table({"index_id": np.arange(s, s + len(part), dtype=np.int64), "jpeg": jpegs}),
                       out_dir / f"images-{s // SHARD_ROWS:03d}.parquet", compression="none")
        total += sum(map(len, jpegs))
    return total


def guard_report(cfg, index, guard, model: str, archives: list[dict]) -> str:
    """Genuine test queries of the public sources and the out-of-type sets against the public guard."""
    from .calibrate import _ood_embeddings
    from .embed import load_embeddings
    from .evaluate import to_markdown
    from .guard import auroc, knn_type_scores

    rows, genuine = [], []
    for d in archives:
        q = load_embeddings(cfg, model, d["name"], "query")
        ts = knn_type_scores(index, q, guard.k)
        genuine.append(ts)
        top, _ = index.search_raw(q, 5, datasets=[d["name"]])
        kept = (top >= guard.sim_threshold(d["name"])) & (ts >= guard.type_threshold)[:, None]
        rows.append({"set": f"{d['name']} test queries", "n": len(q), "type check passed": np.mean(ts >= guard.type_threshold),
                     "answered (>=1 result)": np.mean(kept.any(axis=1)), "AUROC vs genuine": np.nan})
    genuine = np.concatenate(genuine)
    holder = {}
    for spec in cfg["guard"].get("ood_sets", []):
        try:
            emb = _ood_embeddings(cfg, model, spec, holder)
        except (FileNotFoundError, RuntimeError):
            continue
        ts = knn_type_scores(index, emb, guard.k)
        rows.append({"set": f"{spec['name']} (unsupported type)", "n": len(emb),
                     "type check passed": np.mean(ts >= guard.type_threshold), "answered (>=1 result)": np.nan,
                     "AUROC vs genuine": auroc(genuine, ts)})
    table = pd.DataFrame(rows)
    sims = ", ".join(f"{k} {v:.4f}" for k, v in sorted(guard.sim_thresholds.items()))
    return ("## Guard of the online demo (public archive)\n\n"
            f"Recalibrated on the validation splits of {', '.join(d['name'] for d in archives)} (alpha = {guard.alpha}): "
            f"image-type threshold {guard.type_threshold:.4f}; similarity thresholds {sims}.\n\n"
            + to_markdown(table) + "\n")


def dataset_card(counts: dict[str, int], guard_md: str) -> str:
    total = sum(counts.values())
    lines = "\n".join(f"| {k} | {v:,} |" for k, v in counts.items())
    return f"""---
license: other
license_name: mixed-source-licences
pretty_name: SimiRad public archive (online demo bundle)
tags: [medical-imaging, chest-x-ray, image-retrieval]
---

# SimiRad public archive

Files used by the [SimiRad online demo](https://huggingface.co/spaces/Lawl1et-1/simirad): {total:,} chest X-rays
(display copies, longest side 512 px), their metadata and reports, a FAISS index of their BiomedCLIP embeddings,
region features and the guard calibration. Code and documentation: https://github.com/Lawl1et-1/simirad.

**Research prototype, not a medical device. Not for clinical use.**

| Source | Images |
|---|---|
{lines}

## Licences and attribution (each source keeps its own terms)

- **IU X-Ray** (Indiana University Chest X-ray Collection, Open-i, U.S. National Library of Medicine):
  [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Non-commercial use only; images and
  reports are shared unmodified apart from format and size. Demner-Fushman et al., JAMIA 2016.
- **NIH ChestX-ray14** (NIH Clinical Center, subset `images_001`): no restrictions on use; please cite Wang et al.,
  CVPR 2017, and acknowledge the NIH Clinical Center.
- **Kermany et al.** (Guangzhou Women and Children's Medical Center, Mendeley Data):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kermany et al., Cell 2018.

The Montgomery and Shenzhen tuberculosis sets are **not** included: NLM asks not to share them outside a research
group. Full citations, checksums and known biases: [DATA.md](https://github.com/Lawl1et-1/simirad/blob/main/DATA.md).

{guard_md}
"""


def build_bundle(cfg, out: Path) -> Path:
    from .app import SimiRadService, example_caption, write_examples
    from .calibrate import calibrate_guard
    from .config import indexed_datasets
    from .guard import GUARD_FILE
    from .index import SimiIndex, index_dir
    from .guard import index_fingerprint
    from .region import REGION_FILE, REGION_META, RegionIndex

    dcfg, model = cfg["deploy"], cfg["app"]["model"]
    sources = list(dcfg["public_sources"])
    src_dir = index_dir(cfg, model, cfg["app"].get("index_type", cfg["index"]["type"]))
    full = SimiIndex.load(src_dir)
    rows = public_rows(full.meta, sources)
    public = subset_index(full, rows)
    print(f"[deploy] public archive: {len(public):,} of {len(full):,} images "
          f"({', '.join(f'{k} {v:,}' for k, v in public.meta['dataset'].value_counts().items())})")
    if out.exists():
        shutil.rmtree(out)
    (out / "index").mkdir(parents=True)
    public.save(out / "index")

    archives = [d for d in indexed_datasets(cfg) if d["name"] in sources]
    gcfg = cfg["guard"]
    guard, _, _ = calibrate_guard(cfg, public, model, archives, float(gcfg["alpha"]), int(gcfg["type_check_k"]))
    guard.save(out / "index" / GUARD_FILE)
    guard_md = guard_report(cfg, public, guard, model, archives)
    (out / "guard_public.md").write_text(guard_md, encoding="utf-8")
    (cfg.path("results_dir") / "guard_public.md").write_text(guard_md, encoding="utf-8")
    print(guard_md)

    regions = RegionIndex.load(src_dir, full)
    if regions is not None:
        sub = np.lib.format.open_memmap(out / "index" / REGION_FILE, mode="w+", dtype=np.float16,
                                        shape=(len(rows), *regions.cells.shape[1:]))
        for s in range(0, len(rows), 2048):
            sub[s:s + 2048] = regions.cells[rows[s:s + 2048]]
        sub.flush()
        del sub
        (out / "index" / REGION_META).write_text(json.dumps({"model": model, "grid": regions.grid,
                                                             "dim": int(regions.cells.shape[-1]), "size": len(rows),
                                                             "fingerprint": index_fingerprint(public)}, indent=2),
                                                 encoding="utf-8")

    service = SimiRadService(cfg, full, SimpleNamespace(name=model, dim=full.dim), None)
    meta = full.meta.iloc[rows].reset_index(drop=True)
    size = write_images(service, meta, out / "images", int(dcfg.get("display_size", 512)),
                        int(dcfg.get("jpeg_quality", 85)))
    print(f"[deploy] display images: {size / 1e6:.0f} MB")

    (out / "examples").mkdir()
    spec = []
    for path, cap in write_examples(cfg, SimpleNamespace(datasets=sources, guard=guard)):
        shutil.copy2(path, out / "examples" / Path(path).name)
        spec.append({"file": Path(path).name, "caption": cap if isinstance(cap, dict) else example_caption(cap)})
    (out / "examples" / "examples.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(cfg.path("results_dir") / "text_search.csv", out / "text_search.csv")
    counts = public.meta["dataset"].value_counts().to_dict()
    (out / "README.md").write_text(dataset_card(counts, guard_md), encoding="utf-8")
    return out


def stage_space(staging: Path) -> Path:
    """The Space repository: deploy/space/* plus the simirad package (src/simirad)."""
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(SPACE_DIR, staging)
    shutil.copytree(Path(__file__).resolve().parent, staging / "src" / "simirad",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return staging


def upload(cfg, bundle: Path, staging: Path) -> None:
    from huggingface_hub import HfApi

    api, dcfg = HfApi(), cfg["deploy"]
    api.create_repo(dcfg["dataset_repo"], repo_type="dataset", exist_ok=True, private=False)
    api.upload_large_folder(repo_id=dcfg["dataset_repo"], repo_type="dataset", folder_path=str(bundle))
    api.create_repo(dcfg["space_repo"], repo_type="space", space_sdk="gradio", exist_ok=True, private=False)
    api.upload_folder(repo_id=dcfg["space_repo"], repo_type="space", folder_path=str(staging),
                      commit_message="Update the SimiRad demo")
    print(f"[deploy] https://huggingface.co/spaces/{dcfg['space_repo']}")


def main(argv: list[str] | None = None) -> None:
    from .config import load_config, set_seed

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--upload", action="store_true", help="push the bundle and the Space to Hugging Face")
    ap.add_argument("--skip-build", action="store_true", help="upload an existing bundle")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    bundle = Path(cfg["deploy"]["bundle_dir"])
    if not args.skip_build:
        build_bundle(cfg, bundle)
    staging = stage_space(bundle.parent / "simirad_space")
    print(f"[deploy] bundle {bundle}  space files {staging}")
    if args.upload:
        upload(cfg, bundle, staging)


if __name__ == "__main__":
    main()
