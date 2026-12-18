"""Step 1 of the pipeline: turn every configured source into a prepared store.

For each dataset and each role (archive = indexed, query = held out for evaluation) this writes
  data/store/<name>_<role>.npy      uint8 images, memory-mapped by later steps
  data/store/<name>_<role>.parquet  metadata (item_id, dataset, split, label, report, source)

Usage:  simirad-prepare [--config config.yaml] [--only chestmnist ...] [--force]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import ROLES, dataset_entries, load_config, set_seed
from .data import ImageDataset, MedMNISTDataset, build_source, store_paths

META_COLUMNS = ["item_id", "dataset", "split", "label", "report", "source"]


def write_store(ds: ImageDataset, img_path, meta_path, chunk: int = 512) -> None:
    first = ds.get_array(0)
    arr = np.lib.format.open_memmap(img_path, mode="w+", dtype=np.uint8, shape=(len(ds), *first.shape))
    rows = []
    if isinstance(ds, MedMNISTDataset):  # fast path: slice the (memory-mapped) source array
        for s in tqdm(range(0, len(ds), chunk), desc=f"{ds.name}/{ds.split}"):
            idx = ds.indices[s:s + chunk]
            arr[s:s + len(idx)] = ds.images[idx]
        for i in range(len(ds)):
            j = int(ds.indices[i])
            rows.append({"item_id": f"{ds.name}/{ds.split}/{j}", "dataset": ds.name, "split": ds.split,
                         "label": ds.label_of(i), "report": "", "source": f"{ds.path.name}:{ds.source_split}[{j}]"})
    else:
        for i in tqdm(range(len(ds)), desc=f"{ds.name}/{ds.split}"):
            rec = ds[i]
            a = np.asarray(rec.image)
            if a.shape != first.shape:
                raise ValueError(f"Image {rec.source} has shape {a.shape}, expected {first.shape}")
            arr[i] = a
            rows.append({**{k: getattr(rec, k) for k in META_COLUMNS},
                         **{k: str(v) for k, v in rec.extra.items()}})  # report fields, study_id, image_path...
    arr.flush()
    del arr
    meta = pd.DataFrame(rows)
    extra = [c for c in meta.columns if c not in META_COLUMNS]
    meta[extra] = meta[extra].fillna("")
    meta[META_COLUMNS + extra].to_parquet(meta_path, index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", nargs="*", help="dataset names to prepare (default: all)")
    ap.add_argument("--force", action="store_true", help="rebuild stores that already exist")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    store_dir = cfg.path("store_dir")
    roots = {k: cfg.cache_path(k) for k in ("medmnist", "iu_xray", "nih_cxr14", "kermany", "nlm_tb", "mimic_cxr")
             if k in cfg["cache"]}
    image_size = cfg["embedding"]["image_size"]
    for ds_cfg in dataset_entries(cfg, args.only):  # disabled datasets only when named with --only
        for role in ROLES:
            img_path, meta_path = store_paths(store_dir, ds_cfg["name"], role)
            if img_path.exists() and meta_path.exists() and not args.force:
                print(f"[prepare] {ds_cfg['name']}/{role}: exists, skipping")
                continue
            ds = build_source(ds_cfg, role, roots, cfg.seed, image_size)
            if len(ds) == 0:
                print(f"[prepare] {ds_cfg['name']}/{role}: no images for this role, skipping")
                continue
            ds.split = role  # stores are keyed by role, not by the source split name
            write_store(ds, img_path, meta_path)
            labels = pd.read_parquet(meta_path)["label"].value_counts()
            print(f"[prepare] {ds_cfg['name']}/{role}: {len(ds)} images, {len(labels)} labels; "
                  f"top: {labels.head(3).to_dict()}")


if __name__ == "__main__":
    main()
