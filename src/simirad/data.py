"""Dataset abstraction.

Every source exposes the same interface (`ImageDataset`): `len(ds)`, `ds[i] -> Record` and
`ds.get_array(i) -> uint8 HxW[xC]`. Sources:

* `MedMNISTDataset`  - MedMNIST v2 / MedMNIST+ npz files (no login needed).
* `FolderDataset`    - a local folder of PNG/JPG/DICOM files, labels from sub-folders or a CSV.
                       DICOM is anonymized on read (see `dicom_io`).
* `StoreDataset`     - the prepared, memory-mapped store written by `simirad-prepare`, which is
                       what embedding, indexing, evaluation and the app read.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DICOM_EXTS = {".dcm", ".dicom"}
NO_FINDING = "no finding"


@dataclass
class Record:
    item_id: str
    image: Image.Image
    label: str
    dataset: str
    split: str
    report: str = ""
    source: str = ""
    extra: dict = field(default_factory=dict)


class ImageDataset:
    name: str = "dataset"
    split: str = ""

    def __len__(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def __getitem__(self, i: int) -> Record:  # pragma: no cover - abstract
        raise NotImplementedError

    def get_array(self, i: int) -> np.ndarray:
        return np.asarray(self[i].image)

    def __iter__(self) -> Iterator[Record]:
        for i in range(len(self)):
            yield self[i]


def subsample(n: int, max_n: int | None, seed: int) -> np.ndarray:
    """Deterministic, sorted subsample of range(n)."""
    if max_n is None or max_n >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


# --------------------------------------------------------------------------- MedMNIST


def _npz_member(npz_path: Path, key: str) -> np.ndarray:
    """Return an npz member, memory-mapped if it is stored uncompressed, else loaded."""
    name = key + ".npy"
    with zipfile.ZipFile(npz_path) as zf:
        info = zf.getinfo(name)
        if info.compress_type == zipfile.ZIP_STORED:
            with zf.open(info) as f:
                version = np.lib.format.read_magic(f)
                shape, fortran, dtype = np.lib.format._read_array_header(f, version)
                header_len = f.tell()
            with open(npz_path, "rb") as raw:  # local file header precedes the data
                raw.seek(info.header_offset)
                local = raw.read(30)
                n_name = int.from_bytes(local[26:28], "little")
                n_extra = int.from_bytes(local[28:30], "little")
            offset = info.header_offset + 30 + n_name + n_extra + header_len
            return np.memmap(npz_path, dtype=dtype, mode="r", shape=shape,
                             order="F" if fortran else "C", offset=offset)
    with np.load(npz_path) as npz:
        return npz[key]


def medmnist_npz(flag: str, size: int, root: Path, download: bool = True) -> Path:
    """Locate (and download if needed) the MedMNIST npz for a flag/size. No login required."""
    from medmnist import INFO

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fname = f"{flag}.npz" if size == 28 else f"{flag}_{size}.npz"
    path = root / fname
    info = INFO[flag]
    md5 = info["MD5"] if size == 28 else info[f"MD5_{size}"]
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        from torchvision.datasets.utils import download_url

        url = info["url"] if size == 28 else info[f"url_{size}"]
        url = url.replace("?download=1", "") + "?download=1"
        download_url(url, root=str(root), filename=fname, md5=md5)
    verify_md5_once(path, md5)
    return path


def verify_md5_once(path: Path, md5: str) -> None:
    """Check a file against the publisher's MD5; a marker file avoids re-hashing multi-GB files every run."""
    import hashlib

    marker = path.with_name(path.name + ".md5ok")
    if marker.exists() and marker.read_text().strip() == f"{md5} {path.stat().st_size}":
        return
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != md5:
        raise RuntimeError(f"{path.name}: MD5 {h.hexdigest()} != published {md5} (corrupt download? delete it and retry)")
    marker.write_text(f"{md5} {path.stat().st_size}")


def medmnist_label_names(flag: str) -> dict[int, str]:
    from medmnist import INFO

    return {int(k): v for k, v in INFO[flag]["label"].items()}


def medmnist_task(flag: str) -> str:
    from medmnist import INFO

    return INFO[flag]["task"]


def label_to_str(label_row: np.ndarray, names: dict[int, str], multi_label: bool) -> str:
    label_row = np.asarray(label_row).ravel()
    if multi_label:
        pos = [names[i] for i in np.flatnonzero(label_row)]
        return " + ".join(pos) if pos else NO_FINDING
    return names[int(label_row[0])]


class MedMNISTDataset(ImageDataset):
    def __init__(self, flag: str, split: str, root: str | Path, size: int = 224,
                 max_samples: int | None = None, seed: int = 42, name: str | None = None,
                 download: bool = True):
        self.flag, self.split, self.size = flag, split, size
        self.source_split = split
        self.name = name or flag
        self.path = medmnist_npz(flag, size, Path(root), download=download)
        self.images = _npz_member(self.path, f"{split}_images")
        self.labels = np.asarray(_npz_member(self.path, f"{split}_labels"))
        self.indices = subsample(len(self.images), max_samples, seed)
        self.names = medmnist_label_names(flag)
        self.multi_label = medmnist_task(flag).startswith("multi-label")

    def __len__(self) -> int:
        return len(self.indices)

    def label_of(self, i: int) -> str:
        return label_to_str(self.labels[self.indices[i]], self.names, self.multi_label)

    def get_array(self, i: int) -> np.ndarray:
        return np.asarray(self.images[self.indices[i]])

    def __getitem__(self, i: int) -> Record:
        j = int(self.indices[i])
        return Record(
            item_id=f"{self.name}/{self.split}/{j}",
            image=Image.fromarray(self.get_array(i)),
            label=self.label_of(i),
            dataset=self.name,
            split=self.split,
            source=f"{self.path.name}:{self.split}[{j}]",
        )


# --------------------------------------------------------------------------- local folder


def _stable_fraction(text: str) -> float:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def load_image_file(path: str | Path) -> tuple[Image.Image, dict]:
    """Load a PNG/JPG or (anonymized) DICOM file as a PIL image."""
    path = Path(path)
    if path.suffix.lower() in DICOM_EXTS:
        from .dicom_io import read_dicom

        return read_dicom(path)
    img = Image.open(path)
    img.load()
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        # 12/16-bit radiographs (e.g. Montgomery): window to 8 bit by percentiles; convert("L") would clip
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(arr, [0.5, 99.5])
        arr = np.clip((arr - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        img = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="L")
    elif img.mode not in ("L", "RGB"):
        img = img.convert("RGB") if img.mode in ("RGBA", "P", "CMYK", "LA") else img.convert("L")
    return img, {}


def split_from_hash(f: float, query_fraction: float, val_fraction: float = 0.0) -> str:
    """Map a stable hash fraction in [0, 1) to a split: [0, q) query, [q, q+v) val, rest archive. Adding a val
    split never changes which items are queries."""
    if f < query_fraction:
        return "query"
    if f < query_fraction + val_fraction:
        return "val"
    return "archive"


def letterbox(img: Image.Image, size: int = 224, fill: int = 0) -> Image.Image:
    """Resize the longer side to `size` and pad to a square, preserving the aspect ratio (no anatomy is
    cropped or stretched). Used for both archive images and queries so they are preprocessed alike."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("RGB", (size, size), (fill, fill, fill))
    canvas.paste(img.resize((nw, nh), Image.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
    return canvas


# Columns with a fixed meaning; any other CSV column is carried into the metadata as extra text.
FOLDER_CORE_COLUMNS = ("path", "label", "report", "split")


class FolderDataset(ImageDataset):
    """Local archive of PNG/JPG/DICOM, optionally with a report per image.

    Labels come from `labels_csv` (columns: path, label, optional report, optional split, plus any extra
    metadata columns such as study_id, findings, impression) or, if no CSV is given, from the name of each
    file's parent folder (root/<label>/<file>). Without a `split` column, rows go to the query split by a
    stable hash of `group_by` (e.g. study_id, so all images of one study stay together) or of the path.
    Images are letterboxed to `image_size` (resize="pad") or stretched (resize="stretch").
    """

    def __init__(self, root: str | Path, split: str = "archive", labels_csv: str | Path | None = None,
                 query_fraction: float = 0.1, max_samples: int | None = None, seed: int = 42, val_fraction: float = 0.0,
                 name: str = "local", image_size: int = 224, group_by: str | None = None,
                 resize: str = "pad"):
        self.root = Path(root)
        self.name, self.split, self.image_size, self.resize = name, split, image_size, resize
        if resize not in ("pad", "stretch"):
            raise ValueError("resize must be 'pad' or 'stretch'")
        if labels_csv:
            df = pd.read_csv(labels_csv)
            if "path" not in df or "label" not in df:
                raise ValueError("labels_csv needs at least the columns 'path' and 'label'")
            df["path"] = df["path"].astype(str)
        else:
            files = sorted(p for p in self.root.rglob("*")
                           if p.is_file() and p.suffix.lower() in IMAGE_EXTS | DICOM_EXTS)
            df = pd.DataFrame({
                "path": [p.relative_to(self.root).as_posix() for p in files],
                "label": [p.parent.name if p.parent != self.root else "unlabeled" for p in files],
            })
        if "report" not in df:
            df["report"] = ""
        df["report"] = df["report"].fillna("").astype(str)
        if "split" not in df:
            if group_by and group_by not in df:
                raise ValueError(f"group_by column {group_by!r} not in labels_csv")
            keys = df[group_by].astype(str) if group_by else df["path"]
            df["split"] = [split_from_hash(_stable_fraction(k), query_fraction, val_fraction) for k in keys]
        df["split"] = df["split"].replace({"train": "archive", "test": "query"})
        df = df[df["split"] == split].reset_index(drop=True)
        self.extra_columns = [c for c in df.columns if c not in FOLDER_CORE_COLUMNS]
        df[self.extra_columns] = df[self.extra_columns].fillna("").astype(str)
        self.df = df.iloc[subsample(len(df), max_samples, seed)].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def file_path(self, i: int) -> Path:
        p = Path(self.df.at[i, "path"])
        return p if p.is_absolute() else self.root / p

    def _load(self, i: int) -> tuple[Image.Image, dict]:
        img, meta = load_image_file(self.file_path(i))
        if self.resize == "pad":
            img = letterbox(img, self.image_size)
        else:
            img = img.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        return img, meta

    def get_array(self, i: int) -> np.ndarray:
        return np.asarray(self._load(i)[0])

    def __getitem__(self, i: int) -> Record:
        img, meta = self._load(i)
        row = self.df.iloc[i]
        extra = {**{c: row[c] for c in self.extra_columns}, **meta,
                 # original file, so the app can show it at full resolution (not for DICOM: it holds PHI)
                 "image_path": "" if self.file_path(i).suffix.lower() in DICOM_EXTS else str(self.file_path(i))}
        return Record(item_id=f"{self.name}/{self.split}/{row['path']}", image=img,
                      label=str(row["label"]), dataset=self.name, split=self.split,
                      report=row["report"], source=str(row["path"]), extra=extra)


# --------------------------------------------------------------------------- prepared store


def store_paths(store_dir: Path, name: str, role: str) -> tuple[Path, Path]:
    return store_dir / f"{name}_{role}.npy", store_dir / f"{name}_{role}.parquet"


class StoreDataset(ImageDataset):
    """Prepared images (memory-mapped uint8 .npy) + metadata (.parquet)."""

    def __init__(self, store_dir: str | Path, name: str, role: str):
        img_path, meta_path = store_paths(Path(store_dir), name, role)
        self.images = np.load(img_path, mmap_mode="r")
        self.meta = pd.read_parquet(meta_path)
        self.name, self.split = name, role

    def __len__(self) -> int:
        return len(self.meta)

    def get_array(self, i: int) -> np.ndarray:
        return np.asarray(self.images[i])

    def __getitem__(self, i: int) -> Record:
        row = self.meta.iloc[i]
        core = {"item_id", "dataset", "split", "label", "report", "source"}
        return Record(item_id=row["item_id"], image=Image.fromarray(self.get_array(i)),
                      label=row["label"], dataset=row["dataset"], split=row["split"],
                      report=row["report"], source=row["source"],
                      extra={k: v for k, v in row.items() if k not in core})


def build_source(cfg_ds: dict, role: str, roots: dict[str, Path], seed: int, image_size: int = 224) -> ImageDataset:
    """Instantiate the dataset described by one entry of `config.yaml: datasets` for a role.

    `roots` maps download caches: {"medmnist": ..., "iu_xray": ...}."""
    kind = cfg_ds["type"]
    if role not in ("archive", "query", "val"):
        raise ValueError(f"unknown role {role!r}")
    max_n = cfg_ds.get({"archive": "max_archive", "query": "max_queries", "val": "max_val"}[role])
    if kind == "medmnist":
        split = cfg_ds.get({"archive": "archive_split", "query": "query_split", "val": "val_split"}[role],
                           {"archive": "train", "query": "test", "val": "val"}[role])
        return MedMNISTDataset(cfg_ds["flag"], split, roots["medmnist"], size=cfg_ds.get("size", 224),
                               max_samples=max_n, seed=seed, name=cfg_ds["name"])
    if kind == "folder":
        return FolderDataset(cfg_ds["root"], split=role, labels_csv=cfg_ds.get("labels_csv"),
                             query_fraction=cfg_ds.get("query_fraction", 0.1),
                             val_fraction=cfg_ds.get("val_fraction", 0.0), max_samples=max_n,
                             seed=seed, name=cfg_ds["name"], image_size=image_size,
                             group_by=cfg_ds.get("group_by"), resize=cfg_ds.get("resize", "pad"))
    if kind == "iu_xray":
        from .iu_xray import fetch_iu_xray

        root = Path(cfg_ds.get("root") or roots["iu_xray"])
        csv_path = fetch_iu_xray(root, query_fraction=cfg_ds.get("query_fraction", 0.05),
                                 val_fraction=cfg_ds.get("val_fraction", 0.05), seed=seed)
        return FolderDataset(root / "images", split=role, labels_csv=csv_path, max_samples=max_n, seed=seed,
                             name=cfg_ds["name"], image_size=image_size, resize=cfg_ds.get("resize", "pad"))
    if kind in ("nih_cxr14", "kermany", "montgomery", "shenzhen", "mimic_cxr"):
        from .sources import build_source_csv, image_dir

        root = Path(cfg_ds.get("root") or roots[cfg_ds.get("cache_key", kind)])
        kw = {"val_fraction": cfg_ds.get("val_fraction", 0.1)}
        if kind in ("montgomery", "shenzhen"):
            kw["query_fraction"] = cfg_ds.get("query_fraction", 0.2)
        if kind == "mimic_cxr":                         # official split; optional reports, views, subsample
            kw = {"reports_root": cfg_ds.get("reports_root"), "views": cfg_ds.get("views", ["frontal"]),
                  "max_studies": cfg_ds.get("max_studies")}
        csv_path = build_source_csv(kind, root, seed=seed, **kw)
        return FolderDataset(image_dir(kind, root), split=role, labels_csv=csv_path, max_samples=max_n, seed=seed,
                             name=cfg_ds["name"], image_size=image_size, resize=cfg_ds.get("resize", "pad"))
    raise ValueError(f"Unknown dataset type: {kind}")
