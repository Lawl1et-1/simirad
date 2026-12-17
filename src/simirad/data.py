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
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        from torchvision.datasets.utils import download_url

        info = INFO[flag]
        url = info["url"] if size == 28 else info[f"url_{size}"]
        md5 = info["MD5"] if size == 28 else info[f"MD5_{size}"]
        url = url.replace("?download=1", "") + "?download=1"
        download_url(url, root=str(root), filename=fname, md5=md5)
    return path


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
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB") if img.mode in ("RGBA", "P", "CMYK") else img.convert("L")
    return img, {}


class FolderDataset(ImageDataset):
    """Local archive of PNG/JPG/DICOM.

    Labels come from `labels_csv` (columns: path, label, optional report, optional split) or,
    if no CSV is given, from the name of each file's parent folder (root/<label>/<file>).
    Without a `split` column, files are assigned to the query split by a stable hash of their
    relative path (`query_fraction`), everything else is the archive.
    """

    def __init__(self, root: str | Path, split: str = "archive", labels_csv: str | Path | None = None,
                 query_fraction: float = 0.1, max_samples: int | None = None, seed: int = 42,
                 name: str = "local", image_size: int = 224):
        self.root = Path(root)
        self.name, self.split, self.image_size = name, split, image_size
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
            df["split"] = ["query" if _stable_fraction(p) < query_fraction else "archive" for p in df["path"]]
        df["split"] = df["split"].replace({"train": "archive", "test": "query", "val": "query"})
        df = df[df["split"] == split].reset_index(drop=True)
        self.df = df.iloc[subsample(len(df), max_samples, seed)].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def _load(self, i: int) -> tuple[Image.Image, dict]:
        p = Path(self.df.at[i, "path"])
        img, meta = load_image_file(p if p.is_absolute() else self.root / p)
        img = img.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        return img, meta

    def get_array(self, i: int) -> np.ndarray:
        return np.asarray(self._load(i)[0])

    def __getitem__(self, i: int) -> Record:
        img, meta = self._load(i)
        row = self.df.iloc[i]
        return Record(item_id=f"{self.name}/{self.split}/{row['path']}", image=img,
                      label=str(row["label"]), dataset=self.name, split=self.split,
                      report=row["report"], source=str(row["path"]), extra=meta)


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
        return Record(item_id=row["item_id"], image=Image.fromarray(self.get_array(i)),
                      label=row["label"], dataset=row["dataset"], split=row["split"],
                      report=row["report"], source=row["source"])


def build_source(cfg_ds: dict, role: str, medmnist_root: Path, seed: int, image_size: int = 224) -> ImageDataset:
    """Instantiate the dataset described by one entry of `config.yaml: datasets` for a role."""
    kind = cfg_ds["type"]
    max_n = cfg_ds.get("max_archive" if role == "archive" else "max_queries")
    if kind == "medmnist":
        split = cfg_ds["archive_split" if role == "archive" else "query_split"]
        return MedMNISTDataset(cfg_ds["flag"], split, medmnist_root, size=cfg_ds.get("size", 224),
                               max_samples=max_n, seed=seed, name=cfg_ds["name"])
    if kind == "folder":
        return FolderDataset(cfg_ds["root"], split=role, labels_csv=cfg_ds.get("labels_csv"),
                             query_fraction=cfg_ds.get("query_fraction", 0.1), max_samples=max_n,
                             seed=seed, name=cfg_ds["name"], image_size=image_size)
    raise ValueError(f"Unknown dataset type: {kind}")
