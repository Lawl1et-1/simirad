"""Config loading, path resolution and seed handling."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))

    def cache_path(self, key: str) -> Path:
        """Resolve a path from the `cache` section (absolute, machine-specific) and create it."""
        p = Path(self.raw["cache"][key])
        if not p.is_absolute():
            p = self.root / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    def path(self, key: str) -> Path:
        """Resolve a path from the `paths` section relative to the repo root and create it."""
        p = Path(self.raw["paths"][key])
        if not p.is_absolute():
            p = self.root / p
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw=raw, root=path.resolve().parent)


CACHE_ENV = {
    "huggingface": ("HF_HOME",),
    "torch": ("TORCH_HOME",),
    "tmp": ("TMP", "TEMP", "TMPDIR", "GRADIO_TEMP_DIR"),
    "matplotlib": ("MPLCONFIGDIR",),
}


def apply_cache_env(path: str | os.PathLike | None = None) -> dict[str, str]:
    """Point every download/cache/temp location at the `cache` section of the config.

    Must run before torch hub, huggingface_hub or gradio resolve their directories, so it is
    called from `simirad/__init__.py`. The config file can be chosen with $SIMIRAD_CONFIG.
    """
    import tempfile

    path = Path(path or os.environ.get("SIMIRAD_CONFIG") or DEFAULT_CONFIG)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        cache = (yaml.safe_load(f) or {}).get("cache") or {}
    applied = {}
    for key, env_names in CACHE_ENV.items():
        if not cache.get(key):
            continue
        p = Path(cache[key])
        if not p.is_absolute():
            p = path.resolve().parent / p
        p.mkdir(parents=True, exist_ok=True)
        for name in env_names:
            os.environ[name] = str(p)
            applied[name] = str(p)
    if "tmp" in cache:
        tempfile.tempdir = os.environ["TMP"]
    return applied


ROLES = ("archive", "query", "val")  # archive = indexed; query = held-out test; val = held-out calibration


def dataset_entries(cfg: "Config", only: list[str] | None = None) -> list[dict]:
    """Enabled datasets from config.yaml, or exactly the ones named in `only` (an explicit request wins over
    `enabled: false`, e.g. to prepare/embed the optional DermaMNIST benchmark)."""
    if only:
        known = {d["name"] for d in cfg["datasets"]}
        unknown = sorted(set(only) - known)
        if unknown:
            raise SystemExit(f"Unknown dataset(s) {unknown}; known: {sorted(known)}")
        return [d for d in cfg["datasets"] if d["name"] in only]
    return [d for d in cfg["datasets"] if d.get("enabled", True)]


def indexed_datasets(cfg: "Config", only: list[str] | None = None) -> list[dict]:
    """Datasets that go into the app's archive (FAISS index): enabled and `index` not false."""
    return [d for d in dataset_entries(cfg, only) if d.get("index", True)]


def benchmark_kind(ds_cfg: dict) -> str | None:
    """'main', 'extra' or None. `benchmark: true` (default) means main."""
    b = ds_cfg.get("benchmark", True)
    if b is True or b == "main":
        return "main"
    if b == "extra":
        return "extra"
    return None


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed) for reproducible subsampling and inference."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:  # pragma: no cover
        pass


def resolve_device(pref: str = "auto") -> str:
    import torch

    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cuda" and not torch.cuda.is_available():
        print("[simirad] CUDA requested but not available, falling back to CPU")
        return "cpu"
    return pref
