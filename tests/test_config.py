import pytest

from simirad.config import Config, benchmark_kind, dataset_entries, indexed_datasets
from simirad.evaluate import benchmark_datasets


def _cfg():
    return Config(raw={"datasets": [
        {"name": "chest", "benchmark": True},
        {"name": "iu", "benchmark": False},
        {"name": "derma", "enabled": False, "index": False, "benchmark": "extra"},
        {"name": "bench_only", "index": False},
    ]}, root=None)


def test_dataset_roles():
    cfg = _cfg()
    assert [d["name"] for d in dataset_entries(cfg)] == ["chest", "iu", "bench_only"]
    assert [d["name"] for d in dataset_entries(cfg, ["derma"])] == ["derma"]  # explicit request wins
    assert [d["name"] for d in indexed_datasets(cfg)] == ["chest", "iu"]
    assert [d["name"] for d in benchmark_datasets(cfg, "main")] == ["chest", "bench_only"]
    assert [d["name"] for d in benchmark_datasets(cfg, "extra")] == ["derma"]
    assert [benchmark_kind(d) for d in cfg["datasets"]] == ["main", None, "extra", "main"]
    with pytest.raises(SystemExit, match="Unknown dataset"):
        dataset_entries(cfg, ["nope"])


def test_shipped_config_is_radiology_by_default():
    from simirad.config import load_config

    cfg = load_config()
    assert "dermamnist" not in [d["name"] for d in indexed_datasets(cfg)]
    assert "dermamnist" not in [d["name"] for d in benchmark_datasets(cfg, "main")]
    assert all("X-ray" in d["modality"] for d in indexed_datasets(cfg))
