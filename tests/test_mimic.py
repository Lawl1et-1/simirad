"""MIMIC-CXR-JPG loader (sources.build_mimic_cxr) on a tiny synthetic release: nothing is downloaded."""

import pandas as pd
import pytest

from simirad.config import load_config
from simirad.sources import MIMIC_FILES, build_mimic_cxr, mimic_report_sections


def _release(root, with_reports=True):
    meta = pd.DataFrame({
        "dicom_id": ["d1", "d2", "d3", "d4", "d5"],
        "subject_id": [10000032, 10000032, 11000011, 12000012, 13000013],
        "study_id": [50000001, 50000001, 51000001, 52000001, 53000001],
        "ViewPosition": ["PA", "LATERAL", "AP", "PA", "PA"],
    })
    chex = pd.DataFrame({
        "subject_id": [10000032, 11000011, 12000012, 13000013],
        "study_id": [50000001, 51000001, 52000001, 53000001],
        "Pleural Effusion": [1.0, -1.0, None, None], "Pneumonia": [-1.0, 1.0, None, None],
        "Cardiomegaly": [0.0, None, None, None], "Support Devices": [None, None, None, 1.0],
        "No Finding": [None, None, 1.0, None],
    })
    split = pd.DataFrame({"dicom_id": ["d1", "d2", "d3", "d4", "d5"], "study_id": [50000001] * 2 + [51000001, 52000001, 53000001],
                          "subject_id": meta["subject_id"], "split": ["train", "train", "validate", "test", "train"]})
    meta.to_csv(root / MIMIC_FILES[0], index=False)
    chex.to_csv(root / MIMIC_FILES[1], index=False)
    split.to_csv(root / f"{MIMIC_FILES[2]}.gz", index=False, compression="gzip")       # .gz is read too
    if with_reports:
        rp = root / "reports" / "files" / "p10" / "p10000032"
        rp.mkdir(parents=True)
        (rp / "s50000001.txt").write_text("EXAMINATION: CHEST PA\n\nFINDINGS: Small right pleural effusion.\n"
                                          "No pneumothorax.\n\nIMPRESSION: Effusion; pneumonia not excluded.\n")


def test_labels_splits_views_and_reports(tmp_path):
    _release(tmp_path)
    df = build_mimic_cxr(tmp_path, reports_root=tmp_path / "reports")
    assert len(df) == 4                                     # the lateral image is left out (views: frontal)
    by = {p.split("/")[-1][:2]: r for p, r in zip(df["path"], df.to_dict("records"))}
    assert by["d1"]["path"] == "files/p10/p10000032/s50000001/d1.jpg"
    assert by["d1"]["finding_labels"] == "effusion" and by["d1"]["finding_possible"] == "pneumonia"
    assert by["d1"]["split"] == "archive" and by["d1"]["view"] == "frontal"
    assert by["d1"]["findings"] == "Small right pleural effusion. No pneumothorax."
    assert by["d1"]["impression"].startswith("Effusion")
    assert by["d3"]["finding_labels"] == "pneumonia" and by["d3"]["finding_possible"] == "effusion"
    assert by["d3"]["split"] == "val"
    assert by["d4"]["finding_labels"] == "no finding" and by["d4"]["split"] == "query"
    # only a finding outside the vocabulary: no vocabulary finding, and not "normal"
    assert by["d5"]["finding_labels"] == "" and by["d5"]["label"] == "Support Devices"
    assert set(df["patient_id"]) == {"mimic10000032", "mimic11000011", "mimic12000012", "mimic13000013"}
    assert (df["source"] == "mimic_cxr").all()


def test_all_views_and_subsample(tmp_path):
    _release(tmp_path, with_reports=False)
    assert len(build_mimic_cxr(tmp_path, views=None)) == 5
    assert build_mimic_cxr(tmp_path, views=None, max_studies=2, seed=1)["study_id"].nunique() == 2


def test_missing_release_explains_and_downloads_nothing(tmp_path):
    with pytest.raises(FileNotFoundError, match="credentialed access"):
        build_mimic_cxr(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_report_sections():
    assert mimic_report_sections("FINDINGS: a\nb\nIMPRESSION: c") == {"findings": "a b", "impression": "c"}
    assert mimic_report_sections("IMPRESSION: only this.") == {"impression": "only this."}


def test_mimic_is_off_and_never_public():
    cfg = load_config()
    entry = next(d for d in cfg["datasets"] if d["name"] == "mimic_cxr")
    assert entry["enabled"] is False
    assert "mimic_cxr" not in cfg["deploy"]["public_sources"]
