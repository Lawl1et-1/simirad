import tarfile
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from simirad.data import load_image_file
from simirad.sources import _parse_reading, build_kermany, build_nih, build_nlm_tb


def test_16bit_png_is_windowed_not_clipped(tmp_path):
    arr = (np.linspace(0, 4095, 64 * 48).reshape(64, 48)).astype(np.uint16)  # 12-bit values, like Montgomery
    Image.fromarray(arr).save(tmp_path / "x.png")
    img, _ = load_image_file(tmp_path / "x.png")
    out = np.asarray(img)
    assert img.mode == "L" and out.min() < 10 and out.max() > 245      # full 8-bit range used
    assert (out > 250).mean() < 0.05                                    # a naive convert('L') would be ~94% white


@pytest.mark.parametrize("text,sex,age,reading", [
    ("Patient's Sex: F\nPatient's Age: 027Y\nnormal", "F", "27", "normal"),
    ("male 45yrs\nnormal", "M", "45", "normal"),
    ("female 35yrs\nPTB in the left upper field", "F", "35", "PTB in the left upper field"),
])
def test_parse_reading(text, sex, age, reading):
    assert _parse_reading(text) == (sex, age, reading)


def test_nlm_tb_labels_and_patient_splits(tmp_path):
    top = tmp_path / "ChinaSet_AllFiles"
    (top / "CXR_png").mkdir(parents=True), (top / "ClinicalReadings").mkdir()
    notes = {"CHNCXR_0001_0": "male 45yrs\nnormal", "CHNCXR_0002_1": "female 30yrs\nPTB with left pleural effusion",
             "CHNCXR_0003_1": "male 60yrs\nno effusion, right upper PTB"}
    for stem, note in notes.items():
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(top / "CXR_png" / f"{stem}.png")
        (top / "ClinicalReadings" / f"{stem}.txt").write_text(note)
    df = build_nlm_tb(tmp_path, "shenzhen", seed=0, query_fraction=0.3, val_fraction=0.3).set_index("study_id")
    assert df.loc["CHNCXR_0001_0", "finding_labels"] == "no finding" and df.loc["CHNCXR_0001_0", "label"] == "normal"
    assert df.loc["CHNCXR_0002_1", "finding_labels"] == "effusion; tuberculosis"       # note adds a finding
    assert df.loc["CHNCXR_0003_1", "finding_labels"] == "tuberculosis"                 # negated effusion ignored
    assert set(df["institution"]) == {"Shenzhen No.3 People's Hospital, Guangdong"} and (df["view"] == "frontal").all()
    assert df.loc["CHNCXR_0002_1", "sex"] == "F" and df.loc["CHNCXR_0002_1", "age"] == "30"


def test_kermany_patients_and_split_leak_filter(tmp_path):
    (tmp_path / "downloads").mkdir()
    names = ["chest_xray/train/NORMAL/IM-0115-0001.jpeg", "chest_xray/train/PNEUMONIA/person1_bacteria_1.jpeg",
             "chest_xray/train/PNEUMONIA/person2_virus_5.jpeg", "chest_xray/test/PNEUMONIA/person2_virus_9.jpeg",
             "chest_xray/__MACOSX/._junk.jpeg"]
    with zipfile.ZipFile(tmp_path / "downloads" / "ChestXRay2017.zip", "w") as zf:
        for n in names:
            zf.writestr(n, b"jpeg-bytes")
    df = build_kermany(tmp_path, seed=0, val_fraction=0.0)
    assert len(df) == 3                                             # person2's train image dropped (also in test)
    p2 = df[df["patient_id"] == "kermany_p2"]
    assert list(p2["split"]) == ["query"] and p2["label"].iloc[0] == "viral pneumonia"
    assert set(df["finding_labels"]) == {"no finding", "pneumonia"}
    assert df.loc[df["patient_id"] == "kermany_im0115", "split"].iloc[0] == "archive"


def test_nih_official_test_patients_become_queries(tmp_path):
    (tmp_path / "downloads").mkdir(), (tmp_path / "meta").mkdir()
    rows = [("00000001_000.png", "Cardiomegaly|Emphysema", 0, 1, 57, "M", "PA"),
            ("00000002_000.png", "No Finding", 0, 2, 80, "F", "AP"),
            ("00000002_001.png", "Pleural_Thickening", 1, 2, 81, "F", "PA")]
    pd.DataFrame(rows, columns=["Image Index", "Finding Labels", "Follow-up #", "Patient ID", "Patient Age",
                                "Patient Sex", "View Position"]).to_csv(tmp_path / "meta" / "Data_Entry_2017_v2020.csv", index=False)
    (tmp_path / "meta" / "test_list.txt").write_text("00000002_000.png\n00000002_001.png\n")
    with tarfile.open(tmp_path / "downloads" / "images_001.tar.gz", "w:gz") as tf:
        for name, *_ in rows:
            p = tmp_path / name
            Image.fromarray(np.zeros((4, 4), np.uint8)).save(p)
            tf.add(p, arcname=f"images/{name}")
    df = build_nih(tmp_path, seed=0, val_fraction=0.0).set_index("path")
    assert df.loc["00000001_000.png", "finding_labels"] == "cardiomegaly; emphysema"
    assert df.loc["00000002_001.png", "finding_labels"] == "pleural thickening"
    assert set(df.loc[["00000002_000.png", "00000002_001.png"], "split"]) == {"query"}
    assert df.loc["00000001_000.png", "split"] == "archive" and (df["view"] == "frontal").all()
