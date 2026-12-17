import numpy as np
import pandas as pd
import pytest
from PIL import Image

from simirad.data import FolderDataset, label_to_str, subsample


def _write_dicom(path, value=1000):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.PatientName, ds.PatientID = "Doe^Jane", "MRN-123456"
    ds.PatientBirthDate, ds.PatientSex, ds.PatientAge = "19700101", "F", "055Y"
    ds.PatientAddress = "1 Hospital Road"
    ds.OtherPatientIDs = "XYZ"
    ds.InstitutionName, ds.ReferringPhysicianName = "General Hospital", "House^Gregory"
    ds.AccessionNumber, ds.StudyDate, ds.StudyTime = "ACC42", "20240101", "120000"
    ds.Modality, ds.BodyPartExamined = "CR", "CHEST"
    item = Dataset()
    item.PatientName = "Nested^Name"
    item.CodeMeaning = "keep me"
    ds.ProcedureCodeSequence = Sequence([item])
    ds.add_new(0x00091001, "LO", "private vendor tag")
    ds.Rows, ds.Columns = 32, 48
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    arr = np.linspace(0, value, 32 * 48, dtype=np.float32).reshape(32, 48).astype(np.uint16)
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_dicom_anonymization_strips_patient_and_private_tags(tmp_path):
    import pydicom

    from simirad.dicom_io import anonymize_dataset, has_patient_tags, read_dicom, write_anonymized_copy

    src = tmp_path / "raw.dcm"
    _write_dicom(src)
    ds = pydicom.dcmread(str(src))
    assert has_patient_tags(ds)
    old_study_uid = ds.StudyInstanceUID
    anonymize_dataset(ds)
    assert not has_patient_tags(ds)
    present = {e.keyword for e in ds.iterall()}
    for kw in ["PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge", "PatientAddress",
               "OtherPatientIDs", "InstitutionName", "ReferringPhysicianName", "AccessionNumber",
               "StudyDate", "StudyTime"]:
        assert kw not in present, kw
    assert not any(e.tag.is_private for e in ds.iterall())
    assert ds.StudyInstanceUID != old_study_uid
    assert ds.ProcedureCodeSequence[0].CodeMeaning == "keep me"
    assert "PatientName" not in ds.ProcedureCodeSequence[0]
    assert ds.PatientIdentityRemoved == "YES"

    img, safe = read_dicom(src)
    assert img.size == (48, 32) and img.mode == "L"
    assert safe == {"Modality": "CR", "BodyPartExamined": "CHEST"}
    dst = tmp_path / "clean" / "anon.dcm"
    write_anonymized_copy(src, dst)
    assert not has_patient_tags(pydicom.dcmread(str(dst)))
    assert "Doe^Jane" not in dst.read_bytes().decode("latin-1")
    assert "MRN-123456" not in dst.read_bytes().decode("latin-1")


def test_folder_dataset_from_subfolders(tmp_path):
    for label in ["normal", "nodule"]:
        (tmp_path / label).mkdir()
        for i in range(10):
            Image.fromarray(np.full((50, 60), i * 20, np.uint8)).save(tmp_path / label / f"{i}.png")
    _write_dicom(tmp_path / "nodule" / "scan.dcm")
    archive = FolderDataset(tmp_path, split="archive", query_fraction=0.3, image_size=64)
    query = FolderDataset(tmp_path, split="query", query_fraction=0.3, image_size=64)
    assert len(archive) + len(query) == 21
    assert set(archive.df["path"]).isdisjoint(set(query.df["path"]))
    assert set(archive.df["label"]) | set(query.df["label"]) == {"normal", "nodule"}
    rec = archive[0]
    assert rec.image.size == (64, 64) and rec.image.mode == "RGB"
    assert archive.get_array(0).shape == (64, 64, 3)
    # deterministic split
    again = FolderDataset(tmp_path, split="archive", query_fraction=0.3, image_size=64)
    assert list(again.df["path"]) == list(archive.df["path"])
    dcm_rows = [i for i, p in enumerate(list(archive.df["path"]) + list(query.df["path"])) if p.endswith(".dcm")]
    assert len(dcm_rows) == 1


def test_folder_dataset_from_csv_with_reports(tmp_path):
    rows = []
    for i in range(6):
        p = tmp_path / f"img{i}.png"
        Image.fromarray(np.full((20, 20, 3), i * 30, np.uint8)).save(p)
        rows.append({"path": p.name, "label": "a" if i < 3 else "b", "report": f"report {i}",
                     "split": "train" if i % 2 == 0 else "test"})
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)
    arch = FolderDataset(tmp_path, split="archive", labels_csv=tmp_path / "labels.csv", image_size=32)
    assert len(arch) == 3
    assert arch[0].report == "report 0" and arch[0].label == "a"


def test_subsample_and_labels():
    a = subsample(100, 10, seed=1)
    assert len(a) == 10 and (np.diff(a) > 0).all()
    np.testing.assert_array_equal(a, subsample(100, 10, seed=1))
    assert len(subsample(5, None, 0)) == 5
    names = {0: "atelectasis", 1: "effusion", 2: "mass"}
    assert label_to_str(np.array([0, 0, 0]), names, multi_label=True) == "no finding"
    assert label_to_str(np.array([1, 0, 1]), names, multi_label=True) == "atelectasis + mass"
    assert label_to_str(np.array([2]), names, multi_label=False) == "mass"
