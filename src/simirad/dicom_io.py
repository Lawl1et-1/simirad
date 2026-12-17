"""DICOM reading with anonymization.

Every DICOM is anonymized in memory *before* anything else touches it:
  * all patient tags (group 0x0010: name, ID, birth date, sex, age, address, ...) are removed,
  * all private (vendor) tags are removed,
  * other identifying attributes (physicians, institution, accession number, dates/times,
    device serials, free-text comments) are removed,
  * study/series/instance UIDs are replaced with fresh random UIDs.

Limitation: text burned into the pixel data (e.g. annotations on ultrasound or scanned films)
is NOT removed. Real archives need a pixel-level PHI review as well.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PHI_KEYWORDS = {
    "AccessionNumber",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy",
    "PhysiciansOfRecord",
    "OperatorsName",
    "RequestingPhysician",
    "ScheduledPerformingPhysicianName",
    "StationName",
    "StudyID",
    "DeviceSerialNumber",
    "DetectorID",
    "RequestAttributesSequence",
    "RequestedProcedureID",
    "ScheduledProcedureStepID",
    "PerformedProcedureStepID",
    "StudyComments",
    "ImageComments",
    "AdditionalPatientHistory",
    "AdmittingDiagnosesDescription",
    "MedicalRecordLocator",
    "OtherPatientIDsSequence",
    "IssuerOfPatientID",
    "FrameOfReferenceUID",
    "IrradiationEventUID",
    "ContentCreatorName",
}
UID_KEYWORDS = ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID")
DATE_TIME_VRS = {"DA", "DT", "TM"}


def anonymize_dataset(ds) -> "object":
    """Strip identifying information from a pydicom Dataset in place and return it."""
    from pydicom.uid import generate_uid

    ds.remove_private_tags()

    def _strip(dataset) -> None:
        to_delete = []
        for elem in dataset:
            if elem.tag.group == 0x0010:  # all patient tags
                to_delete.append(elem.tag)
            elif elem.keyword in PHI_KEYWORDS:
                to_delete.append(elem.tag)
            elif elem.VR in DATE_TIME_VRS:
                to_delete.append(elem.tag)
            elif elem.VR == "PN":  # any remaining person name
                to_delete.append(elem.tag)
            elif elem.VR == "SQ":
                for item in elem.value:
                    _strip(item)
        for tag in to_delete:
            del dataset[tag]

    _strip(ds)
    for kw in UID_KEYWORDS:
        if kw in ds:
            setattr(ds, kw, generate_uid())
    if getattr(ds, "file_meta", None) is not None and "SOPInstanceUID" in ds:
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "SimiRad: patient/private/PN/date/PHI tags removed"  # LO: <= 64 chars
    return ds


def has_patient_tags(ds) -> bool:
    """True if any patient-group (0x0010) element remains, at any depth, except the flags we set."""
    allowed = {"PatientIdentityRemoved"}
    for elem in ds.iterall():
        if elem.tag.group == 0x0010 and elem.keyword not in allowed:
            return True
    return False


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def dicom_to_image(ds) -> Image.Image:
    """Convert pixel data of an (already anonymized) dataset to an 8-bit PIL image."""
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    arr = ds.pixel_array
    if getattr(ds, "NumberOfFrames", 1) and int(getattr(ds, "NumberOfFrames", 1)) > 1:
        arr = arr[len(arr) // 2]  # middle frame of a multi-frame object
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric.startswith("MONOCHROME"):
        arr = apply_modality_lut(arr, ds)
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:  # no usable window -> fall back to percentile scaling
            pass
        img = _to_uint8(np.asarray(arr))
        if photometric == "MONOCHROME1":
            img = 255 - img
        return Image.fromarray(img, mode="L")
    if arr.ndim == 3 and arr.shape[-1] == 3:
        if arr.dtype != np.uint8:
            arr = _to_uint8(arr)
        return Image.fromarray(arr, mode="RGB")
    return Image.fromarray(_to_uint8(arr), mode="L")


def read_dicom(path: str | Path) -> tuple[Image.Image, dict]:
    """Read a DICOM file, anonymize it, and return (image, safe_metadata)."""
    import pydicom

    ds = pydicom.dcmread(str(path))
    anonymize_dataset(ds)
    safe = {k: str(getattr(ds, k)) for k in ("Modality", "BodyPartExamined", "ViewPosition") if k in ds}
    return dicom_to_image(ds), safe


def write_anonymized_copy(src: str | Path, dst: str | Path) -> None:
    """Write an anonymized copy of a DICOM file (useful to clean an archive once, up front)."""
    import pydicom

    ds = pydicom.dcmread(str(src))
    anonymize_dataset(ds)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(dst))
