"""More public, no-login chest X-ray sources, converted into SimiRad's unified "folder + CSV" schema.

Unified schema (one row per image; read by data.FolderDataset like any center's own export):
  path            image file relative to the source's image folder
  label           the source's own label ("Cardiomegaly|Emphysema", "tuberculosis", "bacterial pneumonia", ...)
  finding_labels  common vocabulary (vocab.py), "; "-joined, negation handled
  report          free text when the source has any (IU report, Montgomery/Shenzhen clinical reading)
  source, institution, country
  view            frontal / lateral (IU: inferred later from embeddings, see views.py)
  patient_id, study_id, age, sex   as given by the source (all de-identified)
  split           archive / val / query. The source's official test split becomes the query split when it has
                  one (NIH, Kermany); otherwise a seeded hash of the patient id. Patients never span splits.

Sources (see DATA.md for licences, citations and verification):
  nih_cxr14   NIH Clinical Center ChestX-ray14, subset = images_001.tar.gz (MD5 from the NIH FAQ)
  kermany     Guangzhou Women and Children's Medical Center pediatric CXR (Mendeley v2, SHA-256 from Mendeley)
  montgomery  Montgomery County TB program (NLM), files verified against NLM's official zip CRC-32s
  shenzhen    Shenzhen No.3 People's Hospital TB set (NLM), same verification
"""

from __future__ import annotations

import hashlib
import re
import tarfile
import zipfile
from pathlib import Path

import pandas as pd

from .vocab import NO_FINDING, finalize, join, label_text, map_label

SOURCE_INFO = {
    "nih_cxr14": ("NIH Clinical Center, Bethesda, Maryland", "USA"),
    "kermany": ("Guangzhou Women and Children's Medical Center, Guangdong", "China"),
    "montgomery": ("Montgomery County Dept. of Health and Human Services TB program, Maryland", "USA"),
    "shenzhen": ("Shenzhen No.3 People's Hospital, Guangdong", "China"),
    "iu_xray": ("Indiana University hospital network, Indiana", "USA"),
    "mimic_cxr": ("Beth Israel Deaconess Medical Center, Boston, Massachusetts", "USA"),
}
COLUMNS = ["path", "label", "finding_labels", "report", "source", "institution", "country", "view",
           "patient_id", "study_id", "age", "sex", "split"]


def _fraction(text: str) -> float:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def patient_split(patient_id: str, seed: int, query_fraction: float, val_fraction: float) -> str:
    from .data import split_from_hash

    return split_from_hash(_fraction(f"{seed}:{patient_id}"), query_fraction, val_fraction)


def _frame(rows: list[dict], name: str) -> pd.DataFrame:
    inst, country = SOURCE_INFO[name]
    df = pd.DataFrame(rows)
    df["source"], df["institution"], df["country"] = name, inst, country
    for c in COLUMNS:
        if c not in df:
            df[c] = ""
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]]


def _safe_extract_tar(tgz: Path, dest: Path, suffix: str) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            if m.isfile() and m.name.lower().endswith(suffix):
                m.name = Path(m.name).name
                if not (dest / m.name).exists():
                    tf.extract(m, dest, filter="data")
                n += 1
    return n


def _safe_extract_zip(zpath: Path, dest: Path, keep) -> list[str]:
    """Extract members for which keep(name) is true, flattened to safe names; verifies each member's CRC-32."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or "__MACOSX" in name or not keep(name):
                continue
            flat = re.sub(r"[^A-Za-z0-9_.-]", "_", "_".join(Path(name).parts[-3:]))
            target = dest / flat
            if not target.exists():
                data = zf.read(info)  # zipfile checks the member's CRC-32 and raises on mismatch
                target.write_bytes(data)
            out.append((name, flat))
    return out


# ---------------------------------------------------------------- NIH ChestX-ray14 (subset)


def build_nih(root: Path, seed: int = 42, val_fraction: float = 0.1) -> pd.DataFrame:
    root = Path(root)
    images = root / "images"
    _safe_extract_tar(root / "downloads" / "images_001.tar.gz", images, ".png")
    meta = pd.read_csv(root / "meta" / "Data_Entry_2017_v2020.csv")
    test = set((root / "meta" / "test_list.txt").read_text().split())
    have = {p.name for p in images.glob("*.png")}
    meta = meta[meta["Image Index"].isin(have)]
    rows = []
    for r in meta.itertuples(index=False):
        labels = str(r[1]).split("|")
        pid = f"nih{int(r[3]):05d}"
        split = "query" if r[0] in test else patient_split(pid, seed, 0.0, val_fraction)
        rows.append({"path": r[0], "label": str(r[1]), "finding_labels": join({map_label(l) for l in labels} - {None}),
                     "view": "frontal", "view_position": r[6], "patient_id": pid,
                     "study_id": f"{pid}_{int(r[2]):03d}", "age": str(int(r[4])), "sex": r[5], "split": split})
    return _frame(rows, "nih_cxr14")


# ---------------------------------------------------------------- Kermany pediatric pneumonia


def build_kermany(root: Path, seed: int = 42, val_fraction: float = 0.1) -> pd.DataFrame:
    root = Path(root)
    images = root / "images"
    members = _safe_extract_zip(root / "downloads" / "ChestXRay2017.zip", images,
                                lambda n: n.lower().endswith((".jpeg", ".jpg", ".png")) and "chest_xray/" in n)
    rows = []
    for name, flat in members:
        parts = Path(name).parts
        official_split, cls, fname = parts[-3].lower(), parts[-2].upper(), parts[-1]
        if cls == "NORMAL":
            m = re.search(r"IM-(\d+)", fname)
            pid, label = f"kermany_im{m.group(1) if m else fname}", "normal"
        else:
            m = re.match(r"person(\d+)_(bacteria|virus)", fname)
            pid = f"kermany_p{m.group(1)}" if m else f"kermany_{fname}"
            label = {"bacteria": "bacterial pneumonia", "virus": "viral pneumonia"}.get(m.group(2) if m else "", "pneumonia")
        split = "query" if official_split == "test" else patient_split(pid, seed, 0.0, val_fraction)
        rows.append({"path": flat, "label": label, "finding_labels": join({map_label(label) or "pneumonia"}),
                     "view": "frontal", "patient_id": pid, "study_id": Path(fname).stem, "split": split,
                     "official_split": official_split})
    df = _frame(rows, "kermany")
    # a patient whose images sit in both official splits: keep the test (query) side only for that patient
    q_pids = set(df.loc[df["split"] == "query", "patient_id"])
    return df[(df["split"] == "query") | ~df["patient_id"].isin(q_pids)].reset_index(drop=True)


# ---------------------------------------------------------------- NLM tuberculosis sets


def _parse_reading(text: str) -> tuple[str, str, str]:
    """(sex, age, reading) from a Montgomery ("Patient's Sex: F / Patient's Age: 027Y / normal") or Shenzhen
    ("male 45yrs / PTB in the left upper field") clinical-readings file."""
    t = text.replace("\r", "\n")
    sex = re.search(r"(?i)patient'?s sex:\s*([MF])|\b(male|female)\b", t)
    age = re.search(r"(?i)patient'?s age:\s*0*(\d+)|\b(\d+)\s*(?:yrs?|years?|yr)\b", t)
    reading = re.sub(r"(?i)patient'?s (?:sex|age):[^\n]*|\b(?:male|female)\b|\b\d+\s*(?:yrs?|years?|yr)\b", " ", t)
    sex_v = (sex.group(1) or sex.group(2) or "")[:1].upper() if sex else ""
    age_v = (age.group(1) or age.group(2)) if age else ""
    return sex_v, age_v, re.sub(r"\s+", " ", reading).strip()


def build_nlm_tb(root: Path, which: str, seed: int = 42, query_fraction: float = 0.2,
                 val_fraction: float = 0.1) -> pd.DataFrame:
    root = Path(root)
    top = {"montgomery": "MontgomerySet", "shenzhen": "ChinaSet_AllFiles"}[which]
    rows = []
    for png in sorted((root / top / "CXR_png").glob("*.png")):
        stem = png.stem                                   # MCUCXR_0001_0 / CHNCXR_0001_0
        tb = stem.endswith("_1")
        note_file = root / top / "ClinicalReadings" / f"{stem}.txt"
        sex, age, reading = _parse_reading(note_file.read_text(errors="replace")) if note_file.exists() else ("", "", "")
        text_findings = label_text(reading) - {"tuberculosis"}
        findings = ({"tuberculosis"} if tb else set()) | (text_findings if tb else set())
        pid = f"{which}_{stem.split('_')[1]}"
        rows.append({"path": f"{top}/CXR_png/{png.name}", "label": "tuberculosis" if tb else "normal",
                     "finding_labels": join(findings) if findings else NO_FINDING, "report": reading,
                     "view": "frontal", "patient_id": pid, "study_id": stem, "age": age, "sex": sex,
                     "split": patient_split(pid, seed, query_fraction, val_fraction)})
    return _frame(rows, which)


# ---------------------------------------------------------------- MIMIC-CXR (optional; credentialed, never downloaded)

MIMIC_FILES = ("mimic-cxr-2.0.0-metadata.csv", "mimic-cxr-2.0.0-chexpert.csv", "mimic-cxr-2.0.0-split.csv")
CHEXPERT_MAP = {"Atelectasis": "atelectasis", "Cardiomegaly": "cardiomegaly", "Consolidation": "consolidation",
                "Edema": "edema", "Pleural Effusion": "effusion", "Pneumonia": "pneumonia",
                "Pneumothorax": "pneumothorax", "Lung Opacity": "opacity"}
CHEXPERT_OTHER = ("Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Pleural Other", "Support Devices")
MIMIC_VIEWS = {"PA": "frontal", "AP": "frontal", "LATERAL": "lateral", "LL": "lateral"}
MIMIC_SPLITS = {"train": "archive", "validate": "val", "test": "query"}


def _read_mimic_csv(root: Path, name: str) -> pd.DataFrame:
    for p in (root / name, root / f"{name}.gz"):
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(p)


def mimic_report_sections(text: str) -> dict:
    """FINDINGS and IMPRESSION sections of a MIMIC-CXR free-text report (either may be missing)."""
    out = {}
    for key, head in (("findings", "FINDINGS"), ("impression", "IMPRESSION")):
        m = re.search(rf"(?ms)^\s*{head}\s*:\s*(.*?)(?=^\s*[A-Z][A-Z /]{{2,}}\s*:|\Z)", text)
        if m:
            out[key] = re.sub(r"\s+", " ", m.group(1)).strip()
    return out


def build_mimic_cxr(root: Path, seed: int = 42, reports_root: Path | str | None = None, views=("frontal",),
                    max_studies: int | None = None, **_) -> pd.DataFrame:
    """MIMIC-CXR-JPG v2.0.0 (Beth Israel Deaconess, PhysioNet credentialed access): SimiRad never downloads it. <root>
    holds the three CSVs of the release (plain or .gz) and its files/ folder; reports (MIMIC-CXR v2.0.0's
    mimic-cxr-reports) are read from <reports_root>/files/pXX/pSUBJECT/sSTUDY.txt when given.

    Labels are the CheXpert labeler's per study: 1 -> the finding (definite), -1 -> finding_possible (uncertain),
    0 or blank -> not named; "no finding" only when CheXpert says so, so an exam whose only positives are outside the
    vocabulary (support devices, fracture, ...) has no vocabulary finding rather than a wrong "normal". The official
    split is kept (train -> archive, validate -> val, test -> query); patients never span splits there."""
    root = Path(root)
    missing = [f for f in MIMIC_FILES if not (root / f).exists() and not (root / f"{f}.gz").exists()]
    if missing:
        raise FileNotFoundError(
            f"MIMIC-CXR-JPG not found in {root} (missing {', '.join(missing)}). It needs credentialed access on "
            "PhysioNet (training + data use agreement); download it yourself, then set cache: mimic_cxr and "
            "enabled: true for the mimic_cxr dataset. SimiRad never downloads it.")
    meta = _read_mimic_csv(root, MIMIC_FILES[0])
    labels = _read_mimic_csv(root, MIMIC_FILES[1])
    splits = _read_mimic_csv(root, MIMIC_FILES[2])
    df = meta.merge(splits[["dicom_id", "split"]], on="dicom_id").merge(labels, on=["subject_id", "study_id"], how="left")
    df["view"] = df["ViewPosition"].map(MIMIC_VIEWS).fillna("")
    if views:
        df = df[df["view"].isin(list(views))]
    if max_studies:
        studies = df["study_id"].drop_duplicates().sample(frac=1.0, random_state=seed)
        df = df[df["study_id"].isin(set(studies.iloc[:max_studies]))]
    rows = []
    for rec in df.to_dict("records"):                    # keeps column names with spaces ("Pleural Effusion")
        definite = {v for k, v in CHEXPERT_MAP.items() if rec.get(k) == 1.0}
        possible = {v for k, v in CHEXPERT_MAP.items() if rec.get(k) == -1.0}
        named = [k for k in (*CHEXPERT_MAP, *CHEXPERT_OTHER) if rec.get(k) == 1.0]
        no_finding = rec.get("No Finding") == 1.0
        sid, pid = int(rec["subject_id"]), int(rec["study_id"])
        row = {"path": f"files/p{str(sid)[:2]}/p{sid}/s{pid}/{rec['dicom_id']}.jpg",
               "label": "|".join(named) or ("No Finding" if no_finding else ""),
               "finding_labels": "; ".join(sorted(definite)) or ("no finding" if no_finding else ""),
               "finding_possible": "; ".join(sorted(possible - definite)), "view": rec["view"],
               "view_position": rec.get("ViewPosition", ""), "patient_id": f"mimic{sid}", "study_id": f"s{pid}",
               "split": MIMIC_SPLITS.get(str(rec["split"]), "archive")}
        if reports_root:
            rp = Path(reports_root) / "files" / f"p{str(sid)[:2]}" / f"p{sid}" / f"s{pid}.txt"
            if rp.exists():
                text = rp.read_text(errors="replace")
                row["report"] = text.strip()
                row.update(mimic_report_sections(text))
        rows.append(row)
    return _frame(rows, "mimic_cxr")


BUILDERS = {"nih_cxr14": build_nih, "kermany": build_kermany,
            "montgomery": lambda root, seed=42, **kw: build_nlm_tb(root, "montgomery", seed, **kw),
            "shenzhen": lambda root, seed=42, **kw: build_nlm_tb(root, "shenzhen", seed, **kw),
            "mimic_cxr": build_mimic_cxr}
IMAGE_SUBDIR = {"nih_cxr14": "images", "kermany": "images", "montgomery": ".", "shenzhen": ".", "mimic_cxr": "."}


def build_source_csv(name: str, root: Path, seed: int = 42, **kw) -> Path:
    """Build (or rebuild) <root>/<name>.csv; returns its path. Image paths are relative to image_dir(name, root)."""
    df = BUILDERS[name](Path(root), seed=seed, **kw)
    out = Path(root) / f"{name}.csv"
    df.to_csv(out, index=False)
    by = df.groupby("split")["patient_id"].nunique().to_dict()
    print(f"[sources] {name}: {len(df):,} images, {df['patient_id'].nunique():,} patients (per split: {by}) -> {out}")
    return out


def image_dir(name: str, root: Path) -> Path:
    return Path(root) / IMAGE_SUBDIR[name]
