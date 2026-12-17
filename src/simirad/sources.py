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


BUILDERS = {"nih_cxr14": build_nih, "kermany": build_kermany,
            "montgomery": lambda root, seed=42, **kw: build_nlm_tb(root, "montgomery", seed, **kw),
            "shenzhen": lambda root, seed=42, **kw: build_nlm_tb(root, "shenzhen", seed, **kw)}
IMAGE_SUBDIR = {"nih_cxr14": "images", "kermany": "images", "montgomery": ".", "shenzhen": "."}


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
