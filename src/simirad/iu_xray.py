"""IU X-Ray: the Indiana University Chest X-ray Collection (Open-i, U.S. National Library of Medicine).

7,470 chest X-ray images (frontal and lateral views) belonging to 3,955 de-identified radiology reports
(3,851 of them have images). Public download, no login: https://openi.nlm.nih.gov/faq
Licence: CC BY-NC-ND 4.0 (attribution, non-commercial, no derivatives). Do not redistribute the images.
Reference: Demner-Fushman D. et al., "Preparing a collection of radiology examinations for distribution
and retrieval", J Am Med Inform Assoc 23(2):304-310, 2016.

SimiRad uses it as a realistic *demo* archive (each image comes with its real report), not as a benchmark.

`fetch_iu_xray(root)` downloads, verifies, extracts and converts the collection into SimiRad's generic
"folder + CSV" format (path,label,report,split,study_id,indication,comparison,findings,impression,mesh),
i.e. the same format a center's own archive export (image + report) would use.

Verification. Open-i publishes no checksum files (its HTTP ETag only encodes file size and mtime), so a
download is accepted only if
  1. its byte size equals the size the server reports (pinned below),
  2. its SHA-256 equals the value pinned below (taken from the copy downloaded on 2026-12-17),
  3. the whole gzip stream decompresses and matches the CRC-32 and length stored in the gzip trailer
     (a checksum written by the publisher when the archive was created), and
  4. it contains exactly the number of files Open-i states (7,470 PNG images, 3,955 XML reports).

Usage:  simirad-fetch-iu [--root D:/cache/iu_xray] [--verify-only]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import queue
import re
import tarfile
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

BASE_URL = "https://openi.nlm.nih.gov/imgs/collections/"
ARCHIVES = {
    "images": {
        "name": "NLMCXR_png.tgz",
        "size": 1_360_814_128,
        "sha256": "baf3abfe19ba5d58efe69002aed1e71aa2e6d5efb3238db9adcac210ad44bdf2",
        "suffix": ".png",
        "count": 7470,
    },
    "reports": {
        "name": "NLMCXR_reports.tgz",
        "size": 1_112_632,
        "sha256": "8fb6de7eec73d8c3665067ad4bb003ccd57f971ae316d2642e1627ac7268667a",
        "suffix": ".xml",
        "count": 3955,
    },
}
SECTIONS = ("INDICATION", "COMPARISON", "FINDINGS", "IMPRESSION")
NON_FINDING_TAGS = {"normal", "no indexing"}
CSV_NAME = "iu_xray.csv"


class VerificationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- download + verify


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_file(path: str | Path, size: int, sha256: str | None) -> str:
    """Check byte size and SHA-256 of a downloaded file; returns the SHA-256."""
    path = Path(path)
    actual_size = path.stat().st_size
    if actual_size != size:
        raise VerificationError(f"{path.name}: {actual_size:,} bytes, expected {size:,}")
    digest = sha256_file(path)
    if sha256 and digest != sha256:
        raise VerificationError(f"{path.name}: SHA-256 {digest} does not match the pinned {sha256}. "
                                "The file is corrupt, or Open-i changed it (then re-check and re-pin).")
    return digest


CHUNK = 4 << 20  # 4 MiB download chunks


def _fetch_chunk(url: str, start: int, end: int, retries: int = 30, timeout: int = 60) -> bytes:
    """Bytes [start, end] of url via an HTTP Range request, retried with backoff."""
    want = end - start + 1
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                   "User-Agent": "simirad-dataset-fetch"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 206:
                    raise VerificationError(f"server ignored the Range request (HTTP {resp.status})")
                data = resp.read()
            if len(data) == want:
                return data
        except (OSError, TimeoutError):
            pass
        time.sleep(min(2 * (attempt + 1), 30))
    raise VerificationError(f"could not download bytes {start}-{end} after {retries} attempts")


def chunk_state_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".chunks.json")


def download(url: str, dest: str | Path, size: int, connections: int = 8, chunk: int = CHUNK) -> Path:
    """Resumable parallel download. Open-i throttles each connection (~10-60 KB/s), so the file is cut into
    `chunk`-sized pieces pulled from a shared queue by `connections` workers: a slow connection only delays
    its current piece, never a whole fixed share of the file. Pieces are written at their offset in a
    preallocated `<dest>.partial`; finished piece numbers are recorded in `<dest>.chunks.json`, so an
    interrupted download resumes where it stopped."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial, state = dest.with_name(dest.name + ".partial"), chunk_state_path(dest)
    n_chunks = -(-size // chunk)
    done: set[int] = set()
    if partial.exists() and partial.stat().st_size == size and state.exists():
        done = set(json.loads(state.read_text(encoding="utf-8")))
    else:
        with open(partial, "wb") as f:
            f.truncate(size)
    todo: queue.Queue[int] = queue.Queue()
    for i in range(n_chunks):
        if i not in done:
            todo.put(i)
    lock = threading.Lock()
    n_conn = max(1, min(connections, todo.qsize()))
    print(f"[iu_xray] downloading {url} ({size / 1e6:,.1f} MB, {n_chunks - len(done)}/{n_chunks} chunks "
          f"to go, {n_conn} connections)")

    def worker() -> None:
        while True:
            try:
                i = todo.get_nowait()
            except queue.Empty:
                return
            start = i * chunk
            data = _fetch_chunk(url, start, min(size, start + chunk) - 1)
            with lock:
                with open(partial, "r+b") as f:
                    f.seek(start)
                    f.write(data)
                done.add(i)
                tmp = state.with_name(state.name + ".tmp")
                tmp.write_text(json.dumps(sorted(done)), encoding="utf-8")
                tmp.replace(state)

    with cf.ThreadPoolExecutor(n_conn) as pool:
        for fut in [pool.submit(worker) for _ in range(n_conn)]:
            fut.result()
    if len(done) != n_chunks:
        raise VerificationError(f"{dest.name}: {n_chunks - len(done)} chunks missing")
    partial.replace(dest)
    state.unlink()
    return dest


# --------------------------------------------------------------------------- safe extraction


def extract_members(tgz: str | Path, dest: str | Path, suffix: str) -> list[Path]:
    """Extract regular files ending in `suffix`, flattened into dest. Uses tarfile's 'data' filter
    (no absolute paths, no '..', no links or devices), so a malicious archive cannot escape dest."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith(suffix):
                continue
            m.name = Path(m.name).name  # flatten: keep the base name only
            tf.extract(m, dest, filter="data")
            out.append(dest / m.name)
    return out


def verify_gzip_stream(path: str | Path, block: int = 1 << 22) -> int:
    """Decompress the whole gzip stream to its end. The gzip trailer holds the CRC-32 and length of the
    uncompressed data, computed by the publisher when the archive was made; Python checks both at EOF and
    raises on a mismatch. Returns the uncompressed size."""
    import gzip

    n = 0
    try:
        with gzip.open(path, "rb") as f:
            for chunk in iter(lambda: f.read(block), b""):
                n += len(chunk)
    except (OSError, EOFError) as e:  # BadGzipFile is an OSError
        raise VerificationError(f"{Path(path).name}: gzip stream check failed ({e})") from e
    return n


def count_members(tgz: str | Path, suffix: str) -> int:
    """Read the whole archive (checks gzip/tar integrity) and count regular files with `suffix`."""
    with tarfile.open(tgz, "r:gz") as tf:
        return sum(1 for m in tf if m.isfile() and m.name.lower().endswith(suffix))


# --------------------------------------------------------------------------- reports


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_report(xml: bytes | str) -> dict:
    """Parse one IU report: study id, the four report sections, MeSH major tags, image ids."""
    root = ET.fromstring(xml)
    uid = root.find("uId")
    sections = {s: "" for s in SECTIONS}
    for node in root.iter("AbstractText"):
        label = (node.get("Label") or "").upper()
        if label in sections:
            sections[label] = _clean("".join(node.itertext()))
    mesh = [_clean(m.text) for m in root.iter("major") if _clean(m.text)]
    images = [p.get("id") for p in root.iter("parentImage") if p.get("id")]
    return {"study_id": uid.get("id") if uid is not None else "", **{k.lower(): v for k, v in sections.items()},
            "mesh": mesh, "images": images}


def mesh_label(mesh: list[str]) -> str:
    """normal / abnormal from the report's MeSH major tags ('not indexed' when there is none)."""
    tags = {m.split("/")[0].strip().lower() for m in mesh}
    if tags - NON_FINDING_TAGS:
        return "abnormal"
    if "normal" in tags:
        return "normal"
    return "not indexed"


def format_report(rep: dict) -> str:
    return "\n".join(f"{s}: {rep[s.lower()]}" for s in SECTIONS if rep.get(s.lower()))


def _stable_fraction(text: str) -> float:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def build_csv(images_dir: str | Path, reports_dir: str | Path, out_csv: str | Path,
              query_fraction: float = 0.05, seed: int = 42, val_fraction: float = 0.0) -> pd.DataFrame:
    """One row per image, with its study's report. Whole studies go to the query, val or archive split
    (a study's frontal and lateral views are never split), by a seeded hash of the study id."""
    from .data import split_from_hash
    from .vocab import join as vocab_join
    from .vocab import map_mesh

    images_dir, reports_dir = Path(images_dir), Path(reports_dir)
    available = {p.stem: p.name for p in images_dir.glob("*.png")}
    rows, missing = [], 0
    for xml in sorted(reports_dir.glob("*.xml"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
        rep = parse_report(xml.read_bytes())
        split = split_from_hash(_stable_fraction(f"{seed}:{rep['study_id']}"), query_fraction, val_fraction)
        for image_id in rep["images"]:
            if image_id not in available:
                missing += 1
                continue
            rows.append({
                "path": available[image_id], "label": mesh_label(rep["mesh"]), "report": format_report(rep),
                "split": split, "study_id": rep["study_id"], "indication": rep["indication"],
                "comparison": rep["comparison"], "findings": rep["findings"], "impression": rep["impression"],
                "mesh": "; ".join(rep["mesh"]),
                # unified schema (sources.py): IU has no patient ids, so each study counts as one patient;
                # view is inferred later from the embeddings (views.py); age/sex were de-identified (XXXX)
                "finding_labels": vocab_join(map_mesh(rep["mesh"])), "source": "iu_xray",
                "institution": "Indiana University hospital network, Indiana", "country": "USA",
                "view": "unknown", "patient_id": rep["study_id"], "age": "", "sex": "",
            })
    df = pd.DataFrame(rows)
    if missing:
        print(f"[iu_xray] warning: {missing} report image ids have no PNG")
    df.to_csv(out_csv, index=False)
    return df


# --------------------------------------------------------------------------- entry points


def verify_downloads(root: str | Path) -> dict[str, str]:
    root = Path(root)
    digests = {}
    for key, spec in ARCHIVES.items():
        path = root / "downloads" / spec["name"]
        pinned = spec["sha256"] if re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]) else None
        digests[key] = verify_file(path, spec["size"], pinned)
        raw = verify_gzip_stream(path)  # publisher's CRC-32 + length in the gzip trailer
        n = count_members(path, spec["suffix"])
        if n != spec["count"]:
            raise VerificationError(f"{spec['name']}: {n} {spec['suffix']} files, expected {spec['count']}")
        print(f"[iu_xray] verified {spec['name']}: {spec['size']:,} bytes, sha256 {digests[key]}, gzip CRC-32 ok "
              f"({raw:,} bytes uncompressed), {n:,} {spec['suffix']} files" + ("" if pinned else "  (sha256 not pinned yet)"))
    return digests


def fetch_iu_xray(root: str | Path, query_fraction: float = 0.05, seed: int = 42, download_missing: bool = True,
                  connections: int = 8, val_fraction: float = 0.0) -> Path:
    """Download + verify + extract + convert. Idempotent: returns root/iu_xray.csv. Download, verification and
    extraction run once (marker file); the CSV is rebuilt every time (a few seconds), so split settings apply."""
    root = Path(root)
    csv_path = root / CSV_NAME
    done = root / ".extracted_ok"
    if done.exists():
        build_csv(root / "images", root / "reports", csv_path, query_fraction, seed, val_fraction)
        return csv_path
    for spec in ARCHIVES.values():
        path = root / "downloads" / spec["name"]
        if not path.exists() or path.stat().st_size != spec["size"]:
            if not download_missing:
                raise FileNotFoundError(path)
            download(BASE_URL + spec["name"], path, spec["size"], connections)
    verify_downloads(root)
    if not done.exists():
        for key, sub in (("images", "images"), ("reports", "reports")):
            spec = ARCHIVES[key]
            files = extract_members(root / "downloads" / spec["name"], root / sub, spec["suffix"])
            if len(files) != spec["count"]:
                raise VerificationError(f"extracted {len(files)} {spec['suffix']} files, expected {spec['count']}")
        done.write_text("ok", encoding="utf-8")
    df = build_csv(root / "images", root / "reports", csv_path, query_fraction, seed, val_fraction)
    by = df.groupby("split")["study_id"].nunique().to_dict()
    print(f"[iu_xray] {len(df):,} images from {df['study_id'].nunique():,} studies -> {csv_path} (studies per split: {by})")
    return csv_path


def main(argv: list[str] | None = None) -> None:
    import simirad  # noqa: F401  (cache/temp dirs from config.yaml)
    from .config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--root", default=None, help="default: cache.iu_xray from config.yaml")
    ap.add_argument("--verify-only", action="store_true", help="only verify the downloaded archives")
    ap.add_argument("--connections", type=int, default=8)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    root = Path(args.root) if args.root else cfg.cache_path("iu_xray")
    if args.verify_only:
        verify_downloads(root)
        return
    ds_cfg = next((d for d in cfg["datasets"] if d.get("type") == "iu_xray"), {})
    fetch_iu_xray(root, ds_cfg.get("query_fraction", 0.05), cfg.seed, connections=args.connections,
                  val_fraction=ds_cfg.get("val_fraction", 0.05))


if __name__ == "__main__":
    main()
