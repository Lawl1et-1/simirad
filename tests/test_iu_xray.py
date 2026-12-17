import io
import tarfile

import numpy as np
import pytest
from PIL import Image

from simirad.iu_xray import (VerificationError, build_csv, count_members, extract_members, format_report,
                             mesh_label, parse_report, sha256_file, verify_file)

XML = """<?xml version="1.0" encoding="utf-8"?>
<eCitation>
  <meta type="rr"/>
  <uId id="CXR{n}"/>
  <MedlineCitation Owner="Indiana University" Status="supplied by publisher">
    <Article PubModel="Electronic">
      <Abstract>
        <AbstractText Label="COMPARISON">None.</AbstractText>
        <AbstractText Label="INDICATION">XXXX-year-old with cough</AbstractText>
        <AbstractText Label="FINDINGS">{findings}</AbstractText>
        <AbstractText Label="IMPRESSION">{impression}</AbstractText>
      </Abstract>
    </Article>
  </MedlineCitation>
  <MeSH>{mesh}</MeSH>
  {images}
</eCitation>"""


def make_xml(n, findings="Heart size normal.", impression="No acute disease.", mesh=("normal",), images=()):
    mesh_xml = "".join(f"<major>{m}</major>" for m in mesh)
    img_xml = "".join(f'<parentImage id="{i}"><caption>Xray Chest PA and Lateral</caption></parentImage>'
                      for i in images)
    return XML.format(n=n, findings=findings, impression=impression, mesh=mesh_xml, images=img_xml)


def test_parse_report_sections_mesh_images():
    rep = parse_report(make_xml(7, findings="Mild\n   cardiomegaly.  ", impression="Cardiomegaly.",
                                mesh=("Cardiomegaly/mild", "Opacity/lung/base/left"),
                                images=("CXR7_1_IM-0001-1001", "CXR7_1_IM-0001-2001")))
    assert rep["study_id"] == "CXR7"
    assert rep["findings"] == "Mild cardiomegaly."  # whitespace normalized
    assert rep["indication"] == "XXXX-year-old with cough"
    assert rep["comparison"] == "None."
    assert rep["mesh"] == ["Cardiomegaly/mild", "Opacity/lung/base/left"]
    assert rep["images"] == ["CXR7_1_IM-0001-1001", "CXR7_1_IM-0001-2001"]
    text = format_report(rep)
    assert text.splitlines()[0] == "INDICATION: XXXX-year-old with cough"
    assert "FINDINGS: Mild cardiomegaly." in text and "IMPRESSION: Cardiomegaly." in text


def test_empty_sections_are_omitted_from_report():
    rep = parse_report(make_xml(8, findings="", impression="Normal chest."))
    assert rep["findings"] == ""
    assert "FINDINGS" not in format_report(rep)


@pytest.mark.parametrize("mesh,label", [
    (["normal"], "normal"),
    (["Cardiomegaly/borderline"], "abnormal"),
    (["normal", "Lung/hypoinflation"], "abnormal"),
    (["No Indexing"], "not indexed"),
    ([], "not indexed"),
])
def test_mesh_label(mesh, label):
    assert mesh_label(mesh) == label


def test_build_csv_one_row_per_image_and_study_level_split(tmp_path):
    images, reports = tmp_path / "images", tmp_path / "reports"
    images.mkdir(), reports.mkdir()
    ids = {}
    for n in range(1, 41):  # 40 studies with 2 views each
        ids[n] = [f"CXR{n}_1_IM-{n:04d}-1001", f"CXR{n}_1_IM-{n:04d}-2001"]
        for i in ids[n]:
            Image.fromarray(np.zeros((8, 6), np.uint8)).save(images / f"{i}.png")
        (reports / f"{n}.xml").write_text(make_xml(n, mesh=("normal",) if n % 2 else ("Opacity/lung",),
                                                   images=ids[n]), encoding="utf-8")
    (reports / "41.xml").write_text(make_xml(41, images=()), encoding="utf-8")            # report, no image
    (reports / "42.xml").write_text(make_xml(42, images=("CXR42_missing",)), encoding="utf-8")  # PNG missing
    df = build_csv(images, reports, tmp_path / "iu.csv", query_fraction=0.25, seed=0)
    assert len(df) == 80 and df["study_id"].nunique() == 40
    assert set(df.columns) >= {"path", "label", "report", "split", "study_id", "findings", "impression", "mesh"}
    assert set(df["label"]) == {"normal", "abnormal"}
    assert (df.groupby("study_id")["split"].nunique() == 1).all()  # views of a study never split
    assert 0 < (df["split"] == "query").sum() < 80
    again = build_csv(images, reports, tmp_path / "iu2.csv", query_fraction=0.25, seed=0)
    assert list(again["split"]) == list(df["split"])  # deterministic


def test_verify_file(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"simirad" * 100)
    digest = sha256_file(f)
    assert verify_file(f, 700, digest) == digest
    with pytest.raises(VerificationError, match="bytes"):
        verify_file(f, 701, digest)
    with pytest.raises(VerificationError, match="SHA-256"):
        verify_file(f, 700, "0" * 64)


def _add(tf, name, data=b"x", type_=tarfile.REGTYPE, linkname=""):
    info = tarfile.TarInfo(name)
    info.type, info.linkname, info.size = type_, linkname, (len(data) if type_ == tarfile.REGTYPE else 0)
    tf.addfile(info, io.BytesIO(data) if type_ == tarfile.REGTYPE else None)


def test_extract_members_is_safe(tmp_path):
    tgz = tmp_path / "evil.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        _add(tf, "NLMCXR_png/CXR1_1.png", b"png1")
        _add(tf, "../escape.png", b"bad")           # path traversal
        _add(tf, "/abs/absolute.png", b"bad2")      # absolute path
        _add(tf, "link.png", type_=tarfile.SYMTYPE, linkname="/etc/passwd")  # symlink
        _add(tf, "notes.txt", b"ignored")
    dest = tmp_path / "out" / "images"
    files = extract_members(tgz, dest, ".png")
    assert sorted(p.name for p in files) == ["CXR1_1.png", "absolute.png", "escape.png"]
    assert all(p.parent == dest for p in files)                    # flattened inside dest
    assert not (tmp_path / "out" / "escape.png").exists() and not (tmp_path / "escape.png").exists()
    assert not (dest / "link.png").exists() and not (dest / "notes.txt").exists()
    assert (dest / "CXR1_1.png").read_bytes() == b"png1"
    assert count_members(tgz, ".png") == 3


class _RangeHandler:
    """Minimal HTTP server that supports Range requests (like Open-i) and counts requests."""

    @staticmethod
    def serve(payload: bytes, honour_range: bool = True):
        import http.server
        import threading

        hits = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                rng = self.headers.get("Range")
                if rng and honour_range:
                    a, b = (int(x) for x in rng.split("=")[1].split("-"))
                    body, code = payload[a:b + 1], 206
                else:
                    body, code = payload, 200
                hits.append(rng)
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}/file.tgz", hits


def test_chunked_download_and_resume(tmp_path):
    import json

    from simirad.iu_xray import chunk_state_path, download

    payload = np.random.default_rng(0).integers(0, 256, 10_000, dtype=np.uint8).tobytes()
    srv, url, hits = _RangeHandler.serve(payload)
    try:
        out = download(url, tmp_path / "a" / "file.tgz", len(payload), connections=4, chunk=1024)
        assert out.read_bytes() == payload and len(hits) == 10
        assert not chunk_state_path(out).exists() and not (out.parent / "file.tgz.partial").exists()
        # resume: chunks 0-6 already on disk -> only chunks 7, 8, 9 are requested
        dest = tmp_path / "b" / "file.tgz"
        dest.parent.mkdir()
        partial = dest.with_name("file.tgz.partial")
        partial.write_bytes(payload[:7 * 1024] + b"\0" * (len(payload) - 7 * 1024))
        chunk_state_path(dest).write_text(json.dumps(list(range(7))))
        hits.clear()
        assert download(url, dest, len(payload), connections=3, chunk=1024).read_bytes() == payload
        assert sorted(hits) == sorted(f"bytes={i * 1024}-{min(len(payload), (i + 1) * 1024) - 1}" for i in (7, 8, 9))
    finally:
        srv.shutdown()


def test_download_rejects_server_without_range_support(tmp_path, monkeypatch):
    import simirad.iu_xray as iu

    monkeypatch.setattr(iu.time, "sleep", lambda s: None)
    srv, url, _ = _RangeHandler.serve(b"x" * 3000, honour_range=False)
    try:
        with pytest.raises(VerificationError):
            iu.download(url, tmp_path / "f.tgz", 3000, connections=2, chunk=1024)
    finally:
        srv.shutdown()


def test_gzip_crc_check_catches_a_flipped_byte(tmp_path):
    from simirad.iu_xray import verify_gzip_stream

    tgz = tmp_path / "ok.tgz"
    payload = np.random.default_rng(1).integers(0, 256, 200_000, dtype=np.uint8).tobytes()
    with tarfile.open(tgz, "w:gz") as tf:
        _add(tf, "a.png", payload)
    assert verify_gzip_stream(tgz) > len(payload)
    raw = bytearray(tgz.read_bytes())
    raw[len(raw) // 2] ^= 0xFF  # corrupt one byte in the middle of the compressed stream
    bad = tmp_path / "bad.tgz"
    bad.write_bytes(bytes(raw))
    with pytest.raises(VerificationError, match="gzip"):
        verify_gzip_stream(bad)


def test_three_way_split_keeps_query_split_and_studies_whole(tmp_path):
    images, reports = tmp_path / "images", tmp_path / "reports"
    images.mkdir(), reports.mkdir()
    for n in range(1, 81):
        ids = [f"CXR{n}_1_IM-{n:04d}-1001", f"CXR{n}_1_IM-{n:04d}-2001"]
        for i in ids:
            Image.fromarray(np.zeros((8, 6), np.uint8)).save(images / f"{i}.png")
        (reports / f"{n}.xml").write_text(make_xml(n, images=ids), encoding="utf-8")
    two = build_csv(images, reports, tmp_path / "a.csv", query_fraction=0.2, seed=3)
    three = build_csv(images, reports, tmp_path / "b.csv", query_fraction=0.2, seed=3, val_fraction=0.2)
    assert set(three["split"]) == {"archive", "query", "val"}
    assert list(two["split"] == "query") == list(three["split"] == "query")   # adding val never moves queries
    assert (three.groupby("study_id")["split"].nunique() == 1).all()
    assert set(three[three.split == "val"].study_id).isdisjoint(set(two[two.split == "query"].study_id))
