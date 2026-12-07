import pytest
from docx import Document

from app.ingestion.chunking import chunk_segments, file_hash, split_text
from app.ingestion.loaders import (
    EmptyDocumentError,
    UnsupportedFileTypeError,
    load_document,
)


def make_pdf(path, pages: list[str]):
    """Build a tiny valid PDF with one line of text per page (no extra libraries)."""
    objects = []
    n = len(pages)
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(n))
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>")
    font_obj = 3 + n * 2
    for i, text in enumerate(pages):
        content_obj = 4 + i * 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_obj} 0 R /Resources << /Font << /F1 {font_obj} 0 R >> >> >>"
        )
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET" if text else ""
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = "%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out.encode("latin-1")))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(out.encode("latin-1"))
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n"
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    path.write_bytes(out.encode("latin-1"))


def test_pdf_keeps_page_numbers(tmp_path):
    pdf = tmp_path / "policy.pdf"
    make_pdf(pdf, ["Annual leave is 24 days.", "Sick leave needs a doctor note."])
    segments = load_document(pdf)
    assert [s["metadata"]["page"] for s in segments] == [1, 2]
    assert "Annual leave" in segments[0]["text"]
    assert segments[1]["metadata"]["source"] == "policy.pdf"


def test_blank_pdf_raises_empty_error(tmp_path):
    pdf = tmp_path / "scan.pdf"
    make_pdf(pdf, [""])
    with pytest.raises(EmptyDocumentError):
        load_document(pdf)


def test_docx_tracks_heading_sections(tmp_path):
    path = tmp_path / "handbook.docx"
    doc = Document()
    doc.add_heading("Leave Policy", level=1)
    doc.add_paragraph("Employees get 24 days of leave.")
    doc.add_heading("Sick Leave", level=2)
    doc.add_paragraph("Sick leave requires a doctor note after 2 days.")
    doc.save(path)

    segments = load_document(path)
    sections = [s["metadata"]["section"] for s in segments]
    assert sections == ["Leave Policy", "Leave Policy > Sick Leave"]
    assert all(s["metadata"]["page"] is None for s in segments)


def test_txt_uses_line_ranges(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("\n".join(f"line {i}" for i in range(1, 61)))
    segments = load_document(path)
    assert [s["metadata"]["section"] for s in segments] == ["lines 1-40", "lines 41-60"]


def test_unsupported_type(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b")
    with pytest.raises(UnsupportedFileTypeError):
        load_document(path)


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_text(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    # overlap adds at most ~overlap characters on top of the base size
    assert all(len(c) <= 200 + 40 + 1 for c in chunks)
    # nothing is lost: every word appears in at least one chunk
    joined = " ".join(chunks)
    assert all(f"word{i}" in joined for i in range(400))


def test_short_text_is_single_chunk():
    assert split_text("Short policy text.", 900, 150) == ["Short policy text."]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, chunk_overlap=100)


def test_chunks_keep_page_metadata_and_stable_ids():
    segments = [
        {"text": "A " * 600, "metadata": {"source": "a.pdf", "page": 3, "section": None}},
        {"text": "Short.", "metadata": {"source": "a.pdf", "page": 4, "section": None}},
    ]
    chunks = chunk_segments(segments, doc_id="abc123", chunk_size=300, chunk_overlap=50)
    assert chunks[0]["id"] == "abc123-0"
    assert [c["metadata"]["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0]["metadata"]["page"] == 3
    assert chunks[-1]["metadata"]["page"] == 4
    assert all(c["metadata"]["doc_id"] == "abc123" for c in chunks)


def test_file_hash_is_content_based(tmp_path):
    a, b, c = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt"
    a.write_text("same")
    b.write_text("same")
    c.write_text("different")
    assert file_hash(a) == file_hash(b)
    assert file_hash(a) != file_hash(c)
