"""Document loaders.

Every loader returns a list of "segments":
    {"text": str, "metadata": {"source": str, "page": int | None, "section": str | None}}

Keeping page/section metadata at load time is what makes page-level
citations possible later.
"""

from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


class EmptyDocumentError(ValueError):
    """Raised when no text could be extracted (e.g. a scanned PDF)."""


class UnsupportedFileTypeError(ValueError):
    pass


def load_pdf(path: Path) -> list[dict]:
    reader = PdfReader(str(path))
    segments = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            segments.append(
                {
                    "text": text,
                    "metadata": {"source": path.name, "page": page_number, "section": None},
                }
            )
    return segments


def load_docx(path: Path) -> list[dict]:
    """Word files have no fixed pages, so we group paragraphs under the
    nearest heading and cite by section instead."""
    doc = DocxDocument(str(path))
    segments = []
    heading_stack: list[str] = []
    buffer: list[str] = []

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            segments.append(
                {
                    "text": text,
                    "metadata": {
                        "source": path.name,
                        "page": None,
                        "section": " > ".join(heading_stack) or "Document",
                    },
                }
            )
        buffer.clear()

    for para in doc.paragraphs:
        style = (para.style.name or "") if para.style is not None else ""
        if style.startswith("Heading") and para.text.strip():
            flush()
            try:
                level = int(style.replace("Heading", "").strip() or 1)
            except ValueError:
                level = 1
            heading_stack = heading_stack[: level - 1] + [para.text.strip()]
        elif para.text.strip():
            buffer.append(para.text.strip())
    flush()
    return segments


def load_txt(path: Path, lines_per_segment: int = 40) -> list[dict]:
    """Plain text: segment by line ranges so citations can say 'lines 1-40'."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    segments = []
    for start in range(0, len(lines), lines_per_segment):
        block = lines[start : start + lines_per_segment]
        text = "\n".join(block).strip()
        if text:
            segments.append(
                {
                    "text": text,
                    "metadata": {
                        "source": path.name,
                        "page": None,
                        "section": f"lines {start + 1}-{start + len(block)}",
                    },
                }
            )
    return segments


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_txt}


def load_document(path: Path) -> list[dict]:
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise UnsupportedFileTypeError(f"Unsupported file type: {path.suffix}")
    segments = loader(path)
    if not segments:
        raise EmptyDocumentError(
            f"No extractable text found in {path.name}. "
            "It may be a scanned document; OCR is not supported yet."
        )
    return segments
