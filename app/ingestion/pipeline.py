"""Ingestion pipeline: validate -> hash -> skip duplicates -> load -> chunk -> embed + store."""

import logging
from pathlib import Path

from app.config import Settings, settings as default_settings
from app.ingestion.chunking import chunk_segments, file_hash
from app.ingestion.loaders import UnsupportedFileTypeError, load_document

log = logging.getLogger(__name__)


class FileTooLargeError(ValueError):
    pass


def ingest_file(path, store, settings: Settings = default_settings) -> dict:
    """Index one file. Returns {"doc_id", "source", "chunks", "status"}
    where status is "ingested" or "duplicate"."""
    path = Path(path)

    if path.suffix.lower() not in settings.allowed_extensions:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{path.suffix}'. Allowed: {', '.join(settings.allowed_extensions)}"
        )
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > settings.max_upload_mb:
        raise FileTooLargeError(
            f"{path.name} is {size_mb:.1f} MB; the limit is {settings.max_upload_mb} MB."
        )

    doc_id = file_hash(path)
    if store.has_document(doc_id):
        log.info("Skipping %s: already indexed (%s)", path.name, doc_id)
        return {"doc_id": doc_id, "source": path.name, "chunks": 0, "status": "duplicate"}

    segments = load_document(path)  # raises EmptyDocumentError for scanned/blank files
    chunks = chunk_segments(segments, doc_id, settings.chunk_size, settings.chunk_overlap)
    store.add_chunks(chunks)
    log.info("Indexed %s: %d chunks (%s)", path.name, len(chunks), doc_id)
    return {"doc_id": doc_id, "source": path.name, "chunks": len(chunks), "status": "ingested"}
