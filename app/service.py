"""Application service: everything the API does, with no web framework in it.

Keeping this separate from FastAPI means the logic is easy to test and the
routes in main.py stay thin."""

import logging
import re
import tempfile
from pathlib import Path

from app.config import Settings, settings as default_settings
from app.ingestion.loaders import EmptyDocumentError, UnsupportedFileTypeError
from app.ingestion.pipeline import FileTooLargeError, ingest_file
from app.rag import RagAssistant

log = logging.getLogger(__name__)


def safe_filename(filename: str, allowed_extensions: tuple) -> str:
    """Keep only the base name (blocks '../../x' tricks) and plain characters."""
    name = Path((filename or "").replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")[:120]
    if not name:
        raise UnsupportedFileTypeError("The uploaded file has no usable name or extension.")
    if Path(name).suffix.lower() not in allowed_extensions:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{Path(name).suffix}'. Allowed: {', '.join(allowed_extensions)}"
        )
    return name


class KnowledgeService:
    def __init__(self, store, assistant: RagAssistant, settings: Settings = default_settings):
        self.store = store
        self.assistant = assistant
        self.settings = settings

    @property
    def max_upload_bytes(self) -> int:
        return self.settings.max_upload_mb * 1024 * 1024

    def upload(self, filename: str, data: bytes) -> dict:
        name = safe_filename(filename, self.settings.allowed_extensions)
        if not data:
            raise EmptyDocumentError("The uploaded file is empty.")
        if len(data) > self.max_upload_bytes:
            raise FileTooLargeError(f"{name} is larger than the {self.settings.max_upload_mb} MB limit.")
        # The original is not kept: the extracted text lives in the vector store.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            return ingest_file(path, self.store, self.settings)

    def list_documents(self) -> list[dict]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> int:
        deleted = self.store.delete_document(doc_id)
        log.info("Deleted document %s (%d chunks)", doc_id, deleted)
        return deleted

    def ask(self, question: str, doc_ids: list[str] | None = None, include_debug: bool = False) -> dict:
        result = self.assistant.ask(question, doc_ids=doc_ids)
        if not include_debug:
            result = {**result, "retrieved": []}
        return result

    def stats(self) -> dict:
        return {"documents": len(self.store.list_documents()), "chunks": self.store.count()}


def build_service(settings: Settings = default_settings) -> KnowledgeService:
    """Wire up the real Gemini + ChromaDB components."""
    # Imported here so the rest of this module (and its tests) works without them installed.
    from app.embeddings import GeminiEmbedder
    from app.llm import GeminiGenerator
    from app.vectorstore import VectorStore

    embedder = GeminiEmbedder(api_key=settings.gemini_api_key, model=settings.embed_model)
    store = VectorStore(embedder, persist_dir=settings.chroma_dir)
    generator = GeminiGenerator(api_key=settings.gemini_api_key, model=settings.chat_model)
    assistant = RagAssistant(
        store, generator, top_k=settings.top_k, min_similarity=settings.min_similarity
    )
    return KnowledgeService(store, assistant, settings)
