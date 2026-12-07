"""FastAPI app. Run with:  uvicorn app.main:app --reload
Interactive API docs are generated automatically at http://localhost:8000/docs"""

import logging

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse

from app.embeddings import EmbeddingError
from app.ingestion.loaders import EmptyDocumentError, UnsupportedFileTypeError
from app.ingestion.pipeline import FileTooLargeError
from app.llm import LLMError
from app.schemas import (
    AskRequest,
    AskResponse,
    DeleteResponse,
    DocumentInfo,
    HealthResponse,
    UploadResponse,
)
from app.service import KnowledgeService, build_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def create_app(service: KnowledgeService | None = None) -> FastAPI:
    """App factory. Tests pass in a service built from fakes; in normal use the
    real service is created on the first request that needs it."""
    app = FastAPI(
        title="Enterprise RAG Knowledge Assistant",
        version="1.0.0",
        description=(
            "Upload company documents (PDF, DOCX, TXT) and ask questions. Answers are "
            "grounded in the documents, include page-level citations, and the assistant "
            "refuses when the answer is not in them."
        ),
    )
    if service is not None:
        app.state.service = service

    def get_service(request: Request) -> KnowledgeService:
        if getattr(request.app.state, "service", None) is None:
            request.app.state.service = build_service()
        return request.app.state.service

    # ---- error mapping: domain errors -> clear HTTP responses ------------
    def register(exc_class, status_code: int, generic: str | None = None):
        @app.exception_handler(exc_class)
        async def handler(request: Request, exc: Exception):
            if generic:  # don't leak provider details to clients; keep them in the logs
                log.error("%s: %s", exc_class.__name__, exc)
            return JSONResponse(status_code=status_code, content={"detail": generic or str(exc)})

    register(UnsupportedFileTypeError, 415)
    register(FileTooLargeError, 413)
    register(EmptyDocumentError, 422)
    register(EmbeddingError, 502, "The AI service is unavailable or rejected the request. Check the API key and try again.")
    register(LLMError, 502, "The AI service is unavailable or rejected the request. Check the API key and try again.")

    # ---- routes (plain `def`, so FastAPI runs them in a worker thread) ----
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request):
        service_ready = getattr(request.app.state, "service", None)
        if service_ready is None:
            return HealthResponse(status="ok")
        return HealthResponse(status="ok", **service_ready.stats())

    @app.post("/documents", response_model=UploadResponse, status_code=201, tags=["documents"])
    def upload_document(
        response: Response,
        file: UploadFile = File(...),
        service: KnowledgeService = Depends(get_service),
    ):
        # Read at most limit+1 bytes so an oversized upload is never fully loaded.
        data = file.file.read(service.max_upload_bytes + 1)
        result = service.upload(file.filename or "", data)
        if result["status"] == "duplicate":
            response.status_code = 200
        return result

    @app.get("/documents", response_model=list[DocumentInfo], tags=["documents"])
    def list_documents(service: KnowledgeService = Depends(get_service)):
        return service.list_documents()

    @app.delete("/documents/{doc_id}", response_model=DeleteResponse, tags=["documents"])
    def delete_document(doc_id: str, service: KnowledgeService = Depends(get_service)):
        deleted = service.delete_document(doc_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
        return DeleteResponse(doc_id=doc_id, deleted_chunks=deleted)

    @app.post("/ask", response_model=AskResponse, tags=["ask"])
    def ask(body: AskRequest, service: KnowledgeService = Depends(get_service)):
        try:
            return service.ask(body.question, doc_ids=body.doc_ids, include_debug=body.include_debug)
        except ValueError as exc:  # e.g. a question that is only whitespace
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
