"""Request and response models. FastAPI uses these to validate input, shape
output and generate the interactive docs at /docs."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, description="The employee's question.")
    doc_ids: list[str] | None = Field(
        default=None, description="Optional: only search these documents (IDs from GET /documents)."
    )
    include_debug: bool = Field(
        default=False, description="Include every retrieved chunk with its similarity score."
    )


class Citation(BaseModel):
    label: str
    source: str | None = None
    page: int | None = None
    section: str | None = None
    chunk_id: str
    passage: str
    score: float


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str | None = None
    page: int | None = None
    section: str | None = None
    score: float
    text: str


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation] = []
    reason: str = Field(
        description="answered | no_relevant_context | model_declined | no_valid_citations | invalid_model_output"
    )
    top_score: float | None = None
    retrieved: list[RetrievedChunk] = []


class UploadResponse(BaseModel):
    doc_id: str
    source: str
    chunks: int
    status: str = Field(description="'ingested' or 'duplicate'")


class DocumentInfo(BaseModel):
    doc_id: str
    source: str | None = None
    uploaded_at: str | None = None
    chunks: int


class DeleteResponse(BaseModel):
    doc_id: str
    deleted_chunks: int


class HealthResponse(BaseModel):
    status: str
    documents: int | None = None
    chunks: int | None = None
