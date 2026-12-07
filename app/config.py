"""Central settings. Everything tunable lives here so it is easy to explain
and easy to change during evaluation (chunk size, top-k, refusal threshold)."""

import os
from dataclasses import dataclass
from pathlib import Path

try:  # optional: loads variables from a local .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
    embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

    # Chunking (tested in the evaluation phase)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.45"))  # tuned later

    # Storage and limits
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", "chroma_db"))
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", "uploads"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "20"))
    allowed_extensions: tuple = (".pdf", ".docx", ".txt")


settings = Settings()
