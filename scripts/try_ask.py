"""Ask a question end to end from the terminal.

Usage (from the project root):
    python -m scripts.try_ask "How many sick days do I get?" data/sample_docs/policy.pdf

The file is optional if it was already indexed. The output shows the answer,
its citations, and the top similarity score, so you can see why it answered
or refused and tune MIN_SIMILARITY in .env.
"""

import sys
from pathlib import Path

from app.config import settings
from app.embeddings import GeminiEmbedder
from app.ingestion.pipeline import ingest_file
from app.llm import GeminiGenerator
from app.rag import RagAssistant, location
from app.vectorstore import VectorStore


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    question, files = sys.argv[1], [Path(p) for p in sys.argv[2:]]

    embedder = GeminiEmbedder(api_key=settings.gemini_api_key, model=settings.embed_model)
    store = VectorStore(embedder, persist_dir=settings.chroma_dir)
    for file_path in files:
        result = ingest_file(file_path, store)
        print(f"{result['status']}: {result['source']} ({result['chunks']} chunks)")

    assistant = RagAssistant(
        store,
        GeminiGenerator(api_key=settings.gemini_api_key, model=settings.chat_model),
        top_k=settings.top_k,
        min_similarity=settings.min_similarity,
    )
    result = assistant.ask(question)

    print(f"\nQ: {question}")
    print(f"A: {result['answer']}")
    print(f"\nanswerable={result['answerable']}  reason={result['reason']}  top_score={result['top_score']}")
    for c in result["citations"]:
        print(f"  [{c['label']}] {c['source']} ({location(c)})  score={c['score']}")
        print(f"      \"{c['passage'][:160].replace(chr(10), ' ')}...\"")


if __name__ == "__main__":
    main()
