"""Try the pipeline end to end from the terminal (no LLM yet).

Usage (from the project root):
    python -m scripts.try_search data/sample_docs/policy.pdf "How many sick days do I get?"

It indexes the file, searches for your question, and prints the top chunks
with their similarity scores and page/section. Use the scores to get a feel
for the refusal threshold you will set in step 3.
"""

import sys
from pathlib import Path

from app.config import settings
from app.embeddings import GeminiEmbedder
from app.ingestion.pipeline import ingest_file
from app.vectorstore import VectorStore


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    file_path, question = Path(sys.argv[1]), " ".join(sys.argv[2:])

    embedder = GeminiEmbedder(api_key=settings.gemini_api_key, model=settings.embed_model)
    store = VectorStore(embedder, persist_dir=settings.chroma_dir)

    result = ingest_file(file_path, store)
    print(f"{result['status']}: {result['source']} ({result['chunks']} chunks)\n")

    for rank, hit in enumerate(store.search(question, top_k=settings.top_k), start=1):
        meta = hit["metadata"]
        where = f"p.{meta['page']}" if "page" in meta else meta.get("section", "")
        print(f"#{rank}  score={hit['score']:.3f}  {meta['source']} ({where})")
        print(f"    {hit['text'][:200].replace(chr(10), ' ')}...\n")


if __name__ == "__main__":
    main()
