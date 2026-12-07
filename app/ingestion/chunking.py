"""Chunking.

A small recursive splitter: try to break on paragraphs first, then lines,
then sentences, then words, so chunks end at natural boundaries.
Chunks are created *within* each page/section segment, so a chunk never
loses its page number or section.
"""

import hashlib

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    if not separators:  # last resort: hard cut
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) > chunk_size:
            pieces.extend(_split(piece, chunk_size, rest))
        else:
            pieces.append(piece)

    # Merge small pieces back together up to chunk_size.
    merged: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_size:
            merged.append(current)
            current = piece
        else:
            current += piece
    if current:
        merged.append(current)
    return merged


def split_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> list[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    base = [c.strip() for c in _split(text.strip(), chunk_size, SEPARATORS) if c.strip()]
    if chunk_overlap == 0 or len(base) <= 1:
        return base

    # Add overlap: prefix each chunk with the tail of the previous one.
    result = [base[0]]
    for prev, cur in zip(base, base[1:]):
        tail = prev[-chunk_overlap:]
        space = tail.find(" ")  # start the overlap on a word boundary
        tail = tail[space + 1 :] if space != -1 else tail
        result.append(f"{tail} {cur}".strip())
    return result


def chunk_segments(
    segments: list[dict],
    doc_id: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Turn page/section segments into chunks with stable IDs and metadata."""
    chunks = []
    for segment in segments:
        for text in split_text(segment["text"], chunk_size, chunk_overlap):
            index = len(chunks)
            chunks.append(
                {
                    "id": f"{doc_id}-{index}",
                    "text": text,
                    "metadata": {**segment["metadata"], "doc_id": doc_id, "chunk_index": index},
                }
            )
    return chunks


def file_hash(path) -> str:
    """Content hash used as the document ID, so re-uploading the same file is a no-op."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]
