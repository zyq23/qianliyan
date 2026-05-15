"""Document chunking utilities for KB indexing."""

from typing import Dict, Iterable, List


def chunk_documents(
    docs: Iterable[Dict[str, object]],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict[str, object]]:
    """Split processed KB docs into overlapping text chunks."""

    chunks: List[Dict[str, object]] = []

    for doc in docs:
        content = str(doc.get("content", "")).strip()
        if not content:
            continue

        start = 0
        chunk_index = 0
        while start < len(content):
            end = min(len(content), start + chunk_size)
            text = content[start:end].strip()
            if text:
                chunks.append(
                    {
                        "chunk_id": "{0}#chunk-{1}".format(
                            doc.get("doc_id", "unknown"), chunk_index
                        ),
                        "doc_id": doc.get("doc_id", ""),
                        "title": doc.get("title", ""),
                        "summary": doc.get("summary", ""),
                        "doc_type": doc.get("doc_type", ""),
                        "doc_subtype": doc.get("doc_subtype", ""),
                        "source_name": doc.get("source_name", ""),
                        "source_url": doc.get("source_url", ""),
                        "published_at": doc.get("published_at", ""),
                        "tags": doc.get("tags", []),
                        "content": text,
                    }
                )
            if end >= len(content):
                break
            start = max(0, end - chunk_overlap)
            chunk_index += 1

    return chunks
