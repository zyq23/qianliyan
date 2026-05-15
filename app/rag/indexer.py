"""RAG indexing pipeline for processed KB documents."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Dict, List

from app.rag.chunker import chunk_documents
from app.rag.embeddings import (
    DEFAULT_CHINESE_EMBEDDING_MODEL,
    EmbeddingBackendError,
    TfidfEmbeddingBackend,
    resolve_embedding_backend,
)
from app.rag.vector_store import FaissVectorStore


INDEX_METADATA_FILENAME = "kb_index_meta.json"


def load_processed_docs(kb_processed_dir: str | Path) -> List[Dict[str, object]]:
    kb_dir = Path(kb_processed_dir)
    docs: List[Dict[str, object]] = []
    if not kb_dir.exists():
        return docs

    for path in sorted(kb_dir.rglob("*.json")):
        try:
            docs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return docs


def build_docs_signature(docs: List[Dict[str, object]]) -> str:
    """Build a stable signature so retrieval can reject stale FAISS indexes."""

    payload = [
        {
            "doc_id": str(doc.get("doc_id", "")),
            "title": str(doc.get("title", "")),
            "source_url": str(doc.get("source_url", "")),
        }
        for doc in docs
    ]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return sha256(encoded).hexdigest()


def build_kb_index(
    kb_processed_dir: str | Path,
    vector_store_dir: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    embedding_backend: str = "auto",
    embedding_model: str = DEFAULT_CHINESE_EMBEDDING_MODEL,
    embedding_device: str = "cpu",
) -> Dict[str, object]:
    docs = load_processed_docs(kb_processed_dir)
    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError("No KB chunks available to index.")

    texts = [str(chunk["content"]) for chunk in chunks]
    fallback_reason = ""

    try:
        embedder = resolve_embedding_backend(
            backend_name=embedding_backend,
            model_name=embedding_model,
            device=embedding_device,
        )
        embeddings = embedder.fit_transform(texts)
    except EmbeddingBackendError as exc:
        embedder = TfidfEmbeddingBackend()
        embeddings = embedder.fit_transform(texts)
        fallback_reason = str(exc)

    store = FaissVectorStore.build(embeddings=embeddings, metadata=chunks)

    vector_dir = Path(vector_store_dir)
    index_path = vector_dir / "kb.index"
    metadata_path = vector_dir / "kb_chunks.json"
    backend_artifact_path = vector_dir / embedder.artifact_filename
    index_meta_path = vector_dir / INDEX_METADATA_FILENAME

    store.save(index_path=index_path, metadata_path=metadata_path)
    embedder.save(backend_artifact_path)
    index_meta_path.write_text(
        json.dumps(
            {
                "backend": embedder.backend_name,
                "artifact_path": backend_artifact_path.name,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "doc_count": len(docs),
                "chunk_count": len(chunks),
                "source_signature": build_docs_signature(docs),
                **embedder.describe(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "doc_count": len(docs),
        "chunk_count": len(chunks),
        "index_path": str(index_path),
        "metadata_path": str(metadata_path),
        "backend_artifact_path": str(backend_artifact_path),
        "index_meta_path": str(index_meta_path),
        "embedding_backend": embedder.backend_name,
        "embedding_model": embedder.describe().get("model_name", ""),
        "embedding_runtime": embedder.describe().get("runtime", ""),
        "fallback_reason": fallback_reason,
    }
