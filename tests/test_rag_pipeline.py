"""Tests for the local RAG pipeline."""

import asyncio
import json
import sys
from pathlib import Path

from app.config import Settings
from app.rag.chunker import chunk_documents
from app.rag.embeddings import (
    ChineseSemanticEmbeddingBackend,
    EmbeddingBackendError,
    TfidfEmbeddingBackend,
)
from app.rag.indexer import build_kb_index
from app.tools.real_retrieval import LocalKnowledgeBaseSearchTool


def test_chunk_documents_splits_long_doc() -> None:
    docs = [
        {
            "doc_id": "doc-1",
            "title": "测试文档",
            "summary": "摘要",
            "content": "A" * 1200,
            "source_name": "Local KB",
            "source_url": "kb://doc-1",
            "tags": ["测试"],
        }
    ]

    chunks = chunk_documents(docs, chunk_size=400, chunk_overlap=50)

    assert len(chunks) >= 3
    assert chunks[0]["chunk_id"].startswith("doc-1#chunk-")


def test_build_kb_index_and_vector_search(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    vector_dir = tmp_path / "vector_store"
    kb_dir.mkdir(parents=True, exist_ok=True)

    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "低温除湿干化在食品加工中的应用",
                "summary": "介绍低温除湿干化设备在食品加工场景中的应用价值。",
                "content": "低温除湿干化设备适用于食品加工、药材处理和精细化控湿。",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["低温除湿", "食品加工"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-2",
                "title": "热泵产业政策观察",
                "summary": "介绍热泵产业政策和市场趋势。",
                "content": "热泵产业与政策标准、国际市场发展关系密切。",
                "source_name": "Local KB",
                "source_url": "kb://doc-2",
                "tags": ["热泵", "政策"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = build_kb_index(
        kb_processed_dir=kb_dir,
        vector_store_dir=vector_dir,
        embedding_backend="tfidf",
    )

    assert result["doc_count"] == 2
    assert Path(result["index_path"]).exists()
    assert Path(result["backend_artifact_path"]).exists()
    assert result["embedding_backend"] == "tfidf"

    settings = Settings(KB_PROCESSED_DIR=str(kb_dir), VECTOR_STORE_DIR=str(vector_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)
    search_result = asyncio.run(tool.run(queries=["低温除湿 食品加工"], top_k=1))

    assert search_result.success is True
    assert search_result.data["mode"] == "faiss"
    assert search_result.data["items"][0]["title"] == "低温除湿干化在食品加工中的应用"


def test_build_kb_index_falls_back_to_tfidf_when_semantic_backend_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kb_dir = tmp_path / "kb_processed"
    vector_dir = tmp_path / "vector_store"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "冷链食品加工解决方案",
                "summary": "介绍冷链食品加工中的控湿方案。",
                "content": "冷链和低温加工场景需要稳定的除湿与节能能力。",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["冷链", "食品加工"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def fail_transform(self, texts):
        raise EmbeddingBackendError("semantic backend unavailable")

    monkeypatch.setattr(ChineseSemanticEmbeddingBackend, "fit_transform", fail_transform)

    result = build_kb_index(
        kb_processed_dir=kb_dir,
        vector_store_dir=vector_dir,
        embedding_backend="semantic",
    )

    assert result["embedding_backend"] == "tfidf"
    assert "semantic backend unavailable" in result["fallback_reason"]
    assert Path(result["backend_artifact_path"]).name == TfidfEmbeddingBackend.artifact_filename


def test_chinese_semantic_backend_uses_sentence_transformer_when_available(
    monkeypatch,
) -> None:
    module_name = "sentence_transformers"

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            self.model_name = model_name
            self.device = device

        def encode(
            self,
            texts,
            convert_to_numpy: bool = True,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ):
            return [[0.9, 0.1] for _ in texts]

    fake_module = type(sys)(module_name)
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    backend = ChineseSemanticEmbeddingBackend(model_name="fake-zh-model", device="cpu")
    vectors = backend.transform(["低温除湿", "食品加工"])

    assert vectors.shape == (2, 2)
    assert vectors.dtype == "float32"


def test_chinese_semantic_backend_adds_bge_prefixes() -> None:
    backend = ChineseSemanticEmbeddingBackend(model_name="BAAI/bge-small-zh-v1.5")

    assert backend._prepare_texts(["低温除湿"], mode="query") == ["query: 低温除湿"]
    assert backend._prepare_texts(["食品加工"], mode="passage") == ["passage: 食品加工"]
