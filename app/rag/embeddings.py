"""Embedding backends for local RAG."""

from __future__ import annotations

import json
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


DEFAULT_CHINESE_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"


class EmbeddingBackendError(RuntimeError):
    """Raised when an embedding backend cannot be initialized or used."""


class BaseEmbeddingBackend(ABC):
    """Common interface for KB embedding backends."""

    backend_name: str
    artifact_filename: str

    @abstractmethod
    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        """Fit if needed and encode texts."""

    @abstractmethod
    def transform(self, texts: Iterable[str]) -> np.ndarray:
        """Encode texts into dense vectors."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist backend artifacts for later retrieval."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseEmbeddingBackend":
        """Load a backend from saved artifacts."""

    def describe(self) -> dict[str, str]:
        return {"backend": self.backend_name}


class TfidfEmbeddingBackend(BaseEmbeddingBackend):
    """Local embedding backend using character n-gram TF-IDF."""

    backend_name = "tfidf"
    artifact_filename = "tfidf_vectorizer.pkl"

    def __init__(
        self,
        vectorizer: TfidfVectorizer | None = None,
        max_features: int = 8192,
    ) -> None:
        self.vectorizer = vectorizer or TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            max_features=max_features,
            lowercase=True,
            norm="l2",
        )

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(list(texts))
        return matrix.toarray().astype("float32")

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(list(texts))
        return matrix.toarray().astype("float32")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self.vectorizer, file)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfEmbeddingBackend":
        with Path(path).open("rb") as file:
            vectorizer = pickle.load(file)
        return cls(vectorizer=vectorizer)


class ChineseSemanticEmbeddingBackend(BaseEmbeddingBackend):
    """Chinese semantic embedding backend based on sentence-transformers."""

    backend_name = "sentence_transformer"
    artifact_filename = "semantic_embedding_config.json"

    def __init__(
        self,
        model_name: str = DEFAULT_CHINESE_EMBEDDING_MODEL,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._runtime = ""

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        return self._encode(texts, mode="passage")

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        return self._encode(texts, mode="query")

    def _encode(self, texts: Iterable[str], mode: str) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0), dtype="float32")

        model = self._get_model()
        prepared = self._prepare_texts(texts, mode=mode)
        try:
            if self._runtime == "fastembed":
                vectors = np.asarray(list(model.embed(prepared)), dtype="float32")
            else:
                vectors = model.encode(
                    prepared,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        except Exception as exc:  # pragma: no cover - depends on optional install/runtime
            raise EmbeddingBackendError(
                "failed to encode texts with semantic model {0}: {1}".format(
                    self.model_name, exc
                )
            ) from exc
        return np.asarray(vectors, dtype="float32")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "backend": self.backend_name,
                    "model_name": self.model_name,
                    "device": self.device,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ChineseSemanticEmbeddingBackend":
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            model_name=str(config.get("model_name", DEFAULT_CHINESE_EMBEDDING_MODEL)),
            device=str(config.get("device", "cpu")),
        )

    def describe(self) -> dict[str, str]:
        return {
            "backend": self.backend_name,
            "model_name": self.model_name,
            "device": self.device,
            "runtime": self._runtime or "unknown",
        }

    def _get_model(self):
        if self._model is not None:
            return self._model

        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
            self._runtime = "fastembed"
            return self._model
        except Exception:
            self._model = None

        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover - depends on optional install
            raise EmbeddingBackendError(
                "semantic backend unavailable (fastembed and sentence-transformers): {0}".format(
                    exc
                )
            ) from exc

        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._runtime = "sentence_transformer"
        except Exception as exc:  # pragma: no cover - depends on optional install/model cache
            raise EmbeddingBackendError(
                "failed to load semantic embedding model {0}: {1}".format(
                    self.model_name, exc
                )
            ) from exc

        return self._model

    def _prepare_texts(self, texts: list[str], mode: str) -> list[str]:
        if "bge" not in self.model_name.lower():
            return texts

        prefix = "query: " if mode == "query" else "passage: "
        return [
            text if text.lower().startswith(("query: ", "passage: ")) else prefix + text
            for text in texts
        ]


def resolve_embedding_backend(
    backend_name: str = "auto",
    model_name: str = DEFAULT_CHINESE_EMBEDDING_MODEL,
    device: str = "cpu",
    artifact_path: str | Path | None = None,
) -> BaseEmbeddingBackend:
    """Resolve an embedding backend from config or persisted metadata."""

    normalized = backend_name.strip().lower()

    if normalized in {"tfidf", "lexical"}:
        if artifact_path:
            return TfidfEmbeddingBackend.load(artifact_path)
        return TfidfEmbeddingBackend()

    if normalized in {"auto", "semantic", "sentence-transformer", "sentence_transformer"}:
        if artifact_path:
            return ChineseSemanticEmbeddingBackend.load(artifact_path)
        return ChineseSemanticEmbeddingBackend(model_name=model_name, device=device)

    raise ValueError("Unsupported embedding backend: {0}".format(backend_name))
