"""FAISS-backed vector store for KB chunks."""

import json
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np


class FaissVectorStore:
    """Persist and query chunk vectors with FAISS."""

    def __init__(self, index: faiss.Index, metadata: List[Dict[str, object]]) -> None:
        self.index = index
        self.metadata = metadata

    @classmethod
    def build(
        cls, embeddings: np.ndarray, metadata: List[Dict[str, object]]
    ) -> "FaissVectorStore":
        if embeddings.size == 0:
            raise ValueError("Cannot build FAISS index with empty embeddings.")
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        return cls(index=index, metadata=metadata)

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[Dict[str, object]]:
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        scores, indices = self.index.search(query_vector.astype("float32"), top_k)

        results: List[Dict[str, object]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(score)
            results.append(item)
        return results

    def save(self, index_path: str | Path, metadata_path: str | Path) -> None:
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        metadata_path.write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(
        cls, index_path: str | Path, metadata_path: str | Path
    ) -> "FaissVectorStore":
        index = faiss.read_index(str(index_path))
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        return cls(index=index, metadata=metadata)
