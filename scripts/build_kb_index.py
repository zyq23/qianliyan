"""Build FAISS index for processed KB documents."""

import argparse

from app.config import get_settings
from app.rag.indexer import build_kb_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build local FAISS KB index.")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap in characters.")
    parser.add_argument(
        "--embedding-backend",
        default=None,
        help="Embedding backend: auto, semantic, or tfidf.",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Semantic embedding model name when semantic backend is enabled.",
    )
    parser.add_argument(
        "--embedding-device",
        default=None,
        help="Embedding device, such as cpu or cuda.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    result = build_kb_index(
        kb_processed_dir=settings.kb_processed_dir,
        vector_store_dir=settings.vector_store_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_backend=args.embedding_backend or settings.kb_embedding_backend,
        embedding_model=args.embedding_model or settings.kb_embedding_model,
        embedding_device=args.embedding_device or settings.kb_embedding_device,
    )
    print(result)


if __name__ == "__main__":
    main()
