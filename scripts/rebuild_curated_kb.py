"""Build a curated demo KB from selected Jikang and CHPA pages.

This script avoids full-site crawl noise by fetching a fixed whitelist of
enterprise pages and industry pages, then optionally activates the curated KB
as the repo's main processed/indexed knowledge base.
"""

from __future__ import annotations

import argparse
import json
import sys
import shutil
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.rag.indexer import build_kb_index
from scripts.ingest_kb import extract_document

CURATED_KB_URLS = {
    "enterprise": [
        "https://www.gdjikang.com/pages_7/",
        "https://www.gdjikang.com/pages_2/",
        "https://www.gdjikang.com/pages_14/",
        "https://www.gdjikang.com/cases_21/",
        "https://www.gdjikang.com/news_28/811.html",
    ],
    "industry": [
        "https://www.chpa.org.cn/news/detail/8789.html",
        "https://www.chpa.org.cn/news/detail/8899.html",
        "https://www.chpa.org.cn/news/detail/8883.html",
        "https://www.chpa.org.cn/news/detail/8904.html",
        "https://www.chpa.org.cn/news/detail/8752.html",
    ],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build curated demo KB.")
    parser.add_argument(
        "--output-dir",
        default="data/kb_curated",
        help="Directory for curated processed docs.",
    )
    parser.add_argument(
        "--vector-dir",
        default="data/vector_store_curated",
        help="Directory for curated vector index.",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Replace the main KB processed/index directories with curated outputs.",
    )
    parser.add_argument(
        "--embedding-backend",
        default="tfidf",
        help="Embedding backend used when building the curated index.",
    )
    return parser


def _write_curated_docs(output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.json"):
        old.unlink()

    ordered_urls = CURATED_KB_URLS["industry"] + CURATED_KB_URLS["enterprise"]
    written = 0
    with httpx.Client(timeout=20, follow_redirects=True, verify=False, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for index, url in enumerate(ordered_urls, start=1):
            response = client.get(url)
            response.raise_for_status()
            doc = extract_document(response.text, str(response.url))
            path = output_dir / "doc-{0:04d}.json".format(index)
            path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
            written += 1
    return written


def _activate_curated_kb(
    *,
    curated_processed_dir: Path,
    curated_vector_dir: Path,
    main_processed_dir: Path,
    main_vector_dir: Path,
) -> None:
    if main_processed_dir.exists():
        shutil.rmtree(main_processed_dir)
    if main_vector_dir.exists():
        shutil.rmtree(main_vector_dir)
    shutil.copytree(curated_processed_dir, main_processed_dir)
    shutil.copytree(curated_vector_dir, main_vector_dir)


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    output_dir = Path(args.output_dir)
    vector_dir = Path(args.vector_dir)

    written = _write_curated_docs(output_dir)
    index_result = build_kb_index(
        kb_processed_dir=output_dir,
        vector_store_dir=vector_dir,
        embedding_backend=args.embedding_backend,
        embedding_model=settings.kb_embedding_model,
        embedding_device=settings.kb_embedding_device,
    )

    if args.activate:
        _activate_curated_kb(
            curated_processed_dir=output_dir,
            curated_vector_dir=vector_dir,
            main_processed_dir=Path(settings.kb_processed_dir),
            main_vector_dir=Path(settings.vector_store_dir),
        )

    print(
        json.dumps(
            {
                "written_docs": written,
                "output_dir": str(output_dir),
                "vector_dir": str(vector_dir),
                "activated": bool(args.activate),
                "index_result": index_result,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
