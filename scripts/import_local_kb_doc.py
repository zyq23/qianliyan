"""Import local text or markdown files into kb_processed and rebuild the KB index.

Example:
    ./qianliyan/bin/python3.11 scripts/import_local_kb_doc.py \
      --input notes/company_case.md \
      --title "吉康环境客户案例补充资料" \
      --doc-type internal \
      --doc-subtype internal.case_collection
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.rag.indexer import build_kb_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import a local text-like file into kb_processed.")
    parser.add_argument("--input", required=True, help="Local .txt or .md file path.")
    parser.add_argument("--title", required=True, help="Document title shown in retrieval.")
    parser.add_argument("--doc-type", default="internal", help="Top-level doc_type.")
    parser.add_argument("--doc-subtype", default="internal", help="Second-level doc_subtype.")
    parser.add_argument("--source-name", default="Local Import", help="Displayed source_name.")
    parser.add_argument("--source-url", default="", help="Optional canonical source URL.")
    parser.add_argument("--published-at", default="", help="Optional publish date YYYY-MM-DD.")
    parser.add_argument("--tags", nargs="*", default=[], help="Optional tags.")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild vector index after import.")
    return parser


def _normalize_text(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    cleaned = [line for line in lines if line]
    return "\n".join(cleaned).strip()


def _next_doc_path(kb_dir: Path) -> Path:
    existing = sorted(kb_dir.glob("doc-*.json"))
    next_index = 1
    if existing:
        last = existing[-1].stem
        try:
            next_index = int(last.split("-")[-1]) + 1
        except ValueError:
            next_index = len(existing) + 1
    return kb_dir / "doc-{0:04d}.json".format(next_index)


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError("Input file not found: {0}".format(input_path))

    if input_path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("Only .txt and .md are supported by this minimal importer.")

    raw_text = input_path.read_text(encoding="utf-8")
    content = _normalize_text(raw_text)
    if len(content) < 40:
        raise ValueError("Imported content is too short.")

    kb_dir = Path(settings.kb_processed_dir)
    kb_dir.mkdir(parents=True, exist_ok=True)

    source_url = args.source_url.strip() or "local://{0}".format(quote(input_path.name))
    doc = {
        "doc_id": source_url,
        "title": args.title.strip(),
        "summary": content[:240],
        "content": content[:8000],
        "doc_type": args.doc_type.strip(),
        "doc_subtype": args.doc_subtype.strip(),
        "published_at": args.published_at.strip(),
        "canonical_url": source_url,
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "source_name": args.source_name.strip(),
        "source_url": source_url,
        "tags": ["local_import", *[tag.strip() for tag in args.tags if tag.strip()]],
    }

    output_path = _next_doc_path(kb_dir)
    output_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "written_doc": str(output_path),
        "title": doc["title"],
        "doc_type": doc["doc_type"],
        "doc_subtype": doc["doc_subtype"],
        "source_url": doc["source_url"],
    }

    if args.rebuild_index:
        result["index_result"] = build_kb_index(
            kb_processed_dir=settings.kb_processed_dir,
            vector_store_dir=settings.vector_store_dir,
            embedding_backend="tfidf",
            embedding_model=settings.kb_embedding_model,
            embedding_device=settings.kb_embedding_device,
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
