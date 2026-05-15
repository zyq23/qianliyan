"""Backfill doc_type/doc_subtype for existing processed KB documents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from scripts.ingest_kb import infer_doc_subtype, infer_doc_type


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backfill KB doc_type/doc_subtype metadata.")
    parser.add_argument(
        "--kb-dir",
        default="",
        help="Override KB processed directory. Defaults to Settings.KB_PROCESSED_DIR.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    kb_dir = Path(args.kb_dir or settings.kb_processed_dir)

    updated = 0
    for path in sorted(kb_dir.glob("doc-*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        canonical_url = str(doc.get("canonical_url") or doc.get("source_url") or "")
        title = str(doc.get("title", ""))
        content = str(doc.get("content", ""))
        new_doc_type = infer_doc_type(canonical_url=canonical_url, title=title, content=content)
        new_doc_subtype = infer_doc_subtype(
            canonical_url=canonical_url,
            title=title,
            content=content,
            doc_type=new_doc_type,
        )

        old_doc_type = doc.get("doc_type")
        old_doc_subtype = doc.get("doc_subtype")

        if old_doc_type == new_doc_type and old_doc_subtype == new_doc_subtype:
            continue

        doc["doc_type"] = new_doc_type
        doc["doc_subtype"] = new_doc_subtype
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        updated += 1
        print(
            "{0}: {1}/{2} -> {3}/{4}".format(
                path.name,
                old_doc_type,
                old_doc_subtype,
                new_doc_type,
                new_doc_subtype,
            )
        )

    print("Backfilled {0} documents in {1}".format(updated, kb_dir))


if __name__ == "__main__":
    main()
