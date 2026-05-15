"""Inspect technical KB coverage for a topic by domain profile.

Example:
    ./qianliyan/bin/python3.11 scripts/diagnose_technical_kb_coverage.py \
      --topic "低温除湿干化技术在中药材加工中的应用" \
      --keywords 中药材 低温除湿 干化
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agents.query_intent import infer_technical_profile
from app.schemas.task_card import TaskCard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diagnose local KB coverage for a technical topic.")
    parser.add_argument("--topic", required=True, help="Topic to inspect.")
    parser.add_argument("--keywords", nargs="*", default=[], help="Optional keywords.")
    parser.add_argument(
        "--kb-dir",
        default="data/kb_processed",
        help="Processed KB directory. Defaults to data/kb_processed.",
    )
    return parser


def _load_docs(kb_dir: Path) -> list[dict]:
    docs: list[dict] = []
    for path in sorted(kb_dir.glob("doc-*.json")):
        try:
            docs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return docs


def _profile_terms(profile: str) -> list[str]:
    mapping = {
        "herb": ["中药材", "药材", "饮片", "药材加工", "药材烘干"],
        "sludge": ["污泥", "污泥干化", "污水处理", "污水处理厂", "减量化"],
        "food": ["食品", "食品加工", "果蔬", "坚果", "烘干"],
        "generic": ["低温干化", "除湿", "热泵", "工艺", "参数"],
    }
    return mapping.get(profile, mapping["generic"])


def _technical_signal_count(text: str) -> int:
    terms = ["工艺", "参数", "温度", "湿度", "含水率", "干化", "除湿", "热泵", "控制", "监测", "案例", "实测"]
    return sum(1 for term in terms if term in text)


def main() -> None:
    args = build_parser().parse_args()
    kb_dir = Path(args.kb_dir)
    docs = _load_docs(kb_dir)

    task = TaskCard(
        topic=args.topic,
        audience="",
        goal="输出一篇技术解读文章",
        keywords=list(args.keywords),
        require_internal_knowledge=True,
    )
    profile = infer_technical_profile(task)
    anchor_terms = _profile_terms(profile)

    candidates: list[dict] = []
    for doc in docs:
        haystack = " ".join(
            [
                str(doc.get("title", "")),
                str(doc.get("summary", "")),
                str(doc.get("content", ""))[:2500],
                " ".join(doc.get("tags", [])),
            ]
        )
        if not any(term in haystack for term in anchor_terms):
            continue
        candidates.append(
            {
                "title": doc.get("title", ""),
                "source_url": doc.get("source_url", ""),
                "doc_type": doc.get("doc_type", ""),
                "doc_subtype": doc.get("doc_subtype", ""),
                "anchor_hits": [term for term in anchor_terms if term in haystack],
                "technical_signal_count": _technical_signal_count(haystack),
            }
        )

    candidates.sort(
        key=lambda item: (
            -len(item["anchor_hits"]),
            -item["technical_signal_count"],
            item["title"],
        )
    )

    payload = {
        "topic": args.topic,
        "technical_profile": profile,
        "anchor_terms": anchor_terms,
        "matched_doc_count": len(candidates),
        "top_matches": candidates[:12],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
