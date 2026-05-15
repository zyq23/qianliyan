"""Dedicated CLI for external source coverage demos."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Iterable, List

from app.agents.query_intent import build_query_hints, intent_terms_for
from app.config import Settings, get_settings
from app.schemas.task_card import TaskCard
from app.tools.external_collection import ExternalCollector, normalize_query_candidates
from app.tools.real_retrieval import TavilyExternalSearchTool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the external source coverage demo against registered sites."
    )
    parser.add_argument("--topic", required=True, help="Coverage topic or search anchor.")
    parser.add_argument(
        "--keywords",
        nargs="*",
        default=[],
        help="Optional keywords appended to coverage queries.",
    )
    parser.add_argument(
        "--audience",
        default="市场推广负责人",
        help="Audience used only for task intent inference.",
    )
    parser.add_argument(
        "--goal",
        default="输出真实来源 coverage 专项演示",
        help="Goal used only for task intent inference.",
    )
    parser.add_argument(
        "--query-intent",
        default="",
        help="Optional explicit query intent override, e.g. policy_standard.",
    )
    parser.add_argument(
        "--task-type",
        default="",
        help="Optional explicit task type override, e.g. trend or event.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=3,
        help="Max Tavily results per registered source.",
    )
    parser.add_argument(
        "--source-limit",
        type=int,
        default=6,
        help="How many registered sources to include. Use 0 for all.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON payload instead of human-readable summary.",
    )
    parser.add_argument(
        "--use-real-tools",
        action="store_true",
        help="Require real Tavily-backed collection instead of mock/demo fallback.",
    )
    return parser


def build_demo_task(args: argparse.Namespace) -> TaskCard:
    return TaskCard(
        topic=args.topic,
        audience=args.audience,
        goal=args.goal,
        keywords=list(args.keywords),
        require_external_research=True,
    )


def build_query_hints_for_demo(args: argparse.Namespace) -> Dict[str, Any]:
    task = build_demo_task(args)
    query_hints = build_query_hints(task)
    if args.query_intent:
        query_hints["query_intent"] = args.query_intent
        query_hints["intent_terms"] = intent_terms_for(args.query_intent)
    if args.task_type:
        query_hints["task_type"] = args.task_type
    return query_hints


def build_seed_queries(topic: str, keywords: Iterable[str], query_hints: Dict[str, Any]) -> List[str]:
    intent_terms = [
        str(item).strip()
        for item in query_hints.get("intent_terms", [])
        if str(item).strip()
    ]
    keyword_terms = [str(item).strip() for item in keywords if str(item).strip()]
    return normalize_query_candidates(
        [
            topic,
            "{0} {1}".format(topic, " ".join(keyword_terms[:3])).strip(),
            "{0} {1}".format(topic, " ".join(intent_terms[:2])).strip(),
            " ".join(keyword_terms[:4]).strip(),
        ],
        limit=4,
    )


def run_external_coverage_demo(
    args: argparse.Namespace,
    *,
    settings: Settings | None = None,
    collector: ExternalCollector | None = None,
    client: Any | None = None,
) -> Dict[str, Any]:
    resolved_settings = settings or get_settings()
    query_hints = build_query_hints_for_demo(args)
    seed_queries = build_seed_queries(args.topic, args.keywords, query_hints)

    if collector is None:
        if client is None:
            if not args.use_real_tools:
                raise RuntimeError(
                    "该专项演示命令默认要求 --use-real-tools，避免把 mock 输出误当成真实覆盖结果。"
                )
            tool = TavilyExternalSearchTool(settings=resolved_settings)
            import asyncio

            result = asyncio.run(
                tool.run(
                    queries=seed_queries,
                    query_hints=query_hints,
                    max_results=args.max_results,
                )
            )
            if not result.success:
                raise RuntimeError(result.error or "真实来源 coverage 采集失败")
            payload = result.data
            return {
                "topic": args.topic,
                "keywords": list(args.keywords),
                "query_hints": query_hints,
                "seed_queries": seed_queries,
                "requested_real_tools": bool(args.use_real_tools),
                "actual_query_strategy": str(payload.get("query_strategy", "")),
                **payload,
            }
        collector = ExternalCollector(client=client)

    payload = collector.collect(
        queries=seed_queries,
        query_hints=query_hints,
        max_results=args.max_results,
        timeout_seconds=float(resolved_settings.request_timeout_seconds),
        source_limit=args.source_limit,
    )

    return {
        "topic": args.topic,
        "keywords": list(args.keywords),
        "query_hints": query_hints,
        "seed_queries": seed_queries,
        "requested_real_tools": bool(args.use_real_tools),
        "actual_query_strategy": str(payload.get("query_strategy", "")),
        **payload,
    }


def build_coverage_table(payload: Dict[str, Any]) -> str:
    details = list(payload.get("source_coverage_details", []))
    if not details:
        return "(no registered sources)"

    lines = [
        "| source_id | category | hit | matched_items | doc_subtypes | domains |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in details:
        subtype_text = ", ".join(item.get("matched_doc_subtypes", [])) or "-"
        domain_text = ", ".join(item.get("selected_domains", [])) or "-"
        lines.append(
            "| {0} | {1} | {2} | {3} | {4} | {5} |".format(
                item.get("source_id", "-"),
                item.get("source_category", "-"),
                "yes" if item.get("coverage_hit") else "no",
                item.get("matched_items", 0),
                subtype_text,
                domain_text,
            )
        )
    return "\n".join(lines)


def build_hit_details(payload: Dict[str, Any]) -> str:
    details = [item for item in payload.get("source_coverage_details", []) if item.get("coverage_hit")]
    if not details:
        return "无命中明细。"

    lines: List[str] = []
    for item in details:
        subtype_text = ", ".join(item.get("matched_doc_subtypes", [])) or "-"
        title_text = " | ".join(item.get("matched_titles", [])) or "-"
        reason_text = " || ".join(item.get("matched_reason_lines", [])) or "-"
        lines.append(
            "- {0} | {1} | matched_items={2} | subtypes={3}".format(
                item.get("source_id", "-"),
                item.get("source_name", "-"),
                item.get("matched_items", 0),
                subtype_text,
            )
        )
        lines.append("  titles: {0}".format(title_text))
        lines.append("  reasons: {0}".format(reason_text))
    return "\n".join(lines)


def render_external_coverage_report(payload: Dict[str, Any]) -> str:
    rewritten_queries = payload.get("rewritten_queries", [])
    selected_sources = payload.get("selected_sources", [])
    lines = [
        "topic={0}".format(payload.get("topic", "")),
        "mode=real; query_strategy={0}; query_intent={1}; task_type={2}; selected_sources={3}; covered_sources={4}".format(
            payload.get("actual_query_strategy", ""),
            payload.get("query_hints", {}).get("query_intent", ""),
            payload.get("query_hints", {}).get("task_type", ""),
            len(selected_sources),
            payload.get("source_coverage_count", 0),
        ),
        "seed_queries={0}".format(" | ".join(payload.get("seed_queries", [])) or "-"),
        "rewritten_queries={0}".format(" | ".join(rewritten_queries) or "-"),
        "",
        "coverage_table:",
        build_coverage_table(payload),
        "",
        "hit_details:",
        build_hit_details(payload),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        payload = run_external_coverage_demo(args)
    except RuntimeError as exc:
        print("error: {0}".format(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    except Exception as exc:
        print("error: 真实来源 coverage 采集失败: {0}".format(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(render_external_coverage_report(payload))


if __name__ == "__main__":
    main()
