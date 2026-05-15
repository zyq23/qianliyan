"""CLI entry point for running the workflow orchestrator."""

import argparse
import asyncio
import json

from app.agents.query_intent import infer_query_intent
from app.core.capability_router import normalize_topic_for_query_intent
from app.core.orchestrator import ContentWorkflowOrchestrator
from app.schemas.task_card import RunState, TaskCard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the qianliyan content workflow.")
    parser.add_argument("--topic", required=True, help="Main content topic.")
    parser.add_argument("--audience", required=True, help="Target audience.")
    parser.add_argument("--goal", required=True, help="Business or writing goal.")
    parser.add_argument(
        "--keywords",
        nargs="*",
        default=[],
        help="Optional keywords for routing and planning.",
    )
    parser.add_argument(
        "--require-internal",
        action="store_true",
        help="Force internal knowledge retrieval.",
    )
    parser.add_argument(
        "--require-external",
        action="store_true",
        help="Force external search retrieval.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print final state as JSON instead of markdown draft only.",
    )
    parser.add_argument(
        "--use-spark",
        action="store_true",
        help="Explicitly enable Spark-driven planner/writer.",
    )
    parser.add_argument(
        "--use-real-tools",
        action="store_true",
        help="Explicitly enable real retrieval tools instead of mock tools.",
    )
    return parser


async def _run(args: argparse.Namespace) -> None:
    provisional_task_card = TaskCard(
        topic=args.topic,
        audience=args.audience,
        goal=args.goal,
        keywords=args.keywords,
        require_internal_knowledge=args.require_internal,
        require_external_research=args.require_external,
    )
    query_intent = infer_query_intent(provisional_task_card)
    normalized_topic = normalize_topic_for_query_intent(
        topic=args.topic,
        user_message=args.topic,
        query_intent=query_intent,
    )
    require_external = args.require_external or query_intent == "technical_general"
    state = RunState(
        task_card=TaskCard(
            topic=normalized_topic,
            audience=args.audience,
            goal=args.goal,
            keywords=args.keywords,
            require_internal_knowledge=args.require_internal,
            require_external_research=require_external,
        )
    )
    orchestrator = ContentWorkflowOrchestrator(
        enable_llm=args.use_spark, enable_real_tools=args.use_real_tools
    )
    result = await orchestrator.run(state)

    if args.json:
        print(json.dumps(result.state.model_dump(mode="json"), ensure_ascii=False, indent=2))
        if result.state.status.value == "failed":
            raise SystemExit(2)
    else:
        if result.state.status.value == "failed":
            print(build_failure_summary(result.state))
        else:
            print(result.state.draft_article or "")
        print("")
        print("----")
        print("review_passed={0}; score={1}; next={2}".format(
            result.state.review_report.passed if result.state.review_report else None,
            result.state.review_report.score if result.state.review_report else None,
            result.trace[-1].next_node if result.trace else None,
        ))
        print(
            "runtime: planner={0}; writer={1}; reviewer={2}; internal={3}; external={4}; used_llm={5}; used_real_tools={6}".format(
                result.state.planner_mode or "rules",
                result.state.writer_mode or "rules",
                result.state.reviewer_mode or "rules",
                result.state.internal_retrieval_mode or "none",
                result.state.external_retrieval_mode or "none",
                str(result.state.used_llm).lower(),
                str(result.state.used_real_tools).lower(),
            )
        )
        runtime_warnings = _collect_runtime_warnings(result.state)
        if runtime_warnings:
            print("warnings:")
            for warning in runtime_warnings:
                print("- {0}".format(warning))
        if result.state.generated_package is not None:
            presentation_summary = build_presentation_summary(result.state)
            if presentation_summary:
                print(presentation_summary)
            print(
                "exports: markdown={0}; json={1}; cover_svg={2}; display_markdown={3}; display_html={4}".format(
                    result.state.export_paths.get("markdown", ""),
                    result.state.export_paths.get("json", ""),
                    result.state.export_paths.get("cover_svg", ""),
                    result.state.export_paths.get("display_markdown", ""),
                    result.state.export_paths.get("display_html", ""),
                )
            )
            coverage_summary = build_external_coverage_summary(result.state)
            if coverage_summary:
                print("external_coverage:")
                print(coverage_summary)
        if result.state.status.value == "failed":
            raise SystemExit(2)


def build_failure_summary(state: RunState) -> str:
    lines = ["当前未生成可交付文章。"]
    if state.evidence_gap_reason:
        lines.append("原因：{0}".format(state.evidence_gap_reason))
    elif state.errors:
        lines.append("原因：{0}".format(state.errors[-1]))
    else:
        lines.append("原因：当前工作流未返回可用成稿。")
    if state.review_report is not None and state.review_report.issues:
        lines.append("评审问题：")
        for issue in state.review_report.issues[:4]:
            lines.append("- {0}".format(issue))
    return "\n".join(lines)


def build_external_coverage_summary(state: RunState) -> str:
    package = state.generated_package
    if package is None:
        return ""
    lines = package.evidence_digest.coverage_report_lines
    if not lines:
        return ""
    return "\n".join("- {0}".format(line) for line in lines)


def build_presentation_summary(state: RunState) -> str:
    package = state.generated_package
    if package is None:
        return ""
    summary = package.presentation_summary
    return "presentation: mode={0}; score={1}; covered_sources={2}; display_html={3}".format(
        summary.mode_badge,
        package.evaluation.score,
        summary.evidence_summary.source_coverage_count,
        package.export_paths.get("display_html", ""),
    )


def _collect_runtime_warnings(state: RunState) -> list[str]:
    warnings = list(state.runtime_warnings)
    if state.generated_package is not None:
        warnings.extend(state.generated_package.runtime_summary.warnings)
    return list(dict.fromkeys(warnings))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
