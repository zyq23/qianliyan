"""Run fixed real-LLM acceptance cases and export a reusable report."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.package_demo_main import render_acceptance_index
from app.core.orchestrator import ContentWorkflowOrchestrator
from app.schemas.task_card import RunState, TaskCard


@dataclass(frozen=True)
class AcceptanceCase:
    slug: str
    topic: str
    audience: str
    goal: str
    keywords: list[str]
    require_internal: bool = True
    require_external: bool = True


CASES: list[AcceptanceCase] = [
    AcceptanceCase(
        slug="policy-trend",
        topic="热泵行业政策动态",
        audience="市场推广负责人",
        goal="生成一篇公众号趋势解读稿",
        keywords=["热泵", "政策", "趋势"],
    ),
    AcceptanceCase(
        slug="technical-herbal",
        topic="低温除湿干化技术在中药材加工中的应用",
        audience="中药材加工企业负责人",
        goal="生成一篇公众号技术解读稿",
        keywords=["低温除湿", "干化", "中药材", "工艺"],
    ),
    AcceptanceCase(
        slug="standard-interpretation",
        topic="热泵安装、维修、存储和运输技术要求标准解读",
        audience="热泵行业从业者",
        goal="生成一篇公众号标准解读稿",
        keywords=["热泵", "标准", "解读", "安装", "维修"],
    ),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run fixed real LLM acceptance cases.")
    parser.add_argument(
        "--output-dir",
        default="data/acceptance",
        help="Directory used to store acceptance JSON/Markdown reports.",
    )
    parser.add_argument(
        "--case-timeout-seconds",
        type=int,
        default=420,
        help="Per-case timeout used to avoid one slow real run blocking the full acceptance pass.",
    )
    return parser


async def run_case(case: AcceptanceCase) -> dict[str, Any]:
    state = RunState(
        task_card=TaskCard(
            topic=case.topic,
            audience=case.audience,
            goal=case.goal,
            keywords=case.keywords,
            require_internal_knowledge=case.require_internal,
            require_external_research=case.require_external,
        )
    )
    orchestrator = ContentWorkflowOrchestrator(
        enable_llm=True,
        enable_real_tools=True,
        max_review_loops=1,
    )
    result = await orchestrator.run(state)
    report = result.state.review_report
    package = result.state.generated_package
    content_plan = result.state.content_plan
    writer_pack = result.state.writer_material_pack
    runtime_summary = {
        "planner_mode": result.state.planner_mode or "",
        "writer_mode": result.state.writer_mode or "",
        "reviewer_mode": result.state.reviewer_mode or "",
        "internal_retrieval_mode": result.state.internal_retrieval_mode or "",
        "external_retrieval_mode": result.state.external_retrieval_mode or "",
        "used_llm": result.state.used_llm,
        "used_real_tools": result.state.used_real_tools,
        "requested_use_llm": result.state.requested_use_llm,
        "requested_use_real_tools": result.state.requested_use_real_tools,
        "runtime_warnings": list(result.state.runtime_warnings),
        "status": result.state.status.value,
    }
    acceptance_failures = _acceptance_failures(case=case, runtime_summary=runtime_summary, review_report=report)
    effective_review = report.model_copy(update={"passed": False}) if report and acceptance_failures else report
    return {
        "slug": case.slug,
        "topic": case.topic,
        "audience": case.audience,
        "goal": case.goal,
        "keywords": case.keywords,
        "runtime_summary": runtime_summary,
        "review_report": effective_review.model_dump(mode="json") if effective_review else {},
        "acceptance_failures": acceptance_failures,
        "content_plan": {
            "title": content_plan.proposed_title if content_plan else "",
            "angle": content_plan.angle if content_plan else "",
            "target_takeaway": content_plan.target_takeaway if content_plan else "",
            "retrieval_queries": content_plan.retrieval_queries if content_plan else [],
            "outline": [item.model_dump(mode="json") for item in content_plan.outline]
            if content_plan
            else [],
        },
        "writer_material_pack": {
            "global_writing_guidance": writer_pack.global_writing_guidance if writer_pack else [],
            "sections": [
                {
                    "heading": section.heading,
                    "objective": section.objective,
                    "source_preference": section.source_preference.value,
                    "key_points": section.key_points,
                    "selected_evidence": [
                        {
                            "title": item.title,
                            "source_name": item.source_name,
                            "url": item.url,
                            "doc_subtype": item.doc_subtype,
                        }
                        for item in section.selected_evidence
                    ],
                }
                for section in writer_pack.sections
            ]
            if writer_pack
            else [],
        },
        "draft_article": result.state.draft_article or "",
        "generated_package": package.model_dump(mode="json") if package else {},
        "export_paths": dict(result.state.export_paths),
        "trace_messages": [
            {
                "agent_name": item.agent_name,
                "messages": item.messages,
                "next_node": item.next_node,
            }
            for item in result.trace
        ],
    }


def _acceptance_failures(
    *,
    case: AcceptanceCase,
    runtime_summary: dict[str, Any],
    review_report,
) -> list[str]:
    failures: list[str] = []
    if review_report is None or not review_report.passed:
        failures.append("Reviewer did not pass the draft.")
    if runtime_summary.get("planner_mode") != "spark":
        failures.append("Planner did not run in spark mode.")
    if runtime_summary.get("writer_mode") != "spark":
        failures.append("Writer did not run in spark mode.")
    if runtime_summary.get("reviewer_mode") != "spark":
        failures.append("Reviewer did not run in spark mode.")
    if case.require_external and runtime_summary.get("external_retrieval_mode") == "mock_external":
        failures.append("External retrieval fell back to mock_external.")
    if case.require_internal and runtime_summary.get("internal_retrieval_mode") == "mock_internal":
        failures.append("Internal retrieval fell back to mock_internal.")
    for warning in runtime_summary.get("runtime_warnings", []):
        if warning not in failures:
            failures.append(str(warning))
    return failures


def build_markdown_report(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Real LLM Acceptance Report",
        "",
        "generated_at: {0}".format(payload["generated_at"]),
        "",
        "## Summary",
        "",
    ]
    for item in payload["cases"]:
        runtime = item["runtime_summary"]
        review = item["review_report"]
        lines.append(
            "- {0}: planner={1}, writer={2}, reviewer={3}, used_llm={4}, score={5}, passed={6}".format(
                item["topic"],
                runtime.get("planner_mode", ""),
                runtime.get("writer_mode", ""),
                runtime.get("reviewer_mode", ""),
                runtime.get("used_llm", False),
                review.get("score", ""),
                review.get("passed", False),
            )
        )

    for item in payload["cases"]:
        runtime = item["runtime_summary"]
        review = item["review_report"]
        content_plan = item["content_plan"]
        digest = item["generated_package"].get("evidence_digest", {})
        lines.extend(
            [
                "",
                "## {0}".format(item["topic"]),
                "",
                "- audience: {0}".format(item["audience"]),
                "- goal: {0}".format(item["goal"]),
                "- runtime: planner={0}; writer={1}; reviewer={2}; internal={3}; external={4}; used_llm={5}; used_real_tools={6}".format(
                    runtime.get("planner_mode", ""),
                    runtime.get("writer_mode", ""),
                    runtime.get("reviewer_mode", ""),
                    runtime.get("internal_retrieval_mode", ""),
                    runtime.get("external_retrieval_mode", ""),
                    runtime.get("used_llm", False),
                    runtime.get("used_real_tools", False),
                ),
                "- review: passed={0}; score={1}".format(
                    review.get("passed", False),
                    review.get("score", ""),
                ),
                "- workflow status: {0}".format(runtime.get("status", "")),
                "- planned title: {0}".format(content_plan.get("title", "")),
                "- retrieval queries: {0}".format(" | ".join(content_plan.get("retrieval_queries", []))),
                "- source coverage count: {0}".format(digest.get("source_coverage_count", 0)),
            ]
        )
        presentation_summary = item["generated_package"].get("presentation_summary", {})
        if presentation_summary:
            lines.append("- mode badge: {0}".format(presentation_summary.get("mode_badge", "")))

        strengths = review.get("strengths", [])
        if strengths:
            lines.append("- review strengths: {0}".format("；".join(strengths[:4])))
        issues = review.get("issues", [])
        if issues:
            lines.append("- review issues: {0}".format("；".join(issues[:4])))
        actions = review.get("revision_actions", [])
        if actions:
            lines.append("- revision actions: {0}".format("；".join(actions[:4])))
        acceptance_failures = item.get("acceptance_failures", [])
        if acceptance_failures:
            lines.append("- acceptance failures: {0}".format("；".join(acceptance_failures[:6])))
        warnings = runtime.get("runtime_warnings", [])
        if warnings:
            lines.append("- runtime warnings: {0}".format("；".join(warnings[:4])))

        lines.append("- export json: {0}".format(item["export_paths"].get("json", "")))
        lines.append("- export markdown: {0}".format(item["export_paths"].get("markdown", "")))
        lines.append("- export cover: {0}".format(item["export_paths"].get("cover_svg", "")))
        lines.append("- export display markdown: {0}".format(item["export_paths"].get("display_markdown", "")))
        lines.append("- export display html: {0}".format(item["export_paths"].get("display_html", "")))
        lines.append("")
        lines.append("### Draft Excerpt")
        lines.append("")
        lines.append("```markdown")
        lines.append((item["draft_article"] or "")[:1600].rstrip())
        lines.append("```")
    return "\n".join(lines).strip() + "\n"


async def main_async(output_dir: str, case_timeout_seconds: int) -> Path:
    generated_at = datetime.now().isoformat(timespec="seconds")
    cases = []
    for case in CASES:
        print("running_case={0}".format(case.slug), flush=True)
        cases.append(
            await asyncio.wait_for(
                run_case(case),
                timeout=case_timeout_seconds,
            )
        )
        print("completed_case={0}".format(case.slug), flush=True)

    payload = {
        "generated_at": generated_at,
        "cases": cases,
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = output_path / "{0}-real-llm-acceptance.json".format(timestamp)
    md_path = output_path / "{0}-real-llm-acceptance.md".format(timestamp)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(build_markdown_report(payload), encoding="utf-8")
    acceptance_index_path = Path(render_acceptance_index(str(json_path)))
    print("json_report={0}".format(json_path))
    print("markdown_report={0}".format(md_path))
    print("acceptance_index={0}".format(acceptance_index_path))
    return json_path


def main() -> None:
    args = build_parser().parse_args()
    asyncio.run(main_async(args.output_dir, args.case_timeout_seconds))


if __name__ == "__main__":
    main()
