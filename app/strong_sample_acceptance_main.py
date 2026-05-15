"""Run repeatable acceptance checks for the three strong sample families."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.orchestrator import ContentWorkflowOrchestrator
from app.presentation.indexes import render_acceptance_index
from app.schemas.task_card import RunState, TaskCard


DEFAULT_CASES: dict[str, dict[str, Any]] = {
    "policy": {
        "slug": "policy-heat-pump-interpretation",
        "topic": "帮我生成一篇热泵政策解读公众号文章",
        "audience": "市场推广负责人",
        "goal": "生成一篇公众号趋势解读稿",
        "keywords": ["热泵", "政策", "解读"],
    },
    "technical": {
        "slug": "technical-food-drying",
        "topic": "低温除湿干化技术在食品加工中的应用",
        "audience": "食品加工企业负责人",
        "goal": "产出一篇兼顾行业趋势与企业方案的公众号文章",
        "keywords": ["低温除湿", "食品加工", "干化"],
    },
    "company": {
        "slug": "company-jikang-intro",
        "topic": "吉康环境公司介绍",
        "audience": "潜在客户与合作伙伴",
        "goal": "产出一篇公司介绍公众号文章",
        "keywords": ["吉康环境", "低温干化", "公司介绍"],
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run strong-sample acceptance for policy / technical / company topics."
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        choices=sorted(DEFAULT_CASES.keys()),
        help="Run only the specified case. Can be passed multiple times.",
    )
    parser.add_argument("--use-spark", action="store_true", help="Enable Spark LLM path.")
    parser.add_argument(
        "--use-real-tools",
        action="store_true",
        help="Enable real retrieval tools instead of mock fallback.",
    )
    parser.add_argument(
        "--acceptance-dir",
        default="./data/acceptance",
        help="Directory used to write the acceptance JSON report.",
    )
    parser.add_argument("--json", action="store_true", help="Print raw JSON payload.")
    return parser


def _case_names(args: argparse.Namespace) -> list[str]:
    if args.cases:
        return list(dict.fromkeys(args.cases))
    return ["policy", "technical", "company"]


def _build_state(case_name: str) -> RunState:
    case = DEFAULT_CASES[case_name]
    return RunState(
        task_card=TaskCard(
            topic=case["topic"],
            audience=case["audience"],
            goal=case["goal"],
            keywords=list(case["keywords"]),
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )


def _section_evidence_mapping(state: RunState) -> list[dict[str, Any]]:
    if state.writer_material_pack is None:
        return []
    mapped: list[dict[str, Any]] = []
    for section in state.writer_material_pack.sections:
        primary = section.selected_evidence[0] if section.selected_evidence else None
        mapped.append(
            {
                "heading": section.heading,
                "objective": section.objective,
                "evidence_count": len(section.selected_evidence),
                "primary_evidence": (
                    {
                        "title": primary.title,
                        "source_name": primary.source_name,
                        "source_id": primary.source_id,
                        "doc_subtype": primary.doc_subtype,
                        "url": primary.url,
                    }
                    if primary is not None
                    else None
                ),
            }
        )
    return mapped


def _acceptance_failures(state: RunState) -> list[str]:
    failures: list[str] = []
    if state.status.value != "finalized":
        failures.append("workflow_not_finalized")
    if state.review_report is None:
        failures.append("missing_review_report")
    elif not state.review_report.passed:
        failures.append("review_not_passed")
    if state.generated_package is None:
        failures.append("missing_generated_package")
    if state.writer_material_pack is None:
        failures.append("missing_writer_material_pack")
    else:
        if not any(section.selected_evidence for section in state.writer_material_pack.sections):
            failures.append("no_section_evidence_selected")
        if any(len(section.selected_evidence) == 0 for section in state.writer_material_pack.sections):
            failures.append("has_empty_sections")
    if state.task_card.require_external_research and len(state.external_context) == 0:
        failures.append("missing_external_evidence")
    return failures


async def _run_case(case_name: str, *, use_spark: bool, use_real_tools: bool) -> dict[str, Any]:
    state = _build_state(case_name)
    orchestrator = ContentWorkflowOrchestrator(
        enable_llm=use_spark,
        enable_real_tools=use_real_tools,
    )
    result = await orchestrator.run(state)
    final_state = result.state
    route = final_state.route_decision.model_dump() if final_state.route_decision else {}
    review = final_state.review_report.model_dump() if final_state.review_report else {}
    generated_package = (
        final_state.generated_package.model_dump(mode="json")
        if final_state.generated_package is not None
        else {}
    )
    export_paths = dict(final_state.export_paths)
    return {
        "slug": DEFAULT_CASES[case_name]["slug"],
        "case_name": case_name,
        "topic": final_state.task_card.topic,
        "status": final_state.status.value,
        "route_decision": route,
        "runtime_summary": (
            generated_package.get("runtime_summary", {})
            if generated_package
            else {
                "planner_mode": final_state.planner_mode or "rules",
                "writer_mode": final_state.writer_mode or "rules",
                "reviewer_mode": final_state.reviewer_mode or "rules",
                "internal_retrieval_mode": final_state.internal_retrieval_mode or "none",
                "external_retrieval_mode": final_state.external_retrieval_mode or "none",
                "used_real_tools": final_state.used_real_tools,
                "used_llm": final_state.used_llm,
            }
        ),
        "review_report": review,
        "retrieval_summary": {
            "internal_count": len(final_state.internal_context),
            "external_count": len(final_state.external_context),
            "source_coverage_count": int(
                final_state.external_collection_summary.get("source_coverage_count", 0)
            ),
            "external_titles": [item.title for item in final_state.external_context[:5]],
        },
        "section_evidence_mapping": _section_evidence_mapping(final_state),
        "generated_package": generated_package,
        "export_paths": export_paths,
        "runtime_warnings": list(final_state.runtime_warnings),
        "errors": list(final_state.errors),
        "acceptance_failures": _acceptance_failures(final_state),
    }


def run_strong_sample_acceptance(
    *,
    case_names: list[str],
    use_spark: bool,
    use_real_tools: bool,
    acceptance_dir: str,
) -> dict[str, Any]:
    cases = [
        asyncio.run(
            _run_case(
                case_name,
                use_spark=use_spark,
                use_real_tools=use_real_tools,
            )
        )
        for case_name in case_names
    ]
    payload = {
        "generated_at": datetime.now().isoformat(),
        "requested_modes": {
            "use_spark": use_spark,
            "use_real_tools": use_real_tools,
        },
        "cases": cases,
    }

    output_dir = Path(acceptance_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mode_label = "real-llm" if use_spark else "rules"
    filename = "{0}-{1}-acceptance.json".format(
        datetime.now().strftime("%Y%m%d-%H%M%S"),
        mode_label,
    )
    output_path = output_dir / filename
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    render_acceptance_index(str(output_path))
    payload["output_path"] = str(output_path)
    payload["acceptance_index"] = str(output_dir / "acceptance_index.html")
    return payload


def render_acceptance_report(payload: dict[str, Any]) -> str:
    lines = [
        "strong_sample_acceptance={0}".format(
            "PASS" if all(not item.get("acceptance_failures") for item in payload.get("cases", [])) else "FAIL"
        ),
        "modes=spark:{0}; real_tools:{1}".format(
            payload.get("requested_modes", {}).get("use_spark", False),
            payload.get("requested_modes", {}).get("use_real_tools", False),
        ),
        "output_path={0}".format(payload.get("output_path", "-")),
        "acceptance_index={0}".format(payload.get("acceptance_index", "-")),
        "",
    ]
    for item in payload.get("cases", []):
        review = item.get("review_report", {})
        lines.extend(
            [
                "[{0}] {1}".format(item.get("case_name", ""), item.get("topic", "")),
                "status={0}; review_passed={1}; score={2}; external_count={3}; coverage={4}".format(
                    item.get("status", ""),
                    review.get("passed", False),
                    review.get("score", "-"),
                    item.get("retrieval_summary", {}).get("external_count", 0),
                    item.get("retrieval_summary", {}).get("source_coverage_count", 0),
                ),
                "failures={0}".format(" | ".join(item.get("acceptance_failures", [])) or "-"),
            ]
        )
        for section in item.get("section_evidence_mapping", []):
            primary = section.get("primary_evidence") or {}
            lines.append(
                "section={0}; evidence_count={1}; primary={2} | {3} | {4}".format(
                    section.get("heading", ""),
                    section.get("evidence_count", 0),
                    primary.get("title", "-"),
                    primary.get("source_id", "-"),
                    primary.get("doc_subtype", "-"),
                )
            )
        lines.append("")
    return "\n".join(lines).strip()


def main() -> None:
    args = build_parser().parse_args()
    payload = run_strong_sample_acceptance(
        case_names=_case_names(args),
        use_spark=bool(args.use_spark),
        use_real_tools=bool(args.use_real_tools),
        acceptance_dir=args.acceptance_dir,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(render_acceptance_report(payload))


if __name__ == "__main__":
    main()
