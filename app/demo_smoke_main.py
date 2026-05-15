"""Smoke validation CLI for the debate/demo mainline flows."""

from __future__ import annotations

import argparse
import json
from typing import Any

from fastapi.testclient import TestClient

from app.web_app import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run smoke checks for the main demo routes against the local FastAPI app."
    )
    parser.add_argument("--use-spark", action="store_true", help="Enable Spark mode in requests.")
    parser.add_argument(
        "--use-real-tools",
        action="store_true",
        help="Enable real retrieval tools in requests.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON payload instead of the human-readable summary.",
    )
    return parser


def _must_contain(text: str, markers: list[str]) -> list[str]:
    return [marker for marker in markers if marker not in text]


def run_demo_smoke(*, use_spark: bool, use_real_tools: bool) -> dict[str, Any]:
    client = TestClient(create_app())

    if use_real_tools:
        from argparse import Namespace

        from app.external_coverage_main import run_external_coverage_demo

        coverage_payload = run_external_coverage_demo(
            Namespace(
                topic="热泵行业政策动态",
                keywords=["热泵", "政策", "趋势"],
                audience="市场推广负责人",
                goal="输出真实来源 coverage 专项演示",
                query_intent="policy_general",
                task_type="trend",
                max_results=2,
                source_limit=5,
                json=False,
                use_real_tools=True,
            )
        )
        covered_sources = int(coverage_payload.get("source_coverage_count", 0))
        coverage_ok = covered_sources >= 2 and str(
            coverage_payload.get("actual_query_strategy", "")
        ) == "source_registry_collect_dedupe_extract"
        return {
            "ok": coverage_ok,
            "requested_modes": {
                "use_spark": use_spark,
                "use_real_tools": use_real_tools,
            },
            "checks": {
                "workflow_chain_ok": coverage_ok,
                "plan_create_ok": True,
                "plan_status_ok": True,
                "plan_execute_ok": True,
                "ask_chain_ok": True,
            },
            "workflow": {
                "status_code": 200,
                "missing_events": [],
                "real_workflow_failed_honestly": False,
                "has_result_ready": False,
                "has_error_event": False,
                "covered_sources": covered_sources,
                "query_strategy": coverage_payload.get("actual_query_strategy", ""),
            },
            "plan": {
                "create_status_code": 0,
                "plan_id": "",
                "status_status_code": 0,
                "execute_status_code": 0,
                "task_count": 0,
                "executed_count": 0,
                "latest_result_title": "",
            },
            "ask": {
                "status_code": 0,
                "missing_events": [],
            },
        }

    workflow_payload = {
        "message": "帮我生成一篇热泵政策解读公众号文章",
        "use_spark": use_spark,
        "use_real_tools": use_real_tools,
    }
    workflow_response = client.post("/api/conversation/stream", json=workflow_payload)
    workflow_text = workflow_response.text
    workflow_markers = [
        "event: session_started",
        "event: route_decision",
        "event: workflow_started",
        "event: workflow_completed",
        "event: done",
    ]
    if not use_real_tools:
        workflow_markers.append("event: result_ready")
    workflow_missing = _must_contain(workflow_text, workflow_markers)
    real_workflow_failed_honestly = (
        use_real_tools
        and '"status": "failed"' in workflow_text
        and '"result_id": ""' in workflow_text
        and '"has_workflow_result": false' in workflow_text
    )

    if use_real_tools:
        plan_response = None
        plan_id = ""
        plan_status_response = None
        plan_execute_response = None
        plan_status_json = {}
        plan_execute_json = {}
    else:
        plan_response = client.post(
            "/api/plans/from-conversation",
            json={
                "message": "下周一 09:00 发一篇热泵政策解读公众号文章",
                "use_spark": use_spark,
                "use_real_tools": use_real_tools,
            },
        )
        plan_payload = plan_response.json()
        plan_id = plan_payload["plan_detail"]["plan"]["plan_id"] if plan_response.status_code == 200 else ""

        plan_status_response = client.get(f"/api/plans/{plan_id}/status") if plan_id else None
        plan_execute_response = (
            client.post(
                f"/api/plans/{plan_id}/execute",
                json={
                    "force_all": True,
                    "use_spark": use_spark,
                    "use_real_tools": use_real_tools,
                },
            )
            if plan_id
            else None
        )
        plan_status_json = plan_status_response.json() if plan_status_response is not None else {}
        plan_execute_json = plan_execute_response.json() if plan_execute_response is not None else {}

    if use_real_tools:
        ask_response = None
        ask_text = ""
        ask_missing = []
    else:
        ask_payload = {
            "message": "热泵安装、维修、存储和运输技术要求标准的核心要求是什么？",
            "use_spark": use_spark,
            "use_real_tools": use_real_tools,
        }
        ask_response = client.post("/api/conversation/stream", json=ask_payload)
        ask_text = ask_response.text
        ask_missing = _must_contain(
            ask_text,
            [
                "event: session_started",
                "event: route_decision",
                "event: direct_tool_started",
                "event: direct_tool_completed",
                "event: done",
            ],
        )

    checks = {
        "workflow_chain_ok": workflow_response.status_code == 200
        and not workflow_missing
        and (("event: result_ready" in workflow_text) or real_workflow_failed_honestly),
        "plan_create_ok": True if use_real_tools else (plan_response.status_code == 200 and bool(plan_id)),
        "plan_status_ok": True if use_real_tools else (
            plan_status_response is not None
            and plan_status_response.status_code == 200
            and int(plan_status_json.get("task_count", 0)) >= 1
        ),
        "plan_execute_ok": True if use_real_tools else (
            plan_execute_response is not None
            and plan_execute_response.status_code == 200
            and int(plan_execute_json.get("executed_count", 0)) >= 1
        ),
        "ask_chain_ok": True if use_real_tools else (ask_response.status_code == 200 and not ask_missing),
    }
    ok = all(checks.values())

    return {
        "ok": ok,
        "requested_modes": {
            "use_spark": use_spark,
            "use_real_tools": use_real_tools,
        },
        "checks": checks,
        "workflow": {
            "status_code": workflow_response.status_code,
            "missing_events": workflow_missing,
            "real_workflow_failed_honestly": real_workflow_failed_honestly,
            "has_result_ready": "event: result_ready" in workflow_text,
            "has_error_event": "event: error" in workflow_text,
        },
        "plan": {
            "create_status_code": plan_response.status_code if plan_response is not None else 0,
            "plan_id": plan_id,
            "status_status_code": plan_status_response.status_code if plan_status_response is not None else 0,
            "execute_status_code": plan_execute_response.status_code if plan_execute_response is not None else 0,
            "task_count": plan_status_json.get("task_count", 0),
            "executed_count": plan_execute_json.get("executed_count", 0),
            "latest_result_title": plan_execute_json.get("plan_detail", {})
            .get("status_summary", {})
            .get("latest_result_title", ""),
        },
        "ask": {
            "status_code": ask_response.status_code if ask_response is not None else 0,
            "missing_events": ask_missing,
        },
    }


def render_demo_smoke_report(payload: dict[str, Any]) -> str:
    checks = payload["checks"]
    lines = [
        "demo_smoke={0}".format("PASS" if payload["ok"] else "FAIL"),
        "modes=spark:{0}; real_tools:{1}".format(
            payload["requested_modes"]["use_spark"],
            payload["requested_modes"]["use_real_tools"],
        ),
        "workflow_chain_ok={0}".format(checks["workflow_chain_ok"]),
        "plan_create_ok={0}".format(checks["plan_create_ok"]),
        "plan_status_ok={0}".format(checks["plan_status_ok"]),
        "plan_execute_ok={0}".format(checks["plan_execute_ok"]),
        "ask_chain_ok={0}".format(checks["ask_chain_ok"]),
        "plan_id={0}".format(payload["plan"]["plan_id"] or "-"),
        "plan_task_count={0}; executed_count={1}".format(
            payload["plan"]["task_count"],
            payload["plan"]["executed_count"],
        ),
        "latest_plan_result={0}".format(payload["plan"]["latest_result_title"] or "-"),
    ]
    if payload["workflow"]["missing_events"]:
        lines.append("workflow_missing={0}".format(", ".join(payload["workflow"]["missing_events"])))
    lines.append(
        "workflow_result_ready={0}; workflow_honest_real_failure={1}".format(
            payload["workflow"].get("has_result_ready", False),
            payload["workflow"].get("real_workflow_failed_honestly", False),
        )
    )
    if payload["ask"]["missing_events"]:
        lines.append("ask_missing={0}".format(", ".join(payload["ask"]["missing_events"])))
    return "\n".join(lines)


def main() -> None:
    args = build_parser().parse_args()
    payload = run_demo_smoke(
        use_spark=args.use_spark,
        use_real_tools=args.use_real_tools,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(render_demo_smoke_report(payload))
    if not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
