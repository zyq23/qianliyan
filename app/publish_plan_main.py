"""CLI entry point for publish-plan splitting and execution."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from app.core.orchestrator import ContentWorkflowOrchestrator
from app.presentation.indexes import render_plan_index
from app.scheduler import PublishPlanBuilder, PublishPlanStore, RunHistoryStore, SchedulerService
from app.schemas.publish_plan import PublishPlan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run publish-plan splitting and execution.")
    source_group = parser.add_mutually_exclusive_group(required=False)
    source_group.add_argument("--message", help="Natural-language publish-plan request.")
    source_group.add_argument("--plan-file", help="Path to a JSON publish plan file.")
    source_group.add_argument("--plan-json", help="Inline JSON publish plan payload.")
    parser.add_argument("--now", help="Reference time in ISO format.")
    parser.add_argument(
        "--store-dir",
        default="./data/publish_scheduler",
        help="Directory for persisted publish plans and run history.",
    )
    parser.add_argument(
        "--persist-plan",
        action="store_true",
        help="Persist the parsed plan and split tasks into the local plan store.",
    )
    parser.add_argument(
        "--list-plans",
        action="store_true",
        help="List persisted plans, task states, and recent writeback fields.",
    )
    parser.add_argument(
        "--tick",
        action="store_true",
        help="Run one scheduler tick against persisted due tasks.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only split and prepare due tasks without executing the workflow.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument("--use-spark", action="store_true", help="Enable Spark inside workflow.")
    parser.add_argument(
        "--use-real-tools",
        action="store_true",
        help="Enable real retrieval tools when available.",
    )
    parser.add_argument(
        "--full-json",
        action="store_true",
        help="Include full execution payloads in JSON output instead of compact summaries.",
    )
    return parser


async def _run(args: argparse.Namespace, *, output_func: Callable[[str], None] = print) -> None:
    now = datetime.fromisoformat(args.now) if args.now else datetime.now().astimezone()
    plan_store = PublishPlanStore(args.store_dir)
    run_history_store = RunHistoryStore(args.store_dir)
    plan = _load_plan(args, now=now)
    scheduler = SchedulerService(
        orchestrator=ContentWorkflowOrchestrator(
            enable_llm=args.use_spark,
            enable_real_tools=args.use_real_tools,
        ),
        publish_plan_store=plan_store,
        run_history_store=run_history_store,
    )

    if args.list_plans:
        payload = _build_plan_store_payload(plan_store=plan_store, run_history_store=run_history_store)
        payload["plan_index_path"] = render_plan_index(args.store_dir)
        if args.json:
            output_func(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        output_func(_render_plan_store_summary(payload))
        return

    if args.tick:
        results = await scheduler.run_scheduler_tick(now=now)
        payload = _build_scheduler_tick_payload(
            results=results,
            plan_store=plan_store,
            run_history_store=run_history_store,
            full_json=args.full_json,
        )
        payload["plan_index_path"] = render_plan_index(args.store_dir)
        if args.json:
            output_func(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        output_func(_render_tick_summary(payload))
        return

    if args.prepare_only:
        tasks, prepared_states = scheduler.prepare_plan(plan, now=now)
        if args.persist_plan:
            scheduler.store_plan(plan, now=now)
        payload = {
            "plan": plan.model_dump(mode="json"),
            "planned_tasks": [task.model_dump(mode="json") for task in tasks],
            "prepared_run_states": [state.model_dump(mode="json") for state in prepared_states],
        }
        if args.json:
            output_func(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        output_func(_render_prepare_summary(plan=plan, tasks=tasks, prepared_count=len(prepared_states)))
        return

    tasks, results = await scheduler.run_plan(plan, now=now)
    if args.persist_plan:
        scheduler.store_plan(plan, tasks=tasks, now=now)
    payload = {
        "plan": plan.model_dump(mode="json"),
        "planned_tasks": [task.model_dump(mode="json") for task in tasks],
        "execution_results": [result.model_dump(mode="json") for result in results],
    }
    if args.json:
        output_func(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    output_func(_render_execution_summary(plan=plan, tasks=tasks, results=results))


def _load_plan(args: argparse.Namespace, *, now: datetime) -> Optional[PublishPlan]:
    if args.list_plans or args.tick:
        return None
    if args.message:
        return PublishPlanBuilder(base_time=now).build_from_message(args.message)
    if args.plan_file:
        return PublishPlan.model_validate_json(Path(args.plan_file).read_text(encoding="utf-8"))
    if args.plan_json is None:
        raise ValueError("message, plan-file, or plan-json is required unless using --list-plans or --tick.")
    return PublishPlan.model_validate_json(args.plan_json)


def _render_prepare_summary(*, plan: PublishPlan, tasks, prepared_count: int) -> str:
    lines = [
        "计划《{0}》已解析。".format(plan.name),
        "共拆分 {0} 个任务。".format(len(tasks)),
        "当前准备就绪的到点任务数: {0}".format(prepared_count),
    ]
    for task in tasks:
        lines.append(
            "- {0} | {1} | {2}".format(
                task.scheduled_for.isoformat(),
                task.content_type.value,
                task.topic,
            )
        )
    return "\n".join(lines)


def _render_execution_summary(*, plan: PublishPlan, tasks, results) -> str:
    lines = [
        "计划《{0}》执行概览：".format(plan.name),
        "拆分任务数: {0}".format(len(tasks)),
        "已执行到点任务数: {0}".format(len(results)),
    ]
    for task in tasks:
        lines.append(
            "- {0} | {1} | {2} | status={3}".format(
                task.scheduled_for.isoformat(),
                task.content_type.value,
                task.topic,
                task.status.value,
            )
        )
    return "\n".join(lines)


def _build_plan_store_payload(*, plan_store: PublishPlanStore, run_history_store: RunHistoryStore) -> dict:
    plans, warnings = plan_store.list_plans_with_warnings()
    payload_warnings = list(warnings)
    plan_payloads = []
    for record in plans:
        history, history_warnings = run_history_store.list_entries_with_warnings(
            plan_id=record.plan.plan_id,
            limit=20,
        )
        payload_warnings.extend(history_warnings)
        plan_payloads.append(
            {
                "plan": record.plan.model_dump(mode="json"),
                "task_summary": _summarize_tasks(record.tasks),
                "tasks": [task.model_dump(mode="json") for task in record.tasks],
                "created_at": record.created_at.isoformat(),
                "updated_at": record.updated_at.isoformat(),
                "run_history_summary": _summarize_run_history(history),
                "run_history": [entry.model_dump(mode="json") for entry in history],
            }
        )
    return {
        "summary": _summarize_plan_records(plan_payloads),
        "plans": plan_payloads,
        "warnings": payload_warnings,
    }


def _build_scheduler_tick_payload(
    *,
    results,
    plan_store: PublishPlanStore,
    run_history_store: RunHistoryStore,
    full_json: bool,
) -> dict:
    summarized_results = [_summarize_execution_result(result) for result in results]
    plan_payload = _build_plan_store_payload(
        plan_store=plan_store,
        run_history_store=run_history_store,
    )
    compact_plans = [_compact_plan_payload(item) for item in plan_payload["plans"]]
    return {
        "tick_summary": _summarize_tick_results(summarized_results),
        "tick_results": summarized_results,
        "plans": compact_plans,
        "summary": plan_payload["summary"],
        "warnings": plan_payload["warnings"],
        **(
            {
                "tick_results_full": [result.model_dump(mode="json") for result in results],
                "plans_full": plan_payload["plans"],
            }
            if full_json
            else {}
        ),
    }


def _render_plan_store_summary(payload: dict) -> str:
    plans = payload["plans"]
    summary = payload.get("summary", {})
    lines = [
        "当前持久化计划数: {0}".format(len(plans)),
        "任务汇总: planned={0} completed={1} failed={2}".format(
            summary.get("planned_tasks", 0),
            summary.get("completed_tasks", 0),
            summary.get("failed_tasks", 0),
        ),
    ]
    for warning in payload.get("warnings", []):
        lines.append("warning: {0}".format(warning))
    if payload.get("plan_index_path"):
        lines.append("plan_index={0}".format(payload["plan_index_path"]))
    for item in plans:
        plan = item["plan"]
        tasks = item["tasks"]
        task_summary = item.get("task_summary", {})
        lines.append(
            "计划《{0}》 | plan_id={1} | planned={2} completed={3} failed={4}".format(
                plan["name"],
                plan["plan_id"],
                task_summary.get("planned", 0),
                task_summary.get("completed", 0),
                task_summary.get("failed", 0),
            )
        )
        for task in tasks:
            lines.append(
                "- {0} | {1} | status={2} | title={3} | exports={4} | display_html={5}".format(
                    task["scheduled_for"],
                    task["topic"],
                    task["status"],
                    task.get("result_title", ""),
                    task.get("result_export_paths", {}),
                    task.get("result_export_paths", {}).get("display_html", ""),
                )
            )
        if item["run_history"]:
            lines.append("最近执行历史数: {0}".format(len(item["run_history"])))
    return "\n".join(lines)


def _render_tick_summary(payload: dict) -> str:
    results = payload["tick_results"]
    tick_summary = payload.get("tick_summary", {})
    lines = [
        "本次 tick 执行任务数: {0}".format(len(results)),
        "成功={0} 失败={1}".format(
            tick_summary.get("success_count", 0),
            tick_summary.get("failure_count", 0),
        ),
    ]
    for warning in payload.get("warnings", []):
        lines.append("warning: {0}".format(warning))
    for result in results:
        lines.append(
            "- planned_task_id={0} | success={1} | workflow_status={2} | title={3} | error={4}".format(
                result["planned_task_id"],
                result["success"],
                result["workflow_status"],
                result["result_title"],
                result["error"],
            )
        )
    if payload.get("plan_index_path"):
        lines.append("plan_index={0}".format(payload["plan_index_path"]))
    lines.append(
        _render_plan_store_summary(
            {
                "plans": payload["plans"],
                "summary": payload.get("summary", {}),
                "warnings": [],
                "plan_index_path": payload.get("plan_index_path", ""),
            }
        )
    )
    return "\n".join(lines)


def _summarize_tasks(tasks) -> dict:
    summary = {"planned": 0, "queued": 0, "triggered": 0, "completed": 0, "failed": 0}
    for task in tasks:
        summary[task.status.value] = summary.get(task.status.value, 0) + 1
    return summary


def _summarize_run_history(entries) -> dict:
    return {
        "total_runs": len(entries),
        "success_count": sum(1 for entry in entries if entry.success),
        "failure_count": sum(1 for entry in entries if not entry.success),
    }


def _summarize_plan_records(plans: list[dict]) -> dict:
    return {
        "plan_count": len(plans),
        "planned_tasks": sum(item.get("task_summary", {}).get("planned", 0) for item in plans),
        "completed_tasks": sum(item.get("task_summary", {}).get("completed", 0) for item in plans),
        "failed_tasks": sum(item.get("task_summary", {}).get("failed", 0) for item in plans),
        "run_history_count": sum(
            item.get("run_history_summary", {}).get("total_runs", 0) for item in plans
        ),
    }


def _summarize_execution_result(result) -> dict:
    workflow_result = result.workflow_result
    state = workflow_result.state if workflow_result is not None else result.run_state
    export_paths = {}
    if workflow_result is not None:
        export_paths = dict(workflow_result.state.export_paths)
    elif result.run_state is not None:
        export_paths = dict(result.run_state.export_paths)
    return {
        "planned_task_id": result.planned_task_id,
        "success": result.success,
        "error": result.error,
        "run_id": state.run_id if state is not None else "",
        "workflow_status": state.status.value if state is not None else "",
        "result_title": _extract_result_title_from_state(state),
        "export_paths": export_paths,
    }


def _summarize_tick_results(results: list[dict]) -> dict:
    return {
        "triggered_count": len(results),
        "success_count": sum(1 for item in results if item["success"]),
        "failure_count": sum(1 for item in results if not item["success"]),
    }


def _extract_result_title_from_state(state) -> str:
    if state is None:
        return ""
    if state.generated_package is not None and state.generated_package.title:
        return state.generated_package.title
    if state.draft_article:
        first_line = state.draft_article.splitlines()[0].strip()
        if first_line.startswith("#"):
            return first_line.lstrip("#").strip()
        return first_line[:80]
    return ""


def _compact_plan_payload(item: dict) -> dict:
    return {
        "plan": item["plan"],
        "task_summary": item.get("task_summary", {}),
        "run_history_summary": item.get("run_history_summary", {}),
        "created_at": item["created_at"],
        "updated_at": item["updated_at"],
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
