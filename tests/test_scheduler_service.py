"""Tests for scheduler-triggered publish-plan execution."""

import asyncio
from datetime import datetime
from pathlib import Path

from app.core.orchestrator import WorkflowExecutionResult
from app.scheduler import PublishPlanStore, RunHistoryStore, SchedulerService, TriggerEngine
from app.schemas.publish_plan import (
    ContentTaskType,
    PlannedTask,
    PlannedTaskStatus,
    PublishPlan,
    PublishPlanItem,
)
from app.schemas.task_card import RunState, TaskStatus


class FakeOrchestrator:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.calls = []

    async def run(self, state: RunState):
        self.calls.append(state)
        if self.should_fail:
            raise RuntimeError("scheduler execution failed")
        state.status = TaskStatus.FINALIZED
        state.draft_article = "# 标题\n\n自动生成内容。"
        state.export_paths = {"markdown": "/tmp/fake.md", "json": "/tmp/fake.json"}
        return WorkflowExecutionResult(state=state, trace=[])


def _build_planned_tasks() -> list[PlannedTask]:
    plan = PublishPlan(
        name="节前内容计划",
        audience="工业客户",
        goal="输出公众号推广内容",
        items=[
            PublishPlanItem(
                topic="已到点的政策解读任务",
                scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
                content_type=ContentTaskType.POLICY,
            ),
            PublishPlanItem(
                topic="未到点的技术任务",
                scheduled_for=datetime.fromisoformat("2026-04-24T09:00:00+08:00"),
                content_type=ContentTaskType.TECHNICAL,
            ),
        ],
    )
    from app.scheduler import TaskSplitter

    return TaskSplitter().split(plan)


def test_trigger_engine_collects_only_due_tasks_in_order() -> None:
    due_task, future_task = _build_planned_tasks()

    collected = TriggerEngine().collect_due_tasks(
        [future_task, due_task],
        now=datetime.fromisoformat("2026-04-23T12:00:00+08:00"),
    )

    assert [item.topic for item in collected] == ["已到点的政策解读任务"]


def test_scheduler_service_prepares_run_states_from_due_tasks() -> None:
    due_task, future_task = _build_planned_tasks()
    scheduler = SchedulerService(orchestrator=FakeOrchestrator())

    states = scheduler.prepare_due_run_states(
        [due_task, future_task],
        now=datetime.fromisoformat("2026-04-23T12:00:00+08:00"),
    )

    assert len(states) == 1
    assert states[0].task_card.topic == "已到点的政策解读任务"
    assert due_task.status == PlannedTaskStatus.TRIGGERED
    assert future_task.status == PlannedTaskStatus.PLANNED


def test_scheduler_service_runs_due_tasks_through_existing_workflow() -> None:
    due_task, future_task = _build_planned_tasks()
    orchestrator = FakeOrchestrator()
    scheduler = SchedulerService(orchestrator=orchestrator)

    results = asyncio.run(
        scheduler.run_due_tasks(
            [due_task, future_task],
            now=datetime.fromisoformat("2026-04-23T12:00:00+08:00"),
        )
    )

    assert len(results) == 1
    assert len(orchestrator.calls) == 1
    assert orchestrator.calls[0].task_card.topic == "已到点的政策解读任务"
    assert results[0].success is True
    assert results[0].workflow_result is not None
    assert results[0].workflow_result.state.status == TaskStatus.FINALIZED
    assert due_task.status == PlannedTaskStatus.COMPLETED
    assert future_task.status == PlannedTaskStatus.PLANNED


def test_scheduler_service_marks_failed_tasks_when_workflow_errors() -> None:
    due_task, _ = _build_planned_tasks()
    scheduler = SchedulerService(orchestrator=FakeOrchestrator(should_fail=True))

    results = asyncio.run(
        scheduler.run_due_tasks(
            [due_task],
            now=datetime.fromisoformat("2026-04-23T12:00:00+08:00"),
        )
    )

    assert len(results) == 1
    assert results[0].success is False
    assert "scheduler execution failed" in results[0].error
    assert due_task.status == PlannedTaskStatus.FAILED


def test_scheduler_service_tick_persists_status_writeback_and_history(tmp_path: Path) -> None:
    due_task, future_task = _build_planned_tasks()
    plan = PublishPlan(
        plan_id=due_task.plan_id,
        name=due_task.plan_name,
        audience="工业客户",
        goal="输出公众号推广内容",
        items=[
            PublishPlanItem(
                topic=due_task.topic,
                scheduled_for=due_task.scheduled_for,
                content_type=due_task.content_type,
            ),
            PublishPlanItem(
                topic=future_task.topic,
                scheduled_for=future_task.scheduled_for,
                content_type=future_task.content_type,
            ),
        ],
    )
    plan_store = PublishPlanStore(tmp_path)
    history_store = RunHistoryStore(tmp_path)
    plan_store.save_plan(plan, [due_task, future_task], now=datetime.fromisoformat("2026-04-23T08:00:00+08:00"))

    scheduler = SchedulerService(
        orchestrator=FakeOrchestrator(),
        publish_plan_store=plan_store,
        run_history_store=history_store,
    )

    results = asyncio.run(
        scheduler.run_scheduler_tick(now=datetime.fromisoformat("2026-04-23T12:00:00+08:00"))
    )

    assert len(results) == 1
    stored = plan_store.get_plan(plan.plan_id)
    assert stored is not None
    stored_due = next(task for task in stored.tasks if task.topic == due_task.topic)
    stored_future = next(task for task in stored.tasks if task.topic == future_task.topic)
    assert stored_due.status == PlannedTaskStatus.COMPLETED
    assert stored_due.last_workflow_status == TaskStatus.FINALIZED.value
    assert stored_due.result_title == "标题"
    assert stored_due.result_export_paths["markdown"] == "/tmp/fake.md"
    assert stored_future.status == PlannedTaskStatus.PLANNED

    history = history_store.list_entries(plan_id=plan.plan_id)
    assert len(history) == 1
    assert history[0].planned_task_id == stored_due.planned_task_id
    assert history[0].success is True
    assert history[0].export_paths["json"] == "/tmp/fake.json"


def test_plan_and_history_store_skip_invalid_json_files(tmp_path: Path) -> None:
    plan_store = PublishPlanStore(tmp_path)
    history_store = RunHistoryStore(tmp_path)
    (plan_store.plans_dir / "broken.json").write_text("{broken", encoding="utf-8")
    (history_store.history_dir / "broken.json").write_text("{broken", encoding="utf-8")

    plans, plan_warnings = plan_store.list_plans_with_warnings()
    history, history_warnings = history_store.list_entries_with_warnings()

    assert plans == []
    assert history == []
    assert plan_warnings
    assert history_warnings
    assert "ignored invalid publish plan file broken.json" in plan_warnings[0]
    assert "ignored invalid run history file broken.json" in history_warnings[0]
