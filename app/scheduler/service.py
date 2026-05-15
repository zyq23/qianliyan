"""Scheduler service that bridges planned tasks into the existing workflow."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.core.orchestrator import ContentWorkflowOrchestrator, WorkflowExecutionResult
from app.schemas.publish_plan import PlannedTask, PlannedTaskStatus, PublishPlan
from app.schemas.task_card import RunState
from app.scheduler.store import PublishPlanStore, RunHistoryEntry, RunHistoryStore, StoredPublishPlan
from app.scheduler.task_splitter import TaskSplitter
from app.scheduler.triggers import TriggerEngine


class ScheduledExecutionResult(BaseModel):
    """Execution result for one scheduler-triggered workflow run."""

    planned_task_id: str = Field(..., description="Triggered planned task identifier.")
    run_state: Optional[RunState] = Field(
        default=None,
        description="Prepared or executed workflow state derived from the task.",
    )
    workflow_result: Optional[WorkflowExecutionResult] = Field(
        default=None,
        description="Workflow result when the task was executed successfully.",
    )
    success: bool = Field(..., description="Whether execution succeeded.")
    error: str = Field(default="", description="Execution error if any.")


class SchedulerService:
    """Bridge time-based planned tasks into the content workflow."""

    def __init__(
        self,
        *,
        trigger_engine: Optional[TriggerEngine] = None,
        orchestrator: Optional[ContentWorkflowOrchestrator] = None,
        task_splitter: Optional[TaskSplitter] = None,
        publish_plan_store: Optional[PublishPlanStore] = None,
        run_history_store: Optional[RunHistoryStore] = None,
    ) -> None:
        self.trigger_engine = trigger_engine or TriggerEngine()
        self.orchestrator = orchestrator or ContentWorkflowOrchestrator()
        self.task_splitter = task_splitter or TaskSplitter()
        self.publish_plan_store = publish_plan_store
        self.run_history_store = run_history_store

    def build_planned_tasks(self, plan: PublishPlan) -> List[PlannedTask]:
        """Split a publish plan into planned tasks."""

        return self.task_splitter.split(plan)

    def build_run_state(self, planned_task: PlannedTask) -> RunState:
        """Convert one planned task into an executable workflow state."""

        return RunState(task_card=planned_task.task_card.model_copy(deep=True))

    def prepare_due_run_states(
        self,
        tasks: List[PlannedTask],
        *,
        now: datetime,
    ) -> List[RunState]:
        """Prepare workflow states for all due tasks without executing them."""

        due_tasks = self.trigger_engine.collect_due_tasks(tasks, now=now)
        prepared_states: List[RunState] = []
        for task in due_tasks:
            task.status = PlannedTaskStatus.TRIGGERED
            task.triggered_at = now
            prepared_states.append(self.build_run_state(task))
        return prepared_states

    def store_plan(
        self,
        plan: PublishPlan,
        *,
        tasks: Optional[List[PlannedTask]] = None,
        now: Optional[datetime] = None,
    ) -> StoredPublishPlan:
        """Split and persist one publish plan."""

        if self.publish_plan_store is None:
            raise ValueError("PublishPlanStore is required for persistent scheduler operations.")
        planned_tasks = tasks if tasks is not None else self.build_planned_tasks(plan)
        return self.publish_plan_store.save_plan(plan, planned_tasks, now=now)

    def prepare_plan(
        self,
        plan: PublishPlan,
        *,
        now: datetime,
    ) -> tuple[List[PlannedTask], List[RunState]]:
        """Split a plan and prepare all due run states."""

        tasks = self.build_planned_tasks(plan)
        return tasks, self.prepare_due_run_states(tasks, now=now)

    async def run_due_tasks(
        self,
        tasks: List[PlannedTask],
        *,
        now: datetime,
    ) -> List[ScheduledExecutionResult]:
        """Trigger and execute all due tasks against the current workflow orchestrator."""

        due_tasks = self.trigger_engine.collect_due_tasks(tasks, now=now)
        results: List[ScheduledExecutionResult] = []
        for task in due_tasks:
            task.status = PlannedTaskStatus.TRIGGERED
            task.triggered_at = now
            state = self.build_run_state(task)
            try:
                workflow_result = await self.orchestrator.run(state)
            except Exception as exc:  # pragma: no cover - exercised by tests with fake failure
                task.status = PlannedTaskStatus.FAILED
                task.failed_at = now
                task.last_run_id = state.run_id
                task.last_error = str(exc)
                task.last_workflow_status = state.status.value
                task.result_title = self._extract_result_title(state)
                task.result_export_paths = dict(state.export_paths)
                results.append(
                    ScheduledExecutionResult(
                        planned_task_id=task.planned_task_id,
                        run_state=state,
                        success=False,
                        error=str(exc),
                    )
                )
                continue

            task.status = PlannedTaskStatus.COMPLETED
            task.completed_at = now
            task.failed_at = None
            task.last_run_id = workflow_result.state.run_id
            task.last_error = ""
            task.last_workflow_status = workflow_result.state.status.value
            task.result_title = self._extract_result_title(workflow_result.state)
            task.result_export_paths = dict(workflow_result.state.export_paths)
            results.append(
                ScheduledExecutionResult(
                    planned_task_id=task.planned_task_id,
                    run_state=state,
                    workflow_result=workflow_result,
                    success=True,
                )
            )
        return results

    async def run_plan(
        self,
        plan: PublishPlan,
        *,
        now: datetime,
    ) -> tuple[List[PlannedTask], List[ScheduledExecutionResult]]:
        """Split a plan and execute all due tasks."""

        tasks = self.build_planned_tasks(plan)
        return tasks, await self.run_due_tasks(tasks, now=now)

    async def run_scheduler_tick(
        self,
        *,
        now: datetime,
    ) -> List[ScheduledExecutionResult]:
        """Run one scheduler tick against all persisted publish plans."""

        if self.publish_plan_store is None:
            raise ValueError("PublishPlanStore is required for persistent scheduler operations.")

        results: List[ScheduledExecutionResult] = []
        stored_plans = self.publish_plan_store.list_plans()
        for record in stored_plans:
            due_tasks = self.trigger_engine.collect_due_tasks(record.tasks, now=now)
            if not due_tasks:
                continue

            plan_results = await self.run_due_tasks(record.tasks, now=now)
            results.extend(plan_results)
            record.updated_at = now
            self.publish_plan_store.save_record(record)

            if self.run_history_store is None:
                continue
            for task, result in zip(due_tasks, plan_results):
                self.run_history_store.append(
                    self._build_run_history_entry(task=task, result=result, finished_at=now)
                )
        return results

    def _build_run_history_entry(
        self,
        *,
        task: PlannedTask,
        result: ScheduledExecutionResult,
        finished_at: datetime,
    ) -> RunHistoryEntry:
        state = result.workflow_result.state if result.workflow_result is not None else result.run_state
        return RunHistoryEntry(
            plan_id=task.plan_id,
            plan_name=task.plan_name,
            planned_task_id=task.planned_task_id,
            topic=task.topic,
            scheduled_for=task.scheduled_for,
            triggered_at=task.triggered_at or finished_at,
            finished_at=finished_at,
            success=result.success,
            run_id=state.run_id if state is not None else "",
            workflow_status=task.last_workflow_status,
            result_title=task.result_title,
            export_paths=dict(task.result_export_paths),
            error=result.error,
        )

    def _extract_result_title(self, state: RunState) -> str:
        if state.generated_package is not None and state.generated_package.title:
            return state.generated_package.title
        if state.draft_article:
            first_line = state.draft_article.splitlines()[0].strip()
            if first_line.startswith("#"):
                return first_line.lstrip("#").strip()
            return first_line[:80]
        return ""
