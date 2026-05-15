"""Simple JSON persistence for publish plans and scheduler run history."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
from typing import List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.publish_plan import PlannedTask, PublishPlan


class StoredPublishPlan(BaseModel):
    """Persistent snapshot of one publish plan and its split tasks."""

    plan: PublishPlan = Field(..., description="Original publish plan payload.")
    tasks: List[PlannedTask] = Field(
        default_factory=list,
        description="Latest persisted planned-task state for this plan.",
    )
    created_at: datetime = Field(..., description="When the plan was first persisted.")
    updated_at: datetime = Field(..., description="When the plan snapshot was last updated.")


class RunHistoryEntry(BaseModel):
    """Append-only scheduler execution history for one planned task run."""

    history_id: str = Field(
        default_factory=lambda: "run-history-" + uuid4().hex[:8],
        description="Unique execution history identifier.",
    )
    plan_id: str = Field(..., description="Source publish plan identifier.")
    plan_name: str = Field(..., description="Source publish plan name.")
    planned_task_id: str = Field(..., description="Triggered planned task identifier.")
    topic: str = Field(..., description="Task topic for quick inspection.")
    scheduled_for: datetime = Field(..., description="Original scheduled time.")
    triggered_at: datetime = Field(..., description="When the scheduler picked up the task.")
    finished_at: datetime = Field(..., description="When execution finished.")
    success: bool = Field(..., description="Whether execution succeeded.")
    run_id: str = Field(default="", description="Workflow run identifier.")
    workflow_status: str = Field(default="", description="Latest workflow terminal status.")
    result_title: str = Field(default="", description="Generated title or markdown heading.")
    export_paths: dict[str, str] = Field(
        default_factory=dict,
        description="Exported artifact paths returned by the workflow.",
    )
    error: str = Field(default="", description="Execution error for failed runs.")


class PublishPlanStore:
    """Persist publish plans as JSON snapshots under one local directory."""

    def __init__(self, base_dir: str | Path = "./data/publish_scheduler") -> None:
        self.base_dir = Path(base_dir)
        self.plans_dir = self.base_dir / "plans"
        self.plans_dir.mkdir(parents=True, exist_ok=True)

    def save_plan(
        self,
        plan: PublishPlan,
        tasks: List[PlannedTask],
        *,
        now: Optional[datetime] = None,
    ) -> StoredPublishPlan:
        timestamp = now or datetime.now().astimezone()
        existing = self.get_plan(plan.plan_id)
        record = StoredPublishPlan(
            plan=plan.model_copy(deep=True),
            tasks=[task.model_copy(deep=True) for task in tasks],
            created_at=existing.created_at if existing is not None else timestamp,
            updated_at=timestamp,
        )
        self.save_record(record)
        return record

    def save_record(self, record: StoredPublishPlan) -> StoredPublishPlan:
        path = self._plan_path(record.plan.plan_id)
        self._atomic_write_text(path, record.model_dump_json(indent=2))
        return record

    def get_plan(self, plan_id: str) -> Optional[StoredPublishPlan]:
        path = self._plan_path(plan_id)
        if not path.exists():
            return None
        return StoredPublishPlan.model_validate_json(path.read_text(encoding="utf-8"))

    def list_plans(self) -> List[StoredPublishPlan]:
        records, _ = self.list_plans_with_warnings()
        return records

    def list_plans_with_warnings(self) -> tuple[List[StoredPublishPlan], List[str]]:
        records: List[StoredPublishPlan] = []
        warnings: List[str] = []
        for path in self.plans_dir.glob("*.json"):
            try:
                records.append(
                    StoredPublishPlan.model_validate_json(path.read_text(encoding="utf-8"))
                )
            except Exception as exc:
                warnings.append("ignored invalid publish plan file {0}: {1}".format(path.name, exc))
        return sorted(records, key=lambda item: (item.updated_at, item.created_at), reverse=True), warnings

    def _plan_path(self, plan_id: str) -> Path:
        return self.plans_dir / "{0}.json".format(plan_id)

    def _atomic_write_text(self, path: Path, content: str) -> None:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(content)
            temp_path = Path(handle.name)
        temp_path.replace(path)


class RunHistoryStore:
    """Persist scheduler execution history as append-only JSON files."""

    def __init__(self, base_dir: str | Path = "./data/publish_scheduler") -> None:
        self.base_dir = Path(base_dir)
        self.history_dir = self.base_dir / "run_history"
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def append(self, entry: RunHistoryEntry) -> RunHistoryEntry:
        path = self._entry_path(entry.history_id)
        self._atomic_write_text(path, entry.model_dump_json(indent=2))
        return entry

    def list_entries(
        self,
        *,
        plan_id: Optional[str] = None,
        planned_task_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[RunHistoryEntry]:
        entries, _ = self.list_entries_with_warnings(
            plan_id=plan_id,
            planned_task_id=planned_task_id,
            limit=limit,
        )
        return entries

    def list_entries_with_warnings(
        self,
        *,
        plan_id: Optional[str] = None,
        planned_task_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> tuple[List[RunHistoryEntry], List[str]]:
        entries: List[RunHistoryEntry] = []
        warnings: List[str] = []
        for path in self.history_dir.glob("*.json"):
            try:
                entries.append(
                    RunHistoryEntry.model_validate_json(path.read_text(encoding="utf-8"))
                )
            except Exception as exc:
                warnings.append("ignored invalid run history file {0}: {1}".format(path.name, exc))
        if plan_id:
            entries = [entry for entry in entries if entry.plan_id == plan_id]
        if planned_task_id:
            entries = [entry for entry in entries if entry.planned_task_id == planned_task_id]
        entries.sort(key=lambda item: item.finished_at, reverse=True)
        if limit is not None:
            return entries[:limit], warnings
        return entries, warnings

    def _entry_path(self, history_id: str) -> Path:
        return self.history_dir / "{0}.json".format(history_id)

    def _atomic_write_text(self, path: Path, content: str) -> None:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(content)
            temp_path = Path(handle.name)
        temp_path.replace(path)
