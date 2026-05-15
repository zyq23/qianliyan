"""Minimal trigger engine for publish-plan based task execution."""

from __future__ import annotations

from datetime import datetime
from typing import List

from app.schemas.publish_plan import PlannedTask, PlannedTaskStatus


class TriggerEngine:
    """Select tasks that should be triggered at the current time."""

    ACTIVE_STATUSES = {
        PlannedTaskStatus.PLANNED,
        PlannedTaskStatus.QUEUED,
    }

    def collect_due_tasks(
        self,
        tasks: List[PlannedTask],
        *,
        now: datetime,
    ) -> List[PlannedTask]:
        due_tasks = [
            task
            for task in tasks
            if task.status in self.ACTIVE_STATUSES and task.scheduled_for <= now
        ]
        return sorted(due_tasks, key=lambda task: (task.scheduled_for, task.sequence))
