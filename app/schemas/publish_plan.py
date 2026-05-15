"""Schemas for publish-plan driven content workflows."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.task_card import ContentChannel, TaskCard


class ContentTaskType(str, Enum):
    """High-level content types required by the competition task."""

    EVENT = "event"
    TECHNICAL = "technical"
    POLICY = "policy"


class PlannedTaskStatus(str, Enum):
    """Lifecycle of one planned task before it enters the workflow."""

    PLANNED = "planned"
    QUEUED = "queued"
    TRIGGERED = "triggered"
    COMPLETED = "completed"
    FAILED = "failed"


class PublishPlanItem(BaseModel):
    """One scheduled content slot inside a publish plan."""

    item_id: str = Field(
        default_factory=lambda: "plan-item-" + uuid4().hex[:8],
        description="Unique identifier for one scheduled plan item.",
    )
    topic: str = Field(..., description="Topic to generate for this slot.")
    scheduled_for: datetime = Field(..., description="Planned publish time for this slot.")
    content_type: ContentTaskType = Field(
        ..., description="Competition-facing content type classification."
    )
    angle: str = Field(
        default="",
        description="Optional content angle for this slot, e.g. policy interpretation.",
    )
    keywords: List[str] = Field(
        default_factory=list,
        description="Extra keywords specific to this slot.",
    )
    goal_override: str = Field(
        default="",
        description="Optional explicit workflow goal that overrides the default template.",
    )
    extra_requirements: List[str] = Field(
        default_factory=list,
        description="Additional instructions attached to this slot.",
    )
    require_internal_knowledge: Optional[bool] = Field(
        default=None,
        description="Optional slot-level override for internal knowledge usage.",
    )
    require_external_research: Optional[bool] = Field(
        default=None,
        description="Optional slot-level override for external information usage.",
    )


class PublishPlan(BaseModel):
    """Structured publishing plan that can be split into executable tasks."""

    plan_id: str = Field(
        default_factory=lambda: "plan-" + uuid4().hex[:8],
        description="Unique publish plan identifier.",
    )
    name: str = Field(..., description="Human-readable plan name.")
    audience: str = Field(..., description="Primary audience for all generated content.")
    goal: str = Field(..., description="Overall business goal of the plan.")
    channel: ContentChannel = Field(
        default=ContentChannel.WECHAT,
        description="Target publishing channel for the plan.",
    )
    tone: str = Field(
        default="professional",
        description="Default writing tone inherited by planned tasks.",
    )
    default_keywords: List[str] = Field(
        default_factory=list,
        description="Plan-level keywords that should flow into all split tasks.",
    )
    require_internal_knowledge: bool = Field(
        default=True,
        description="Whether planned tasks should use the internal KB by default.",
    )
    require_external_research: bool = Field(
        default=True,
        description="Whether planned tasks should use external information by default.",
    )
    items: List[PublishPlanItem] = Field(
        default_factory=list,
        description="Scheduled content items that will be split into tasks.",
    )
    notes: List[str] = Field(
        default_factory=list,
        description="Plan-level notes for operators or future scheduler integrations.",
    )


class PlannedTask(BaseModel):
    """Executable task produced after splitting a publish plan."""

    planned_task_id: str = Field(
        default_factory=lambda: "planned-task-" + uuid4().hex[:8],
        description="Unique identifier for one planned task.",
    )
    plan_id: str = Field(..., description="Source publish plan identifier.")
    plan_name: str = Field(..., description="Source publish plan name.")
    sequence: int = Field(..., ge=1, description="Execution order inside the publish plan.")
    scheduled_for: datetime = Field(..., description="When this task should be triggered.")
    content_type: ContentTaskType = Field(..., description="Derived content type.")
    topic: str = Field(..., description="Task topic for debugging and display.")
    status: PlannedTaskStatus = Field(
        default=PlannedTaskStatus.PLANNED,
        description="Planned-task lifecycle before workflow execution.",
    )
    triggered_at: Optional[datetime] = Field(
        default=None,
        description="When the scheduler actually picked up the task for execution.",
    )
    completed_at: Optional[datetime] = Field(
        default=None,
        description="When the workflow completed successfully for this task.",
    )
    failed_at: Optional[datetime] = Field(
        default=None,
        description="When the workflow failed for this task.",
    )
    last_run_id: str = Field(
        default="",
        description="Latest workflow run identifier tied to this planned task.",
    )
    last_error: str = Field(
        default="",
        description="Latest scheduler or workflow execution error.",
    )
    last_workflow_status: str = Field(
        default="",
        description="Latest terminal workflow status written back by the scheduler.",
    )
    result_title: str = Field(
        default="",
        description="Latest generated article title or markdown heading for quick inspection.",
    )
    result_export_paths: Dict[str, str] = Field(
        default_factory=dict,
        description="Latest exported artifact paths written back by the workflow.",
    )
    task_card: TaskCard = Field(..., description="Executable workflow task derived from the plan.")
