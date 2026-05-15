"""HTTP API schemas for the web frontend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ConversationStreamRequest(BaseModel):
    """Incoming web conversation request."""

    message: str = Field(..., min_length=1)
    session_id: str = Field(default="", description="Existing in-memory session identifier.")
    use_spark: bool = Field(default=False)
    use_real_tools: bool = Field(default=False)


class PlanFromConversationRequest(BaseModel):
    """Natural-language plan creation request."""

    message: str = Field(..., min_length=1)
    use_spark: bool = Field(default=False)
    use_real_tools: bool = Field(default=False)


class ExecutePlanRequest(BaseModel):
    """Plan execution request."""

    force_all: bool = Field(default=True)
    use_spark: bool = Field(default=False)
    use_real_tools: bool = Field(default=False)


class SessionSummary(BaseModel):
    """Compact session summary for the frontend shell."""

    session_id: str
    turns: int
    latest_user_message: str
    current_subject: str
    current_facet: str
    active_capability: str
    planned_tasks: int
    has_active_publish_plan: bool
    has_workflow_result: bool
    latest_result_id: str = ""
    latest_result_title: str = ""
    latest_result_detail_url: str = ""
    runtime_risk_summary: Dict[str, Any] = Field(default_factory=dict)


class ResultListItem(BaseModel):
    """Compact list item for exported article packages."""

    result_id: str
    package_id: str
    topic: str
    title: str
    score: int
    passed: bool
    mode_badge: str
    source_coverage_count: int
    runtime_summary: Dict[str, Any] = Field(default_factory=dict)
    has_warnings: bool = False
    warning_reasons: List[str] = Field(default_factory=list)
    trust_level: str = "high"
    updated_at: str
    detail_url: str
    display_html_url: str = ""


class PlanListItem(BaseModel):
    """Compact list item for persisted publish plans."""

    plan_id: str
    name: str
    audience: str
    goal: str
    planned_tasks: int
    completed_tasks: int
    failed_tasks: int
    updated_at: str
    detail_url: str
    latest_result_title: str = ""
    latest_result_detail_url: str = ""


class ApiEvent(BaseModel):
    """One SSE event payload."""

    event: str
    data: Dict[str, Any]


class PlanStatusSummary(BaseModel):
    """Readable publish-plan status summary."""

    plan_id: str
    plan_name: str
    task_count: int
    planned: int
    triggered: int
    completed: int
    failed: int
    latest_workflow_status: str
    remaining_tasks: int
    latest_result_title: str = ""
    latest_result_detail_url: str = ""


class PlanDetailResponse(BaseModel):
    """Detailed persisted publish-plan payload."""

    plan: Dict[str, Any]
    task_summary: Dict[str, int]
    tasks: List[Dict[str, Any]]
    run_history: List[Dict[str, Any]]
    status_summary: PlanStatusSummary


class ResultsListResponse(BaseModel):
    """Response payload for recent results."""

    items: List[ResultListItem] = Field(default_factory=list)


class PlansListResponse(BaseModel):
    """Response payload for persisted plans."""

    items: List[PlanListItem] = Field(default_factory=list)
