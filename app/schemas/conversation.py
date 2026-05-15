"""Conversation-facing state models for the platform shell."""

from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from app.capabilities.models import CapabilityKind
from app.schemas.evidence import EvidenceItem
from app.schemas.publish_plan import PlannedTask, PublishPlan
from app.schemas.task_card import RunState, TaskCard


class ConversationExecutionMode(str, Enum):
    """How the router plans to satisfy a user message."""

    DIRECT_TOOL = "direct_tool"
    WORKFLOW = "workflow"


class ConversationIntentType(str, Enum):
    """Top-level conversation intent types."""

    COMMAND_SESSION = "command.session"
    ASK_STANDARD = "ask.standard"
    PUBLISH_PLAN_CREATE = "publish_plan.create"
    PUBLISH_PLAN_DESCRIBE = "publish_plan.describe"
    PUBLISH_PLAN_EXECUTE = "publish_plan.execute"
    PUBLISH_PLAN_STATUS = "publish_plan.status"
    SESSION_ROUTE = "session.route"
    SESSION_STATE = "session.state"
    CREATE_ARTICLE = "create.article"
    GENERAL = "general"


class ConversationTargetRef(str, Enum):
    """Conversation state reference targeted by the current request."""

    ACTIVE_PUBLISH_PLAN = "active_publish_plan"
    CURRENT_SUBJECT = "current_subject"
    NONE = "none"


class SessionCapabilityContext(BaseModel):
    """Normalized conversation capability context carried across turns."""

    capability_name: str = Field(default="", description="Latest selected capability name.")
    intent_type: str = Field(default="", description="Latest normalized conversation intent type.")
    execution_mode: str = Field(default="", description="Latest execution mode.")
    subject: str = Field(default="", description="Current session subject for follow-up resolution.")
    facet: str = Field(default="", description="Current facet for follow-up resolution.")
    target_ref: str = Field(
        default=ConversationTargetRef.NONE.value,
        description="Current state reference targeted by follow-up requests.",
    )
    follow_up_enabled: bool = Field(
        default=False,
        description="Whether this context can safely resolve follow-up requests.",
    )


class ConversationRouteDecision(BaseModel):
    """Routing result for one natural-language user message."""

    capability_name: str = Field(..., description="Selected capability name.")
    capability_kind: CapabilityKind = Field(..., description="Selected capability kind.")
    execution_mode: ConversationExecutionMode = Field(
        ..., description="Whether to run a tool directly or enter a workflow."
    )
    matched_capabilities: List[str] = Field(
        default_factory=list,
        description="Top matched capability names for traceability.",
    )
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords that triggered the selected capability.",
    )
    confidence: float = Field(default=0.0, ge=0.0, description="Routing confidence.")
    direct_tool_params: Optional["DirectToolParams"] = Field(
        default=None,
        description="Resolved tool-call parameters for direct-tool execution.",
    )
    workflow_task_card: Optional[TaskCard] = Field(
        default=None,
        description="Resolved workflow task card for workflow execution.",
    )
    reason: str = Field(..., description="Human-readable routing reason.")


class DirectToolParams(BaseModel):
    """Resolved direct-tool invocation parameters produced by the router."""

    tool_name: str = Field(..., description="Tool name to execute.")
    task_card: TaskCard = Field(
        ..., description="Structured task derived from the current conversation context."
    )
    queries: List[str] = Field(
        default_factory=list,
        description="Normalized retrieval queries for the tool call.",
    )
    query_hints: Dict[str, Any] = Field(
        default_factory=dict,
        description="Intent-aware hints for retrieval rewrite and rerank.",
    )
    doc_types: List[str] = Field(
        default_factory=list,
        description="Preferred internal document types when applicable.",
    )
    exclude_urls: List[str] = Field(
        default_factory=list,
        description="URLs already shown in the session and excluded from this call.",
    )
    top_k: int = Field(default=3, ge=1, description="Top-k limit for local KB retrieval.")
    max_unique_docs: int = Field(
        default=3,
        ge=1,
        description="Unique document cap for local KB retrieval.",
    )
    max_results: int = Field(
        default=3,
        ge=1,
        description="Result cap for external search retrieval.",
    )


class DirectAnswerEvidence(BaseModel):
    """One cited evidence entry in a direct-answer response."""

    title: str = Field(..., description="Evidence title shown to the user.")
    source_name: str = Field(..., description="Evidence source display name.")
    source_type: str = Field(..., description="Internal or external evidence label.")
    summary: str = Field(..., description="Short user-facing summary.")
    url: str = Field(..., description="Citation link or internal KB URL.")


class DirectAnswer(BaseModel):
    """Structured response for direct tool execution."""

    answer: str = Field(..., description="Natural-language answer shown to the user.")
    evidence: List[DirectAnswerEvidence] = Field(
        default_factory=list,
        description="Evidence entries cited by the answer.",
    )
    citation_urls: List[str] = Field(
        default_factory=list,
        description="Unique citation URLs mentioned in the answer.",
    )


class ConversationIntent(BaseModel):
    """Structured intent produced before capability execution."""

    intent_type: ConversationIntentType = Field(..., description="Top-level intent type.")
    subject: str = Field(default="", description="Current conversation subject.")
    facet: str = Field(default="", description="Current ask facet or focus.")
    target_ref: ConversationTargetRef = Field(
        default=ConversationTargetRef.NONE,
        description="State reference targeted by this request.",
    )
    capability_hint: str = Field(
        default="",
        description="Preferred capability name derived by intent classification.",
    )
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords that triggered this intent.",
    )
    confidence: float = Field(default=0.0, ge=0.0, description="Intent confidence score.")
    reason: str = Field(default="", description="Why this intent was selected.")


class ConversationTurn(BaseModel):
    """One completed conversation turn."""

    turn_id: str = Field(
        default_factory=lambda: "turn-" + uuid4().hex[:8],
        description="Turn identifier for tracing.",
    )
    user_message: str = Field(..., description="Original user message.")
    assistant_response: str = Field(default="", description="Rendered response text.")
    route_decision: Optional[ConversationRouteDecision] = Field(
        default=None,
        description="Capability route used for this turn.",
    )
    conversation_intent: Optional[ConversationIntent] = Field(
        default=None,
        description="Conversation intent used for this turn.",
    )
    direct_answer: Optional[DirectAnswer] = Field(
        default=None,
        description="Structured direct answer produced in this turn when applicable.",
    )
    task_card: Optional[TaskCard] = Field(
        default=None,
        description="Structured task resolved for this turn.",
    )
    evidence_count: int = Field(
        default=0,
        ge=0,
        description="How many evidence items were returned in this turn.",
    )
    workflow_status: str = Field(
        default="",
        description="Workflow status snapshot when this turn entered workflow mode.",
    )


class SessionState(BaseModel):
    """Mutable conversation state for one platform-style session."""

    session_id: str = Field(
        default_factory=lambda: "session-" + uuid4().hex[:8],
        description="Conversation session identifier.",
    )
    latest_user_message: str = Field(default="", description="Latest user input.")
    route_decision: Optional[ConversationRouteDecision] = Field(
        default=None,
        description="Capability routing result for the latest message.",
    )
    conversation_intent: Optional[ConversationIntent] = Field(
        default=None,
        description="Structured conversation intent for the latest message.",
    )
    capability_context: SessionCapabilityContext = Field(
        default_factory=SessionCapabilityContext,
        description="Normalized conversation capability context shared across turns.",
    )
    task_card: Optional[TaskCard] = Field(
        default=None,
        description="Derived structured task when the router selects workflow mode.",
    )
    retrieved_evidence: List[EvidenceItem] = Field(
        default_factory=list,
        description="Direct-tool retrieval outputs for the latest message.",
    )
    direct_answer: Optional[DirectAnswer] = Field(
        default=None,
        description="Structured direct answer for the latest direct-tool execution.",
    )
    workflow_state: Optional[RunState] = Field(
        default=None,
        description="Nested workflow state when the router enters content workflow mode.",
    )
    active_publish_plan: Optional[PublishPlan] = Field(
        default=None,
        description="Latest publish plan created in this session.",
    )
    planned_tasks: List[PlannedTask] = Field(
        default_factory=list,
        description="Latest planned tasks associated with the active publish plan.",
    )
    response_text: str = Field(
        default="",
        description="Human-readable assistant response or draft text.",
    )
    messages: List[str] = Field(
        default_factory=list,
        description="Execution notes for debugging and demos.",
    )
    errors: List[str] = Field(
        default_factory=list,
        description="Recoverable conversation-layer errors.",
    )
    current_subject: str = Field(
        default="",
        description="Current multi-turn subject tracked by the conversation layer.",
    )
    current_question_facet: str = Field(
        default="",
        description="Current ask facet tracked by the conversation layer.",
    )
    current_intent_type: str = Field(
        default="",
        description="Latest top-level intent type for follow-up resolution.",
    )
    turns: List[ConversationTurn] = Field(
        default_factory=list,
        description="Completed conversation turns accumulated in this session.",
    )
