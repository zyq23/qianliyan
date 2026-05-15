"""Core workflow state models.

These models act as the shared truth objects passed between the router,
retrievers, writer, and reviewer. Keeping them structured makes the
workflow easier to debug, test, and later connect into LangGraph.
"""

from enum import Enum
from typing import Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.article import ReviewReport, WriterMaterialPack
from app.schemas.content import SectionSource
from app.schemas.evidence import EvidenceItem
from app.schemas.package import GeneratedArticlePackage


class ContentChannel(str, Enum):
    """Publishing channels supported by the workflow."""

    WECHAT = "wechat"
    XIAOHONGSHU = "xiaohongshu"
    WEBSITE = "website"


class TaskStatus(str, Enum):
    """High-level lifecycle of a content task."""

    PENDING = "pending"
    ROUTED = "routed"
    RESEARCHING = "researching"
    WRITING = "writing"
    REVIEWING = "reviewing"
    FINALIZED = "finalized"
    FAILED = "failed"


class RouteStrategy(str, Enum):
    """Retrieval strategies that the router may choose."""

    INTERNAL_ONLY = "internal_only"
    EXTERNAL_ONLY = "external_only"
    HYBRID = "hybrid"


class RouteDecision(BaseModel):
    """Structured output produced by the router."""

    strategy: RouteStrategy = Field(..., description="Chosen retrieval strategy.")
    use_internal_knowledge: bool = Field(
        ..., description="Whether the RAG knowledge base should be queried."
    )
    use_external_search: bool = Field(
        ..., description="Whether external search / crawler tools should run."
    )
    next_nodes: List[str] = Field(
        default_factory=list,
        description="Ordered workflow nodes to execute after routing.",
    )
    reason: str = Field(..., description="Human-readable reason for this route.")
    confidence: float = Field(
        default=0.8, ge=0.0, le=1.0, description="Router confidence score."
    )


class PlannedSection(BaseModel):
    """One planned section of the future article."""

    heading: str = Field(..., description="Section heading or theme.")
    objective: str = Field(..., description="Why this section exists.")
    source_preference: SectionSource = Field(
        ..., description="Preferred evidence source for this section."
    )
    key_points: List[str] = Field(
        default_factory=list,
        description="Important talking points the writer should cover.",
    )


class ContentPlan(BaseModel):
    """Structured writing plan produced by the PlannerAgent."""

    angle: str = Field(..., description="Overall content angle.")
    target_takeaway: str = Field(
        ..., description="What the audience should remember after reading."
    )
    proposed_title: str = Field(..., description="Working title for the article.")
    outline: List[PlannedSection] = Field(
        default_factory=list, description="Ordered article outline."
    )
    retrieval_queries: List[str] = Field(
        default_factory=list,
        description="Suggested research queries for downstream retrieval.",
    )
    call_to_action: str = Field(..., description="Suggested ending CTA.")


class TaskCard(BaseModel):
    """Normalized content request created from raw user input.

    Think of this as the stable task contract for the whole system.
    The router should read this object instead of parsing free text again.
    """

    task_id: str = Field(
        default_factory=lambda: "task-" + uuid4().hex[:8],
        description="Unique task identifier for tracing logs and outputs.",
    )
    topic: str = Field(..., description="Main content topic.")
    audience: str = Field(..., description="Primary target audience.")
    goal: str = Field(..., description="Business or communication goal.")
    channel: ContentChannel = Field(
        default=ContentChannel.WECHAT, description="Target publishing channel."
    )
    keywords: List[str] = Field(
        default_factory=list,
        description="Optional user-provided keywords that help routing.",
    )
    tone: str = Field(
        default="professional",
        description="Desired writing tone, e.g. professional or technical.",
    )
    require_internal_knowledge: bool = Field(
        default=False,
        description="Whether the user explicitly requires internal knowledge / RAG.",
    )
    require_external_research: bool = Field(
        default=False,
        description="Whether the user explicitly requires latest external information.",
    )
    extra_requirements: List[str] = Field(
        default_factory=list,
        description="Additional constraints such as CTA, word count, or structure.",
    )


class RunState(BaseModel):
    """Mutable shared state for one end-to-end workflow run."""

    run_id: str = Field(
        default_factory=lambda: "run-" + uuid4().hex[:8],
        description="Unique workflow run identifier.",
    )
    task_card: TaskCard = Field(..., description="Normalized task definition.")
    status: TaskStatus = Field(
        default=TaskStatus.PENDING, description="Current workflow status."
    )
    current_node: str = Field(
        default="router", description="Current or latest workflow node."
    )
    route_decision: Optional[RouteDecision] = Field(
        default=None, description="Filled after the router runs."
    )
    content_plan: Optional[ContentPlan] = Field(
        default=None, description="Filled after the planner agent runs."
    )
    writer_material_pack: Optional[WriterMaterialPack] = Field(
        default=None, description="Filled after the synthesize step runs."
    )
    internal_context: List[EvidenceItem] = Field(
        default_factory=list,
        description="Structured snippets returned by the internal knowledge base.",
    )
    external_context: List[EvidenceItem] = Field(
        default_factory=list,
        description="Structured snippets returned by search or crawling tools.",
    )
    external_collection_summary: Dict[str, object] = Field(
        default_factory=dict,
        description="Structured source coverage summary produced by external collection.",
    )
    draft_article: Optional[str] = Field(
        default=None, description="Current article draft."
    )
    generated_package: Optional[GeneratedArticlePackage] = Field(
        default=None, description="Competition-facing exported package."
    )
    export_paths: Dict[str, str] = Field(
        default_factory=dict, description="Exported output paths after finalization."
    )
    review_report: Optional[ReviewReport] = Field(
        default=None, description="Filled after the reviewer agent runs."
    )
    review_feedback: List[str] = Field(
        default_factory=list, description="Reviewer suggestions or detected issues."
    )
    iteration_count: int = Field(
        default=0, ge=0, description="How many revise loops have happened."
    )
    errors: List[str] = Field(
        default_factory=list, description="Captured execution errors."
    )
    planner_mode: str = Field(default="", description="Actual planner runtime mode.")
    writer_mode: str = Field(default="", description="Actual writer runtime mode.")
    reviewer_mode: str = Field(default="", description="Actual reviewer runtime mode.")
    internal_retrieval_mode: str = Field(
        default="", description="Actual internal retrieval mode."
    )
    external_retrieval_mode: str = Field(
        default="", description="Actual external retrieval mode."
    )
    evidence_readiness: str = Field(
        default="unknown",
        description="High-level evidence readiness flag such as ready/insufficient/unsupported_topic.",
    )
    evidence_gap_reason: str = Field(
        default="",
        description="Human-readable reason when the current topic lacks usable evidence coverage.",
    )
    requested_use_llm: bool = Field(
        default=False, description="Whether the caller requested LLM mode."
    )
    requested_use_real_tools: bool = Field(
        default=False, description="Whether the caller requested real tools."
    )
    used_llm: bool = Field(default=False, description="Whether an LLM actually ran.")
    used_real_tools: bool = Field(
        default=False, description="Whether any non-mock retrieval tool actually ran."
    )
    runtime_warnings: List[str] = Field(
        default_factory=list, description="Resolved runtime fallback warnings."
    )

    def advance(self, next_node: str, status: TaskStatus) -> None:
        """Move the workflow to its next node and lifecycle status."""

        self.current_node = next_node
        self.status = status

    def attach_route(self, decision: RouteDecision) -> None:
        """Persist the routing result onto the shared state."""

        self.route_decision = decision
        self.status = TaskStatus.ROUTED
        self.current_node = "router"
