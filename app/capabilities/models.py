"""Capability models for the platform-style orchestration layer."""

from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class CapabilityExecutionMode(str, Enum):
    """Default execution shape exposed to the conversation layer."""

    DIRECT_TOOL = "direct_tool"
    WORKFLOW = "workflow"


class CapabilityKind(str, Enum):
    """Supported high-level capability categories."""

    TOOL = "tool"
    SKILL = "skill"
    WORKFLOW = "workflow"
    AGENT = "agent"


class CapabilitySpec(BaseModel):
    """Declarative metadata for one callable system capability."""

    name: str = Field(..., description="Unique capability identifier.")
    kind: CapabilityKind = Field(..., description="Capability category.")
    description: str = Field(..., description="Human-readable capability summary.")
    trigger_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords used for lightweight lexical matching.",
    )
    input_schema: str = Field(
        default="",
        description="Input contract description or schema name.",
    )
    output_schema: str = Field(
        default="",
        description="Output contract description or schema name.",
    )
    requires_internal_kb: bool = Field(
        default=False,
        description="Whether this capability depends on internal KB retrieval.",
    )
    requires_external_search: bool = Field(
        default=False,
        description="Whether this capability depends on external search.",
    )
    requires_scheduler: bool = Field(
        default=False,
        description="Whether this capability depends on scheduling support.",
    )
    conversation_group: str = Field(
        default="",
        description="Conversation-facing capability group used for routing consistency.",
    )
    default_execution_mode: CapabilityExecutionMode = Field(
        default=CapabilityExecutionMode.WORKFLOW,
        description="Default execution mode used by the conversation layer.",
    )
    requires_active_session_plan: bool = Field(
        default=False,
        description="Whether the capability requires an active publish plan in session state.",
    )
    is_read_only_session_capability: bool = Field(
        default=False,
        description="Whether the capability is a read-only session inspection ability.",
    )
    enabled: bool = Field(default=True, description="Whether the capability is enabled.")


class CapabilityMatch(BaseModel):
    """Lexical match result returned by the registry."""

    capability: CapabilitySpec = Field(..., description="Matched capability.")
    score: float = Field(..., ge=0.0, description="Relative match score.")
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords that matched the input text.",
    )
