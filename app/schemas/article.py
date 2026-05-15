"""Writer-facing material pack models."""

from typing import List

from pydantic import BaseModel, Field

from app.schemas.content import SectionSource
from app.schemas.evidence import EvidenceItem


class SectionMaterial(BaseModel):
    """One outline section plus the evidence selected for it."""

    heading: str = Field(..., description="Section heading.")
    objective: str = Field(..., description="Purpose of the section.")
    source_preference: SectionSource = Field(
        ..., description="Preferred evidence source for this section."
    )
    key_points: List[str] = Field(
        default_factory=list, description="Points the writer should cover."
    )
    selected_evidence: List[EvidenceItem] = Field(
        default_factory=list, description="Evidence items assigned to this section."
    )
    writing_hint: str = Field(..., description="Short writing instruction.")


class WriterMaterialPack(BaseModel):
    """Unified material pack produced by the synthesize step."""

    proposed_title: str = Field(..., description="Working title from planning stage.")
    angle: str = Field(..., description="Overall content angle.")
    target_takeaway: str = Field(..., description="Core reader takeaway.")
    audience: str = Field(..., description="Target audience.")
    tone: str = Field(..., description="Desired tone.")
    sections: List[SectionMaterial] = Field(
        default_factory=list, description="Ordered writer-facing sections."
    )
    global_writing_guidance: List[str] = Field(
        default_factory=list,
        description="High-level writing instructions for the writer agent.",
    )
    citation_notes: List[str] = Field(
        default_factory=list,
        description="Source usage notes to keep writing grounded.",
    )
    call_to_action: str = Field(..., description="Ending CTA.")


class ReviewReport(BaseModel):
    """Structured review result produced by the ReviewerAgent."""

    passed: bool = Field(..., description="Whether the draft passes review.")
    score: int = Field(..., ge=0, le=100, description="Simple review score.")
    strengths: List[str] = Field(
        default_factory=list, description="Detected strengths in the draft."
    )
    issues: List[str] = Field(
        default_factory=list, description="Problems that should be fixed."
    )
    revision_actions: List[str] = Field(
        default_factory=list,
        description="Concrete rewrite suggestions for the writer step.",
    )
