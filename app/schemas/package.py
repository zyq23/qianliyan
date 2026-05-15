"""Competition-facing delivery package schemas."""

from __future__ import annotations

from typing import List
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.article import ReviewReport


class EvidenceSourceSummary(BaseModel):
    """Compact evidence record exposed in the final package."""

    title: str = Field(..., description="Evidence title.")
    source_name: str = Field(..., description="Source label.")
    source_id: str = Field(default="", description="Normalized source identifier.")
    source_category: str = Field(default="", description="Source category for evaluation.")
    url: str = Field(..., description="Evidence URL or KB identifier.")
    published_at: str = Field(default="", description="Optional publish timestamp.")
    doc_subtype: str = Field(default="", description="Subtype used during retrieval.")
    subtype_reason: str = Field(default="", description="Why the subtype was assigned.")


class ExternalCoverageEntry(BaseModel):
    """Coverage summary for one registered external source."""

    source_id: str = Field(..., description="Registered source identifier.")
    source_name: str = Field(..., description="Display label.")
    source_category: str = Field(..., description="Policy / technical / industry group.")
    selected_domains: List[str] = Field(default_factory=list, description="Domains queried for this source.")
    coverage_hit: bool = Field(default=False, description="Whether this source returned any hit.")
    matched_items: int = Field(default=0, ge=0, description="How many raw hits came from this source.")
    matched_doc_subtypes: List[str] = Field(
        default_factory=list,
        description="Doc subtypes accepted by the adapter for this source.",
    )
    matched_titles: List[str] = Field(
        default_factory=list,
        description="Representative matched titles kept for demo reporting.",
    )
    matched_reason_lines: List[str] = Field(
        default_factory=list,
        description="Per-hit subtype rationale lines for demo and audit.",
    )


class PrimaryCitation(BaseModel):
    """One citation highlighted in the package digest."""

    section_heading: str = Field(..., description="Section that consumed the evidence.")
    title: str = Field(..., description="Evidence title.")
    source_name: str = Field(..., description="Source label.")
    url: str = Field(..., description="Evidence URL or KB identifier.")
    doc_subtype: str = Field(default="", description="Evidence subtype.")


class EvidenceDigest(BaseModel):
    """Evidence overview used for package export and demo summary."""

    internal_sources: List[EvidenceSourceSummary] = Field(default_factory=list)
    external_sources: List[EvidenceSourceSummary] = Field(default_factory=list)
    external_source_coverage: List[ExternalCoverageEntry] = Field(default_factory=list)
    coverage_report_lines: List[str] = Field(
        default_factory=list,
        description="Human-readable coverage summary lines for demo output.",
    )
    primary_citations: List[PrimaryCitation] = Field(default_factory=list)
    source_coverage_count: int = Field(default=0, ge=0)


class RuntimeSummary(BaseModel):
    """Resolved runtime modes for one workflow run."""

    planner_mode: str = Field(default="rules")
    writer_mode: str = Field(default="rules")
    reviewer_mode: str = Field(default="rules")
    internal_retrieval_mode: str = Field(default="none")
    external_retrieval_mode: str = Field(default="none")
    used_real_tools: bool = Field(default=False)
    used_llm: bool = Field(default=False)
    requested_use_real_tools: bool = Field(default=False)
    requested_use_llm: bool = Field(default=False)
    warnings: List[str] = Field(default_factory=list)


class PresentationEvaluationSummary(BaseModel):
    """Compact review summary for demo rendering."""

    passed: bool = Field(default=False)
    score: int = Field(default=0, ge=0, le=100)
    strengths: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
    revision_actions: List[str] = Field(default_factory=list)


class PresentationEvidenceSummary(BaseModel):
    """Compact evidence summary for demo rendering."""

    internal_source_count: int = Field(default=0, ge=0)
    external_source_count: int = Field(default=0, ge=0)
    source_coverage_count: int = Field(default=0, ge=0)
    primary_citation_titles: List[str] = Field(default_factory=list)
    summary_lines: List[str] = Field(default_factory=list)


class PresentationCoverageHighlight(BaseModel):
    """Compact external coverage highlight."""

    source_id: str = Field(default="")
    source_name: str = Field(default="")
    source_category: str = Field(default="")
    summary_line: str = Field(default="")


class PresentationSummary(BaseModel):
    """Deterministic presentation-focused summary derived from the package."""

    mode_badge: str = Field(default="规则兜底")
    mode_explanation_lines: List[str] = Field(default_factory=list)
    evaluation_summary: PresentationEvaluationSummary = Field(
        default_factory=PresentationEvaluationSummary
    )
    evidence_summary: PresentationEvidenceSummary = Field(
        default_factory=PresentationEvidenceSummary
    )
    coverage_highlights: List[PresentationCoverageHighlight] = Field(default_factory=list)
    demo_talking_points: List[str] = Field(default_factory=list)


class CoverAssetPackage(BaseModel):
    """Renderable placeholder cover plus future image-generation inputs."""

    cover_svg_path: str = Field(default="", description="Exported SVG placeholder path.")
    cover_title: str = Field(..., description="Headline shown on cover.")
    visual_direction: str = Field(..., description="High-level visual theme.")
    palette: List[str] = Field(default_factory=list, description="Color palette hex values.")
    layout_notes: List[str] = Field(default_factory=list, description="Deterministic layout notes.")
    image_prompt: str = Field(..., description="Reusable prompt for future image generation.")


class GeneratedArticlePackage(BaseModel):
    """Final competition-facing package exported by the workflow."""

    package_id: str = Field(
        default_factory=lambda: "pkg-" + uuid4().hex[:8],
        description="Unique package identifier.",
    )
    run_id: str = Field(..., description="Workflow run identifier.")
    task_id: str = Field(..., description="Original task identifier.")
    topic: str = Field(..., description="Topic requested by the user or schedule.")
    channel: str = Field(..., description="Publishing channel.")
    audience: str = Field(..., description="Target audience.")
    title: str = Field(..., description="Final article title.")
    body_markdown: str = Field(..., description="Markdown article body.")
    body_plaintext_excerpt: str = Field(..., description="Plaintext excerpt for previews.")
    cover_asset: CoverAssetPackage = Field(..., description="Placeholder cover asset export.")
    evaluation: ReviewReport = Field(..., description="Current structured review result.")
    evidence_digest: EvidenceDigest = Field(..., description="Evidence overview used for writing.")
    runtime_summary: RuntimeSummary = Field(..., description="Resolved runtime modes.")
    presentation_summary: PresentationSummary = Field(
        default_factory=PresentationSummary,
        description="Deterministic demo-facing summary derived from the package.",
    )
    export_paths: dict[str, str] = Field(
        default_factory=dict, description="Written artifact paths."
    )
