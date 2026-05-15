"""Structured evidence models for retrieval outputs."""

from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class EvidenceSourceType(str, Enum):
    """Where an evidence item comes from."""

    INTERNAL = "internal"
    EXTERNAL = "external"


class EvidenceItem(BaseModel):
    """One normalized evidence item used by downstream writing."""

    item_id: str = Field(..., description="Unique evidence identifier.")
    title: str = Field(..., description="Evidence title.")
    summary: str = Field(..., description="Cleaned summary.")
    source_type: EvidenceSourceType = Field(
        ..., description="Whether the evidence is internal or external."
    )
    source_name: str = Field(..., description="Source site or knowledge base name.")
    source_id: str = Field(default="", description="Normalized source identifier.")
    source_category: str = Field(default="", description="Source category for reporting.")
    coverage_hit: bool = Field(
        default=False,
        description="Whether this evidence came from a source that counted as a coverage hit.",
    )
    query: str = Field(..., description="The retrieval query that produced this item.")
    url: str = Field(..., description="Source URL or internal document identifier.")
    tags: List[str] = Field(
        default_factory=list, description="Simple tags for filtering and display."
    )
    score: float = Field(default=0.0, description="Retrieval or rerank score.")
    excerpt: str = Field(
        default="", description="Short citation-ready snippet clipped from the source."
    )
    published_at: str = Field(
        default="", description="Optional publish date extracted during ingest."
    )
    doc_type: str = Field(
        default="", description="Optional internal KB document type classification."
    )
    doc_subtype: str = Field(
        default="",
        description="Optional internal KB second-level document classification.",
    )
    subtype_reason: str = Field(
        default="",
        description="Short rationale describing why the subtype was assigned.",
    )
