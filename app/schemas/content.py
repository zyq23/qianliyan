"""Shared content-planning enums and small models."""

from enum import Enum


class SectionSource(str, Enum):
    """Evidence source preference for a planned content section."""

    INTERNAL = "internal"
    EXTERNAL = "external"
    HYBRID = "hybrid"
