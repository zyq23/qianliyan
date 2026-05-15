"""Capability registry package for the platform shell."""

from app.capabilities.builtins import build_builtin_capability_registry
from app.capabilities.models import (
    CapabilityExecutionMode,
    CapabilityKind,
    CapabilityMatch,
    CapabilitySpec,
)
from app.capabilities.registry import CapabilityRegistry

__all__ = [
    "CapabilityExecutionMode",
    "CapabilityKind",
    "CapabilityMatch",
    "CapabilityRegistry",
    "CapabilitySpec",
    "build_builtin_capability_registry",
]
