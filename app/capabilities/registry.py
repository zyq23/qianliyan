"""Registry for all callable tools, workflows, skills, and agents."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from app.capabilities.models import CapabilityKind, CapabilityMatch, CapabilitySpec


class CapabilityRegistry:
    """Simple in-memory capability registry with keyword-based matching."""

    def __init__(self, capabilities: Optional[Iterable[CapabilitySpec]] = None) -> None:
        self._capabilities: Dict[str, CapabilitySpec] = {}
        for capability in capabilities or []:
            self.register(capability)

    def register(self, capability: CapabilitySpec) -> CapabilitySpec:
        """Register one capability by unique name."""

        if capability.name in self._capabilities:
            raise ValueError("Capability '{0}' is already registered.".format(capability.name))
        self._capabilities[capability.name] = capability
        return capability

    def get(self, name: str) -> Optional[CapabilitySpec]:
        """Return one capability by name."""

        return self._capabilities.get(name)

    def list_capabilities(
        self,
        *,
        kind: Optional[CapabilityKind] = None,
        enabled_only: bool = True,
    ) -> List[CapabilitySpec]:
        """List capabilities with optional kind and enabled filters."""

        capabilities = list(self._capabilities.values())
        if kind is not None:
            capabilities = [item for item in capabilities if item.kind == kind]
        if enabled_only:
            capabilities = [item for item in capabilities if item.enabled]
        return sorted(capabilities, key=lambda item: (item.kind.value, item.name))

    def match_capabilities(
        self,
        user_text: str,
        *,
        top_k: int = 5,
        enabled_only: bool = True,
    ) -> List[CapabilityMatch]:
        """Return the best lexical capability matches for a user message."""

        normalized_text = _normalize_text(user_text)
        matches: List[CapabilityMatch] = []

        for capability in self.list_capabilities(enabled_only=enabled_only):
            matched_keywords = [
                keyword
                for keyword in capability.trigger_keywords
                if _normalize_text(keyword) and _normalize_text(keyword) in normalized_text
            ]
            if not matched_keywords:
                continue

            matches.append(
                CapabilityMatch(
                    capability=capability,
                    score=float(len(set(matched_keywords))),
                    matched_keywords=sorted(set(matched_keywords)),
                )
            )

        matches.sort(
            key=lambda item: (
                -item.score,
                _kind_rank(item.capability.kind),
                item.capability.name,
            )
        )
        return matches[:top_k]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text).strip().lower())


def _kind_rank(kind: CapabilityKind) -> int:
    order = {
        CapabilityKind.WORKFLOW: 0,
        CapabilityKind.TOOL: 1,
        CapabilityKind.AGENT: 2,
        CapabilityKind.SKILL: 3,
    }
    return order.get(kind, 99)
