"""Deterministic router for content workflow tasks.

Phase 2 uses a rule-based router so the system is easy to test and debug.
In Phase 3, we can upgrade this into a hybrid router:

1. Spark LLM reads the task and proposes a route.
2. Rule logic performs validation / fallback.
3. The final RouteDecision is persisted into RunState.
"""

from typing import List, Set

from app.schemas.task_card import RouteDecision, RouteStrategy, RunState


class Router:
    """Route a task to internal retrieval, external retrieval, or both."""

    INTERNAL_HINTS = {
        "企业",
        "公司",
        "产品",
        "方案",
        "优势",
        "案例",
        "客户",
        "吉康",
        "除湿",
        "干化",
        "设备",
        "技术能力",
    }
    EXTERNAL_HINTS = {
        "最新",
        "新闻",
        "政策",
        "趋势",
        "行业",
        "报告",
        "标准",
        "工信部",
        "联盟",
        "协会",
        "市场",
        "动态",
    }

    def route(self, state: RunState) -> RouteDecision:
        """Create a RouteDecision and attach it to the shared state."""

        task = state.task_card
        merged_text = " ".join(
            [task.topic, task.goal, task.audience, " ".join(task.keywords)]
        ).lower()

        explicit_internal = task.require_internal_knowledge
        explicit_external = task.require_external_research

        internal_matches = self._match_keywords(merged_text, self.INTERNAL_HINTS)
        external_matches = self._match_keywords(merged_text, self.EXTERNAL_HINTS)

        if explicit_internal and explicit_external:
            decision = self._build_hybrid_decision(
                reason="Task explicitly requires both internal knowledge and external research.",
                confidence=0.98,
            )
        elif explicit_internal:
            decision = self._build_internal_decision(
                reason="Task explicitly requires internal knowledge retrieval.",
                confidence=0.96,
            )
        elif explicit_external:
            decision = self._build_external_decision(
                reason="Task explicitly requires external information retrieval.",
                confidence=0.96,
            )
        elif internal_matches and external_matches:
            decision = self._build_hybrid_decision(
                reason=(
                    "Task mentions both internal-product signals and external-industry "
                    "signals: {0} / {1}.".format(
                        ", ".join(internal_matches), ", ".join(external_matches)
                    )
                ),
                confidence=0.88,
            )
        elif external_matches:
            decision = self._build_external_decision(
                reason="Task strongly emphasizes external signals: {0}.".format(
                    ", ".join(external_matches)
                ),
                confidence=0.84,
            )
        elif internal_matches:
            decision = self._build_internal_decision(
                reason="Task strongly emphasizes enterprise/internal signals: {0}.".format(
                    ", ".join(internal_matches)
                ),
                confidence=0.84,
            )
        else:
            decision = self._build_hybrid_decision(
                reason=(
                    "No strong single-source signal was found, so hybrid retrieval is "
                    "safer for professional enterprise content generation."
                ),
                confidence=0.70,
            )

        state.attach_route(decision)
        return decision

    def _match_keywords(self, merged_text: str, hints: Set[str]) -> List[str]:
        """Find routing keywords appearing in the task description."""

        return sorted([hint for hint in hints if hint.lower() in merged_text])

    def _build_internal_decision(self, reason: str, confidence: float) -> RouteDecision:
        return RouteDecision(
            strategy=RouteStrategy.INTERNAL_ONLY,
            use_internal_knowledge=True,
            use_external_search=False,
            next_nodes=["query_internal_kb", "synthesize", "writer"],
            reason=reason,
            confidence=confidence,
        )

    def _build_external_decision(self, reason: str, confidence: float) -> RouteDecision:
        return RouteDecision(
            strategy=RouteStrategy.EXTERNAL_ONLY,
            use_internal_knowledge=False,
            use_external_search=True,
            next_nodes=["query_external_sources", "synthesize", "writer"],
            reason=reason,
            confidence=confidence,
        )

    def _build_hybrid_decision(self, reason: str, confidence: float) -> RouteDecision:
        return RouteDecision(
            strategy=RouteStrategy.HYBRID,
            use_internal_knowledge=True,
            use_external_search=True,
            next_nodes=[
                "query_internal_kb",
                "query_external_sources",
                "synthesize",
                "writer",
            ],
            reason=reason,
            confidence=confidence,
        )
