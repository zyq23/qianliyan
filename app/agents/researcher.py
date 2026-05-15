"""Researcher agent with mock/real retrieval tool switching.

This agent consumes the content plan and route decision, invokes retrieval
tools, and normalizes the results into RunState evidence fields.
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import List, Optional

from app.agents.base import AgentResult, BaseAgent
from app.agents.query_intent import (
    build_query_hints,
    infer_internal_doc_types,
    infer_query_intent,
    infer_task_type,
    intent_terms_for,
    infer_technical_profile,
    technical_profile_anchor_terms,
)
from app.config import Settings, get_settings
from app.schemas.evidence import EvidenceItem
from app.schemas.task_card import RouteStrategy, RunState, TaskStatus
from app.tools.base import BaseTool, ToolResult
from app.tools.chatdoc_kb import ChatDocKnowledgeBaseSearchTool
from app.tools.mock_retrieval import MockExternalSearchTool, MockInternalKnowledgeTool
from app.tools.real_retrieval import LocalKnowledgeBaseSearchTool, TavilyExternalSearchTool


class ResearcherAgent(BaseAgent):
    """Run retrieval tools based on the planner output and routing strategy."""

    def __init__(
        self,
        tools: Optional[List[BaseTool]] = None,
        settings: Optional[Settings] = None,
        enable_real_tools: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        selected_tools = tools or self._build_tools(enable_real_tools)
        super().__init__(
            name="researcher",
            description="Collect internal and/or external evidence for the planned article.",
            tools=selected_tools,
        )

    async def run(self, state: RunState) -> AgentResult:
        if state.route_decision is None:
            raise ValueError("ResearcherAgent requires route_decision before retrieval.")
        if state.content_plan is None:
            raise ValueError("ResearcherAgent requires content_plan before retrieval.")

        strategy = state.route_decision.strategy
        queries = state.content_plan.retrieval_queries

        internal_items: List[EvidenceItem] = []
        external_items: List[EvidenceItem] = []
        notes: List[str] = []

        if strategy in (RouteStrategy.INTERNAL_ONLY, RouteStrategy.HYBRID):
            internal_queries = self._build_internal_queries(state)
            internal_hints = self._build_query_hints(state)
            preferred_doc_types = self._infer_internal_doc_types(state)
            internal_result, internal_note, internal_mode = await self._run_internal(
                internal_queries,
                query_hints=internal_hints,
                doc_types=preferred_doc_types,
            )
            state.internal_retrieval_mode = internal_mode
            if (
                state.requested_use_real_tools
                and internal_mode == "mock_internal"
                and "Real internal retrieval was requested, but the run fell back to mock internal search."
                not in state.runtime_warnings
            ):
                state.runtime_warnings.append(
                    "Real internal retrieval was requested, but the run fell back to mock internal search."
                )
            if internal_note:
                notes.append(internal_note)
            if internal_result.data.get("query_strategy"):
                notes.append(
                    "Internal RAG used {0} with {1} top-level queries.".format(
                        internal_result.data["query_strategy"], len(internal_queries)
                    )
                )
            if preferred_doc_types:
                notes.append(
                    "Internal KB preferred doc types: {0}.".format(
                        ", ".join(preferred_doc_types)
                    )
                )
            if internal_hints.get("query_intent"):
                notes.append(
                    "Internal retrieval query intent: {0}.".format(
                        internal_hints["query_intent"]
                    )
                )
            internal_items = self._to_evidence_items(internal_result)
            internal_items, internal_filter_note = self._filter_evidence_items(
                state=state,
                items=internal_items,
                channel_name="internal",
            )
            if internal_filter_note:
                notes.append(internal_filter_note)
            internal_items, diversity_note = await self._maybe_expand_internal_diversity(
                state=state,
                existing_items=internal_items,
                query_hints=internal_hints,
            )
            if diversity_note:
                notes.append(diversity_note)

        if strategy in (RouteStrategy.EXTERNAL_ONLY, RouteStrategy.HYBRID):
            external_hints = self._build_query_hints(state)
            external_result, external_note, external_mode = await self._run_external(
                queries,
                query_hints=external_hints,
            )
            state.external_retrieval_mode = external_mode
            if (
                state.requested_use_real_tools
                and external_mode == "mock_external"
                and "Real external retrieval was requested, but the run fell back to mock external search."
                not in state.runtime_warnings
            ):
                state.runtime_warnings.append(
                    "Real external retrieval was requested, but the run fell back to mock external search."
                )
            if external_note:
                notes.append(external_note)
            if external_result.data.get("query_strategy"):
                notes.append(
                    "External search used {0} with {1} top-level queries.".format(
                        external_result.data["query_strategy"], len(queries)
                    )
                )
            if external_result.data.get("source_coverage_count") is not None:
                notes.append(
                    "External collector covered {0} registered sources.".format(
                        external_result.data.get("source_coverage_count", 0)
                    )
                )
            external_items = self._to_evidence_items(external_result)
            external_items, external_filter_note = self._filter_evidence_items(
                state=state,
                items=external_items,
                channel_name="external",
            )
            if external_filter_note:
                notes.append(external_filter_note)
            external_items, external_diversity_note = await self._maybe_expand_external_diversity(
                state=state,
                existing_items=external_items,
                query_hints=external_hints,
            )
            if external_diversity_note:
                notes.append(external_diversity_note)
            state.external_collection_summary = self._build_external_collection_summary(
                result=external_result,
                evidence=external_items,
                mode=external_mode,
            )
            reason_note = self._build_external_reason_note(state.external_collection_summary)
            if reason_note:
                notes.append(reason_note)

        state.internal_context = internal_items
        state.external_context = external_items
        state.used_real_tools = self._used_real_tools(state)
        self._update_evidence_readiness(state)
        state.advance(next_node="researcher", status=TaskStatus.RESEARCHING)

        return AgentResult(
            agent_name=self.name,
            success=True,
            updated_fields=["internal_context", "external_context", "current_node"],
            messages=notes
            + [
                "Collected {0} internal and {1} external evidence items.".format(
                    len(internal_items), len(external_items)
                )
            ],
            next_node="synthesize",
        )

    def _update_evidence_readiness(self, state: RunState) -> None:
        all_items = list(state.internal_context) + list(state.external_context)
        if not all_items:
            state.evidence_readiness = "insufficient"
            state.evidence_gap_reason = "当前没有检索到可用证据。"
            return

        query_intent = infer_query_intent(state.task_card)
        if query_intent != "technical_general":
            state.evidence_readiness = "ready"
            state.evidence_gap_reason = ""
            return

        technical_profile = infer_technical_profile(state.task_card)
        if technical_profile == "generic":
            state.evidence_readiness = "ready"
            state.evidence_gap_reason = ""
            return

        required_terms = self._topic_specific_technical_anchor_terms(state)
        viable_items = [
            item
            for item in all_items
            if item.doc_subtype == "internal.technical"
            and not self._looks_like_cross_domain_technical_noise(state, item)
            and not self._looks_like_missing_domain_anchor_technical_item(state, item)
            and self._matches_topic_specific_technical_anchor(item, required_terms)
        ]
        if viable_items:
            state.evidence_readiness = "ready"
            state.evidence_gap_reason = ""
            return

        profile_labels = {
            "herb": "中药材/药材加工",
            "sludge": "污泥干化",
            "food": "食品加工",
        }
        state.evidence_readiness = "insufficient"
        state.evidence_gap_reason = (
            "当前知识库和外部保留证据中，缺少可直接支撑“{0}”主题的技术主证据。".format(
                profile_labels.get(technical_profile, state.task_card.topic)
            )
        )

    def _topic_specific_technical_anchor_terms(self, state: RunState) -> list[str]:
        compact = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                state.task_card.audience,
                " ".join(state.task_card.keywords),
                " ".join(state.task_card.extra_requirements),
            ]
        ).replace(" ", "")
        if any(term in compact for term in ("中药材", "药材", "饮片", "药材加工", "药材烘干", "中草药")):
            return ["中药材", "药材", "饮片", "药材加工", "药材烘干", "中草药"]
        if any(term in compact for term in ("制药", "药企", "药业", "生物医药")):
            return ["制药", "药企", "药业", "生物医药", "医药"]
        if any(term in compact for term in ("污泥", "污水处理", "污泥干化", "污泥处理")):
            return ["污泥", "污水处理", "污泥干化", "污泥处理", "减量化"]
        if any(term in compact for term in ("食品", "食品加工", "果蔬", "坚果", "农产品", "夏威夷果")):
            return ["食品", "食品加工", "果蔬", "坚果", "农产品", "夏威夷果"]
        return []

    def _matches_topic_specific_technical_anchor(
        self,
        item: EvidenceItem,
        required_terms: list[str],
    ) -> bool:
        if not required_terms:
            return True
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        return any(term in haystack for term in required_terms)

    def _to_evidence_items(self, result: ToolResult) -> List[EvidenceItem]:
        if not result.success:
            raise RuntimeError(
                "Tool '{0}' failed during retrieval: {1}".format(
                    result.tool_name, result.error
                )
            )

        items = result.data.get("items", [])
        return [EvidenceItem.model_validate(item) for item in items]

    def _build_tools(self, enable_real_tools: bool) -> List[BaseTool]:
        use_external_real = enable_real_tools or self.settings.agent_use_real_tools
        tools: List[BaseTool] = [MockInternalKnowledgeTool(), MockExternalSearchTool()]

        if use_external_real and self.settings.chatdoc_ready:
            tools.append(ChatDocKnowledgeBaseSearchTool(settings=self.settings))
        # Local KB is repo-local capability, so prefer it automatically when available.
        if self._local_kb_available():
            tools.append(LocalKnowledgeBaseSearchTool(settings=self.settings))
        if use_external_real and self.settings.tavily_api_key:
            tools.append(TavilyExternalSearchTool(settings=self.settings))

        return tools

    async def _run_internal(
        self,
        queries: List[str],
        query_hints: dict[str, object],
        doc_types: List[str],
    ):
        if "chatdoc_kb_search" in self.tool_map:
            result = await self.get_tool("chatdoc_kb_search").run(
                queries=queries,
                query_hints=query_hints,
                doc_types=doc_types,
            )
            if result.success and result.data.get("items"):
                return result, "", str(result.data.get("mode", "chatdoc"))
        if "local_kb_search" in self.tool_map:
            result = await self.get_tool("local_kb_search").run(
                queries=queries, query_hints=query_hints, doc_types=doc_types
            )
            if result.success:
                return result, "", str(result.data.get("mode", "faiss"))
            if "chatdoc_kb_search" in self.tool_map:
                fallback_chatdoc = await self.get_tool("chatdoc_kb_search").run(
                    queries=queries,
                    query_hints=query_hints,
                    doc_types=doc_types,
                )
                if fallback_chatdoc.success and fallback_chatdoc.data.get("items"):
                    return (
                        fallback_chatdoc,
                        "Local KB retrieval failed, switched to ChatDoc internal retrieval: {0}".format(
                            result.error
                        ),
                        str(fallback_chatdoc.data.get("mode", "chatdoc")),
                    )
            fallback = await self.get_tool("mock_internal_kb").run(queries=queries)
            return (
                fallback,
                "Local KB retrieval failed, downgraded to mock internal tool: {0}".format(
                    result.error
                ),
                "mock_internal",
            )
        return await self.get_tool("mock_internal_kb").run(queries=queries), "", "mock_internal"

    def _build_internal_queries(self, state: RunState) -> List[str]:
        plan = state.content_plan
        assert plan is not None

        query_intent = infer_query_intent(state.task_card)
        if query_intent == "technical_general":
            technical_profile = infer_technical_profile(state.task_card)
            profile_terms = technical_profile_anchor_terms(technical_profile)
            candidates = [
                "{0} 技术创新 核心技术".format(state.task_card.topic),
                "{0} 质量控制 质检 交付 改造方案".format(state.task_card.topic),
                "{0} 技术改造 现场勘察 方案优化".format(state.task_card.topic),
                state.task_card.topic,
            ]
            if profile_terms:
                candidates.append(
                    "{0} {1}".format(state.task_card.topic, " ".join(profile_terms[:3]))
                )
            candidates.extend(plan.retrieval_queries)
            candidates.append(self._build_intent_query(state.task_card.topic, query_intent))
        else:
            candidates = [state.task_card.topic]
            candidates.extend(plan.retrieval_queries)
            candidates.append(self._build_intent_query(state.task_card.topic, query_intent))
        if query_intent == "company_intro":
            candidates.extend(
                [
                    "{0} 品牌简介 公司简介".format(state.task_card.topic),
                    "{0} 企业背景 成立于 主营方向".format(state.task_card.topic),
                    "{0} 产品体系 机组系列 应用场景".format(state.task_card.topic),
                    "{0} 客户案例 客户价值 合作方向".format(state.task_card.topic),
                    "{0} 工程案例 客户案例".format(state.task_card.topic),
                ]
            )
        if query_intent == "technical_general":
            technical_profile = infer_technical_profile(state.task_card)
            profile_terms = technical_profile_anchor_terms(technical_profile)
            candidates.extend(
                [
                    "{0} 低温干化 闭式循环 40~60℃".format(state.task_card.topic),
                    "{0} 应用场景 质量控制 检测 验证".format(state.task_card.topic),
                ]
            )
            if technical_profile == "herb":
                candidates.append("{0} 中药材 药材 饮片 质量检测".format(state.task_card.topic))
                candidates.append("{0} 制药 医药污泥 药企案例 干化".format(state.task_card.topic))
            elif technical_profile == "sludge":
                candidates.append("{0} 污泥 含水率 减量化 全密闭".format(state.task_card.topic))
            elif technical_profile == "food":
                candidates.append("{0} 食品加工 烘干 品质 控湿".format(state.task_card.topic))
            elif profile_terms:
                candidates.append(
                    "{0} {1}".format(state.task_card.topic, " ".join(profile_terms[:3]))
                )

        if state.task_card.keywords:
            candidates.append(
                "{0} {1}".format(state.task_card.topic, " ".join(state.task_card.keywords[:3]))
            )

        deduped: List[str] = []
        seen = set()
        for item in candidates:
            normalized = " ".join(str(item).split()).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        if query_intent == "technical_general":
            return deduped[:6]
        if query_intent == "company_intro":
            return deduped[:6]
        return deduped[:4]

    def _build_query_hints(self, state: RunState) -> dict[str, object]:
        return build_query_hints(state.task_card)

    def _infer_internal_doc_types(self, state: RunState) -> List[str]:
        return infer_internal_doc_types(state.task_card)

    def _build_intent_query(self, topic: str, query_intent: str) -> str:
        intent_terms = intent_terms_for(query_intent)
        if not intent_terms:
            return ""
        return "{0} {1}".format(topic, " ".join(intent_terms[:2])).strip()

    async def _run_external(self, queries: List[str], query_hints: dict[str, object]):
        if "tavily_external_search" in self.tool_map:
            result = await self.get_tool("tavily_external_search").run(
                queries=queries,
                query_hints=query_hints,
            )
            if result.success:
                return result, "", str(result.data.get("query_strategy", "external_real"))
            fallback = await self.get_tool("mock_external_search").run(queries=queries)
            return (
                fallback,
                "Tavily retrieval failed, downgraded to mock external tool: {0}".format(
                    result.error
                ),
                "mock_external",
            )
        return await self.get_tool("mock_external_search").run(queries=queries), "", "mock_external"

    def _used_real_tools(self, state: RunState) -> bool:
        return any(
            mode and mode not in {"none", "mock_internal", "mock_external"}
            for mode in (state.internal_retrieval_mode, state.external_retrieval_mode)
        )

    def _build_external_collection_summary(
        self,
        *,
        result: ToolResult,
        evidence: List[EvidenceItem],
        mode: str,
    ) -> dict[str, object]:
        if mode == "mock_external":
            source_name = evidence[0].source_name if evidence else "Mock External Search"
            return {
                "selected_sources": ["mock_external_search"],
                "source_coverage": ["mock_external_search"] if evidence else [],
                "source_coverage_count": 1 if evidence else 0,
                "source_coverage_details": [
                    {
                        "source_id": "mock_external_search",
                        "source_name": source_name,
                        "source_category": "mock",
                        "selected_domains": [],
                        "coverage_hit": bool(evidence),
                        "matched_items": len(evidence),
                    }
                ],
            }
        return {
            "selected_sources": list(result.data.get("selected_sources", [])),
            "source_coverage": list(result.data.get("source_coverage", [])),
            "source_coverage_count": int(result.data.get("source_coverage_count", 0)),
            "source_coverage_details": list(result.data.get("source_coverage_details", [])),
        }

    def _build_external_reason_note(self, summary: dict[str, object]) -> str:
        details = [
            item
            for item in summary.get("source_coverage_details", [])
            if isinstance(item, dict) and item.get("coverage_hit")
        ]
        if not details:
            return ""

        rendered: list[str] = []
        for item in details[:3]:
            source_id = str(item.get("source_id", "")).strip() or "unknown"
            reason_lines = list(item.get("matched_reason_lines", []))
            if reason_lines:
                rendered.append("{0}: {1}".format(source_id, reason_lines[0]))
                continue
            subtypes = ", ".join(item.get("matched_doc_subtypes", [])) or "-"
            rendered.append("{0}: subtypes={1}".format(source_id, subtypes))
        if not rendered:
            return ""
        return "External subtype rationale: {0}".format(" ; ".join(rendered))

    def _local_kb_available(self) -> bool:
        from pathlib import Path

        kb_dir = Path(self.settings.kb_processed_dir)
        return kb_dir.exists() and any(kb_dir.rglob("*.json"))

    async def _maybe_expand_internal_diversity(
        self,
        state: RunState,
        existing_items: List[EvidenceItem],
        query_hints: dict[str, object],
    ) -> tuple[List[EvidenceItem], str]:
        query_intent = str(query_hints.get("query_intent", "")).strip()
        if not self._should_expand_diversity(state, query_intent, existing_items):
            return existing_items, ""
        if "local_kb_search" not in self.tool_map:
            return existing_items, ""

        diversity_queries = self._build_diversity_queries(state, query_intent)
        diversity_doc_types = self._diversity_doc_types(query_intent)
        if not diversity_queries or not diversity_doc_types:
            return existing_items, ""

        if query_intent == "technical_general":
            target_unique_docs = 5 if infer_technical_profile(state.task_card) == "food" else 4
        elif query_intent == "company_intro":
            target_unique_docs = 5
        else:
            target_unique_docs = 3
        current_unique_docs = self._unique_url_count(existing_items)
        if current_unique_docs >= target_unique_docs:
            return existing_items, ""

        result = await self.get_tool("local_kb_search").run(
            queries=diversity_queries,
            query_hints={
                **query_hints,
                "query_intent": self._diversity_query_intent(query_intent),
                "preferred_doc_types": diversity_doc_types,
                "intent_terms": self._diversity_intent_terms(query_intent),
            },
            doc_types=diversity_doc_types,
            top_k=4,
            max_unique_docs=target_unique_docs - current_unique_docs,
            exclude_urls=sorted(
                {self._item_url(item) for item in existing_items if self._item_url(item)}
            ),
        )
        if not result.success:
            return existing_items, ""

        diversity_items, _ = self._filter_evidence_items(
            state=state,
            items=self._to_evidence_items(result),
            channel_name="internal",
        )
        if query_intent == "company_intro":
            diversity_items = self._prefer_company_intro_diversity_items(diversity_items)
        merged_items = self._merge_unique_internal_items(
            existing_items,
            diversity_items,
            target_unique_docs=target_unique_docs,
        )
        if query_intent == "company_intro" and not self._has_company_intro_case_item(merged_items):
            case_result = await self.get_tool("local_kb_search").run(
                queries=self._dedupe_queries(
                    [
                        "{0} 客户案例 项目案例 工程案例".format(state.task_card.topic),
                        "{0} 客户价值 合作案例".format(state.task_card.topic),
                    ]
                ),
                query_hints={
                    **query_hints,
                    "query_intent": "company_case",
                    "intent_terms": ["客户案例", "项目案例", "工程案例", "客户价值"],
                },
                doc_types=["internal", "about.organization", "about"],
                top_k=4,
                max_unique_docs=max(1, target_unique_docs - self._unique_url_count(merged_items)),
                exclude_urls=sorted(
                    {self._item_url(item) for item in merged_items if self._item_url(item)}
                ),
            )
            if case_result.success:
                case_items, _ = self._filter_evidence_items(
                    state=state,
                    items=self._to_evidence_items(case_result),
                    channel_name="internal",
                )
                merged_items = self._merge_unique_internal_items(
                    merged_items,
                    self._prefer_company_intro_diversity_items(case_items),
                    target_unique_docs=target_unique_docs,
                )
        if query_intent == "company_intro":
            merged_items = self._prefer_company_intro_diversity_items(merged_items)

        if self._unique_url_count(merged_items) <= self._unique_url_count(existing_items):
            return existing_items, ""

        return (
            merged_items,
            "Internal diversity expansion added {0} new unique documents via adjacent subtype recall.".format(
                self._unique_url_count(merged_items) - self._unique_url_count(existing_items)
            ),
        )

    def _prefer_company_intro_diversity_items(
        self,
        items: List[EvidenceItem],
    ) -> List[EvidenceItem]:
        def rank(item: EvidenceItem) -> tuple[int, float]:
            url = self._item_url(item).lower()
            title = item.title
            score = float(item.score)
            if any(token in url for token in ["/pages_7/", "kb://pages-7"]):
                return (0, -score)
            if any(token in url for token in ["/cases_21/", "kb://cases-21"]):
                return (1, -score)
            if any(
                token in url
                for token in [
                    "/pages_2/",
                    "/pages_17/",
                    "/pages_33/",
                    "/pages_34/",
                    "kb://pages-2",
                    "kb://pages-17",
                    "kb://pages-33",
                    "kb://pages-34",
                ]
            ):
                return (2, -score)
            if "/photoes_10/" in url or "/pages_16/" in url:
                return (4, -score)
            if any(token in title for token in ["荣誉", "证书", "流程图"]):
                return (4, -score)
            return (3, -score)

        return sorted(items, key=rank)

    def _should_expand_diversity(
        self,
        state: RunState,
        query_intent: str,
        existing_items: List[EvidenceItem],
    ) -> bool:
        expandable_intents = {
            "policy_standard",
            "policy_notice",
            "policy_bid",
            "policy_guide",
            "event_forum",
            "event_annual_meeting",
            "technical_general",
            "company_intro",
        }
        if query_intent == "company_intro":
            threshold = 5
        elif query_intent == "technical_general":
            threshold = 5 if infer_technical_profile(state.task_card) == "food" else 4
        else:
            threshold = 3
        return query_intent in expandable_intents and self._unique_url_count(existing_items) < threshold

    def _build_diversity_queries(self, state: RunState, query_intent: str) -> List[str]:
        topic = state.task_card.topic
        keywords = [keyword for keyword in state.task_card.keywords if keyword]
        keyword_anchor = keywords[0].strip() if keywords else topic
        broad_anchor = keyword_anchor or topic

        if query_intent == "policy_standard":
            return self._dedupe_queries(
                [
                    "{0} 安装 维修 存储 运输 规程".format(topic),
                    "{0} 作业要求 人员资质 安全操作".format(broad_anchor),
                    "{0} 仓储 装卸 检修 验收".format(broad_anchor),
                ]
            )
        if query_intent == "policy_notice":
            return self._dedupe_queries(
                [
                    "{0} 通知 公告 申报".format(topic),
                    "{0} 指南 实施方案".format(broad_anchor),
                    "{0} 标准 规范".format(broad_anchor),
                ]
            )
        if query_intent == "policy_bid":
            return self._dedupe_queries(
                [
                    "{0} 招标 采购 中标".format(topic),
                    "{0} 通知 公告".format(broad_anchor),
                    "{0} 指南 实施方案".format(broad_anchor),
                ]
            )
        if query_intent == "policy_guide":
            return self._dedupe_queries(
                [
                    "{0} 指南 实施方案 路线图".format(topic),
                    "{0} 标准 规范".format(broad_anchor),
                    "{0} 通知 公告".format(broad_anchor),
                ]
            )
        if query_intent == "event_forum":
            return self._dedupe_queries(
                [
                    "{0} 论坛 交流会".format(topic),
                    "{0} 年会 大会".format(broad_anchor),
                ]
            )
        if query_intent == "event_annual_meeting":
            return self._dedupe_queries(
                [
                    "{0} 年会 大会".format(topic),
                    "{0} 论坛 交流会".format(broad_anchor),
                ]
            )
        if query_intent == "technical_general":
            queries = [
                "{0} 质量控制 质检 交付 改造方案".format(topic),
                "{0} 技术改造 现场勘察 方案优化".format(broad_anchor),
                "{0} 应用场景 质量控制 检测 验证".format(broad_anchor),
                "{0} 技术创新 核心技术".format(broad_anchor),
            ]
            if infer_technical_profile(state.task_card) == "food":
                queries.extend(
                    [
                        "{0} 发货 交付 质检 工艺标准".format(topic),
                        "{0} 全密闭 冷凝水 尾气处理 运行监测".format(topic),
                    ]
                )
            return self._dedupe_queries(queries)
        if query_intent == "company_intro":
            return self._dedupe_queries(
                [
                    "{0} 产品体系 机组系列 应用场景".format(topic),
                    "{0} 客户案例 项目案例 客户价值".format(topic),
                    "{0} 企业优势 合作方向".format(topic),
                ]
            )
        return []

    def _diversity_doc_types(self, query_intent: str) -> List[str]:
        mapping = {
            "policy_standard": [
                "policy.standard",
                "policy.guide",
                "policy.notice",
                "policy",
                "news",
            ],
            "policy_notice": [
                "policy.notice",
                "policy.guide",
                "policy.standard",
                "policy",
                "news",
            ],
            "policy_bid": [
                "policy.bid",
                "policy.notice",
                "policy.guide",
                "policy",
                "news",
            ],
            "policy_guide": [
                "policy.guide",
                "policy.standard",
                "policy.notice",
                "policy",
                "news",
            ],
            "event_forum": ["event.forum", "event.annual_meeting", "event", "news"],
            "event_annual_meeting": ["event.annual_meeting", "event.forum", "event", "news"],
            "technical_general": [
                "internal.technical",
                "internal",
            ],
            "company_intro": [
                "about.organization",
                "internal",
                "member.service",
                "about",
            ],
        }
        return mapping.get(query_intent, [])

    def _diversity_intent_terms(self, query_intent: str) -> List[str]:
        mapping = {
            "policy_standard": ["标准", "规程", "技术要求", "安装", "维修", "存储", "运输"],
            "policy_notice": ["通知", "公告", "申报", "指南", "标准"],
            "policy_bid": ["招标", "采购", "中标", "通知", "指南"],
            "policy_guide": ["指南", "实施方案", "路线图", "标准", "通知"],
            "event_forum": ["论坛", "交流会", "年会"],
            "event_annual_meeting": ["年会", "大会", "论坛"],
            "technical_general": ["质检", "交付", "改造方案", "现场勘察", "方案优化", "技术创新"],
            "company_intro": ["产品体系", "机组系列", "应用场景", "客户案例", "客户价值", "合作方向"],
        }
        return mapping.get(query_intent, [])

    def _diversity_query_intent(self, query_intent: str) -> str:
        if query_intent.startswith("policy_"):
            return "policy_general"
        if query_intent.startswith("event_"):
            return "event_general"
        if query_intent == "technical_general":
            return "technical_general"
        return query_intent

    def _merge_unique_internal_items(
        self,
        primary_items: List[EvidenceItem],
        supplemental_items: List[EvidenceItem],
        target_unique_docs: int = 3,
    ) -> List[EvidenceItem]:
        merged: List[EvidenceItem] = []
        seen_urls = set()
        existing_ids = set()
        for item in primary_items:
            url = self._item_url(item)
            if url and url in seen_urls:
                continue
            merged.append(item)
            if url:
                seen_urls.add(url)
            existing_ids.add(item.item_id)
        added = 0

        for item in supplemental_items:
            url = self._item_url(item)
            if not url or url in seen_urls:
                continue
            next_id = item.item_id
            while next_id in existing_ids:
                added += 1
                next_id = "{0}-diversity-{1}".format(item.item_id, added)
            merged.append(item.model_copy(update={"item_id": next_id}))
            seen_urls.add(url)
            existing_ids.add(next_id)
            if len(seen_urls) >= target_unique_docs:
                break

        return merged

    async def _maybe_expand_external_diversity(
        self,
        state: RunState,
        existing_items: List[EvidenceItem],
        query_hints: dict[str, object],
    ) -> tuple[List[EvidenceItem], str]:
        query_intent = str(query_hints.get("query_intent", "")).strip()
        if query_intent not in {"policy_general", "technical_general"}:
            return existing_items, ""
        if "tavily_external_search" not in self.tool_map:
            return existing_items, ""
        if query_intent == "policy_general":
            if self._has_policy_general_response_and_value_support(existing_items):
                return existing_items, ""
            diversity_queries = self._build_external_diversity_queries(state)
            if not diversity_queries:
                return existing_items, ""

            result = await self.get_tool("tavily_external_search").run(
                queries=diversity_queries,
                query_hints={
                    **query_hints,
                    "intent_terms": ["答记者问", "解读之二", "绿色转型", "应用价值", "下一步"],
                },
                max_results=5,
            )
            if not result.success:
                return existing_items, ""

            diversity_items, _ = self._filter_evidence_items(
                state=state,
                items=self._to_evidence_items(result),
                channel_name="external",
            )
            diversity_items = [
                item
                for item in diversity_items
                if self._looks_like_policy_general_response_support(item)
                or self._looks_like_policy_general_value_interpretation(item)
            ]
            merged_items = self._merge_unique_external_items(existing_items, diversity_items)
            if self._unique_url_count(merged_items) <= self._unique_url_count(existing_items):
                return existing_items, ""
            return merged_items, "External diversity expansion added policy response/value interpretation evidence."

        if self._has_technical_backbone_page(existing_items):
            return existing_items, ""
        diversity_queries = self._build_external_technical_backbone_queries(state)
        if not diversity_queries:
            return existing_items, ""
        result = await self.get_tool("tavily_external_search").run(
            queries=diversity_queries,
            query_hints={
                **query_hints,
                "intent_terms": ["技术创新", "核心技术", "极干空气", "闭式循环", "热回收"],
            },
            max_results=5,
        )
        if not result.success:
            return existing_items, ""
        diversity_items, _ = self._filter_evidence_items(
            state=state,
            items=self._to_evidence_items(result),
            channel_name="external",
        )
        diversity_items = [item for item in diversity_items if self._looks_like_technical_backbone_page(item)]
        merged_items = self._merge_unique_external_items(existing_items, diversity_items)
        if self._unique_url_count(merged_items) <= self._unique_url_count(existing_items):
            return existing_items, ""
        return merged_items, "External diversity expansion added technical backbone evidence."

    def _build_external_diversity_queries(self, state: RunState) -> List[str]:
        topic = state.task_card.topic.strip()
        candidates = [
            "国家发展改革委 推动热泵行业高质量发展行动方案 答记者问",
            "推动热泵行业高质量发展行动方案 答记者问",
            "推动热泵行业高质量发展行动方案 解读之二",
            "国家发展改革委 推动热泵行业高质量发展行动方案 解读之二",
            "{0} 解读之二 绿色转型".format(topic or "热泵行业政策动态"),
        ]
        return self._dedupe_queries(candidates)

    def _build_external_technical_backbone_queries(self, state: RunState) -> List[str]:
        topic = state.task_card.topic.strip()
        return self._dedupe_queries(
            [
                "{0} 技术创新 核心技术".format(topic or "低温除湿干化"),
                "广东吉康 {0} 技术创新".format(topic or "低温除湿干化"),
                "广东吉康 低温干化 技术创新 闭式循环 热回收",
            ]
        )

    def _has_policy_general_response_and_value_support(
        self, items: List[EvidenceItem]
    ) -> bool:
        has_response = any(self._looks_like_policy_general_response_support(item) for item in items)
        has_value = any(self._looks_like_policy_general_value_interpretation(item) for item in items)
        return has_response and has_value

    def _has_technical_backbone_page(self, items: List[EvidenceItem]) -> bool:
        return any(self._looks_like_technical_backbone_page(item) for item in items)

    def _looks_like_technical_backbone_page(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        url = self._item_url(item).lower()
        if item.source_id != "gdjikang_technical":
            return False
        return any(
            marker in haystack or marker in url
            for marker in ["技术创新", "极干空气", "闭式循环", "热回收", "/pages_14/", "kb://pages-14"]
        )

    def _looks_like_policy_general_response_support(
        self, item: EvidenceItem
    ) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        if item.source_id != "ndrc_policy":
            return False
        return "答记者问" in haystack or (
            "有关负责同志就" in haystack and "行动方案" in haystack
        )

    def _looks_like_policy_general_value_interpretation(
        self, item: EvidenceItem
    ) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        return item.source_id == "ndrc_policy" and (
            "解读之二" in haystack
            or (
                "解读" in haystack
                and any(term in haystack for term in ["绿色转型", "应用价值", "下一步"])
            )
        )

    def _merge_unique_external_items(
        self,
        primary_items: List[EvidenceItem],
        supplemental_items: List[EvidenceItem],
    ) -> List[EvidenceItem]:
        merged = list(primary_items)
        seen_urls = {self._item_url(item) for item in primary_items if self._item_url(item)}
        existing_ids = {item.item_id for item in primary_items}
        added = 0
        for item in supplemental_items:
            url = self._item_url(item)
            if not url or url in seen_urls:
                continue
            next_id = item.item_id
            while next_id in existing_ids:
                added += 1
                next_id = "{0}-external-diversity-{1}".format(item.item_id, added)
            merged.append(item.model_copy(update={"item_id": next_id}))
            seen_urls.add(url)
            existing_ids.add(next_id)
        return merged

    def _unique_url_count(self, items: List[EvidenceItem]) -> int:
        return len({self._item_url(item) for item in items if self._item_url(item)})

    def _item_url(self, item: EvidenceItem) -> str:
        return str(item.url).strip()

    def _dedupe_queries(self, queries: List[str]) -> List[str]:
        deduped: List[str] = []
        seen = set()
        for query in queries:
            normalized = " ".join(str(query).split()).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        return deduped[:6]

    def _filter_evidence_items(
        self,
        *,
        state: RunState,
        items: List[EvidenceItem],
        channel_name: str,
    ) -> tuple[List[EvidenceItem], str]:
        query_intent = infer_query_intent(state.task_card)
        task_type = infer_task_type(state.task_card)
        kept: List[EvidenceItem] = []
        removed_reasons: List[str] = []

        for item in items:
            reason = self._evidence_exclusion_reason(
                state=state,
                item=item,
                query_intent=query_intent,
                task_type=task_type,
            )
            if reason:
                removed_reasons.append(reason)
                continue
            kept.append(item)

        if query_intent.startswith("policy_"):
            kept.sort(
                key=lambda item: (
                    item.doc_subtype.startswith("event."),
                    self._looks_like_search_or_aggregate(item),
                    self._looks_like_generic_pdf_index(item),
                )
            )
        elif query_intent == "technical_general":
            kept.sort(
                key=lambda item: (
                    not self._is_preferred_technical_item(item),
                    item.doc_subtype.startswith("event."),
                    item.source_category == "policy" and item.doc_subtype != "policy.guide",
                    self._looks_like_search_or_aggregate(item),
                    self._looks_like_generic_pdf_index(item),
                )
            )

        if not removed_reasons:
            return kept, ""
        return (
            kept,
            "{0} evidence filtered out {1} low-confidence items.".format(
                channel_name.capitalize(),
                len(removed_reasons),
            ),
        )

    def _evidence_exclusion_reason(
        self,
        *,
        state: RunState,
        item: EvidenceItem,
        query_intent: str,
        task_type: str,
    ) -> str:
        if self._looks_like_search_or_aggregate(item):
            return "search_or_aggregate"
        if self._looks_like_generic_pdf_index(item):
            return "generic_pdf_index"
        if (
            query_intent.startswith("policy_")
            and self._looks_like_policy_noise_event(item)
            and not (
                query_intent == "policy_standard"
                and item.doc_subtype == "policy.standard"
                and self._has_standard_background_signal(item)
            )
        ):
            return "policy_noise_event"
        if (
            query_intent == "policy_standard"
            and self._looks_like_non_current_standard(item)
            and not self._has_standard_background_signal(item)
        ):
            return "non_current_standard"
        if (
            (not query_intent.startswith("policy_") or self._is_technical_like_task(state))
            and item.source_category == "policy"
            and not self._matches_task_topic(state, item)
        ):
            return "weak_policy_overlap"
        if (
            (not query_intent.startswith("policy_") or self._is_technical_like_task(state))
            and (
                self._looks_like_unverified_future_plan(item)
                or self._looks_like_planning_range_document(item)
            )
        ):
            return "future_plan_like"
        if self._is_technical_like_task(state):
            if self._looks_like_environment_or_project_doc(item) and not self._has_technical_signal(item):
                return "weak_technical_doc"
            if self._looks_like_cross_domain_technical_noise(state, item):
                return "cross_domain_technical_noise"
            if infer_technical_profile(state.task_card) == "food":
                if (
                    item.source_id == "news_cn_industry"
                    and item.source_type.value == "external"
                    and not any(
                        term in " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
                        for term in [
                            "质检",
                            "交付",
                            "工艺",
                            "参数",
                            "闭式循环",
                            "热回收",
                            "案例",
                            "项目",
                        ]
                    )
                ):
                    return "food_industry_news_noise"
            if self._looks_like_missing_domain_anchor_technical_item(state, item):
                return "missing_domain_anchor"
            if (
                item.source_type.value == "external"
                and not self._matches_generic_technical_external_focus(state, item)
            ):
                return "generic_technical_external_mismatch"
            if item.doc_subtype.startswith("event."):
                return "technical_event_noise"
            if item.source_category == "policy" and item.doc_subtype not in {"policy.guide"}:
                return "technical_policy_noise"
        if query_intent == "company_case":
            if self._looks_like_company_case_support_page(item):
                return "company_case_support_page"
        if query_intent in {
            "company_intro",
            "company_capability",
            "company_service",
            "company_advantage",
            "company_technology",
        }:
            if self._looks_like_company_intro_noise(item):
                return "company_intro_noise"
        if (
            query_intent == "policy_standard"
            and self._looks_like_standard_topic_scope_mismatch(item)
        ):
            return "standard_topic_scope_mismatch"
        if query_intent == "policy_standard" and self._looks_like_standard_topic_policy_noise(item):
            return "standard_topic_policy_noise"
        return ""

    def _matches_task_topic(self, state: RunState, item: EvidenceItem) -> bool:
        haystack = " ".join(
            [item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)]
        ).lower()
        topic_terms = list(state.task_card.keywords)
        if not topic_terms:
            topic_terms = re.split(r"[、，,：:\s和的在]", state.task_card.topic)
        filtered_terms = [
            term.strip().lower()
            for term in topic_terms
            if len(term.strip()) >= 2 and term not in {"技术", "应用", "解读", "行业", "政策", "动态"}
        ]
        return any(term in haystack for term in filtered_terms)

    def _looks_like_search_or_aggregate(self, item: EvidenceItem) -> bool:
        title = item.title.lower()
        url = item.url.lower()
        if any(keyword in title for keyword in ["搜索结果", "检索结果", "站内搜索", "标准信息公共服务平台"]):
            return True
        return any(keyword in url for keyword in ["search?", "/search/", "search=", "/list", "/index"])

    def _looks_like_generic_pdf_index(self, item: EvidenceItem) -> bool:
        title = item.title.strip()
        if not title.lower().startswith("[pdf]"):
            return False
        return bool(re.fullmatch(r"\[PDF\]\s*.+\d{4}\s*年\d{1,2}\s*月", title, flags=re.IGNORECASE))

    def _looks_like_unverified_future_plan(self, item: EvidenceItem) -> bool:
        if item.source_category != "policy":
            return False
        if item.published_at:
            return False
        match = re.search(r"(20\d{2})\s*[—\-至]\s*(20\d{2})", item.title)
        if not match:
            return False
        start_year = int(match.group(1))
        current_year = datetime.now().year
        return start_year >= current_year

    def _looks_like_planning_range_document(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt])
        if not re.search(r"(20\d{2})\s*[—\-至]\s*(20\d{2})", haystack):
            return False
        return any(term in haystack for term in ["方案", "规划", "行动计划", "实施方案", "路线图"])

    def _looks_like_non_current_standard(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.url])
        if any(term in haystack for term in ["启动编制", "启动会", "征求意见", "解释说明", "指导目录", "目录"]):
            return True
        date_candidates = re.findall(r"20\d{2}-\d{2}-\d{2}", haystack)
        if date_candidates:
            today = datetime.now().date()
            for token in date_candidates:
                try:
                    if datetime.strptime(token, "%Y-%m-%d").date() > today:
                        return True
                except ValueError:
                    continue
        return False

    def _has_standard_background_signal(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        if item.doc_subtype != "policy.standard":
            return False
        if not any(term in haystack for term in ["标准", "规程", "规范", "技术要求"]):
            return False
        return any(
            term in haystack
            for term in [
                "适用范围",
                "人员资质",
                "安全操作",
                "维修安全",
                "存储安全",
                "运输安全",
                "详细讨论",
                "编制启动会",
                "启动编制",
            ]
        )

    def _looks_like_policy_noise_event(self, item: EvidenceItem) -> bool:
        haystack = " ".join(
            [item.title, item.summary, item.excerpt, " ".join(item.tags)]
        )
        if item.doc_subtype.startswith("event."):
            return True
        return any(
            keyword in haystack
            for keyword in ["大讲堂", "培训", "论坛", "年会", "交流会", "启动会", "结业", "宣讲活动"]
        )

    def _is_technical_like_task(self, state: RunState) -> bool:
        query_intent = infer_query_intent(state.task_card)
        if query_intent.startswith("policy_") or query_intent.startswith("company_"):
            return False
        merged = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                " ".join(state.task_card.keywords),
            ]
        )
        return any(
            keyword in merged
            for keyword in ["技术", "工艺", "应用", "参数", "设备选型", "干化", "除湿", "热泵", "烘干"]
        )

    def _is_preferred_technical_item(self, item: EvidenceItem) -> bool:
        if item.doc_subtype == "internal.technical":
            url = self._item_url(item).lower()
            haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
            if item.source_id == "gdjikang_technical" and any(
                marker in haystack or marker in url
                for marker in ["技术创新", "极干空气", "闭式循环", "热回收", "/pages_14/", "kb://pages-14"]
            ):
                return True
            return True
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        if item.source_category == "internal" and self._has_technical_signal(item):
            return True
        return any(
            term in haystack
            for term in ["低温除湿", "低温干化", "除湿热泵", "热回收系统", "湿度梯度控制", "工艺参数"]
        )

    def _looks_like_company_case_support_page(self, item: EvidenceItem) -> bool:
        url = str(item.url).lower()
        title = str(item.title)
        if "/cases_21/" in url:
            return False
        if any(token in url for token in ["/pages_16/", "/pages_15/", "/pages_31/"]):
            return True
        if "流程图" in title and "案例" not in title:
            return True
        return False

    def _looks_like_company_intro_noise(self, item: EvidenceItem) -> bool:
        url = str(item.url).lower()
        title = str(item.title)
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])

        if any(token in url for token in ["/cases_21/", "kb://cases-21"]):
            return False
        if url.startswith("kb://"):
            if any(term in title for term in ["荣誉", "证书", "流程图"]) and "案例" not in title:
                return True
            if any(
                term in haystack
                for term in ["协会简介", "委员会简介", "会员名单", "秘书处", "分会介绍"]
            ):
                return True
            return False
        if any(
            token in url
            for token in [
                "kb://pages-7",
                "kb://pages-2",
                "kb://pages-17",
                "kb://pages-33",
                "kb://pages-34",
            ]
        ):
            return False
        if any(
            token in url
            for token in [
                "/pages_7/",
                "/pages_2/",
                "/pages_17/",
                "/pages_33/",
                "/pages_34/",
                "kb://pages-7",
                "kb://pages-2",
                "kb://pages-17",
                "kb://pages-33",
                "kb://pages-34",
            ]
        ):
            return False
        if "广东吉康" in haystack or "吉康环境" in haystack or "gdjikang.com" in url:
            if any(token in url for token in ["/photoes_10/", "/pages_16/", "/pages_15/", "/pages_31/"]):
                return True
            if any(term in title for term in ["荣誉", "证书", "流程图"]) and "案例" not in title:
                return True
            return False

        if any(term in haystack for term in ["协会简介", "委员会简介", "会员名单", "秘书处", "分会介绍"]):
            return True
        if any(
            term in haystack
            for term in [
                "中国热泵行业年会",
                "启动会",
                "论坛",
                "交流会",
                "培训班",
                "宣讲活动",
            ]
        ):
            return True
        return True

    def _has_company_intro_case_item(self, items: List[EvidenceItem]) -> bool:
        for item in items:
            url = self._item_url(item).lower()
            if item.doc_subtype == "internal.case_collection":
                return True
            if any(token in url for token in ["/cases_21/", "kb://cases-21"]):
                return True
        return False

    def _looks_like_environment_or_project_doc(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt])
        return any(term in haystack for term in ["环境影响报告", "项目报告表", "可行性研究报告", "备案信息"])

    def _has_technical_signal(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        return any(
            term in haystack
            for term in [
                "工艺",
                "参数",
                "温度",
                "湿度",
                "能耗",
                "含水率",
                "干化",
                "除湿",
                "热泵",
                "模块",
                "控制",
                "监测",
                "案例",
                "实测",
                "曲线",
            ]
        )

    def _looks_like_cross_domain_technical_noise(
        self,
        state: RunState,
        item: EvidenceItem,
    ) -> bool:
        haystack = " ".join(
            [item.title, item.summary, item.excerpt, " ".join(item.tags)]
        )
        technical_profile = infer_technical_profile(state.task_card)
        if technical_profile == "herb":
            if any(
                term in haystack
                for term in ["粮食", "粮机", "喷涂生产", "车间烟尘处理", "发酵设备", "夏威夷果", "食品加工"]
            ):
                return True
            if any(term in haystack for term in ["烘干"]) and not any(
                term in haystack for term in ["中药材", "药材", "饮片", "制药", "药业", "医药", "除湿", "干化"]
            ):
                return True
        if technical_profile == "sludge":
            if any(term in haystack for term in ["中药材", "药材", "饮片", "夏威夷果", "食品加工", "粮机装备"]):
                return True
        if technical_profile == "food":
            url = self._item_url(item).lower()
            if item.source_id == "gdjikang_technical" and any(
                term in haystack
                for term in [
                    "食品",
                    "食品加工",
                    "果蔬",
                    "坚果",
                    "夏威夷果",
                    "烘干",
                    "质检",
                    "交付",
                    "现场勘察",
                    "方案优化",
                    "发货",
                ]
            ):
                return False
            if item.source_id == "gdjikang_technical" and any(
                term in haystack
                for term in [
                    "全密闭",
                    "无气体泄露",
                    "尾气处理",
                    "冷凝水",
                    "排放",
                    "监测",
                    "安装调试",
                    "工艺标准",
                ]
            ):
                return False
            if any(term in haystack for term in ["中药材", "药材", "饮片", "污泥", "污水处理厂"]):
                return True
            if item.source_id == "gdjikang_technical" and any(
                marker in haystack or marker in url
                for marker in [
                    "技术创新",
                    "极干空气",
                    "闭式循环",
                    "热回收",
                    "/pages_14/",
                    "kb://pages-14",
                ]
            ):
                return False
            if item.source_type.value == "external":
                if not any(
                    term in haystack
                    for term in [
                        "食品",
                        "食品加工",
                        "果蔬",
                        "坚果",
                        "夏威夷果",
                        "烘干",
                        "品质",
                        "交付",
                        "质检",
                        "改造方案",
                        "技术创新",
                        "极干空气",
                        "闭式循环",
                        "热回收",
                    ]
                ):
                    return True
                if any(
                    term in haystack
                    for term in [
                        "酶工程",
                        "舌尖健康",
                        "石头科技",
                        "第三种烘干技术",
                        "洗烘",
                        "家电",
                    ]
                ):
                    return True
        return False

    def _looks_like_missing_domain_anchor_technical_item(
        self,
        state: RunState,
        item: EvidenceItem,
    ) -> bool:
        technical_profile = infer_technical_profile(state.task_card)
        if technical_profile == "generic":
            return False
        haystack = " ".join(
            [item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)]
        )
        if any(
            term in haystack
            for term in [
                "40~60",
                "极干空气",
                "闭式循环",
                "高温热源",
                "除湿冷源",
                "全密闭",
                "冷凝水",
                "尾气处理",
            ]
        ):
            return False
        anchor_mapping = {
            "herb": ["中药材", "药材", "饮片", "药材加工", "药材烘干", "制药", "药业", "医药"],
            "sludge": ["污泥", "污泥干化", "污水处理厂", "污水处理", "减量化"],
            "food": ["食品", "食品加工", "果蔬", "坚果", "烘干"],
        }
        anchor_terms = anchor_mapping.get(technical_profile, [])
        if technical_profile == "food" and item.source_id == "gdjikang_technical":
            implementation_support_terms = [
                "质检",
                "交付",
                "现场勘察",
                "方案优化",
                "发货",
                "安装调试",
                "工艺标准",
                "全密闭",
                "无气体泄露",
                "尾气处理",
                "冷凝水",
                "排放",
                "监测",
            ]
            if any(term in haystack for term in implementation_support_terms):
                return False
        return bool(anchor_terms) and not any(term in haystack for term in anchor_terms)

    def _matches_generic_technical_external_focus(
        self,
        state: RunState,
        item: EvidenceItem,
    ) -> bool:
        technical_profile = infer_technical_profile(state.task_card)
        if technical_profile != "generic":
            return True
        haystack = " ".join(
            [item.title, item.summary, item.excerpt, " ".join(item.tags)]
        )
        direct_terms = [
            "低温干化",
            "低温除湿",
            "除湿热泵",
            "热泵",
            "干化",
            "烘干",
            "闭式循环",
            "除湿冷源",
            "高温热源",
            "冷凝水",
            "全密闭",
            "污泥",
            "食品加工",
            "果蔬",
            "坚果",
            "改造方案",
        ]
        if not any(term in haystack for term in direct_terms):
            return False
        blocked_terms = [
            "科大讯飞",
            "ai+",
            "共探ai",
            "技术交流",
            "校企联动",
            "课题组",
            "签约",
            "调研",
        ]
        return not any(term in haystack.lower() for term in blocked_terms)

    def _looks_like_standard_topic_policy_noise(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        if any(term in haystack for term in ["零碳工厂", "绿色低碳转型", "产业指导目录", "行动方案"]):
            return not any(
                term in haystack
                for term in [
                    "标准",
                    "规程",
                    "规范",
                    "技术要求",
                    "安装",
                    "维修",
                    "存储",
                    "运输",
                    "仓储",
                    "装卸",
                    "吊装",
                    "检修",
                ]
            )
        return False

    def _looks_like_standard_topic_scope_mismatch(self, item: EvidenceItem) -> bool:
        if item.doc_subtype not in {"policy.guide", "policy.notice"}:
            return False
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        if "热泵" not in haystack:
            return False
        if any(
            term in haystack
            for term in [
                "标准",
                "规程",
                "规范",
                "技术要求",
                "安装",
                "维修",
                "存储",
                "运输",
                "仓储",
                "装卸",
                "吊装",
                "检修",
                "保养",
                "验收",
                "安全操作",
                "人员资质",
            ]
        ):
            return False
        return any(
            term in haystack
            for term in [
                "零碳工厂",
                "绿色低碳",
                "高质量发展",
                "产业园区",
                "行动方案",
                "推广应用",
                "综合供能站",
            ]
        )
