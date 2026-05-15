"""Ask pipeline that handles standard Q&A before article workflows."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.agents.query_intent import build_query_hints
from app.schemas.conversation import (
    ConversationIntent,
    ConversationIntentType,
    DirectAnswer,
    DirectAnswerEvidence,
    DirectToolParams,
    SessionState,
)
from app.schemas.evidence import EvidenceItem
from app.schemas.task_card import TaskCard
from app.tools.base import BaseTool, ToolResult


class AskPipelineResult(BaseModel):
    """Structured result returned by the ask pipeline."""

    task_card: TaskCard = Field(..., description="Resolved ask task card.")
    direct_tool_params: DirectToolParams = Field(..., description="Underlying retrieval call.")
    evidence: List[EvidenceItem] = Field(default_factory=list, description="Retrieved evidence.")
    direct_answer: DirectAnswer = Field(..., description="Rendered answer with citations.")


class AskPipeline:
    """Minimal ask pipeline with a first-class ask.standard path."""

    FACET_EVIDENCE_ROLE_PREFIXES: Dict[str, Dict[str, str]] = {
        "core_requirements": {
            "policy.standard": "作为主标准文本，",
            "policy.guide": "配套指南进一步细化了要求口径，",
            "policy.notice": "相关通知补充了执行要求，",
        },
        "implementation_impact": {
            "policy.standard": "标准原文提供了实施影响判断的基线，",
            "policy.guide": "配套指南把实施影响进一步落到应用方向，",
            "policy.notice": "相关通知体现了近期推进节奏和配套要求，",
        },
        "scope": {
            "policy.standard": "标准原文界定了主要适用边界，",
            "policy.notice": "相关通知补充了适用对象和推进范围，",
        },
        "background": {
            "policy.standard": "从标准本身看，启动编制的直接背景是，",
            "policy.guide": "配套指南反映了政策牵引方向，",
            "policy.notice": "相关通知体现了出台背景和推进动因，",
        },
        "recommendations": {
            "policy.notice": "优先可执行的准备动作，更多体现在近期通知里，",
            "policy.guide": "中期落地路径，更多由配套指南来展开，",
            "policy.standard": "而具体执行边界，仍要回到标准原文，",
        },
        "overview": {
            "policy.standard": "标准原文给出核心锚点，",
            "policy.guide": "配套指南补充了解读方向，",
            "policy.notice": "相关通知补充了推进信号，",
        },
    }

    POLICY_LIKE_TERMS = (
        "通知",
        "公告",
        "指南",
        "实施方案",
        "行动方案",
        "意见",
        "办法",
        "标准",
        "规范",
        "规程",
        "技术要求",
        "细则",
        "解读",
        "发布",
        "印发",
        "编制",
        "启动",
    )
    EVENT_LIKE_TERMS = (
        "论坛",
        "年会",
        "大讲堂",
        "活动",
        "大会",
        "峰会",
        "成功召开",
        "采购节",
        "培训",
        "研讨会",
        "交流会",
    )
    FACET_DOC_TYPES: Dict[str, List[str]] = {
        "core_requirements": ["policy.standard", "policy.guide", "policy", "news"],
        "implementation_impact": ["policy.guide", "policy.notice", "policy.standard", "policy"],
        "scope": ["policy.standard", "policy", "news"],
        "background": ["policy.standard", "news", "policy"],
        "recommendations": ["policy.notice", "policy.guide", "policy.standard", "policy"],
        "overview": ["policy.standard", "policy.guide", "policy.notice", "policy"],
    }
    FACET_TERMS: Dict[str, List[str]] = {
        "core_requirements": ["核心要求", "关键要求", "技术要求"],
        "implementation_impact": ["实施影响", "落地影响", "行业影响"],
        "scope": ["适用范围", "适用对象", "应用场景"],
        "background": ["制定背景", "启动背景", "编制背景"],
        "recommendations": ["落地建议", "准备动作", "后续关注"],
        "overview": ["标准解读", "关键内容", "关注重点"],
    }
    FACET_LABELS: Dict[str, str] = {
        "core_requirements": "核心要求",
        "implementation_impact": "实施影响",
        "scope": "适用范围",
        "background": "制定背景",
        "recommendations": "落地建议",
        "overview": "标准解读",
    }
    FOLLOW_UP_ADJACENT_TERMS: Dict[str, List[str]] = {
        "core_requirements": ["指南", "实施方案"],
        "implementation_impact": ["指南", "通知", "实施方案"],
        "scope": ["通知", "适用对象"],
        "background": ["通知", "启动", "编制"],
        "recommendations": ["通知", "指南", "实施方案"],
        "overview": ["指南", "通知"],
    }
    FOLLOW_UP_ADJACENT_DOC_TYPES: Dict[str, List[str]] = {
        "core_requirements": ["policy.guide"],
        "implementation_impact": ["policy.guide", "policy.notice"],
        "scope": ["policy.notice"],
        "background": ["policy.notice", "policy.guide"],
        "recommendations": ["policy.notice", "policy.guide"],
        "overview": ["policy.guide", "policy.notice"],
    }
    FOLLOW_UP_TARGET_SUBTYPES: Dict[str, List[str]] = {
        "implementation_impact": ["policy.standard", "policy.guide", "policy.notice"],
        "recommendations": ["policy.notice", "policy.guide", "policy.standard"],
    }

    def __init__(self, tools: Optional[List[BaseTool]] = None) -> None:
        self.tools = tools or []
        self.tool_map = {tool.name: tool for tool in self.tools}

    def update_tools(self, tools: List[BaseTool]) -> None:
        self.tools = tools
        self.tool_map = {tool.name: tool for tool in tools}

    async def run(
        self, intent: ConversationIntent, session_state: Optional[SessionState] = None
    ) -> AskPipelineResult:
        subject = intent.subject or (
            session_state.current_subject if session_state is not None else ""
        )
        facet = intent.facet or "overview"
        is_follow_up = self._is_follow_up(intent=intent, session_state=session_state, subject=subject)
        previous_evidence = (
            list(session_state.retrieved_evidence) if session_state is not None else []
        )
        reusable_primary = self._select_reusable_primary(previous_evidence)
        task_card = TaskCard(
            topic=subject,
            audience="当前会话用户",
            goal="回答标准相关问题",
            keywords=[subject, self.FACET_LABELS.get(facet, "标准解读")],
            require_internal_knowledge=True,
            require_external_research=False,
        )
        doc_types = self.FACET_DOC_TYPES.get(facet, self.FACET_DOC_TYPES["overview"])
        queries = self._build_queries(subject=subject, facet=facet, is_follow_up=is_follow_up)
        exclude_urls = self._build_exclude_urls(
            previous_evidence=previous_evidence,
            reusable_primary=reusable_primary,
            is_follow_up=is_follow_up,
        )
        intent_terms = self._build_intent_terms(facet=facet, is_follow_up=is_follow_up)
        query_hints = {
            **build_query_hints(task_card),
            "query_intent": "policy_standard",
            "intent_terms": intent_terms,
            "preferred_doc_types": doc_types,
            "ask_facet": facet,
            "ask_follow_up": is_follow_up,
        }
        direct_tool_params = DirectToolParams(
            tool_name="local_kb_search" if "local_kb_search" in self.tool_map else "mock_internal_kb",
            task_card=task_card,
            queries=queries,
            query_hints=query_hints,
            doc_types=doc_types,
            exclude_urls=exclude_urls,
            top_k=4 if is_follow_up else 3,
            max_unique_docs=4 if is_follow_up else 3,
        )

        result = await self._run_internal_retrieval(direct_tool_params)
        evidence = self._to_evidence(result)
        if is_follow_up and self._needs_adjacent_recall(evidence=evidence, facet=facet):
            adjacent_params = DirectToolParams(
                tool_name=direct_tool_params.tool_name,
                task_card=task_card,
                queries=self._build_adjacent_queries(subject=subject, facet=facet),
                query_hints={
                    **query_hints,
                    "intent_terms": self.FOLLOW_UP_ADJACENT_TERMS.get(facet, []),
                    "preferred_doc_types": self.FOLLOW_UP_ADJACENT_DOC_TYPES.get(facet, []),
                    "ask_recall_mode": "adjacent_subtype_recall",
                },
                doc_types=self.FOLLOW_UP_ADJACENT_DOC_TYPES.get(facet, []),
                exclude_urls=self._merge_urls(
                    exclude_urls,
                    [item.url for item in evidence if item.url],
                ),
                top_k=3,
                max_unique_docs=2,
            )
            adjacent_result = await self._run_internal_retrieval(adjacent_params)
            adjacent_evidence = self._select_policy_like_adjacent_evidence(
                self._to_evidence(adjacent_result),
                preferred_doc_types=self.FOLLOW_UP_ADJACENT_DOC_TYPES.get(facet, []),
            )
            evidence = self._merge_unique_evidence(evidence, adjacent_evidence)

        if is_follow_up:
            evidence = self._reuse_previous_target_evidence(
                evidence=evidence,
                previous_evidence=previous_evidence,
                facet=facet,
                primary_url=reusable_primary.url if reusable_primary is not None else "",
            )
            evidence = await self._complete_target_subtypes(
                evidence=evidence,
                subject=subject,
                facet=facet,
                task_card=task_card,
            )

        if is_follow_up and reusable_primary is not None:
            if not evidence:
                evidence = [reusable_primary]
            elif reusable_primary.url and reusable_primary.url not in {
                item.url for item in evidence if item.url
            }:
                evidence = self._merge_unique_evidence(evidence, [reusable_primary])
            evidence = self._finalize_follow_up_evidence(
                evidence,
                primary_url=reusable_primary.url,
                facet=facet,
            )
        direct_answer = self._build_direct_answer(subject=subject, facet=facet, evidence=evidence)
        return AskPipelineResult(
            task_card=task_card,
            direct_tool_params=direct_tool_params,
            evidence=evidence,
            direct_answer=direct_answer,
        )

    async def _run_internal_retrieval(self, params: DirectToolParams) -> ToolResult:
        if "local_kb_search" in self.tool_map:
            result = await self.tool_map["local_kb_search"].run(
                queries=params.queries,
                query_hints=params.query_hints,
                doc_types=params.doc_types,
                top_k=params.top_k,
                max_unique_docs=params.max_unique_docs,
                exclude_urls=params.exclude_urls,
            )
            if result.success:
                return result
        if "mock_internal_kb" in self.tool_map:
            return await self.tool_map["mock_internal_kb"].run(queries=params.queries)
        return ToolResult(tool_name=params.tool_name, success=False, error="No internal ask tool registered.")

    def _to_evidence(self, result: ToolResult) -> List[EvidenceItem]:
        if not result.success:
            return []
        return [EvidenceItem.model_validate(item) for item in result.data.get("items", [])]

    def _build_queries(self, *, subject: str, facet: str, is_follow_up: bool) -> List[str]:
        candidates = [subject]
        candidates.append(
            "{0} {1}".format(subject, " ".join(self.FACET_TERMS.get(facet, [])[:2])).strip()
        )
        candidates.append("{0} {1}".format(subject, self.FACET_LABELS.get(facet, "标准解读")).strip())
        if is_follow_up and self.FOLLOW_UP_ADJACENT_TERMS.get(facet):
            candidates.append(
                "{0} {1}".format(
                    subject,
                    " ".join(self.FOLLOW_UP_ADJACENT_TERMS.get(facet, [])[:2]),
                ).strip()
            )

        deduped: List[str] = []
        seen = set()
        for item in candidates:
            normalized = " ".join(str(item).split()).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        return deduped[:4]

    def _build_adjacent_queries(self, *, subject: str, facet: str) -> List[str]:
        anchor = self._subject_policy_anchor(subject)
        templates = {
            "core_requirements": [
                "{subject} 指南 实施方案",
            ],
            "implementation_impact": [
                "{anchor} 零碳工厂 指导意见",
                "{anchor} 微电网 建设 应用 指南",
                "{anchor} 农村能源转型 实施意见 通知",
                "{anchor} 粮食烘干 紧急通知",
            ],
            "scope": [
                "{subject} 通知 适用对象",
            ],
            "background": [
                "{subject} 启动 通知",
                "{subject} 编制 指南",
            ],
            "recommendations": [
                "{subject} 通知 指南",
                "{subject} 实施方案 落地",
            ],
            "overview": [
                "{subject} 指南 通知",
            ],
        }
        candidates = [
            item.format(subject=subject, anchor=anchor).strip()
            for item in templates.get(facet, [])
        ]
        deduped: List[str] = []
        seen = set()
        for item in candidates:
            normalized = " ".join(str(item).split()).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        return deduped[:3]

    def _build_intent_terms(self, *, facet: str, is_follow_up: bool) -> List[str]:
        candidates = list(self.FACET_TERMS.get(facet, self.FACET_TERMS["overview"]))
        if is_follow_up:
            candidates.extend(self.FOLLOW_UP_ADJACENT_TERMS.get(facet, []))
        deduped: List[str] = []
        seen = set()
        for item in candidates:
            normalized = str(item).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        return deduped

    def _is_follow_up(
        self,
        *,
        intent: ConversationIntent,
        session_state: Optional[SessionState],
        subject: str,
    ) -> bool:
        if session_state is None:
            return False
        if session_state.current_intent_type != ConversationIntentType.ASK_STANDARD.value:
            return False
        if not session_state.retrieved_evidence:
            return False
        previous_subject = str(session_state.current_subject or "").strip()
        return bool(subject and previous_subject and subject == previous_subject and intent.facet)

    def _select_reusable_primary(
        self, previous_evidence: List[EvidenceItem]
    ) -> Optional[EvidenceItem]:
        if not previous_evidence:
            return None
        for preferred_subtype in ("policy.standard", "policy.guide", "policy.notice"):
            for item in previous_evidence:
                if item.doc_subtype == preferred_subtype:
                    return deepcopy(item)
        return deepcopy(previous_evidence[0])

    def _build_exclude_urls(
        self,
        *,
        previous_evidence: List[EvidenceItem],
        reusable_primary: Optional[EvidenceItem],
        is_follow_up: bool,
    ) -> List[str]:
        if not is_follow_up:
            return [item.url for item in previous_evidence if item.url]

        excluded: List[str] = []
        primary_url = reusable_primary.url if reusable_primary is not None else ""
        for item in previous_evidence:
            if not item.url or item.url == primary_url:
                continue
            if item.url not in excluded:
                excluded.append(item.url)
        return excluded

    def _needs_adjacent_recall(self, *, evidence: List[EvidenceItem], facet: str) -> bool:
        target_subtypes = self.FOLLOW_UP_TARGET_SUBTYPES.get(facet)
        if target_subtypes:
            seen = {item.doc_subtype for item in evidence if item.doc_subtype}
            return any(subtype not in seen for subtype in target_subtypes)

        adjacent_doc_types = self.FOLLOW_UP_ADJACENT_DOC_TYPES.get(facet, [])
        if not adjacent_doc_types:
            return False
        if not evidence:
            return True
        return not any(item.doc_subtype in adjacent_doc_types for item in evidence)

    def _merge_urls(self, first: List[str], second: List[str]) -> List[str]:
        merged: List[str] = []
        for item in list(first) + list(second):
            normalized = str(item).strip()
            if normalized and normalized not in merged:
                merged.append(normalized)
        return merged

    def _merge_unique_evidence(
        self, first: List[EvidenceItem], second: List[EvidenceItem]
    ) -> List[EvidenceItem]:
        merged: List[EvidenceItem] = []
        seen = set()
        for item in list(first) + list(second):
            key = item.url or item.item_id
            if not key or key in seen:
                continue
            merged.append(item)
            seen.add(key)
        return merged

    def _subject_policy_anchor(self, subject: str) -> str:
        normalized = str(subject).strip()
        if "热泵" in normalized and "可燃性制冷剂" in normalized:
            return "可燃性制冷剂 热泵"
        if "热泵" in normalized:
            return "热泵"
        return normalized

    def _select_policy_like_adjacent_evidence(
        self,
        evidence: List[EvidenceItem],
        *,
        preferred_doc_types: List[str],
    ) -> List[EvidenceItem]:
        if not evidence:
            return []

        ranked = sorted(
            evidence,
            key=lambda item: self._policy_like_score(item, preferred_doc_types=preferred_doc_types),
            reverse=True,
        )
        filtered = [
            item
            for item in ranked
            if self._policy_like_score(item, preferred_doc_types=preferred_doc_types) >= 1.2
        ]
        return filtered[:2]

    async def _complete_target_subtypes(
        self,
        *,
        evidence: List[EvidenceItem],
        subject: str,
        facet: str,
        task_card: TaskCard,
    ) -> List[EvidenceItem]:
        target_subtypes = self.FOLLOW_UP_TARGET_SUBTYPES.get(facet, [])
        if not target_subtypes:
            return evidence

        merged = list(evidence)
        seen_subtypes = {item.doc_subtype for item in merged if item.doc_subtype}
        for subtype in target_subtypes:
            if subtype in seen_subtypes:
                continue
            queries = self._build_missing_subtype_queries(subject=subject, facet=facet, subtype=subtype)
            if not queries:
                continue
            params = DirectToolParams(
                tool_name="local_kb_search" if "local_kb_search" in self.tool_map else "mock_internal_kb",
                task_card=task_card,
                queries=queries,
                query_hints={
                    **build_query_hints(task_card),
                    "query_intent": self._query_intent_for_subtype(subtype),
                    "intent_terms": self._intent_terms_for_subtype(subtype),
                    "preferred_doc_types": [subtype],
                    "ask_facet": facet,
                    "ask_recall_mode": "missing_subtype_completion",
                },
                doc_types=[subtype],
                exclude_urls=[item.url for item in merged if item.url],
                top_k=3,
                max_unique_docs=1,
            )
            result = await self._run_internal_retrieval(params)
            candidates = self._select_policy_like_adjacent_evidence(
                self._to_evidence(result),
                preferred_doc_types=[subtype],
            )
            merged = self._merge_unique_evidence(merged, candidates)
            seen_subtypes = {item.doc_subtype for item in merged if item.doc_subtype}
        return merged

    def _reuse_previous_target_evidence(
        self,
        *,
        evidence: List[EvidenceItem],
        previous_evidence: List[EvidenceItem],
        facet: str,
        primary_url: str,
    ) -> List[EvidenceItem]:
        target_subtypes = self.FOLLOW_UP_TARGET_SUBTYPES.get(facet, [])
        if not target_subtypes or not previous_evidence:
            return evidence

        merged = list(evidence)
        seen_urls = {item.url for item in merged if item.url}
        seen_subtypes = {item.doc_subtype for item in merged if item.doc_subtype}
        for subtype in target_subtypes:
            if subtype in seen_subtypes:
                continue
            candidates = [
                item
                for item in previous_evidence
                if item.doc_subtype == subtype and item.url and item.url not in seen_urls
            ]
            if not candidates:
                continue
            if primary_url:
                candidates = sorted(
                    candidates,
                    key=lambda item: 1 if item.url == primary_url else 0,
                    reverse=True,
                )
            best = max(
                candidates,
                key=lambda item: self._policy_like_score(item, preferred_doc_types=[subtype]),
            )
            merged = self._merge_unique_evidence(merged, [deepcopy(best)])
            seen_urls = {item.url for item in merged if item.url}
            seen_subtypes = {item.doc_subtype for item in merged if item.doc_subtype}
        return merged

    def _finalize_follow_up_evidence(
        self,
        evidence: List[EvidenceItem],
        *,
        primary_url: str,
        facet: str,
    ) -> List[EvidenceItem]:
        if not evidence:
            return evidence

        target_subtypes = self.FOLLOW_UP_TARGET_SUBTYPES.get(facet, [])
        if target_subtypes:
            selected: List[EvidenceItem] = []
            used_urls = set()
            for subtype in target_subtypes:
                candidates = [
                    item
                    for item in evidence
                    if item.doc_subtype == subtype and item.url not in used_urls
                ]
                if not candidates:
                    continue
                best = max(
                    candidates,
                    key=lambda item: self._policy_like_score(item, preferred_doc_types=[subtype]),
                )
                selected.append(best)
                if best.url:
                    used_urls.add(best.url)
            fallback = sorted(
                [
                    item
                    for item in evidence
                    if (not item.url or item.url not in used_urls)
                ],
                key=lambda item: self._policy_like_score(item, preferred_doc_types=target_subtypes),
                reverse=True,
            )
            fallback = [
                item
                for item in fallback
                if self._policy_like_score(item, preferred_doc_types=target_subtypes) >= 1.2
            ]
            merged = selected + fallback
            deduped: List[EvidenceItem] = []
            seen = set()
            for item in merged:
                key = item.url or item.item_id
                if not key or key in seen:
                    continue
                deduped.append(item)
                seen.add(key)
            return deduped[:3]

        primary_items = [item for item in evidence if item.url and item.url == primary_url]
        preferred_doc_types = self.FOLLOW_UP_ADJACENT_DOC_TYPES.get(facet, [])
        secondary_items = [item for item in evidence if item.url != primary_url]
        secondary_items = sorted(
            secondary_items,
            key=lambda item: self._policy_like_score(item, preferred_doc_types=preferred_doc_types),
            reverse=True,
        )
        secondary_items = [
            item
            for item in secondary_items
            if self._policy_like_score(item, preferred_doc_types=preferred_doc_types) >= 1.2
        ]
        return (primary_items[:1] + secondary_items)[:3]

    def _build_missing_subtype_queries(self, *, subject: str, facet: str, subtype: str) -> List[str]:
        anchor = self._subject_policy_anchor(subject)
        templates = {
            ("implementation_impact", "policy.guide"): [
                "{anchor} 微电网 建设 应用 指南",
                "{anchor} 2030年前 碳达峰 行动方案",
            ],
            ("implementation_impact", "policy.notice"): [
                "{anchor} 零碳工厂 指导意见 通知",
                "{anchor} 农村能源转型 实施意见 通知",
            ],
            ("implementation_impact", "policy.standard"): [
                "{subject} 标准 技术要求",
            ],
            ("recommendations", "policy.notice"): [
                "{anchor} 零碳工厂 指导意见 通知",
                "{anchor} 清洁供暖 通知",
                "{anchor} 粮食烘干 紧急通知",
            ],
            ("recommendations", "policy.guide"): [
                "{anchor} 微电网 建设 应用 指南",
                "{anchor} 碳达峰 实施方案",
                "{anchor} 工作方案 指引",
            ],
            ("recommendations", "policy.standard"): [
                "{subject} 标准 技术要求",
            ],
        }
        candidates = [
            item.format(subject=subject, anchor=anchor).strip()
            for item in templates.get((facet, subtype), [])
        ]
        deduped: List[str] = []
        seen = set()
        for item in candidates:
            normalized = " ".join(str(item).split()).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        return deduped[:3]

    def _query_intent_for_subtype(self, subtype: str) -> str:
        mapping = {
            "policy.standard": "policy_standard",
            "policy.guide": "policy_guide",
            "policy.notice": "policy_notice",
            "policy.bid": "policy_bid",
        }
        return mapping.get(subtype, "policy_general")

    def _intent_terms_for_subtype(self, subtype: str) -> List[str]:
        mapping = {
            "policy.standard": ["标准", "规范", "技术要求"],
            "policy.guide": ["指南", "实施方案", "行动方案"],
            "policy.notice": ["通知", "公告", "指导意见"],
            "policy.bid": ["招标", "采购", "中标"],
        }
        return mapping.get(subtype, [])

    def _policy_like_score(
        self, item: EvidenceItem, *, preferred_doc_types: List[str]
    ) -> float:
        title = item.title.strip()
        summary = item.summary.strip()
        excerpt = item.excerpt.strip()
        haystack = " ".join([title, summary, excerpt]).strip()

        score = 0.0
        if item.doc_subtype and item.doc_subtype in preferred_doc_types:
            score += 2.8
        elif item.doc_type == "policy":
            score += 1.2

        score += self._term_hits(title, self.POLICY_LIKE_TERMS) * 0.8
        score += self._term_hits(" ".join([summary, excerpt]), self.POLICY_LIKE_TERMS) * 0.3
        score -= self._term_hits(title, self.EVENT_LIKE_TERMS) * 1.1
        score -= self._term_hits(" ".join([summary, excerpt]), self.EVENT_LIKE_TERMS) * 0.45

        for tag in item.tags:
            normalized = str(tag).strip()
            if normalized in self.POLICY_LIKE_TERMS:
                score += 0.25
            if normalized in self.EVENT_LIKE_TERMS:
                score -= 0.35

        if title and any(term in title for term in ("通知", "公告", "指南", "实施方案")):
            score += 0.5
        if title and any(term in title for term in ("论坛", "年会", "大讲堂", "活动")):
            score -= 0.8

        return score

    def _term_hits(self, text: str, terms: tuple[str, ...]) -> int:
        normalized = str(text).strip()
        if not normalized:
            return 0
        return sum(1 for term in terms if term in normalized)

    def _build_direct_answer(
        self, *, subject: str, facet: str, evidence: List[EvidenceItem]
    ) -> DirectAnswer:
        if not evidence:
            return DirectAnswer(answer="当前没有检索到足够的标准相关证据来回答这个问题。")

        cited = [
            DirectAnswerEvidence(
                title=item.title,
                source_name=item.source_name,
                source_type=item.source_type.value,
                summary=item.summary,
                url=item.url,
            )
            for item in evidence[:3]
        ]
        intro = {
            "core_requirements": "围绕《{0}》，当前检索到的资料显示，核心要求主要集中在以下方面：",
            "implementation_impact": "围绕《{0}》，结合标准及相邻配套资料，实施影响主要体现在以下方面：",
            "scope": "围绕《{0}》，当前资料显示其适用范围主要包括：",
            "background": "围绕《{0}》，当前资料显示其制定或启动背景主要是：",
            "recommendations": "围绕《{0}》，当前可优先关注的落地建议包括：",
            "overview": "围绕《{0}》，当前检索到的标准相关线索主要包括：",
        }.get(facet, "围绕《{0}》，当前检索到的标准相关线索主要包括：").format(subject)
        lines = [intro]
        for item in evidence[:3]:
            lines.append("- {0}".format(self._render_facet_evidence_line(item=item, facet=facet)))

        citation_urls: List[str] = []
        for item in cited:
            if item.url and item.url not in citation_urls:
                citation_urls.append(item.url)

        return DirectAnswer(
            answer="\n".join(lines),
            evidence=cited,
            citation_urls=citation_urls,
        )

    def _render_facet_evidence_line(self, *, item: EvidenceItem, facet: str) -> str:
        prefix = self.FACET_EVIDENCE_ROLE_PREFIXES.get(facet, {}).get(
            item.doc_subtype,
            self._default_evidence_prefix(item),
        )
        detail = self._normalize_evidence_detail(item)
        if detail.startswith(prefix):
            return detail
        return "{0}{1}".format(prefix, detail)

    def _default_evidence_prefix(self, item: EvidenceItem) -> str:
        mapping = {
            "policy.standard": "从标准原文看，",
            "policy.guide": "从配套指南看，",
            "policy.notice": "从相关通知看，",
            "policy": "从相邻政策资料看，",
        }
        return mapping.get(item.doc_subtype or item.doc_type, "从当前证据看，")

    def _normalize_evidence_detail(self, item: EvidenceItem) -> str:
        candidate = item.summary or item.excerpt or item.title
        text = " ".join(str(candidate).split()).strip("，。；; ")
        if not text:
            return item.title
        clauses = [segment.strip("，。；; ") for segment in text.replace("；", "。").split("。")]
        for clause in clauses:
            if clause:
                return clause
        return text
