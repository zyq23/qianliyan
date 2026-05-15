"""Minimal synthesize agent for Phase 2.

This agent merges the content plan with retrieved evidence and prepares
one unified writer-facing material pack.
"""

import re
from typing import List, Sequence
from urllib.parse import urlparse

from app.agents.base import AgentResult, BaseAgent
from app.agents.query_intent import infer_query_intent, infer_technical_profile, intent_terms_for
from app.schemas.article import SectionMaterial, WriterMaterialPack
from app.schemas.content import SectionSource
from app.schemas.evidence import EvidenceItem
from app.schemas.task_card import RunState, TaskStatus


class SynthesizeAgent(BaseAgent):
    """Fuse content plan and evidence into a writer material pack."""

    def __init__(self) -> None:
        super().__init__(
            name="synthesizer",
            description="Fuse plan and evidence into a writer-facing material pack.",
        )

    async def run(self, state: RunState) -> AgentResult:
        if state.content_plan is None:
            raise ValueError("SynthesizeAgent requires content_plan before synthesis.")
        if not state.internal_context and not state.external_context:
            raise ValueError("SynthesizeAgent requires evidence before synthesis.")
        if state.evidence_readiness == "insufficient":
            raise ValueError(
                state.evidence_gap_reason
                or "Current topic lacks direct, writable evidence coverage for stable synthesis."
            )

        task = state.task_card
        plan = state.content_plan
        sections: List[SectionMaterial] = []
        query_intent = infer_query_intent(task)
        used_evidence_keys: set[str] = set()
        technical_like_task = self._is_technical_like_task(task)

        for index, section in enumerate(plan.outline):
            candidates = self._select_pool(
                section.source_preference,
                state.internal_context,
                state.external_context,
                query_intent=query_intent,
                section=section,
            )
            ranked = self._rank_evidence(section, candidates, query_intent=query_intent)
            limit = self._section_evidence_limit(
                candidates=candidates,
                used_keys=used_evidence_keys,
                remaining_sections=len(plan.outline) - index,
                query_intent=query_intent,
            )
            selected = self._select_unique_evidence(
                ranked,
                used_keys=used_evidence_keys,
                limit=limit,
                query_intent=query_intent,
                preferred_subtypes=self._section_preferred_subtypes(section, query_intent),
            )
            selected = self._post_filter_section_evidence(
                section=section,
                selected=selected,
                query_intent=query_intent,
                technical_like_task=technical_like_task,
                task_topic=task.topic,
            )
            if query_intent == "technical_general":
                selected = self._stabilize_technical_section_evidence(
                    section=section,
                    selected=selected,
                    ranked=ranked,
                    task_topic=task.topic,
                )
            sections.append(
                SectionMaterial(
                    heading=section.heading,
                    objective=section.objective,
                    source_preference=section.source_preference,
                    key_points=section.key_points,
                    selected_evidence=selected,
                    writing_hint=self._build_writing_hint(section, selected),
                )
            )

        material_pack = WriterMaterialPack(
            proposed_title=plan.proposed_title,
            angle=plan.angle,
            target_takeaway=plan.target_takeaway,
            audience=task.audience,
            tone=task.tone,
            sections=sections,
            global_writing_guidance=[
                "先围绕提纲写作，再使用证据支撑关键判断。",
                "优先引用与章节目标最贴近的证据，不要堆砌所有检索结果。",
                "面向{0}，保持{1}语气。".format(task.audience, task.tone),
            ],
            citation_notes=self._build_citation_notes(sections),
            call_to_action=plan.call_to_action,
        )

        state.writer_material_pack = material_pack
        state.advance(next_node="synthesizer", status=TaskStatus.WRITING)

        return AgentResult(
            agent_name=self.name,
            success=True,
            updated_fields=["writer_material_pack", "status", "current_node"],
            messages=[
                "Built writer material pack with {0} sections and {1} citation notes.".format(
                    len(material_pack.sections), len(material_pack.citation_notes)
                )
            ],
            next_node="writer",
        )

    def _select_pool(
        self,
        source_preference: SectionSource,
        internal_items: Sequence[EvidenceItem],
        external_items: Sequence[EvidenceItem],
        query_intent: str = "general",
        section: SectionMaterial | None = None,
    ) -> List[EvidenceItem]:
        if source_preference == SectionSource.INTERNAL:
            pool = list(internal_items)
            if query_intent in {"company_intro", "company_capability", "company_service", "company_advantage", "company_case", "company_technology"}:
                pool.extend(
                    item
                    for item in external_items
                    if item.source_id in {"gdjikang_company", "gdjikang_technical"}
                    or item.doc_subtype in {"about.organization", "internal.case_collection", "internal.technical"}
                )
            if (
                query_intent == "technical_general"
                and section is not None
                and any(
                    token in " ".join([section.heading, section.objective] + section.key_points)
                    for token in ["质量控制", "实施建议", "验证"]
                )
            ):
                pool.extend(
                    item
                    for item in external_items
                    if item.doc_subtype == "internal.technical"
                )
            if self._needs_external_policy_support(pool, query_intent):
                pool.extend(
                    item
                    for item in external_items
                    if self._is_viable_primary_evidence(item, query_intent)
                )
            return pool
        if source_preference == SectionSource.EXTERNAL:
            return list(external_items)
        return list(internal_items) + list(external_items)

    def _rank_evidence(
        self,
        section: SectionMaterial,
        candidates: Sequence[EvidenceItem],
        query_intent: str = "general",
    ) -> List[EvidenceItem]:
        section_text = " ".join(
            [section.heading, section.objective] + section.key_points
        ).lower()
        section_tokens = self._tokenize(section_text)
        intent_terms = [term.lower() for term in intent_terms_for(query_intent)]
        preferred_subtype = self._preferred_subtype(query_intent)
        section_subtypes = self._section_preferred_subtypes(section, query_intent)
        score_map = {}

        def score(item: EvidenceItem) -> float:
            haystack = " ".join(
                [item.title, item.summary, item.query, item.excerpt, " ".join(item.tags)]
            ).lower()
            title_haystack = item.title.lower()
            overlap = sum(1 for token in section_tokens if token and token in haystack)
            title_overlap = sum(1 for token in section_tokens if token and token in title_haystack)
            intent_overlap = sum(1 for term in intent_terms if term and term in haystack)
            subtype_bonus = (
                1.0 if preferred_subtype and item.doc_subtype == preferred_subtype else 0.0
            )
            section_subtype_bonus = self._section_subtype_bonus(item, section_subtypes)
            company_section_bonus = self._company_section_role_bonus(
                item, section, query_intent
            )
            section_role_bonus = self._policy_general_section_role_bonus(
                item, section, query_intent
            )
            authority_bonus = self._authority_bonus(item, query_intent, section_subtypes)
            substantive_bonus = self._substantive_signal_bonus(item, query_intent, section_subtypes)
            credibility_bonus = self._credibility_bonus(
                item,
                section_text=section_text,
                query_intent=query_intent,
                preferred_subtypes=section_subtypes,
            )
            return (
                float(item.score)
                + overlap * 0.15
                + title_overlap * 0.2
                + intent_overlap * 0.12
                + subtype_bonus
                + section_subtype_bonus
                + company_section_bonus
                + section_role_bonus
                + authority_bonus
                + substantive_bonus
                + credibility_bonus
            )

        for item in candidates:
            score_map[self._evidence_key(item)] = score(item)

        ranked = sorted(
            candidates,
            key=lambda item: score_map[self._evidence_key(item)],
            reverse=True,
        )
        if section_subtypes:
            matched = [
                item for item in ranked if item.doc_subtype in section_subtypes
            ]
            if matched:
                matched.sort(
                    key=lambda item: (
                        -score_map[self._evidence_key(item)],
                        section_subtypes.index(item.doc_subtype),
                    )
                )
                fallback = [
                    item for item in ranked if item.doc_subtype not in section_subtypes
                ]
                return matched + fallback
        return ranked

    def _section_evidence_limit(
        self,
        candidates: Sequence[EvidenceItem],
        used_keys: set[str],
        remaining_sections: int,
        query_intent: str = "general",
    ) -> int:
        if query_intent.startswith("company_"):
            return min(5, len(candidates)) if candidates else 0
        if query_intent == "technical_general":
            return 1 if candidates else 0
        if query_intent.startswith("policy_"):
            if query_intent == "policy_standard":
                return min(3, len(candidates)) if candidates else 0
            return 1 if candidates else 0
        unique_keys = {self._evidence_key(item) for item in candidates}
        unused_unique = len([key for key in unique_keys if key not in used_keys])
        if unused_unique <= 0:
            return 1 if candidates else 0

        reserved_for_later = max(remaining_sections - 1, 0)
        return min(2, max(1, unused_unique - reserved_for_later))

    def _select_unique_evidence(
        self,
        ranked: Sequence[EvidenceItem],
        used_keys: set[str],
        limit: int = 2,
        query_intent: str = "general",
        preferred_subtypes: Sequence[str] = (),
    ) -> List[EvidenceItem]:
        unique_ranked: List[EvidenceItem] = []
        seen_local = set()
        for item in ranked:
            key = self._evidence_key(item)
            if key in seen_local:
                continue
            unique_ranked.append(item)
            seen_local.add(key)

        if query_intent == "technical_general":
            selected: List[EvidenceItem] = []
            selected_keys = set()
            for item in unique_ranked:
                key = self._evidence_key(item)
                if (
                    item.doc_subtype == "internal.technical"
                    and self._is_viable_primary_evidence(
                        item,
                        query_intent,
                        preferred_subtypes=preferred_subtypes,
                    )
                ):
                    selected.append(item)
                    selected_keys.add(key)
                    if len(selected) >= limit:
                        return selected

            for item in unique_ranked:
                key = self._evidence_key(item)
                if key in selected_keys:
                    continue
                if not self._is_viable_primary_evidence(
                    item,
                    query_intent,
                    preferred_subtypes=preferred_subtypes,
                ):
                    continue
                selected.append(item)
                selected_keys.add(key)
                if len(selected) >= limit:
                    return selected
            return selected

        if query_intent in {"company_intro", "company_capability", "company_service"}:
            selected: List[EvidenceItem] = []
            selected_keys = set()

            for item in unique_ranked:
                key = self._evidence_key(item)
                if key in used_keys:
                    continue
                if self._looks_like_company_intro_association_noise(item):
                    continue
                selected.append(item)
                selected_keys.add(key)
                if len(selected) >= limit:
                    return selected

            for item in unique_ranked:
                key = self._evidence_key(item)
                if key in selected_keys:
                    continue
                if self._looks_like_company_intro_association_noise(item):
                    continue
                selected.append(item)
                selected_keys.add(key)
                if len(selected) >= limit:
                    return selected

            for item in unique_ranked:
                key = self._evidence_key(item)
                if key in selected_keys:
                    continue
                selected.append(item)
                selected_keys.add(key)
                if len(selected) >= limit:
                    return selected
            return selected

        selected: List[EvidenceItem] = []
        for item in unique_ranked:
            key = self._evidence_key(item)
            if key in used_keys:
                continue
            if query_intent.startswith("policy_") and not self._is_viable_primary_evidence(
                item,
                query_intent,
                preferred_subtypes=preferred_subtypes,
            ):
                continue
            selected.append(item)
            used_keys.add(key)
            if len(selected) >= limit:
                return selected

        if query_intent.startswith("policy_"):
            for item in unique_ranked:
                if self._evidence_key(item) in {self._evidence_key(existing) for existing in selected}:
                    continue
                if not self._is_viable_primary_evidence(
                    item,
                    query_intent,
                    preferred_subtypes=preferred_subtypes,
                ):
                    continue
                selected.append(item)
                if len(selected) >= limit:
                    return selected

            for item in unique_ranked:
                if self._evidence_key(item) in {self._evidence_key(existing) for existing in selected}:
                    continue
                if not self._is_viable_primary_evidence(
                    item,
                    query_intent,
                    preferred_subtypes=preferred_subtypes,
                ):
                    continue
                selected.append(item)
                if len(selected) >= limit:
                    return selected

        for item in unique_ranked:
            key = self._evidence_key(item)
            if key in {self._evidence_key(existing) for existing in selected}:
                continue
            if query_intent.startswith("policy_") and not self._is_viable_primary_evidence(
                item,
                query_intent,
                preferred_subtypes=preferred_subtypes,
            ):
                continue
            selected.append(item)
            if len(selected) >= limit:
                break

        return selected

    def _evidence_key(self, item: EvidenceItem) -> str:
        return item.url or "{0}::{1}".format(item.source_name, item.title)

    def _preferred_subtype(self, query_intent: str) -> str:
        mapping = {
            "policy_standard": "policy.standard",
            "policy_notice": "policy.notice",
            "policy_bid": "policy.bid",
            "policy_guide": "policy.guide",
            "event_forum": "event.forum",
            "event_annual_meeting": "event.annual_meeting",
            "company_service": "member.service",
            "company_capability": "about.organization",
        }
        return mapping.get(query_intent, "")

    def _section_preferred_subtypes(
        self, section: SectionMaterial, query_intent: str
    ) -> List[str]:
        heading = section.heading
        objective = section.objective

        if query_intent == "policy_standard":
            if "背景" in heading or "适用范围" in heading:
                return ["policy.standard", "policy.notice"]
            if "实施影响" in heading or "核心要求" in objective:
                return ["policy.standard", "policy.notice", "policy.guide"]
            if "建议" in heading or "后续" in heading:
                return ["policy.notice", "policy.standard", "policy.guide"]

        if query_intent == "policy_general":
            if "政策" in heading or "全景" in heading or "背景" in heading:
                return ["policy.notice", "policy.guide", "policy.standard"]
            if "响应" in heading or "变化" in heading or "影响" in heading or "趋势" in heading:
                return ["policy.guide", "policy.notice", "industry.news"]
            if "策略" in heading or "建议" in heading or "破局" in heading:
                return ["policy.guide", "policy.notice", "industry.news"]
            if "展望" in heading or "未来" in heading:
                return ["policy.guide", "policy.notice", "industry.news"]

        if query_intent == "technical_general":
            if any(token in heading for token in ["技术原理", "参数边界"]):
                return ["internal.technical", "internal", "policy.guide"]
            if any(token in heading for token in ["应用场景", "实施建议", "质量控制"]):
                return ["internal.technical", "internal", "industry.news", "policy.guide"]

        return []

    def _section_subtype_bonus(
        self, item: EvidenceItem, preferred_subtypes: Sequence[str]
    ) -> float:
        if not preferred_subtypes:
            return 0.0
        if item.doc_subtype not in preferred_subtypes:
            return 0.0
        index = preferred_subtypes.index(item.doc_subtype)
        return max(0.0, 0.8 - index * 0.25)

    def _company_section_role_bonus(
        self,
        item: EvidenceItem,
        section: SectionMaterial,
        query_intent: str,
    ) -> float:
        if query_intent == "technical_general":
            heading = section.heading
            title = item.title
            haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
            bonus = 0.0
            task_topic = " ".join([section.heading, section.objective, " ".join(section.key_points)])
            if item.doc_subtype == "internal.technical":
                bonus += 0.8
            if any(token in heading for token in ["场景", "现实问题"]) and any(
                token in haystack
                for token in ["应用场景", "首次", "食品加工", "天然气消耗量大", "热效率低", "痛点", "改造方案"]
            ):
                bonus += 0.95
            if any(token in heading for token in ["技术原理", "参数边界"]) and any(
                token in haystack
                for token in ["40~60", "极干空气", "闭式循环", "高温热源", "除湿冷源", "热回收", "湿度梯度", "工艺参数"]
            ):
                bonus += 1.05
            if any(token in heading for token in ["技术原理", "参数边界"]) and not any(
                token in haystack
                for token in ["40~60", "极干空气", "闭式循环", "高温热源", "除湿冷源", "热回收", "湿度梯度"]
            ):
                bonus -= 0.95
            if "中药材" in task_topic and any(
                token in haystack for token in ["中药材", "药材", "饮片", "药材加工", "药材烘干"]
            ):
                bonus += 1.1
            if "中药材" in task_topic and any(token in heading for token in ["技术原理", "参数边界"]) and any(
                token in haystack for token in ["40~60", "极干空气", "闭式循环", "除湿冷源", "工艺参数"]
            ):
                bonus += 0.85
            if any(token in heading for token in ["应用场景", "实施建议", "质量控制"]) and any(
                token in haystack
                for token in ["应用场景", "改造方案", "项目", "质量", "质检", "交付", "实施", "验证", "控制"]
            ):
                bonus += 0.55
            if any(token in heading for token in ["质量控制", "实施建议"]) and any(
                token in haystack
                for token in ["现场勘察", "优化方案", "质检", "交付", "安装调试", "工艺标准"]
            ):
                bonus += 0.95
            if any(token in heading for token in ["质量控制", "实施建议"]):
                if self._looks_like_technical_backbone_page(item) and not any(
                    token in haystack
                    for token in ["现场勘察", "优化方案", "质检", "交付", "安装调试", "工艺标准", "项目", "案例", "发货"]
                ):
                    bonus -= 0.95
                if not any(
                    token in haystack
                    for token in [
                        "现场勘察",
                        "优化方案",
                        "质检",
                        "交付",
                        "安装调试",
                        "工艺标准",
                        "品质",
                        "质量",
                        "发货",
                    ]
                ):
                    bonus -= 1.15
                if any(token in title for token in ["入选", "权威目录", "喜报"]):
                    bonus -= 1.1
                if item.source_type.value == "external" and any(
                    token in haystack
                    for token in ["现场勘察", "优化方案", "质检", "交付", "安装调试", "工艺标准"]
                ):
                    bonus += 0.75
            if any(token in title for token in ["论坛", "年会", "启动会", "培训"]):
                bonus -= 1.0
            return bonus

        if not query_intent.startswith("company_"):
            return 0.0

        heading = section.heading
        title = item.title
        url = item.url.lower()
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        bonus = 0.0

        if query_intent == "company_advantage":
            if any(token in heading for token in ["设备定位", "适用场景"]):
                if any(token in url for token in ["/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 1.2
                if "/pages_2/" in url:
                    bonus -= 0.15
            if any(token in heading for token in ["核心优势", "关键能力"]):
                if any(token in url for token in ["/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 0.95
                if "/pages_2/" in url:
                    bonus += 0.35
                if any(token in haystack for token in ["高效节能", "智能可控", "一体化设计", "余热"]):
                    bonus += 0.25
            if any(token in heading for token in ["实施价值", "选型建议"]):
                if any(token in url for token in ["/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 0.85
                if any(token in haystack for token in ["适用于", "行业", "场合", "余热", "电能型"]):
                    bonus += 0.2

        if query_intent == "company_technology":
            if any(token in heading for token in ["技术路线", "核心原理"]):
                if "/pages_14/" in url:
                    bonus += 1.15
                if any(token in url for token in ["/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 0.25
            if any(token in heading for token in ["关键模块", "方案能力"]):
                if "/pages_14/" in url:
                    bonus += 0.4
                if "/pages_7/" in url:
                    bonus += 0.55
                if any(token in url for token in ["/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 0.4
            if any(token in heading for token in ["应用边界", "落地建议"]):
                if any(token in url for token in ["/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 0.45
                if "/pages_14/" in url:
                    bonus += 0.25

        if query_intent == "company_case":
            if "/cases_21/" in url:
                bonus += 1.0
            if any(token in heading for token in ["案例背景", "项目场景"]) and any(
                token in haystack for token in ["项目名称", "施工时间", "污水处理厂", "有限公司"]
            ):
                bonus += 0.35
            if any(token in heading for token in ["实施过程", "方案配置"]) and any(
                token in haystack for token in ["施工时间", "工程案例", "项目案例"]
            ):
                bonus += 0.2

        if query_intent in {"company_intro", "company_capability", "company_service"}:
            if any(token in heading for token in ["企业背景", "业务定位"]):
                if "/pages_7/" in url:
                    bonus += 1.35
                if any(token in haystack for token in ["成立于", "核心团队", "主营", "研发、生产、销售、售后服务"]):
                    bonus += 0.55
                if any(token in url for token in ["/photoes_10/", "/cases_21/"]):
                    bonus -= 0.45
            if any(token in heading for token in ["产品体系", "核心能力"]):
                if any(token in url for token in ["/pages_7/", "/pages_2/", "/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 1.15
                if any(token in haystack for token in ["四大系列机组", "中小型", "大型", "余热型", "适用于不同行业污泥干化减量场合"]):
                    bonus += 0.75
                if "/pages_16/" in url or "流程图" in title:
                    bonus -= 0.85
                if "/photoes_10/" in url:
                    bonus -= 1.25
                if any(token in haystack for token in ["证书", "荣誉", "起草单位"]):
                    bonus -= 0.55
            if any(token in heading for token in ["客户价值", "合作建议"]):
                if "/cases_21/" in url:
                    bonus += 1.7
                if any(token in url for token in ["/pages_2/", "/pages_17/", "/pages_33/", "/pages_34/"]):
                    bonus += 0.1
                if "/photoes_10/" in url:
                    bonus -= 0.6
                if any(term in haystack for term in ["项目名称", "施工时间", "工程案例", "项目案例", "合作客户", "有限公司"]):
                    bonus += 0.7
                if any(term in haystack for term in ["协会简介", "委员会简介", "会员名单", "秘书处"]):
                    bonus -= 1.2

        return bonus

    def _policy_general_section_role_bonus(
        self,
        item: EvidenceItem,
        section: SectionMaterial,
        query_intent: str,
    ) -> float:
        if query_intent != "policy_general":
            return 0.0

        heading = section.heading
        title = item.title
        evidence_text = " ".join([item.title, item.summary, item.excerpt])
        bonus = 0.0
        is_notice_like = any(term in title for term in ["通知", "印发", "发布"])
        is_qa_like = "答记者问" in title
        is_interpretation_two_like = "解读之二" in title
        is_interpretation_three_like = "解读之三" in title
        is_general_interpretation_like = (
            "解读" in title or "政策解读" in title or "发展改革委" in title
        )

        if ("背景" in heading or "现实问题" in heading) and (
            is_notice_like or item.doc_subtype == "policy.notice"
        ):
            bonus += 1.1
        if ("背景" in heading or "现实问题" in heading) and is_qa_like:
            bonus -= 0.55
        if ("背景" in heading or "现实问题" in heading) and (
            is_interpretation_two_like or is_interpretation_three_like
        ):
            bonus -= 0.85
        if ("背景" in heading or "现实问题" in heading) and item.source_id == "ndrc_policy":
            bonus += 0.35
        if ("背景" in heading or "现实问题" in heading) and "重点方向" in evidence_text:
            bonus += 0.3
        if ("背景" in heading or "现实问题" in heading) and item.source_id == "ndrc_policy" and any(
            term in evidence_text for term in ["行动方案", "重点方向", "重点任务"]
        ):
            bonus += 1.0
        if ("响应" in heading or "变化" in heading) and is_qa_like:
            bonus += 1.45
        if ("响应" in heading or "变化" in heading) and is_interpretation_two_like:
            bonus -= 0.85
        if ("响应" in heading or "变化" in heading) and is_interpretation_three_like:
            bonus -= 0.25
        if ("响应" in heading or "变化" in heading) and is_notice_like:
            bonus -= 0.55
        if ("响应" in heading or "变化" in heading) and any(
            term in evidence_text for term in ["重点任务", "推进", "实施", "抓手", "答记者问"]
        ):
            bonus += 0.45
        if ("建议" in heading or "价值" in heading or "下一步" in heading) and (
            is_general_interpretation_like
        ):
            bonus += 1.05
        if ("建议" in heading or "价值" in heading or "下一步" in heading) and is_interpretation_two_like:
            bonus += 1.35
        if ("建议" in heading or "价值" in heading or "下一步" in heading) and is_interpretation_three_like:
            bonus += 0.55
        if ("建议" in heading or "价值" in heading or "下一步" in heading) and is_qa_like:
            bonus -= 0.65
        if ("建议" in heading or "价值" in heading or "下一步" in heading) and is_notice_like:
            bonus -= 0.95
        if ("建议" in heading or "价值" in heading or "下一步" in heading) and any(
            term in evidence_text for term in ["应用价值", "绿色转型", "下一步", "取得实效"]
        ):
            bonus += 0.7
        return bonus

    def _authority_bonus(
        self,
        item: EvidenceItem,
        query_intent: str,
        preferred_subtypes: Sequence[str],
    ) -> float:
        if not query_intent.startswith("policy_"):
            return 0.0

        bonus = 0.0
        source_id_bonus = {
            "ndrc_policy": 0.9,
            "miit_policy": 0.25 if query_intent == "policy_general" else 0.85,
            "gov_cn_policy": 0.75,
            "samr_standard": 0.8,
            "news_cn_industry": 0.2,
            "chpa_industry": -0.45,
        }
        bonus += source_id_bonus.get(item.source_id, 0.0)

        source_name = item.source_name.lower()
        if any(
            keyword in source_name
            for keyword in ["国家发改委", "工信部", "中国政府网", "国家标准信息公共服务平台"]
        ):
            bonus += 0.25
        if query_intent == "policy_general" and self._looks_like_policy_mirror_page(item):
            bonus -= 0.55
        if item.source_category == "policy":
            bonus += 0.35
        if item.source_category in {"industry_news", "industry"} and not self._has_policy_or_standard_signal(item):
            bonus -= 0.55

        if item.doc_subtype.startswith("event.") and preferred_subtypes:
            bonus -= 0.35
        return bonus

    def _substantive_signal_bonus(
        self,
        item: EvidenceItem,
        query_intent: str,
        preferred_subtypes: Sequence[str],
    ) -> float:
        haystack = " ".join(
            [item.title, item.summary, item.excerpt, " ".join(item.tags)]
        ).lower()
        bonus = 0.0
        strong_terms = [
            "明确",
            "提出",
            "要求",
            "支持",
            "通知",
            "方案",
            "意见",
            "解读",
            "指南",
            "标准",
            "目标",
            "实施",
        ]
        if any(term in haystack for term in strong_terms):
            bonus += 0.25
        if re.search(r"\d", haystack):
            bonus += 0.12
        if len((item.excerpt or item.summary or "").strip()) >= 36:
            bonus += 0.08

        if query_intent.startswith("policy_") and item.doc_subtype.startswith("event."):
            bonus -= 0.55
        if preferred_subtypes and item.doc_subtype not in preferred_subtypes and item.doc_subtype.startswith("event."):
            bonus -= 0.2
        return bonus

    def _credibility_bonus(
        self,
        item: EvidenceItem,
        *,
        section_text: str,
        query_intent: str,
        preferred_subtypes: Sequence[str],
    ) -> float:
        bonus = 0.0
        title = item.title.lower()
        summary = item.summary.lower()
        url = item.url.lower()
        combined = " ".join([title, summary, item.excerpt.lower(), url])

        if self._looks_like_search_or_aggregate(item):
            bonus -= 1.1
        if self._looks_like_generic_pdf_index(item):
            bonus -= 1.0

        if query_intent.startswith("policy_") and item.doc_subtype.startswith("event."):
            bonus -= 1.1
            if item.source_category in {"industry_news", "industry"} or item.source_id == "chpa_industry":
                bonus -= 0.8
        elif (
            query_intent.startswith("policy_")
            and item.source_category in {"industry_news", "industry"}
            and not self._has_policy_or_standard_signal(item)
        ):
            bonus -= 1.1

        if query_intent == "policy_standard":
            if self._has_formal_standard_signal(item):
                bonus += 0.5
            else:
                bonus -= 0.65

        if not query_intent.startswith("policy_"):
            section_needs_policy = any(token in section_text for token in ["政策", "通知", "标准", "规程", "规范"])
            if item.source_category == "policy" and not section_needs_policy:
                bonus -= 0.8
            if item.doc_subtype.startswith("event.") and "论坛" not in section_text and "年会" not in section_text:
                bonus -= 0.9
            if self._section_prefers_technical_evidence(section_text):
                if any(term in combined for term in ["温度", "湿度", "风速", "cop", "含水率", "工艺", "参数", "干化", "脱水", "复水"]):
                    bonus += 0.35
                if any(term in title for term in ["培训", "论坛", "年会", "结业", "启动会"]):
                    bonus -= 1.0

        if preferred_subtypes and not self._is_viable_primary_evidence(item, query_intent):
            bonus -= 0.4

        if re.search(r"\b20\d{2}\b", combined):
            bonus += 0.05
        return bonus

    def _tokenize(self, text: str) -> List[str]:
        compact = re.sub(r"\s+", "", text.lower())
        if len(compact) <= 4:
            return [compact] if compact else []

        tokens = {compact}
        tokens.update(compact[i : i + 2] for i in range(len(compact) - 1))
        return sorted(tokens, key=len, reverse=True)

    def _build_writing_hint(
        self, section: SectionMaterial, selected: Sequence[EvidenceItem]
    ) -> str:
        if not selected:
            return "围绕章节目标展开，但当前证据较少，保持表达克制。"

        source_names = ", ".join(sorted({item.source_name for item in selected}))
        return "先说明“{0}”，再结合来自 {1} 的证据展开。".format(
            section.objective, source_names
        )

    def _build_citation_notes(self, sections: Sequence[SectionMaterial]) -> List[str]:
        notes: List[str] = []
        seen = set()

        for section in sections:
            for item in section.selected_evidence:
                note = "{0} -> {1}".format(item.title, item.url)
                if note not in seen:
                    notes.append(note)
                    seen.add(note)

        return notes

    def _needs_external_policy_support(
        self,
        pool: Sequence[EvidenceItem],
        query_intent: str,
    ) -> bool:
        if not query_intent.startswith("policy_"):
            return False
        viable_items = [
            item for item in pool if self._is_viable_primary_evidence(item, query_intent)
        ]
        return not viable_items

    def _is_viable_primary_evidence(
        self,
        item: EvidenceItem,
        query_intent: str,
        preferred_subtypes: Sequence[str] = (),
    ) -> bool:
        if self._looks_like_search_or_aggregate(item) or self._looks_like_generic_pdf_index(item):
            return False
        if query_intent.startswith("policy_") and item.doc_subtype.startswith("event."):
            return False
        if (
            query_intent.startswith("policy_")
            and self._looks_like_policy_noise_event(item)
            and not (
                query_intent == "policy_standard"
                and item.doc_subtype == "policy.standard"
                and self._has_formal_standard_signal(item)
            )
        ):
            return False
        if (
            query_intent.startswith("policy_")
            and item.source_category in {"industry_news", "industry"}
            and not self._has_policy_or_standard_signal(item)
        ):
            return False
        if query_intent == "policy_general" and not self._matches_policy_topic_focus(item):
            return False
        if query_intent == "policy_general" and self._looks_like_policy_mirror_page(item):
            return False
        if query_intent == "policy_standard":
            if preferred_subtypes and item.doc_subtype in preferred_subtypes and item.doc_subtype != "policy.standard":
                return True
            return self._has_formal_standard_signal(item)
        if query_intent == "technical_general":
            if item.doc_subtype.startswith("event."):
                return False
            if item.source_category == "policy" and item.doc_subtype not in {"policy.guide"}:
                return False
            return self._is_technical_section_evidence(item)
        return True

    def _post_filter_section_evidence(
        self,
        *,
        section: SectionMaterial,
        selected: Sequence[EvidenceItem],
        query_intent: str,
        technical_like_task: bool,
        task_topic: str,
    ) -> List[EvidenceItem]:
        if not selected:
            return []
        if query_intent == "policy_standard":
            section_text = " ".join([section.heading, section.objective] + section.key_points)
            filtered = [
                item
                for item in selected
                if self._is_current_standard_evidence(item)
                and self._matches_standard_section_scope(section, item)
            ]
            if not filtered and self._section_requires_operational_standard(section_text):
                filtered = [
                    item
                    for item in selected
                    if self._has_formal_standard_signal(item)
                    and not self._looks_like_standard_background_only_item(item)
                    and self._matches_standard_section_scope(section, item)
                    and not self._looks_like_standard_topic_policy_noise(item)
                ]
            if not filtered and self._section_allows_standard_followup_guidance(section_text):
                filtered = [
                    item
                    for item in selected
                    if item.source_category == "policy"
                    and item.doc_subtype in {"policy.notice", "policy.guide"}
                    and self._has_standard_operational_signal(item)
                    and self._matches_standard_section_scope(section, item)
                    and not self._looks_like_standard_topic_policy_noise(item)
                ]
            if not filtered:
                if self._section_requires_operational_standard(section_text):
                    filtered = [
                        item
                        for item in selected
                        if self._has_formal_standard_signal(item)
                        and not self._looks_like_standard_background_only_item(item)
                        and self._matches_standard_section_scope(section, item)
                        and not self._looks_like_standard_topic_policy_noise(item)
                    ]
                else:
                    filtered = [
                        item
                        for item in selected
                        if self._has_formal_standard_signal(item)
                        and self._matches_standard_section_scope(section, item)
                        and not self._looks_like_standard_topic_policy_noise(item)
                    ]
            return filtered[:1]
        if technical_like_task and self._section_prefers_technical_evidence(
            " ".join([section.heading, section.objective] + section.key_points)
        ):
            section_text = " ".join([section.heading, section.objective] + section.key_points)
            if any(token in section_text for token in ["质量控制", "实施建议", "验证"]):
                external_delivery_items = [
                    item
                    for item in selected
                    if item.source_type.value == "external"
                    and any(
                        term in " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
                        for term in [
                            "现场勘察",
                            "优化方案",
                            "质检",
                            "交付",
                            "安装调试",
                            "工艺标准",
                            "品质",
                            "质量",
                            "发货",
                            "项目",
                            "改造方案",
                        ]
                    )
                ]
                if external_delivery_items:
                    return [external_delivery_items[0]]
            technical_profile = self._technical_profile_for_topic(task_topic)
            technical_selected = [
                item for item in selected if item.doc_subtype == "internal.technical"
            ]
            if technical_selected:
                selected = list(technical_selected) + [
                    item for item in selected if item.doc_subtype != "internal.technical"
                ]
            filtered = [
                item
                for item in selected
                if self._is_technical_section_evidence(item)
                and self._matches_technical_section_scope(section, item, task_topic=task_topic)
            ]
            if not filtered and "中药材" in task_topic:
                filtered = [
                    item
                    for item in selected
                    if "example.com/external/" not in str(item.url).lower()
                    if any(
                        term in " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
                        for term in ["中药材", "药材", "饮片", "制药", "药业", "医药"]
                    )
                    and not any(
                        term in " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
                        for term in ["粮食", "粮机", "喷涂生产", "车间烟尘处理", "发酵设备"]
                    )
                ]
            if technical_profile == "herb":
                filtered = [
                    item
                    for item in filtered
                    if self._has_direct_technical_domain_anchor(item, technical_profile)
                ]
            if not filtered:
                filtered = [
                    item
                    for item in selected
                    if item.doc_subtype == "internal.technical"
                    and self._matches_technical_section_scope(section, item, task_topic=task_topic)
                ]
                if technical_profile == "herb":
                    filtered = [
                        item
                        for item in filtered
                        if self._has_direct_technical_domain_anchor(item, technical_profile)
                    ]
            return filtered[:1]
        if query_intent == "policy_general":
            section_text = " ".join([section.heading, section.objective] + section.key_points)
            filtered = [
                item
                for item in selected
                if self._matches_policy_topic_focus(item)
                and self._matches_policy_general_section_scope(section_text, item)
            ]
            if filtered and ("背景" in section_text or "现实问题" in section_text):
                ndrc_items = [item for item in filtered if item.source_id == "ndrc_policy"]
                if ndrc_items:
                    filtered = ndrc_items
            if filtered:
                return filtered[:1]
        if query_intent in {"company_intro", "company_capability", "company_service", "company_advantage"}:
            filtered = self._filter_company_intro_section_evidence(section, selected)
            if filtered:
                return filtered[:1]
        return list(selected[:1] if query_intent.startswith("policy_") else selected)

    def _filter_company_intro_section_evidence(
        self,
        section: SectionMaterial,
        selected: Sequence[EvidenceItem],
    ) -> List[EvidenceItem]:
        heading = section.heading
        if not selected:
            return []

        if any(token in heading for token in ["设备定位", "适用场景"]):
            external_scene_items = [
                item
                for item in selected
                if item.source_type.value == "external"
                and any(
                    token in " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
                    for token in ["污泥", "减量化", "应用", "项目", "热泵", "干化"]
                )
            ]
            if external_scene_items:
                return external_scene_items
            scene_items = [
                item
                for item in selected
                if any(
                    token in item.url.lower()
                    for token in ["/pages_17/", "/pages_33/", "/pages_34/", "kb://pages-17", "kb://pages-33", "kb://pages-34"]
                )
            ]
            if scene_items:
                return scene_items

        if any(token in heading for token in ["客户价值", "合作建议"]):
            case_items = [
                item
                for item in selected
                if item.doc_subtype == "internal.case_collection"
                or "/cases_" in item.url.lower()
            ]
            if case_items:
                return case_items

            preferred_items = [
                item
                for item in selected
                if any(
                    token in item.url.lower()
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
                )
                and not self._looks_like_company_intro_association_noise(item)
            ]
            if preferred_items:
                return preferred_items

            filtered = [
                item
                for item in selected
                if not self._looks_like_company_intro_association_noise(item)
            ]
            if filtered:
                return filtered
            return list(selected)

        if any(token in heading for token in ["实施价值", "选型建议"]):
            external_policy_or_news = [
                item
                for item in selected
                if item.source_type.value == "external"
                and item.source_category in {"policy", "industry_news", "industry"}
            ]
            if external_policy_or_news:
                return external_policy_or_news
            case_or_route_items = [
                item
                for item in selected
                if item.doc_subtype == "internal.case_collection"
                or any(
                    token in item.url.lower()
                    for token in ["/cases_21/", "/pages_34/", "kb://cases-21", "kb://pages-34"]
                )
            ]
            if case_or_route_items:
                return case_or_route_items

        if any(token in heading for token in ["企业背景", "业务定位"]):
            background_items = [
                item for item in selected if "/pages_7/" in item.url.lower()
            ]
            if background_items:
                return background_items

        if any(token in heading for token in ["产品体系", "核心能力"]):
            product_items = [
                item
                for item in selected
                if any(token in item.url.lower() for token in ["/pages_17/", "/pages_33/", "/pages_34/", "/pages_2/"])
            ]
            if product_items:
                return product_items

        return list(selected)

    def _looks_like_company_intro_association_noise(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.url]).lower()
        if any(term in haystack for term in ["委员会简介", "协会简介", "会员名单", "秘书处", "分会介绍"]):
            return True
        if "chpa.org.cn" in haystack and "广东吉康" not in haystack and "吉康环境" not in haystack:
            return True
        return False

    def _stabilize_technical_section_evidence(
        self,
        *,
        section: SectionMaterial,
        selected: Sequence[EvidenceItem],
        ranked: Sequence[EvidenceItem],
        task_topic: str,
    ) -> List[EvidenceItem]:
        section_text = " ".join([section.heading, section.objective] + section.key_points)
        external_candidates = [
            item
            for item in ranked
            if item.source_type.value == "external"
            and item.doc_subtype == "internal.technical"
            and self._is_technical_section_evidence(item)
            and self._matches_technical_section_scope(section, item, task_topic=task_topic)
        ]
        if any(token in section_text for token in ["场景", "现实问题", "痛点"]):
            external_scenario_candidate = self._find_best_external_technical_candidate(
                candidates=external_candidates,
                required_terms=self._technical_scenario_required_terms(task_topic),
            )
            if external_scenario_candidate is not None:
                return [external_scenario_candidate]

        if any(token in section_text for token in ["场景", "现实问题", "痛点"]):
            scenario_candidate = self._find_ranked_technical_candidate(
                ranked=ranked,
                task_topic=task_topic,
                section=section,
                required_terms=self._technical_scenario_required_terms(task_topic),
            )
            if scenario_candidate is not None:
                return [scenario_candidate]

        if any(token in section_text for token in ["技术原理", "参数边界"]):
            external_principle_candidate = self._find_best_external_technical_candidate(
                candidates=external_candidates,
                required_terms=[
                    "40~60",
                    "极干空气",
                    "闭式循环",
                    "高温热源",
                    "除湿冷源",
                    "热回收",
                    "湿度梯度",
                    "工艺参数",
                    "技术创新",
                ],
            )
            if external_principle_candidate is not None:
                supplemental_candidates = self._collect_distinct_technical_candidates(
                    ranked=ranked,
                    task_topic=task_topic,
                    section=section,
                    primary_item=external_principle_candidate,
                    required_terms=[
                        "工艺参数",
                        "温度",
                        "湿度",
                        "含水率",
                        "监测",
                        "检测",
                        "测试",
                        "能效",
                        "评估",
                    ],
                    limit=1,
                    allow_relaxed_scope=True,
                )
                return [external_principle_candidate] + supplemental_candidates
            principle_candidate = self._find_ranked_technical_candidate(
                ranked=ranked,
                task_topic=task_topic,
                section=section,
                required_terms=[
                    "40~60",
                    "极干空气",
                    "闭式循环",
                    "高温热源",
                    "除湿冷源",
                    "热回收",
                    "湿度梯度",
                    "工艺参数",
                ],
            )
            if principle_candidate is not None:
                supplemental_candidates = self._collect_distinct_technical_candidates(
                    ranked=ranked,
                    task_topic=task_topic,
                    section=section,
                    primary_item=principle_candidate,
                    required_terms=[
                        "工艺参数",
                        "温度",
                        "湿度",
                        "含水率",
                        "监测",
                        "检测",
                        "测试",
                        "能效",
                        "评估",
                    ],
                    limit=1,
                    allow_relaxed_scope=True,
                )
                return [principle_candidate] + supplemental_candidates
            generic_principle_candidate = self._find_profileless_technical_backbone_candidate(
                ranked=ranked,
                section=section,
                required_terms=[
                    "40~60",
                    "极干空气",
                    "闭式循环",
                    "高温热源",
                    "除湿冷源",
                    "热回收",
                    "湿度梯度",
                    "工艺参数",
                    "技术创新",
                ],
            )
            if generic_principle_candidate is not None:
                supplemental_candidates = self._collect_distinct_technical_candidates(
                    ranked=ranked,
                    task_topic=task_topic,
                    section=section,
                    primary_item=generic_principle_candidate,
                    required_terms=[
                        "工艺参数",
                        "温度",
                        "湿度",
                        "含水率",
                        "监测",
                        "检测",
                        "测试",
                        "能效",
                        "评估",
                    ],
                    limit=1,
                    allow_relaxed_scope=True,
                )
                return [generic_principle_candidate] + supplemental_candidates

        if any(token in section_text for token in ["质量控制", "实施建议", "验证"]):
            technical_profile = self._technical_profile_for_topic(task_topic)
            if technical_profile == "food":
                food_quality_support_candidate: EvidenceItem | None = None
                food_quality_terms = [
                    "质量",
                    "品质",
                    "质检",
                    "交付",
                    "交货",
                    "工艺标准",
                    "安装调试",
                    "现场勘察",
                    "方案优化",
                ]
                for item in ranked:
                    if item.doc_subtype != "internal.technical":
                        continue
                    if not self._is_technical_section_evidence(item):
                        continue
                    if self._looks_like_technical_backbone_page(item):
                        continue
                    haystack = " ".join(
                        [item.title, item.summary, item.excerpt, " ".join(item.tags)]
                    )
                    if not any(term in haystack for term in food_quality_terms):
                        continue
                    if self._has_direct_technical_domain_anchor(item, technical_profile):
                        food_quality_support_candidate = item
                        break
                    if self._matches_relaxed_technical_support_scope(
                        section=section,
                        item=item,
                        required_terms=food_quality_terms,
                    ):
                        food_quality_support_candidate = item
                        break
                if (
                    food_quality_support_candidate is not None
                    and not self._looks_like_technical_backbone_page(
                        food_quality_support_candidate
                    )
                ):
                    supplemental_candidates = self._collect_distinct_technical_candidates(
                        ranked=ranked,
                        task_topic=task_topic,
                        section=section,
                        primary_item=food_quality_support_candidate,
                        required_terms=[
                            "项目",
                            "案例",
                            "改造方案",
                            "食品加工场景",
                            "应用场景",
                            "全密闭",
                            "无气体泄露",
                            "尾气处理",
                            "冷凝水",
                            "排放",
                            "监测",
                        ],
                        limit=1,
                        allow_relaxed_scope=True,
                    )
                    return [food_quality_support_candidate] + supplemental_candidates
            if selected:
                selected_external_case = [
                    item
                    for item in selected
                    if item.source_type.value == "external"
                    and any(
                        term in " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
                        for term in [
                            "现场勘察",
                            "优化方案",
                            "质检",
                            "交付",
                            "安装调试",
                            "工艺标准",
                            "品质",
                            "质量",
                            "发货",
                            "项目",
                        ]
                    )
                ]
                if selected_external_case:
                    supplemental_candidates = self._collect_distinct_technical_candidates(
                        ranked=ranked,
                        task_topic=task_topic,
                        section=section,
                        primary_item=selected_external_case[0],
                        required_terms=[
                            "质检",
                            "交付",
                            "工艺标准",
                            "安装调试",
                            "全密闭",
                            "无气体泄露",
                            "尾气处理",
                            "冷凝水",
                            "排放",
                            "监测",
                        ],
                        limit=1,
                        allow_relaxed_scope=True,
                    )
                    return [selected_external_case[0]] + supplemental_candidates
            quality_case_candidate = self._find_best_external_technical_candidate(
                candidates=external_candidates,
                required_terms=[
                    "现场勘察",
                    "优化方案",
                    "质检",
                    "交付",
                    "安装调试",
                    "工艺标准",
                    "发货",
                    "项目",
                    "首次",
                    "食品加工场景",
                    "应用于食品加工",
                    "改造方案",
                ],
            )
            if quality_case_candidate is not None:
                supplemental_candidates = self._collect_distinct_technical_candidates(
                    ranked=ranked,
                    task_topic=task_topic,
                    section=section,
                    primary_item=quality_case_candidate,
                    required_terms=[
                        "质检",
                        "交付",
                        "工艺标准",
                        "安装调试",
                        "全密闭",
                        "无气体泄露",
                        "尾气处理",
                        "冷凝水",
                        "排放",
                        "监测",
                    ],
                    limit=1,
                    allow_relaxed_scope=True,
                )
                return [quality_case_candidate] + supplemental_candidates
            quality_control_candidate = self._find_ranked_technical_candidate(
                ranked=ranked,
                task_topic=task_topic,
                section=section,
                required_terms=[
                    "全密闭",
                    "无气体泄露",
                    "尾气处理",
                    "冷凝水",
                    "废气",
                    "粉尘",
                    "排放",
                    "控制",
                    "监测",
                    "现场勘察",
                    "优化方案",
                    "质检",
                    "交付",
                    "安装调试",
                    "工艺标准",
                ],
            )
            if (
                quality_control_candidate is not None
                and not self._looks_like_technical_backbone_page(quality_control_candidate)
            ):
                supplemental_candidates = self._collect_distinct_technical_candidates(
                    ranked=ranked,
                    task_topic=task_topic,
                    section=section,
                    primary_item=quality_control_candidate,
                    required_terms=[
                        "项目",
                        "案例",
                        "改造方案",
                        "发货",
                        "食品加工场景",
                        "现场勘察",
                        "方案优化",
                    ],
                    limit=1,
                    allow_relaxed_scope=True,
                )
                return [quality_control_candidate] + supplemental_candidates
            quality_project_candidate = self._find_ranked_technical_candidate(
                ranked=ranked,
                task_topic=task_topic,
                section=section,
                required_terms=[
                    "项目",
                    "案例",
                    "改造方案",
                    "应用场景",
                    "首次",
                    "食品加工场景",
                    "发货",
                ],
            )
            if quality_project_candidate is not None:
                supplemental_candidates = self._collect_distinct_technical_candidates(
                    ranked=ranked,
                    task_topic=task_topic,
                    section=section,
                    primary_item=quality_project_candidate,
                    required_terms=[
                        "质检",
                        "交付",
                        "工艺标准",
                        "安装调试",
                        "全密闭",
                        "无气体泄露",
                        "尾气处理",
                        "冷凝水",
                        "排放",
                        "监测",
                    ],
                    limit=1,
                    allow_relaxed_scope=True,
                )
                return [quality_project_candidate] + supplemental_candidates

        if any(token in section_text for token in ["技术原理", "参数边界", "质量控制", "实施建议", "验证"]):
            return []

        if selected:
            return list(selected[:1])

        recovered = self._find_ranked_technical_candidate(
            ranked=ranked,
            task_topic=task_topic,
            section=section,
        )
        return [recovered] if recovered is not None else []

    def _collect_distinct_technical_candidates(
        self,
        *,
        ranked: Sequence[EvidenceItem],
        task_topic: str,
        section: SectionMaterial,
        primary_item: EvidenceItem,
        required_terms: Sequence[str],
        limit: int = 1,
        allow_relaxed_scope: bool = False,
    ) -> List[EvidenceItem]:
        primary_key = self._evidence_key(primary_item)
        selected: List[EvidenceItem] = []
        seen = {primary_key}
        technical_profile = self._technical_profile_for_topic(task_topic)
        relaxed_scope_enabled = allow_relaxed_scope and technical_profile in {
            "food",
            "generic",
        }
        for item in ranked:
            item_key = self._evidence_key(item)
            if item_key in seen:
                continue
            if item.doc_subtype != "internal.technical":
                continue
            if not self._is_technical_section_evidence(item):
                continue
            if technical_profile != "generic" and not self._has_direct_technical_domain_anchor(
                item, technical_profile
            ):
                if not relaxed_scope_enabled:
                    continue
                if technical_profile == "food" and not any(
                    term in " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
                    for term in (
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
                    )
                ):
                    continue
            if not self._matches_technical_section_scope(section, item, task_topic=task_topic):
                if not relaxed_scope_enabled or not self._matches_relaxed_technical_support_scope(
                    section=section,
                    item=item,
                    required_terms=required_terms,
                ):
                    continue
            haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
            if required_terms and not any(term in haystack for term in required_terms):
                continue
            selected.append(item)
            seen.add(item_key)
            if len(selected) >= limit:
                break
        return selected

    def _matches_relaxed_technical_support_scope(
        self,
        *,
        section: SectionMaterial,
        item: EvidenceItem,
        required_terms: Sequence[str],
    ) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        if required_terms and not any(term in haystack for term in required_terms):
            return False
        section_text = " ".join([section.heading, section.objective] + section.key_points)
        if any(token in section_text for token in ["技术原理", "参数边界", "工艺", "模块"]):
            return any(
                token in haystack
                for token in ["检测", "监测", "测试", "能效", "评估", "温度", "湿度", "含水率", "技术改进建议"]
            )
        if any(token in section_text for token in ["质量控制", "实施建议", "验证"]):
            return any(
                token in haystack
                for token in [
                    "质检",
                    "交付",
                    "工艺标准",
                    "安装调试",
                    "发货",
                    "现场勘察",
                    "方案优化",
                    "全密闭",
                    "无气体泄露",
                    "尾气处理",
                    "冷凝水",
                    "排放",
                    "监测",
                ]
            )
        return False

    def _find_best_external_technical_candidate(
        self,
        *,
        candidates: Sequence[EvidenceItem],
        required_terms: Sequence[str],
    ) -> EvidenceItem | None:
        best_item: EvidenceItem | None = None
        best_score: tuple[int, float] | None = None
        for item in candidates:
            haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
            if required_terms and not any(term in haystack for term in required_terms):
                continue
            score = (
                sum(1 for term in required_terms if term in haystack),
                float(item.score),
            )
            if best_score is None or score > best_score:
                best_item = item
                best_score = score
        return best_item

    def _technical_scenario_required_terms(self, task_topic: str) -> List[str]:
        lowered_topic = task_topic.lower()
        if any(term in lowered_topic for term in ["中药材", "药材", "饮片"]):
            return ["中药材", "药材", "饮片", "药材加工", "品质", "含水率", "检测"]
        if any(term in lowered_topic for term in ["污泥", "污水处理"]):
            return ["污泥", "污水处理", "减量化", "全密闭", "冷凝水", "排放"]
        if any(term in lowered_topic for term in ["食品", "果蔬", "坚果", "夏威夷果"]):
            return ["食品", "食品加工", "果蔬", "坚果", "烘干", "品质"]
        if any(term in lowered_topic for term in ["低温干化", "低温除湿", "干化技术", "技术方案"]):
            return [
                "应用场景",
                "改造方案",
                "项目",
                "能耗",
                "热效率低",
                "天然气消耗量大",
                "痛点",
                "质量",
                "检测",
            ]
        return ["应用", "场景", "项目", "改造方案", "能耗", "痛点"]

    def _technical_profile_for_topic(self, task_topic: str) -> str:
        lowered_topic = task_topic.lower()
        if any(term in lowered_topic for term in ["中药材", "药材", "饮片", "制药", "药业", "医药"]):
            return "herb"
        if any(term in lowered_topic for term in ["污泥", "污水处理"]):
            return "sludge"
        if any(term in lowered_topic for term in ["食品", "果蔬", "坚果", "夏威夷果"]):
            return "food"
        return "generic"

    def _has_direct_technical_domain_anchor(self, item: EvidenceItem, technical_profile: str) -> bool:
        if technical_profile == "generic":
            return True
        anchor_mapping = {
            "herb": ["中药材", "药材", "饮片", "制药", "药业", "医药"],
            "sludge": ["污泥", "污水处理", "污水处理厂", "减量化"],
            "food": ["食品", "食品加工", "果蔬", "坚果", "农产品"],
        }
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        return any(term in haystack for term in anchor_mapping.get(technical_profile, []))

    def _find_ranked_technical_candidate(
        self,
        *,
        ranked: Sequence[EvidenceItem],
        task_topic: str,
        section: SectionMaterial,
        required_terms: Sequence[str] = (),
    ) -> EvidenceItem | None:
        best_item: EvidenceItem | None = None
        best_score: tuple[int, float] | None = None
        technical_profile = self._technical_profile_for_topic(task_topic)
        for item in ranked:
            if item.doc_subtype != "internal.technical":
                continue
            if not self._is_technical_section_evidence(item):
                continue
            if technical_profile != "generic" and not self._has_direct_technical_domain_anchor(
                item, technical_profile
            ):
                continue
            haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
            if required_terms:
                if not any(term in haystack for term in required_terms):
                    continue
            if not self._matches_technical_section_scope(section, item, task_topic=task_topic):
                continue
            if not required_terms:
                return item
            term_hits = sum(1 for term in required_terms if term in haystack)
            candidate_score = (term_hits, int(item.score * 1000))
            if best_score is None or candidate_score > best_score:
                best_item = item
                best_score = candidate_score
        return best_item

    def _find_profileless_technical_backbone_candidate(
        self,
        *,
        ranked: Sequence[EvidenceItem],
        section: SectionMaterial,
        required_terms: Sequence[str],
    ) -> EvidenceItem | None:
        best_item: EvidenceItem | None = None
        best_score: tuple[int, int] | None = None
        for item in ranked:
            if item.doc_subtype != "internal.technical":
                continue
            if not self._is_technical_section_evidence(item):
                continue
            if not self._matches_technical_section_scope(section, item, task_topic=""):
                continue
            haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
            if required_terms and not any(term in haystack for term in required_terms):
                continue
            if not any(
                marker in haystack or marker in item.url.lower()
                for marker in [
                    "技术创新",
                    "极干空气",
                    "闭式循环",
                    "热回收",
                    "/pages_14/",
                    "kb://pages-14",
                ]
            ):
                continue
            term_hits = sum(1 for term in required_terms if term in haystack)
            candidate_score = (term_hits, int(item.score * 1000))
            if best_score is None or candidate_score > best_score:
                best_item = item
                best_score = candidate_score
        return best_item

    def _matches_policy_topic_focus(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        strong_topic_terms = ["热泵"]
        if any(term in haystack for term in strong_topic_terms):
            return True
        paired_terms = [
            ("节能", "降碳"),
            ("绿色", "转型"),
            ("清洁", "供暖"),
        ]
        return any(all(term in haystack for term in group) for group in paired_terms)

    def _matches_policy_general_section_scope(self, section_text: str, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        if "背景" in section_text or "现实问题" in section_text:
            return any(term in haystack for term in ["通知", "印发", "行动方案", "目标", "重点任务"])
        if "响应" in section_text or "变化" in section_text:
            return any(term in haystack for term in ["答记者问", "重点任务", "实施", "推进", "升级"])
        if "建议" in section_text or "价值" in section_text or "下一步" in section_text:
            if item.source_id not in {"ndrc_policy", "gov_cn_policy"}:
                return False
            return any(term in haystack for term in ["解读之二", "绿色转型", "应用价值", "落地", "下一步"])
        return True

    def _matches_standard_section_scope(self, section: SectionMaterial, item: EvidenceItem) -> bool:
        section_text = " ".join([section.heading, section.objective] + section.key_points)
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        if any(token in section_text for token in ["存储", "运输", "储运"]):
            return any(
                token in haystack
                for token in ["存储", "运输", "仓储", "装卸", "搬运", "包装", "防撞", "倾角", "堆放"]
            )
        if "安装" in section_text and all(token not in section_text for token in ["实施影响", "后续", "建议"]):
            return any(token in haystack for token in ["安装", "吊装", "施工", "验收", "防水层"])
        if "维修" in section_text and all(token not in section_text for token in ["实施影响", "后续", "建议"]):
            return any(token in haystack for token in ["维修", "检修", "保养", "冷媒", "故障"])
        if "实施影响" in section_text or "核心要求" in section_text:
            return any(
                token in haystack
                for token in ["维修", "检修", "存储", "运输", "仓储", "装卸", "包装", "人员资质", "安全操作"]
            )
        if "建议" in section_text or "后续" in section_text:
            return any(
                token in haystack
                for token in ["存储", "运输", "仓储", "装卸", "包装", "维修", "检修", "安全操作", "人员资质"]
            )
        return True

    def _section_requires_operational_standard(self, section_text: str) -> bool:
        return any(token in section_text for token in ["实施影响", "核心要求", "建议", "后续"])

    def _section_allows_standard_followup_guidance(self, section_text: str) -> bool:
        return any(token in section_text for token in ["建议", "后续", "实施影响"])

    def _looks_like_standard_background_only_item(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.url])
        return any(
            term in haystack
            for term in ["启动编制", "启动会", "征求意见", "解释说明", "编制背景"]
        )

    def _has_standard_operational_signal(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        scope_terms = [
            "安装",
            "维修",
            "存储",
            "运输",
            "仓储",
            "装卸",
            "包装",
            "吊装",
            "检修",
            "保养",
            "施工",
            "验收",
            "安全操作",
            "人员资质",
        ]
        requirement_terms = [
            "标准",
            "规程",
            "规范",
            "技术要求",
            "要求",
            "资质",
            "实施",
            "执行",
            "宣贯",
            "培训",
            "通知",
            "指南",
        ]
        return any(term in haystack for term in scope_terms) and any(
            term in haystack for term in requirement_terms
        )

    def _matches_technical_section_scope(
        self,
        section: SectionMaterial,
        item: EvidenceItem,
        task_topic: str = "",
    ) -> bool:
        section_text = " ".join([section.heading, section.objective] + section.key_points)
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        technical_profile = "generic"
        lowered_topic = task_topic.lower()
        if any(term in lowered_topic for term in ["中药材", "药材", "饮片"]):
            technical_profile = "herb"
        elif any(term in lowered_topic for term in ["污泥", "污水处理"]):
            technical_profile = "sludge"
        elif any(term in lowered_topic for term in ["食品", "果蔬", "坚果", "夏威夷果"]):
            technical_profile = "food"
        if any(token in section_text for token in ["场景", "现实问题", "痛点"]):
            basic_match = any(
                token in haystack
                for token in [
                    "场景",
                    "痛点",
                    "天然气",
                    "热效率",
                    "能耗",
                    "改造方案",
                    "食品加工",
                    "应用",
                    "项目",
                ]
            )
            if not basic_match:
                return False
            if technical_profile == "herb":
                if not any(token in haystack for token in ["中药材", "药材", "饮片", "制药", "药业", "医药"]):
                    return False
                if any(token in haystack for token in ["发酵", "专利导航", "粮机装备", "喷涂生产", "烟尘处理"]):
                    return False
            if technical_profile == "sludge":
                if not any(token in haystack for token in ["污泥", "污水处理", "减量化", "含水率"]):
                    return False
            if technical_profile == "food":
                if not any(token in haystack for token in ["食品", "食品加工", "果蔬", "坚果", "烘干"]):
                    return False
            return True
        if any(token in section_text for token in ["技术原理", "参数", "工艺", "模块"]):
            if any(
                marker in haystack or marker in item.url.lower()
                for marker in [
                    "技术创新",
                    "极干空气",
                    "闭式循环",
                    "热回收",
                    "/pages_14/",
                    "kb://pages-14",
                    "technical-backbone",
                ]
            ):
                return True
            basic_match = any(
                token in haystack
                for token in ["工艺", "参数", "温度", "湿度", "含水率", "热泵", "除湿", "模块", "控制", "监测", "曲线"]
            )
            if not basic_match:
                return False
            principle_match = any(
                token in haystack
                for token in [
                    "40~60",
                    "极干空气",
                    "闭式循环",
                    "高温热源",
                    "除湿冷源",
                    "热回收",
                    "湿度梯度",
                    "一体化设计",
                    "动态传输",
                ]
            )
            parameter_boundary_match = any(
                token in haystack for token in ["工艺参数", "温度", "湿度", "含水率", "曲线"]
            )
            if not (principle_match or parameter_boundary_match):
                return False
            if technical_profile == "herb":
                if not (
                    any(token in haystack for token in ["中药材", "药材", "饮片", "制药", "药业", "医药"])
                    or any(token in haystack for token in ["40~60", "极干空气", "闭式循环", "除湿冷源"])
                ):
                    return False
                if any(token in haystack for token in ["发酵", "专利导航", "粮机装备", "喷涂生产", "烟尘处理", "夏威夷果"]):
                    return False
            if technical_profile == "sludge":
                if not (
                    any(token in haystack for token in ["污泥", "污水处理", "减量化", "含水率"])
                    or any(token in haystack for token in ["40~60", "极干空气", "闭式循环", "除湿冷源"])
                ):
                    return False
            if technical_profile == "food":
                if not (
                    any(token in haystack for token in ["食品", "食品加工", "果蔬", "坚果", "烘干"])
                    or any(token in haystack for token in ["40~60", "极干空气", "闭式循环", "除湿冷源"])
                ):
                    return False
            return True
        if any(token in section_text for token in ["质量控制", "实施建议", "验证"]):
            basic_match = any(
                token in haystack
                for token in [
                    "质量",
                    "验证",
                    "检测",
                    "监测",
                    "案例",
                    "应用",
                    "实测",
                    "记录",
                    "控制",
                    "质检",
                    "交付",
                    "方案",
                    "优化",
                    "现场勘察",
                    "安装调试",
                    "现场",
                    "调试",
                    "发货",
                    "全密闭",
                    "无气体泄露",
                    "尾气处理",
                    "冷凝水",
                    "废气",
                    "排放",
                    "粉尘",
                ]
            )
            if not basic_match:
                return False
            if technical_profile == "herb":
                if not any(token in haystack for token in ["中药材", "药材", "饮片", "制药", "药业", "医药"]):
                    return False
                if not any(
                    token in haystack
                    for token in ["工艺", "检测", "监测", "实测", "含水率", "干化", "除湿", "质量", "控制"]
                ):
                    return False
            if technical_profile == "sludge":
                if not any(token in haystack for token in ["污泥", "污水处理", "减量化", "全密闭", "冷凝水", "排放"]):
                    return False
            if technical_profile == "food":
                if not any(token in haystack for token in ["食品", "食品加工", "果蔬", "坚果", "烘干", "品质", "质量"]):
                    return False
            return True
        return True

    def _has_formal_standard_signal(self, item: EvidenceItem) -> bool:
        if self._looks_like_search_or_aggregate(item) or self._looks_like_generic_pdf_index(item):
            return False
        haystack = " ".join([item.title, item.summary, item.excerpt, item.url])
        if re.search(
            r"\b(?:GB|GB/T|JB/T|DB/?T|T/[A-Z0-9]+)\s*[-]?\s*\d+(?:\.\d+)?\b",
            haystack,
            flags=re.IGNORECASE,
        ):
            return True
        return any(term in haystack for term in ["规程", "规范", "技术要求"])

    def _is_current_standard_evidence(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.url])
        if not self._has_formal_standard_signal(item):
            return False
        if any(term in haystack for term in ["启动编制", "启动会", "征求意见", "解释说明", "指导目录", "目录"]):
            return False
        if re.search(r"\|\s*20\d{2}-\d{2}-\d{2}\s*\|\s*20\d{2}-\d{2}-\d{2}\s*\|", haystack):
            matches = re.findall(r"20\d{2}-\d{2}-\d{2}", haystack)
            if matches:
                from datetime import datetime

                today = datetime.now().date()
                try:
                    implement_date = datetime.strptime(matches[-1], "%Y-%m-%d").date()
                    if implement_date > today:
                        return False
                except ValueError:
                    return False
        return True

    def _is_technical_section_evidence(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)])
        url = str(item.url).lower()
        if "example.com/external/" in url:
            return False
        if item.doc_subtype.startswith("event."):
            return False
        if item.source_category == "policy" and item.doc_subtype not in {"policy.guide"}:
            return False
        if any(term in haystack for term in ["环境影响报告", "项目报告表", "可行性研究报告", "备案信息"]):
            return False
        if any(term in haystack for term in ["专利导航", "发酵设备", "喷涂生产", "烟尘处理"]):
            return False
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
                "质检",
                "交付",
                "发货",
                "现场勘察",
                "方案优化",
                "安装调试",
                "工艺标准",
            ]
        )

    def _looks_like_technical_backbone_page(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, " ".join(item.tags)]).lower()
        url = str(item.url).lower()
        return any(
            marker in haystack or marker in url
            for marker in [
                "技术创新",
                "极干空气",
                "闭式循环",
                "热回收",
                "/pages_14/",
                "kb://pages-14",
                "technical-backbone",
            ]
        )

    def _looks_like_policy_mirror_page(self, item: EvidenceItem) -> bool:
        url = str(item.url).lower()
        host = urlparse(url).netloc.lower()
        official_hosts = {
            "ndrc.gov.cn",
            "www.ndrc.gov.cn",
            "miit.gov.cn",
            "www.miit.gov.cn",
            "gov.cn",
            "www.gov.cn",
            "samr.gov.cn",
            "www.samr.gov.cn",
            "std.samr.gov.cn",
        }
        if host in official_hosts:
            return False
        title = item.title
        excerpt = item.excerpt
        return any(
            signal in title or signal in excerpt
            for signal in [
                "国家发展改革委等部门关于印发",
                "国家发展改革委有关负责同志就",
                "工业和信息化部等",
                "中国政府网",
            ]
        )

    def _has_policy_or_standard_signal(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.url])
        if self._has_formal_standard_signal(item):
            return True
        return any(
            term in haystack
            for term in [
                "通知",
                "公告",
                "公示",
                "申报",
                "方案",
                "意见",
                "指南",
                "实施方案",
                "路线图",
                "标准",
                "规程",
                "规范",
                "招标",
                "采购",
                "中标",
                "法规",
                "条例",
            ]
        )

    def _looks_like_standard_topic_policy_noise(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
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

    def _section_prefers_technical_evidence(self, section_text: str) -> bool:
        return any(
            token in section_text
            for token in [
                "技术",
                "工艺",
                "参数",
                "质量",
                "案例",
                "能耗",
                "温度",
                "湿度",
                "风速",
                "药材",
                "干化",
                "脱水",
                "复水",
                "核算",
            ]
        )

    def _is_technical_like_task(self, task) -> bool:
        query_intent = infer_query_intent(task)
        if query_intent.startswith("policy_") or query_intent.startswith("company_"):
            return False
        merged = " ".join([task.topic, task.goal, " ".join(task.keywords)])
        return any(
            keyword in merged
            for keyword in ["技术", "工艺", "参数", "干化", "中药材", "温湿度", "能耗", "检测", "除湿", "热泵", "烘干"]
        )

    def _looks_like_search_or_aggregate(self, item: EvidenceItem) -> bool:
        title = item.title.lower()
        url = item.url.lower()
        if any(keyword in title for keyword in ["搜索结果", "检索结果", "标准信息公共服务平台"]):
            return True
        return any(keyword in url for keyword in ["search?", "/search/", "search=", "/list", "/index"])

    def _looks_like_generic_pdf_index(self, item: EvidenceItem) -> bool:
        title = item.title.strip()
        if not title.lower().startswith("[pdf]"):
            return False
        return bool(re.fullmatch(r"\[PDF\]\s*.+\d{4}\s*年\d{1,2}\s*月", title, flags=re.IGNORECASE))

    def _looks_like_policy_noise_event(self, item: EvidenceItem) -> bool:
        haystack = " ".join([item.title, item.summary, item.excerpt, item.query, " ".join(item.tags)])
        return any(
            keyword in haystack
            for keyword in ["大讲堂", "培训", "论坛", "年会", "交流会", "启动会", "结业", "宣讲活动"]
        )
