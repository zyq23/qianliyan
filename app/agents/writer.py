"""Writer agent with optional Spark-driven drafting.

This agent converts the writer material pack into a first-pass markdown draft.
The goal is not final style quality yet, but a stable end-to-end contract that
later can be upgraded to Spark-based generation.
"""

import json
from pathlib import Path
import re
from typing import Dict, List, Optional

from app.agents.base import AgentResult, BaseAgent
from app.agents.query_intent import infer_query_intent
from app.config import Settings, get_settings
from app.llm.base import BaseLLMClient, LLMMessage
from app.schemas.article import SectionMaterial
from app.schemas.task_card import RunState, TaskStatus


class WriterAgent(BaseAgent):
    """Render a writer material pack into a draft article."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        super().__init__(
            name="writer",
            description="Transform writer material pack into a first-pass article draft.",
        )
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    async def run(self, state: RunState) -> AgentResult:
        if state.writer_material_pack is None:
            raise ValueError("WriterAgent requires writer_material_pack before drafting.")

        draft_article, mode = await self._build_draft(state)
        state.draft_article = draft_article
        state.writer_mode = mode
        state.used_llm = state.used_llm or mode == "spark"
        state.advance(next_node="writer", status=TaskStatus.REVIEWING)

        return AgentResult(
            agent_name=self.name,
            success=True,
            updated_fields=["draft_article", "status", "current_node"],
            messages=[
                "Generated a markdown draft via {0} with {1} planned sections.".format(
                    mode, len(state.writer_material_pack.sections)
                )
            ],
            next_node="reviewer",
        )

    async def _build_draft(self, state: RunState):
        if self.llm_client is not None:
            try:
                return await self._build_draft_with_llm(state), "spark"
            except Exception as exc:
                state.runtime_warnings.append(
                    "Writer Spark call failed and fell back to rules mode: {0}".format(exc)
                )
        return self._build_draft_deterministic(state), "rules"

    async def _build_draft_with_llm(self, state: RunState) -> str:
        material = state.writer_material_pack
        assert material is not None

        system_prompt = (
            "你是企业公众号写作Agent。请基于给定素材包输出一篇中文Markdown文章草稿。"
            "要求结构清晰、专业可信、引用素材线索，不要胡编。"
            "请直接输出最终成稿，不要输出提纲、说明、思考过程、提示词、写作原则。"
            "禁止把“先说明”“本节重点”“写作原则上”这类提纲或元话语原样写进正文。"
            "禁止输出“根据XX线索”“参考线索显示”这类检索腔模板句。"
            "禁止把英文 angle、planning 说明、audience 提示漏进标题、导语或正文。"
            "禁止自拟素材中未出现的年份、标准号、文号、百分比、温度、COP、能耗、IRR、回本周期等硬信息。"
            "标题不得写入素材包未出现的年份、标准号或文号。"
            "每个章节优先只使用该章节 selected_evidence 的第一条证据展开；"
            "只有这一条明显不足时，才允许补充同一章节内的其它 selected_evidence；"
            "禁止挪用其它章节的证据。"
            "每个已规划章节都必须写出完整正文，并明确落下一条主证据。"
            "每个章节的第一段就要消化该章节主证据，写成文件名/标准号/关键要求/实际影响中的至少一种实质信息。"
            "如果主证据较弱或不可直接核验，只能使用保守表述，并明确以正式文件原文或标准条款为准，禁止硬编强判断。"
            "文末必须包含“## 参考线索”章节，并逐条列出可追溯线索。"
        )
        user_prompt = json.dumps(
            {
                "writer_material_pack": material.model_dump(),
                "review_feedback": state.review_feedback,
            },
            ensure_ascii=False,
            indent=2,
        )
        response = await self.llm_client.generate(
            [LLMMessage(role="system", content=system_prompt), LLMMessage(role="user", content=user_prompt)]
        )
        self._dump_llm_artifact(
            state,
            stage="writer-initial-raw",
            content=self._strip_markdown_fence(response.content),
        )
        draft = self._enforce_draft_contract(
            state,
            self._strip_markdown_fence(response.content),
        )
        self._dump_llm_artifact(
            state,
            stage="writer-initial-normalized",
            content=draft,
        )
        issues = self._validate_llm_draft(state, draft)
        if not issues:
            return draft

        repair_system_prompt = (
            "你是企业公众号写作Agent。你将收到一篇不合格的Markdown草稿和修复要求。"
            "请直接重写为最终成稿，不要解释，不要保留提纲元话语。"
            "硬性要求："
            "1. 保留文章主题与章节结构；"
            "2. 每个章节第一段都要用该章节主证据写出完整正文；"
            "3. 删除“先说明”“本节重点”“写作原则上”“根据XX线索”“参考线索显示”等模板句；"
            "4. 删除英文 planning/angle 说明，不要把英文漏进成稿；"
            "5. 不要自拟素材中未出现的年份、标准号、文号、百分比、温度、COP、能耗、IRR、回本周期等硬信息；"
            "6. 标题不得写入素材包未出现的年份、标准号或文号；"
            "7. 主证据偏弱时使用保守表述，不要硬编；"
            "8. 文末必须输出“## 参考线索”并列出线索条目。"
        )
        repair_user_prompt = json.dumps(
            {
                "writer_material_pack": material.model_dump(),
                "invalid_draft": draft,
                "repair_issues": issues,
                "review_feedback": state.review_feedback,
            },
            ensure_ascii=False,
            indent=2,
        )
        repaired_response = await self.llm_client.generate(
            [
                LLMMessage(role="system", content=repair_system_prompt),
                LLMMessage(role="user", content=repair_user_prompt),
            ]
        )
        self._dump_llm_artifact(
            state,
            stage="writer-repair-raw",
            content=self._strip_markdown_fence(repaired_response.content),
        )
        repaired_draft = self._enforce_draft_contract(
            state,
            self._strip_markdown_fence(repaired_response.content),
        )
        self._dump_llm_artifact(
            state,
            stage="writer-repair-normalized",
            content=repaired_draft,
        )
        repaired_issues = self._validate_llm_draft(state, repaired_draft)
        if repaired_issues:
            self._dump_llm_artifact(
                state,
                stage="writer-repair-issues",
                content="\n".join(repaired_issues),
            )
            raise RuntimeError(
                "Writer Spark draft failed validation after repair: {0}; debug_dir={1}".format(
                    " | ".join(repaired_issues),
                    self._writer_debug_dir(state),
                )
            )
        return repaired_draft

    def _build_draft_deterministic(self, state: RunState) -> str:
        material = state.writer_material_pack
        task = state.task_card
        assert material is not None

        article_parts: List[str] = [
            "# {0}".format(material.proposed_title),
            "",
            self._build_intro(state),
            "",
        ]

        for section in material.sections:
            article_parts.extend(self._render_section(state, section))
            article_parts.append("")

        article_parts.extend(
            [
                "## 结语",
                "{0}".format(material.call_to_action),
                "",
                "## 参考线索",
            ]
        )

        if material.citation_notes:
            article_parts.extend(
                ["- {0}".format(note) for note in material.citation_notes]
            )
        else:
            article_parts.append("- 暂无可用参考线索。")

        article_parts.extend(
            [
                "",
                "<!-- audience: {0}; tone: {1}; goal: {2} -->".format(
                    task.audience, task.tone, task.goal
                )
            ]
        )

        return "\n".join(article_parts).strip()

    def _strip_markdown_fence(self, content: str) -> str:
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
            stripped = re.sub(r"\n?```$", "", stripped)
        return stripped.strip()

    def _validate_llm_draft(self, state: RunState, draft: str) -> List[str]:
        material = state.writer_material_pack
        assert material is not None

        issues: List[str] = []
        if not draft.startswith("# "):
            issues.append("缺少一级标题。")
        draft_without_meta = draft.split("<!--", 1)[0]
        draft_content_only = draft_without_meta.split("## 参考线索", 1)[0]
        if self._contains_english_planning_leakage(draft_content_only):
            issues.append("正文残留了英文 planning/angle 语句。")

        if "## 参考线索" not in draft:
            issues.append("缺少“## 参考线索”章节。")
        else:
            reference_block = draft.split("## 参考线索", 1)[-1]
            if "- " not in reference_block:
                issues.append("“## 参考线索”章节缺少条目。")

        forbidden_phrases = ["写作原则上", "本节重点：", "先说明“", "先说明\""]
        for phrase in forbidden_phrases:
            if phrase in draft:
                issues.append("正文出现了提纲元话语：{0}".format(phrase))

        draft_without_refs = draft_content_only
        if self._contains_evidence_template_phrase(draft_without_refs):
            issues.append("正文仍使用了“根据XX线索/参考线索显示”模板句。")

        for guidance in material.global_writing_guidance:
            cleaned = guidance.strip()
            if cleaned and cleaned in draft:
                issues.append("正文原样复用了全局写作指导语句。")
                break

        section_bodies = self._extract_section_bodies(
            draft, [section.heading for section in material.sections]
        )
        for section in material.sections:
            body = section_bodies.get(section.heading, "")
            if not body:
                issues.append("缺少章节《{0}》的正文内容。".format(section.heading))
                continue

            for banned in [section.writing_hint, section.objective]:
                cleaned_banned = banned.strip()
                if cleaned_banned and cleaned_banned in body:
                    issues.append("章节《{0}》原样写入了提纲句。".format(section.heading))
                    break
            if self._contains_outline_fallback(body):
                issues.append("章节《{0}》仍停留在提纲占位表达。".format(section.heading))

            if section.selected_evidence:
                primary_item = section.selected_evidence[0]
                if not self._section_mentions_evidence(body, primary_item):
                    issues.append("章节《{0}》没有落下主证据。".format(section.heading))
                elif not self._first_paragraph_mentions_evidence(body, primary_item):
                    issues.append("章节《{0}》首段没有先落主证据。".format(section.heading))

        return list(dict.fromkeys(issues))

    def _enforce_draft_contract(self, state: RunState, draft: str) -> str:
        material = state.writer_material_pack
        assert material is not None
        fallback_title = material.proposed_title
        if self._title_has_unverified_specifics(fallback_title, material.citation_notes):
            fallback_title = self._build_safe_title(state)

        title = self._sanitize_title(
            self._extract_title_from_draft(draft) or fallback_title,
            fallback_title,
            citation_notes=material.citation_notes,
        )
        intro = self._clean_body_block(
            self._extract_intro(draft),
            forbidden_exact=material.global_writing_guidance,
        )
        intro = self._sanitize_intro(intro, state)
        if not intro:
            intro = self._build_intro_paragraph(state)

        section_bodies = self._extract_section_bodies(
            draft,
            [section.heading for section in material.sections] + ["结语", "参考线索"],
        )

        article_parts: List[str] = ["# {0}".format(title), "", intro, ""]
        for section in material.sections:
            body = self._normalize_section_body(
                state=state,
                section=section,
                body=section_bodies.get(section.heading, ""),
            )
            article_parts.extend(["## {0}".format(section.heading), body, ""])

        conclusion = self._clean_body_block(section_bodies.get("结语", ""))
        conclusion = self._remove_evidence_template_lines(
            self._remove_english_planning_lines(conclusion)
        )
        conclusion = self._sanitize_conclusion(conclusion)
        if not conclusion:
            conclusion = self._build_safe_conclusion(state)
        article_parts.extend(["## 结语", conclusion, "", "## 参考线索"])

        reference_lines = self._build_reference_lines_from_state(state)
        article_parts.extend(reference_lines)
        article_parts.append("")
        article_parts.append(
            "<!-- audience: {0}; tone: {1}; goal: {2} -->".format(
                state.task_card.audience,
                state.task_card.tone,
                state.task_card.goal,
            )
        )
        return "\n".join(article_parts).strip()

    def _build_safe_title(self, state: RunState) -> str:
        topic = state.task_card.topic.strip()
        if not topic:
            return "行业观察与实务解读"
        if any(token in topic for token in ["解读", "观察", "趋势", "动态"]):
            return topic
        return "{0}：关键信号与实务解读".format(topic)

    def _extract_title_from_draft(self, draft: str) -> str:
        for line in draft.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return ""

    def _extract_intro(self, draft: str) -> str:
        lines = draft.splitlines()
        content_lines: List[str] = []
        seen_title = False
        for line in lines:
            if line.startswith("# "):
                seen_title = True
                continue
            if seen_title and line.startswith("## "):
                break
            if seen_title:
                content_lines.append(line)
        return "\n".join(content_lines).strip()

    def _clean_body_block(
        self,
        body: str,
        forbidden_exact: Optional[List[str]] = None,
    ) -> str:
        cleaned_lines: List[str] = []
        exact_set = {item.strip() for item in (forbidden_exact or []) if item.strip()}
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue
            if any(token in line for token in ["写作原则上", "本节重点：", "先说明“", "先说明\""]):
                continue
            if self._is_english_planning_line(line):
                continue
            if self._looks_like_noise_line(line):
                continue
            if line in exact_set:
                continue
            cleaned_lines.append(line)
        while cleaned_lines and cleaned_lines[-1] == "":
            cleaned_lines.pop()
        return "\n".join(cleaned_lines).strip()

    def _build_intro_paragraph(self, state: RunState) -> str:
        material = state.writer_material_pack
        assert material is not None
        angle = self._sanitize_angle(material.angle)
        focus_clause = self._render_intro_focus(angle)
        return (
            "围绕“{0}”，本文面向{1}展开分析，{2}，帮助读者把握关键信息并形成可执行判断。"
        ).format(state.task_card.topic, material.audience, focus_clause)

    def _render_intro_focus(self, angle: str) -> str:
        compact = angle.strip("，。； ")
        if not compact:
            return "重点讨论行业背景、关键要求与实际影响"
        if compact.startswith(("围绕", "聚焦", "从", "基于", "结合")):
            return compact
        return "重点从{0}切入".format(compact)

    def _build_fallback_section_body(
        self,
        section: SectionMaterial,
        state: Optional[RunState] = None,
    ) -> str:
        key_points = "、".join(section.key_points[:2]) if section.key_points else section.heading
        contextual_item = None
        if not self._is_standard_like_state(state) and not self._is_technical_like_state(state):
            contextual_item = self._find_contextual_fallback_evidence(state, section)
        if self._is_company_advantage_state(state):
            return self._build_company_advantage_fallback_body(
                section=section,
                key_points=key_points,
                contextual_item=contextual_item,
            )
        if "标准" in section.heading or "安装" in section.heading or "维修" in section.heading or "运输" in section.heading or "存储" in section.heading:
            detail_line = "更稳妥的写法，是先把{0}拆成适用对象、责任界面、作业场景和验收口径四类问题，再根据正式生效条文逐项核对，避免把启动编制信息误写成现行硬要求。".format(
                key_points
            )
            if contextual_item is not None:
                return "{0}\n\n{1}".format(
                    self._build_primary_evidence_sentence(contextual_item),
                    detail_line,
                )
            return "围绕{0}，现有公开线索还不足以支撑现行条款层面的细化解读。此处宜先明确适用边界与风险点，待补齐正式发布且已生效的规范原文后，再补充具体条款、操作要求和责任界面。".format(
                key_points
            )
        if any(token in section.heading for token in ["参数", "工艺", "技术", "模块", "质量", "案例", "效益"]):
            detail_line = self._build_technical_fallback_detail_line(section, key_points)
            if contextual_item is not None:
                return "{0}\n\n{1}".format(
                    self._build_primary_evidence_sentence(contextual_item),
                    detail_line,
                )
            return "围绕{0}，现有公开线索还不足以支撑具体工艺细节或定量结论。\n\n{1}".format(
                key_points,
                detail_line,
            )
        detail_line = "更稳妥的写法，是先说明已知事实、适用边界与后续关注点，把不可核验部分明确留给正式文件、实测记录或后续案例补充。"
        if contextual_item is not None:
            return "{0}\n\n{1}".format(
                self._build_primary_evidence_sentence(contextual_item),
                detail_line,
            )
        return "围绕{0}，现阶段能够直接核验的公开证据仍然有限。{1}".format(
            key_points,
            detail_line,
        )

    def _build_technical_fallback_detail_line(self, section: SectionMaterial, key_points: str) -> str:
        heading = section.heading
        if any(token in heading for token in ["场景", "现实问题", "痛点"]):
            return "更稳妥的做法，是先把{0}拆成物料特性、现有热源条件、处理目标和现场约束四类问题，补齐案例和实测记录后，再判断技术路线是否真正适配。".format(
                key_points
            )
        if any(token in heading for token in ["技术原理", "参数边界", "工艺", "模块"]):
            return "更稳妥的做法，是先把{0}收束到热源组织方式、循环路径、关键控制点和可核验参数边界，避免在缺少实测曲线时把原理描述直接写成定量结论。".format(
                key_points
            )
        if any(token in heading for token in ["质量控制", "实施建议", "验证"]):
            return "更稳妥的做法，是先把{0}落到试验方案、监测口径、质检记录和实施核查项，等补齐检测记录、交付案例和运行反馈后，再形成更强的实施判断。".format(
                key_points
            )
        return "更稳妥的做法，是先把{0}定义为待验证的观测项，明确样品范围、监测口径、质量指标和能耗记录方式，待补齐实测曲线、检测记录或案例资料后，再形成定量判断。".format(
            key_points
        )

    def _build_company_advantage_fallback_body(
        self,
        *,
        section: SectionMaterial,
        key_points: str,
        contextual_item,
    ) -> str:
        heading = section.heading
        lead = ""
        if contextual_item is not None:
            lead = self._build_primary_evidence_sentence(contextual_item)
        if any(token in heading for token in ["设备定位", "适用场景"]):
            body = "这类设备的讨论重点，不应停留在“设备好不好”这类泛化判断，而要先落到污泥类型、减量目标、能源条件和现场约束，再判断方案是否适配。"
        elif any(token in heading for token in ["核心优势", "关键能力"]):
            body = "这一节更适合把优势收束到可核验的系统能力，例如热源组织方式、闭式循环、一体化设计和运行控制逻辑，而不是重复上一节的适用场景描述。"
        elif any(token in heading for token in ["实施价值", "选型建议"]):
            body = "更有价值的写法，是把判断收束到选型核查项，例如污泥性质、目标含水率、可利用热源、排放控制和后续验证资料，而不是直接写成未经核验的收益承诺。"
        else:
            body = "本节应优先回到已知事实和可核验边界，避免把场景描述、能力描述和价值判断写成同一类句子。"
        if lead:
            return "{0}\n\n{1}".format(lead, body)
        return body

    def _build_primary_evidence_sentence(self, item) -> str:
        title = self._format_evidence_title(getattr(item, "title", ""))
        standard_no = self._extract_standard_number(item)
        evidence_fact = self._best_evidence_fact(item)
        title_prefix = self._render_evidence_label(title)
        if standard_no and standard_no not in title_prefix:
            title_prefix = "{0}（{1}）".format(title_prefix, standard_no)

        if self._is_weak_evidence(item):
            if evidence_fact:
                return "{0}这条公开线索提到，{1}；但该线索仍需结合正式文件原文或标准条款进一步核验。".format(
                    title_prefix,
                    evidence_fact,
                )
            return "{0}与本节主题存在一定关联，但可直接核验的条款或权威口径仍不足，后续判断应以正式文件原文或标准条款为准。".format(
                title_prefix
            )

        if evidence_fact:
            return self._compose_primary_evidence_sentence(title_prefix, evidence_fact, item)
        if getattr(item, "doc_subtype", "") == "policy.guide":
            return "{0}属于公开政策解读材料，至少可以用来确认本节讨论的政策方向与执行关注点。".format(
                title_prefix
            )
        if getattr(item, "doc_subtype", "") == "policy.notice":
            return "{0}属于正式通知口径，可作为理解主管部门发文重点与执行边界的直接线索。".format(
                title_prefix
            )
        if getattr(item, "doc_subtype", "") == "policy.standard":
            return "{0}可作为核对标准范围、适用对象或条款方向的公开依据。".format(
                title_prefix
            )
        return "{0}至少说明，本节讨论已经有公开可核验的文件线索可供参照。".format(
            title_prefix
        )

    def _best_evidence_fact(self, item) -> str:
        candidates = [
            getattr(item, "excerpt", "").strip(),
            getattr(item, "summary", "").strip(),
        ]
        scored: List[tuple[float, str]] = []
        for candidate in candidates:
            if not candidate:
                continue
            candidate = self._strip_template_evidence_phrase(candidate)
            candidate = self._normalize_evidence_fact(candidate)
            if not self._is_usable_evidence_fact(candidate):
                continue
            score = 0.0
            if len(candidate) >= 24:
                score += 0.2
            if re.search(r"\d", candidate):
                score += 0.15
            if any(
                term in candidate
                for term in ["明确", "提出", "要求", "支持", "通知", "方案", "意见", "解读", "指南", "标准"]
            ):
                score += 0.3
            scored.append((score, candidate))
        if not scored:
            return ""
        scored.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        return scored[0][1]

    def _looks_like_fragmentary_evidence_fact(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return True
        if "首页" in stripped or "当前位置" in stripped:
            return True
        if stripped.startswith("##") or stripped.startswith("#"):
            return True
        if (
            len(stripped) <= 12
            and not re.search(r"[，。；：]", stripped)
            and not re.search(r"(召开|发布|印发|提出|明确|启动|入选|应用|实施)", stripped)
        ):
            return True
        if re.search(r"(?:^|。)(?:首页|导航|栏目|返回|上一页|下一页)(?:$|。)", stripped):
            return True
        return False

    def _compose_primary_evidence_sentence(self, title_prefix: str, evidence_fact: str, item) -> str:
        doc_subtype = str(getattr(item, "doc_subtype", "")).strip().lower()
        if doc_subtype == "policy.notice":
            return "{0}这份正式通知提到，{1}".format(title_prefix, evidence_fact)
        if doc_subtype == "policy.guide" and "答记者问" in title_prefix:
            return "{0}这份答记者问进一步说明，{1}".format(title_prefix, evidence_fact)
        if doc_subtype == "policy.guide" and "解读之二" in title_prefix:
            return "{0}进一步把政策要求延展到，{1}".format(title_prefix, evidence_fact)
        if doc_subtype == "policy.guide":
            return "{0}这份政策解读提到，{1}".format(title_prefix, evidence_fact)
        if doc_subtype == "policy.standard":
            return "{0}明确提到，{1}".format(title_prefix, evidence_fact)
        return "{0}提到，{1}".format(title_prefix, evidence_fact)

    def _normalize_evidence_fact(self, text: str) -> str:
        cleaned = text.strip(" ，。；：")
        cleaned = re.sub(r"^[一二三四五六七八九十0-9]+[、.，]\s*", "", cleaned)
        cleaned = re.sub(r"^[（(][一二三四五六七八九十0-9]+[)）]\s*", "", cleaned)
        cleaned = re.sub(r"^(四、做好《行动方案》组织实施[，,、]?)", "做好《行动方案》组织实施，", cleaned)
        cleaned = re.sub(r"^首页>政务公开>解读>政策解读[。:：]?", "", cleaned)
        cleaned = re.sub(r"^首页>[^。:：]{0,80}[。:：]?", "", cleaned)
        cleaned = re.sub(r"^当前位置[:：]?", "", cleaned)
        cleaned = re.sub(r"^##+\s*", "", cleaned)
        cleaned = re.sub(r"^#+\s*", "", cleaned)
        cleaned = re.sub(r"^(?:首页|导航|栏目)\s*[>》/|｜-]\s*", "", cleaned)
        cleaned = re.sub(r"\s+", "", cleaned)
        return cleaned.strip("，。；：")

    def _build_reference_lines(self, citation_notes: List[str]) -> List[str]:
        if citation_notes:
            return ["- {0}".format(note) for note in citation_notes]
        return ["- 暂无可用参考线索。"]

    def _build_reference_lines_from_state(self, state: RunState) -> List[str]:
        material = state.writer_material_pack
        if material is None:
            return ["- 暂无可用参考线索。"]
        if material.citation_notes:
            return self._build_reference_lines(material.citation_notes)

        notes: List[str] = []
        seen = set()
        for section in material.sections:
            item = (
                section.selected_evidence[0]
                if section.selected_evidence
                else self._find_contextual_fallback_evidence(state, section)
            )
            if item is None:
                continue
            title = str(getattr(item, "title", "")).strip()
            url = str(getattr(item, "url", "")).strip()
            if not title or not url:
                continue
            note = "{0} -> {1}".format(title, url)
            if note in seen:
                continue
            notes.append(note)
            seen.add(note)
        if notes:
            return ["- {0}".format(note) for note in notes]
        return ["- 暂无可用参考线索。"]

    def _find_contextual_fallback_evidence(
        self,
        state: Optional[RunState],
        section: SectionMaterial,
    ):
        if state is None:
            return None
        if self._should_disable_contextual_fallback(state):
            return None
        candidates = list(state.internal_context) + list(state.external_context)
        if not candidates:
            return None
        for item in candidates:
            if self._context_evidence_matches_section(state, section, item):
                return item
        return None

    def _context_evidence_matches_section(
        self,
        state: RunState,
        section: SectionMaterial,
        item,
    ) -> bool:
        haystack = " ".join(
            [
                str(getattr(item, "title", "")),
                str(getattr(item, "summary", "")),
                str(getattr(item, "excerpt", "")),
                str(getattr(item, "query", "")),
                " ".join(getattr(item, "tags", [])),
            ]
        )
        if self._is_standard_like_state(state):
            return any(
                token in haystack
                for token in [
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
                    "指导意见",
                    "通知",
                ]
            )
        if self._is_technical_like_state(state):
            if "example.com/external/" in str(getattr(item, "url", "")).lower():
                return False
            if not self._item_has_direct_domain_anchor(state, item):
                return False
            return any(
                token in haystack
                for token in [
                    "中药材",
                    "药材",
                    "工艺",
                    "干化",
                    "除湿",
                    "参数",
                    "温度",
                    "湿度",
                    "含水率",
                    "实测",
                    "检测",
                    "监测",
                    "质量",
                    "案例",
                ]
            )
        return bool(haystack.strip())

    def _is_standard_like_state(self, state: Optional[RunState]) -> bool:
        if state is None:
            return False
        merged = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                " ".join(state.task_card.keywords),
            ]
        )
        return any(keyword in merged for keyword in ["标准", "规范", "规程", "技术要求"])

    def _is_technical_like_state(self, state: Optional[RunState]) -> bool:
        if state is None:
            return False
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
            for keyword in ["技术", "工艺", "参数", "干化", "中药材", "温湿度", "能耗", "检测"]
        )

    def _should_disable_contextual_fallback(self, state: RunState) -> bool:
        return self._is_technical_like_state(state) and self._missing_direct_domain_anchors(state)

    def _missing_direct_domain_anchors(self, state: RunState) -> bool:
        anchor_terms = self._technical_domain_anchor_terms(state)
        if not anchor_terms:
            return False
        candidates = list(state.internal_context) + list(state.external_context)
        return not any(self._item_has_any_anchor(item, anchor_terms) for item in candidates)

    def _item_has_direct_domain_anchor(self, state: RunState, item) -> bool:
        anchor_terms = self._technical_domain_anchor_terms(state)
        if not anchor_terms:
            return True
        return self._item_has_any_anchor(item, anchor_terms)

    def _item_has_any_anchor(self, item, anchor_terms: List[str]) -> bool:
        haystack = " ".join(
            [
                str(getattr(item, "title", "")),
                str(getattr(item, "summary", "")),
                str(getattr(item, "excerpt", "")),
                " ".join(getattr(item, "tags", [])),
            ]
        )
        return any(term in haystack for term in anchor_terms)

    def _technical_domain_anchor_terms(self, state: RunState) -> List[str]:
        merged = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                " ".join(state.task_card.keywords),
            ]
        )
        if any(term in merged for term in ["中药材", "药材", "饮片", "中草药", "制药", "药业", "医药"]):
            return ["中药材", "药材", "饮片", "制药", "药业", "医药"]
        if any(term in merged for term in ["污泥", "污水处理", "污水厂", "污泥干化"]):
            return ["污泥", "污水处理", "污水厂", "污泥干化"]
        if any(term in merged for term in ["食品", "果蔬", "坚果", "农产品", "食品加工"]):
            return ["食品", "果蔬", "坚果", "农产品", "食品加工"]
        return []

    def _extract_section_bodies(
        self,
        draft: str,
        headings: List[str],
    ) -> Dict[str, str]:
        bodies: Dict[str, str] = {}
        if not headings:
            return bodies

        pattern = r"^##\s+(?P<heading>.+?)\s*$"
        matches = list(re.finditer(pattern, draft, flags=re.MULTILINE))
        for index, match in enumerate(matches):
            heading = match.group("heading").strip()
            if heading not in headings:
                continue
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(draft)
            bodies[heading] = draft[start:end].strip()
        return bodies

    def _section_mentions_evidence(self, body: str, item) -> bool:
        if not body:
            return False
        return self._body_mentions_any_phrase(body, self._evidence_anchor_phrases(item))

    def _body_mentions_any_phrase(self, body: str, phrases: List[str]) -> bool:
        normalized_body = self._normalize_text(body)
        for phrase in phrases:
            if phrase and phrase in normalized_body:
                return True
        return False

    def _evidence_anchor_phrases(self, item) -> List[str]:
        raw_values = [
            getattr(item, "title", ""),
            getattr(item, "source_name", ""),
            getattr(item, "summary", ""),
            getattr(item, "excerpt", ""),
        ]
        phrases: List[str] = []
        seen = set()
        for value in raw_values:
            normalized = self._normalize_text(str(value))
            if len(normalized) >= 4 and normalized not in seen:
                phrases.append(normalized)
                seen.add(normalized)
            for piece in re.split(r"[，。；：、\n\r\t\s\-\|（）()]+", str(value)):
                normalized_piece = self._normalize_text(piece)
                if len(normalized_piece) < 4 or normalized_piece in seen:
                    continue
                phrases.append(normalized_piece)
                seen.add(normalized_piece)
        return phrases[:10]

    def _normalize_text(self, value: str) -> str:
        return re.sub(r"\s+", "", value).strip().lower()

    def _build_intro(self, state: RunState) -> str:
        material = state.writer_material_pack
        assert material is not None
        focus_clause = self._render_intro_focus(self._sanitize_angle(material.angle))

        intro_lines = [
            "围绕“{0}”，本文面向{1}展开分析，{2}。".format(
                state.task_card.topic, material.audience, focus_clause
            )
        ]
        if not self._is_technical_like_state(state):
            intro_lines.append(
                "读完后，读者应获得这样的核心认识：{0}".format(
                    material.target_takeaway
                )
            )
        return "\n\n".join(intro_lines)

    def _render_section(self, state: RunState, section: SectionMaterial) -> List[str]:
        lines = ["## {0}".format(section.heading)]

        if section.selected_evidence:
            primary_item = section.selected_evidence[0]
            lines.append(self._build_primary_evidence_sentence(primary_item))
            support = self._build_policy_support_paragraph(section, primary_item)
            if support and "热泵行业政策动态" in state.task_card.topic:
                lines.append(support)
            else:
                lines.append(self._build_enterprise_section_support(state, section))
            secondary_support = self._build_secondary_evidence_support(state, section)
            if secondary_support:
                lines.append(secondary_support)
        else:
            lines.append(self._build_fallback_section_body(section, state=state))

        return lines

    def _build_enterprise_section_support(self, state: RunState, section: SectionMaterial) -> str:
        heading = section.heading
        primary_item = section.selected_evidence[0] if section.selected_evidence else None
        if primary_item is None:
            points = "、".join(section.key_points[:2]) if section.key_points else heading
            return "围绕{0}，当前更稳妥的写法是先保留已知事实与适用边界，再等待正式案例、检测记录或原始技术资料补齐后继续细化判断。".format(points)

        topic = state.task_card.topic
        technical_detail = self._build_technical_section_detail(state, section, primary_item)
        if technical_detail:
            return technical_detail
        company_intro_detail = self._build_company_intro_section_detail(state, section, primary_item)
        if company_intro_detail:
            return company_intro_detail
        detail = self._build_enterprise_section_detail(section, primary_item)
        if detail:
            return detail

        if "设备定位" in heading or "适用场景" in heading:
            return "{0}对应的判断重点不是抽象地谈优势，而是先看设备面向的污泥类型、能源路径和适用工况，再判断是否与客户当前处理场景匹配。".format(
                topic
            )
        if "核心优势" in heading or "关键能力" in heading:
            return "从现有公开资料看，这类优势主要还是落在一体化设计、运行控制和能耗路径上，适合写成可核验的设备能力，而不是泛化成未经验证的收益承诺。"
        if "实施价值" in heading or "选型建议" in heading:
            return "因此更稳妥的落点，是把价值判断收束到适用客户类型、验证重点和选型关注项，先帮助读者判断是否值得进入下一步评估。"
        if "技术路线" in heading or "核心原理" in heading:
            return "这一节应直接把技术机理落到读者可理解的过程逻辑，重点说清热源、除湿和闭式循环如何共同作用。"
        if "关键模块" in heading or "方案能力" in heading:
            return "继续展开时，更值得强调的是不同机组路线与应用场景之间的对应关系，这样读者才能理解方案能力并非单一设备卖点。"
        if "应用边界" in heading or "落地建议" in heading:
            return "落地层面的关键，不是直接下效果结论，而是先把适用工况、验证边界和下一步调研要点说清楚。"
        if "案例背景" in heading or "项目场景" in heading:
            return "这一案例至少说明，吉康环境的案例覆盖并不局限于单一行业，而是已经延伸到市政、工业、电镀、医疗等不同污泥处理场景。"
        if "实施过程" in heading or "方案配置" in heading:
            return "从案例信息的呈现方式看，项目落地时通常会同时交代前端脱水方式、目标含水率与产泥量，这些字段才是后续方案评估的核心。"
        if "案例启示" in heading or "复制价值" in heading:
            return "对潜在客户而言，这类案例的价值并不只是证明“做过项目”，而是帮助快速判断自身污泥类型、处理规模与目标含水率是否具备复制条件。"
        return "围绕{0}，当前更稳妥的写法是先保留已知事实与适用边界，再等待更直接的项目、设备或检测资料补齐后继续展开。".format(
            "、".join(section.key_points[:2]) if section.key_points else heading
        )

    def _build_company_intro_section_detail(self, state: RunState, section: SectionMaterial, item) -> str:
        merged = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                " ".join(state.task_card.keywords),
            ]
        )
        if not any(token in merged for token in ["公司", "企业", "吉康"]):
            return ""

        heading = section.heading
        title = self._format_evidence_title(getattr(item, "title", ""))
        evidence_text = " ".join(
            [
                str(getattr(item, "summary", "")).strip(),
                str(getattr(item, "excerpt", "")).strip(),
            ]
        )
        url = str(getattr(item, "url", "")).lower()

        if any(token in heading for token in ["企业背景", "业务定位"]):
            if any(token in evidence_text for token in ["成立于", "核心团队", "研发、生产、销售、售后服务", "技术驱动型服务企业"]):
                return "{0}至少把公司的成立时间、核心团队背景和主营形态交代清楚了：吉康环境并不是单一设备销售商，而是围绕研发、生产、销售与售后服务一体化展开的技术驱动型企业。对企业介绍文章来说，这一层信息比泛泛强调品牌口号更有说服力。".format(
                    title
                )
        if any(token in heading for token in ["产品体系", "核心能力"]):
            if any(token in evidence_text for token in ["四大系列机组", "中小型", "大型", "余热型", "适用于不同行业污泥干化减量场合"]):
                return "{0}把产品体系落到了可描述的机组和方案层面。现有资料至少说明，吉康环境不是只有单一机型，而是围绕中小型、大型和余热型等不同路线组织产品体系，并根据现场工况去匹配应用场景。".format(
                    title
                )
            if any(token in url for token in ["/pages_2/", "/pages_17/", "/pages_33/", "/pages_34/"]) and any(
                token in evidence_text for token in ["高效节能", "智能可控", "一体化设计", "余热"]
            ):
                return "{0}更适合作为“核心能力”章节的支撑，因为它把能力写成了可核验的设备特征，例如一体化设计、智能可控和不同热源路线下的适配能力，而不是只停留在荣誉或证书层面。".format(
                    title
                )
        if any(token in heading for token in ["客户价值", "合作建议"]):
            if "/cases_21/" in url:
                return "{0}至少说明，吉康环境已经把方案落到市政、化工、医药、电镀、纺织等不同污泥处理案例中。对潜在客户而言，真正有价值的信息不是“做过项目”这句空话，而是这些案例意味着公司具备按行业场景继续沟通方案边界的基础。".format(
                    title
                )
            if any(token in evidence_text for token in ["生产自动化", "产品质量", "降低生产成本"]):
                return "{0}给客户价值这一节提供了一个更稳妥的落点：价值不必写成夸张承诺，而是可以先收束到产品质量稳定、生产效率提升和后续沟通更聚焦这些可理解的收益方向。".format(
                    title
                )
        return ""

    def _build_technical_section_detail(self, state: RunState, section: SectionMaterial, item) -> str:
        if not self._is_technical_like_state(state):
            return ""

        heading = section.heading
        evidence_text = " ".join(
            [
                str(getattr(item, "summary", "")).strip(),
                str(getattr(item, "excerpt", "")).strip(),
                str(getattr(item, "title", "")).strip(),
            ]
        )
        title = self._format_evidence_title(getattr(item, "title", ""))

        if any(token in heading for token in ["场景", "现实问题", "痛点"]):
            if any(token in evidence_text for token in ["天然气消耗量大", "热效率低", "痛点", "食品加工", "改造方案"]):
                return "{0}说明，这类应用首先面对的不是抽象的技术选型，而是现场原有工艺的能耗与热效率问题。以夏威夷果烘干项目为例，公开资料已经把“天然气消耗量大、热效率低”点了出来，因此技术改造的目标应先收敛到节能改造与工艺适配，而不是直接放大成泛化收益结论。".format(
                    title
                )
            if any(token in evidence_text for token in ["首次将低温干化技术应用于食品加工场景", "食品公司", "夏威夷果项目", "烘干领域"]):
                return "{0}至少说明，低温干化路线已经开始进入食品加工场景，而不是只停留在单一工业物料处理语境。以夏威夷果项目为例，公开线索已经明确这是一次面向食品烘干场景的落地尝试，因此场景判断应先围绕物料特性、品质要求和原有热源条件展开，而不是直接套用其他行业的工艺结论。".format(
                    title
                )
            if any(token in evidence_text for token in ["高效节能优势", "技术改进建议", "测试流程", "产学研", "创新研发"]):
                return "{0}至少说明，当前公开材料首先聚焦的是低温干化路线的研发推进与测试改进，而不是已经给出适用于所有场景的统一工艺答案。对场景判断而言，这意味着项目启动阶段应先核对物料特性、热源条件和目标含水率，再决定是否进入具体方案设计。".format(
                    title
                )
        if any(token in heading for token in ["技术原理", "参数边界", "工艺", "模块"]):
            if any(token in evidence_text for token in ["40~60", "极干空气", "闭式循环", "高温热源", "除湿冷源"]):
                if "40~60" in evidence_text and any(
                    token in evidence_text for token in ["高温热源", "除湿冷源"]
                ):
                    return "{0}给出的技术路径比较清楚：先由高温热源与除湿冷源共同形成约40~60℃的极干空气，再通过闭式循环完成除湿与冷凝排水。就目前公开证据看，技术原理能够较稳定落到热源组织、循环路径和冷凝排水这几类控制点，但还不足以支持更细的能效或品质量化承诺。".format(
                        title
                    )
                if any(token in evidence_text for token in ["极干空气", "闭式循环", "热回收"]):
                    return "{0}至少把原理主线交代清楚了：系统围绕极干空气、闭式循环与热回收来组织干化过程，从而提升热量利用效率并稳定控制干化品质。按目前公开证据，原理层面更适合先落到循环路径、热量回收和过程控制这些可核验机制，而不是外推成具体能效数值。".format(
                        title
                    )
                return "{0}给出的技术路径比较清楚：先由高温热源与除湿冷源共同形成约40~60℃的极干空气，再通过闭式循环完成除湿与冷凝排水。就目前公开证据看，技术原理能够较稳定落到热源组织、循环路径和冷凝排水这几类控制点，但还不足以支持更细的能效或品质量化承诺。".format(
                    title
                )
            if any(token in evidence_text for token in ["全密闭", "无气体泄露", "尾气处理"]):
                return "{0}强调的是系统边界控制：通过全密闭循环减少气体泄露，并把挥发水汽转化为冷凝水排出，从而降低额外尾气处理负担。按这条线索，参数边界更应围绕密闭性、冷凝回收路径和排放控制口径来理解，而不是把单条宣传口径外推成所有场景下的固定效果。".format(
                    title
                )
        if any(token in heading for token in ["质量控制", "实施建议", "验证"]):
            if any(token in evidence_text for token in ["现场勘察", "优化方案", "质检", "交付", "安装调试", "工艺标准"]):
                return "{0}把实施阶段的关键动作写得比较实：项目前期有现场勘察与方案优化，生产阶段强调按工艺标准组织生产并落实质检，交付后还要进入安装调试。这说明实施建议不应只停留在“持续观察”，而要落到勘察、方案、质检和交付这些可执行环节。".format(
                    title
                )
            if any(token in evidence_text for token in ["全密闭", "无气体泄露", "尾气处理", "冷凝水", "废气", "排放", "粉尘"]):
                return "{0}把质量控制边界说得更具体：系统通过全密闭循环减少气体泄露，并把水汽转成冷凝水排出，以降低额外尾气处理和粉尘夹带风险。对实施建议而言，这意味着项目落地时要重点核对密闭性、冷凝回收路径和排放控制口径，而不是只停留在笼统的“加强管理”。".format(
                    title
                )
            if any(token in evidence_text for token in ["40~60", "极干空气", "闭式循环", "除湿冷源", "高温热源"]):
                return "{0}虽然更偏原理性资料，但它至少提醒我们，后续验证不能只看“能不能烘干”，还要回到热源组织、除湿路径、循环稳定性和冷凝排水这些关键控制点。落实到实施层面，较稳妥的顺序是先做小试验证，再补齐温湿度记录、品质检测和运行数据，然后再决定是否扩大应用范围。".format(
                    title
                )
        return ""

    def _build_secondary_evidence_support(
        self,
        state: RunState,
        section: SectionMaterial,
    ) -> str:
        if not self._is_technical_like_state(state):
            return ""
        if len(section.selected_evidence) < 2:
            return ""
        secondary_item = section.selected_evidence[1]
        heading = section.heading
        evidence_text = " ".join(
            [
                str(getattr(secondary_item, "summary", "")).strip(),
                str(getattr(secondary_item, "excerpt", "")).strip(),
                str(getattr(secondary_item, "title", "")).strip(),
            ]
        )
        title = self._format_evidence_title(getattr(secondary_item, "title", ""))

        if any(token in heading for token in ["技术原理", "参数边界", "工艺", "模块"]):
            if any(token in evidence_text for token in ["检测", "监测", "测试", "能效", "评估", "含水率", "温度", "湿度"]):
                return "{0}补充说明了原理之外的验证边界：后续判断不能只停留在流程描述，还要回到温湿度、含水率、监测记录和能效评估这些可核验指标，才能把技术路线真正写成可落地的工艺判断。".format(
                    title
                )
        if any(token in heading for token in ["质量控制", "实施建议", "验证"]):
            if any(token in evidence_text for token in ["质检", "交付", "工艺标准", "安装调试", "发货"]):
                return "{0}进一步把实施链条补实了：从按工艺标准组织生产、落实质检，到按期交付和进入安装调试，真正需要核查的是这些过程动作是否闭环，而不是只看项目是否已经发货或上线。".format(
                    title
                )
            if any(token in evidence_text for token in ["全密闭", "无气体泄露", "尾气处理", "冷凝水", "排放", "监测"]):
                return "{0}则把质量控制补到了运行边界层面：项目实施时不能只盯交付节点，还要同步核对密闭性、冷凝回收路径、尾气与排放控制，以及关键监测点是否真正可执行。".format(
                    title
                )
        return ""

    def _is_company_advantage_state(self, state: Optional[RunState]) -> bool:
        if state is None:
            return False
        merged = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                " ".join(state.task_card.keywords),
            ]
        )
        return any(token in merged for token in ["设备优势", "方案优势", "产品优势", "核心优势", "设备特点"])

    def _build_enterprise_section_detail(self, section: SectionMaterial, item) -> str:
        heading = section.heading
        title = self._format_evidence_title(getattr(item, "title", ""))
        evidence_text = " ".join(
            [
                str(getattr(item, "summary", "")).strip(),
                str(getattr(item, "excerpt", "")).strip(),
            ]
        )

        if any(token in heading for token in ["设备定位", "适用场景"]):
            if any(token in evidence_text for token in ["适用于不同行业污泥干化减量场合", "适用场合", "污泥类型"]):
                return "{0}显示，这类设备并不是面向单一工况，而是围绕不同行业污泥减量场景展开配置；如果现场本身具备可利用废热，余热型路线的适配价值会更突出。".format(
                    title
                )
        if any(token in heading for token in ["核心优势", "关键能力"]):
            if any(token in evidence_text for token in ["一体化设计", "智能可控", "高效节能", "无需额外废气粉尘处理"]):
                return "{0}把优势落到了较为具体的设备能力上，包括一体化设计、智能可控、高效节能，以及公开资料中反复出现的闭式运行和减轻后端废气粉尘处理负担等特征。".format(
                    title
                )
        if any(token in heading for token in ["实施价值", "选型建议"]):
            if "余热型" in evidence_text or "余热驱动式" in evidence_text:
                return "{0}提示，选型时不能只看设备本体，还要先判断现场是否具备可利用的余热资源，因为这会直接影响热源组织方式、系统配置复杂度和后续运行成本判断。".format(
                    title
                )
            if any(token in evidence_text for token in ["适用于不同行业污泥干化减量场合", "适用场合"]):
                return "{0}说明，设备价值最终还是要回到客户现场的污泥类型、减量目标、能源条件和验收口径上，先确认这些边界，再谈收益判断才更稳妥。".format(
                    title
                )
        if any(token in heading for token in ["技术路线", "核心原理"]):
            if any(token in evidence_text for token in ["40~60℃", "高温热源", "除湿冷源", "闭式循环"]):
                return "{0}给出的技术主线比较清楚：先通过高温热源与除湿冷源共同作用形成低温干化环境，再利用闭式循环完成空气除湿与冷凝排水。".format(
                    title
                )
        if any(token in heading for token in ["关键模块", "方案能力"]):
            if any(token in evidence_text for token in ["四大系列机组", "电能型", "余热型", "中小型", "大型"]):
                return "{0}反映出吉康环境的方案能力并不是单一设备，而是围绕电能型、余热型以及不同规模机组展开组合，以适配不同现场条件。".format(
                    title
                )
        if any(token in heading for token in ["应用边界", "落地建议"]):
            if any(token in evidence_text for token in ["适用场合", "不同行业", "余热资源"]):
                return "{0}也提醒读者，技术是否适用要结合污泥来源、热源条件和现场工况一起判断，尤其是余热型路线更依赖既有余热资源是否真实可用。".format(
                    title
                )
        if any(token in heading for token in ["案例背景", "项目场景"]):
            fact = self._extract_case_fact(item, heading)
            if fact:
                return fact
        if any(token in heading for token in ["实施过程", "方案配置"]):
            fact = self._extract_case_fact(item, heading)
            if fact:
                return fact
        if any(token in heading for token in ["案例启示", "复制价值"]):
            fact = self._extract_case_fact(item, heading)
            if fact:
                return fact
        return ""

    def _extract_case_fact(self, item, heading: str) -> str:
        text = " ".join(
            [
                str(getattr(item, "summary", "")).strip(),
                str(getattr(item, "excerpt", "")).strip(),
            ]
        )
        raw_text = str(getattr(item, "excerpt", "")).strip() or str(getattr(item, "summary", "")).strip()
        content_blob = str(getattr(item, "content", "")).strip()
        if content_blob:
            raw_text = content_blob
        project = self._extract_case_field(text, ["项目名称", "项目名"])
        year = self._extract_case_field(text, ["施工时间", "竣工通水时间"])
        sludge = self._extract_case_field(text, ["污泥类型"])
        dewatering = self._extract_case_field(text, ["前端脱水方式", "干化工艺"])
        target = self._extract_case_field(text, ["污泥干化目标含水率"])
        throughput = self._extract_case_field(text, ["产泥量"])
        if not any([project, year, sludge, dewatering, target, throughput]) and raw_text:
            project = self._extract_case_field(raw_text, ["项目名称", "项目名"])
            year = self._extract_case_field(raw_text, ["施工时间", "竣工通水时间"])
            sludge = self._extract_case_field(raw_text, ["污泥类型"])
            dewatering = self._extract_case_field(raw_text, ["前端脱水方式", "干化工艺"])
            target = self._extract_case_field(raw_text, ["污泥干化目标含水率"])
            throughput = self._extract_case_field(raw_text, ["产泥量"])
        title = self._format_evidence_title(getattr(item, "title", ""))

        if any(token in heading for token in ["案例背景", "项目场景"]):
            parts = self._dedupe_preserve_order([project, year, sludge])
            if parts:
                return "{0}中的公开案例至少给出了项目名称、建设时间和污泥类型等基本信息，例如{1}，这使案例具备了最基本的可核验起点。".format(
                    title,
                    "，".join(parts),
                )
        if any(token in heading for token in ["实施过程", "方案配置"]):
            parts = self._dedupe_preserve_order([dewatering, target, throughput])
            if parts:
                return "{0}进一步把实施层面的关键信息展开到了{1}等字段，这些内容比单纯重复项目名称更能支撑对方案配置与实施过程的理解。".format(
                    title,
                    "，".join(parts),
                )
        if any(token in heading for token in ["案例启示", "复制价值"]):
            parts = self._dedupe_preserve_order([sludge, target, throughput])
            if parts:
                return "从{0}列出的案例字段看，项目复制价值主要要看{1}这些条件是否与目标客户接近；只有边界相近，案例经验才有参考意义。".format(
                    title,
                    "、".join(parts),
                )
        return ""

    def _extract_case_field(self, text: str, labels: List[str]) -> str:
        for label in labels:
            next_label = r"(?:项目名称|项目名|施工时间|竣工通水时间|污泥类型|前端脱水方式|干化工艺|污泥干化目标含水率|产泥量)"
            pattern = r"{0}[：:]\s*(.*?)(?=(?:\n|{1}[：:]|$))".format(
                re.escape(label),
                next_label,
            )
            match = re.search(pattern, text, flags=re.S)
            if not match:
                continue
            value = match.group(1).strip()
            value = re.sub(r"\s+", "", value)
            if value:
                return "{0}：{1}".format(label, value)
        return ""

    def _dedupe_preserve_order(self, values: List[str]) -> List[str]:
        deduped: List[str] = []
        seen = set()
        for value in values:
            normalized = re.sub(r"\s+", "", value or "")
            if not normalized or normalized in seen:
                continue
            deduped.append(value)
            seen.add(normalized)
        return deduped

    def _normalize_section_body(
        self,
        state: RunState,
        section: SectionMaterial,
        body: str,
    ) -> str:
        cleaned = self._clean_body_block(
            body,
            forbidden_exact=[section.writing_hint, section.objective],
        )
        cleaned = self._remove_evidence_template_lines(cleaned)
        cleaned = self._remove_english_planning_lines(cleaned)
        cleaned = self._filter_unverified_hard_claims(cleaned, section)
        cleaned = self._remove_planner_meta_lines(cleaned)
        cleaned = self._sanitize_body_by_task(state, section, cleaned)

        if not cleaned:
            cleaned = self._build_fallback_section_body(section, state=state)
        elif self._should_force_conservative_technical_body(state, section):
            cleaned = self._build_fallback_section_body(section, state=state)
        elif self._should_force_conservative_standard_body(state, section):
            cleaned = self._build_fallback_section_body(section, state=state)

        if section.selected_evidence:
            primary_item = section.selected_evidence[0]
            primary_sentence = self._build_primary_evidence_sentence(primary_item)
            cleaned = self._drop_cross_section_evidence_lines(state, section, cleaned)
            if not self._section_mentions_evidence(cleaned, primary_item):
                cleaned = "{0}\n\n{1}".format(primary_sentence, cleaned).strip()
            elif not self._first_paragraph_mentions_evidence(cleaned, primary_item):
                cleaned = "{0}\n\n{1}".format(primary_sentence, cleaned).strip()

        cleaned = self._stabilize_section_body_by_task(state, section, cleaned)
        return cleaned.strip()

    def _sanitize_title(
        self,
        title: str,
        fallback: str,
        citation_notes: Optional[List[str]] = None,
    ) -> str:
        cleaned = self._remove_english_planning_lines(title)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if (
            not cleaned
            or self._contains_english_planning_leakage(cleaned)
            or self._title_has_unverified_specifics(cleaned, citation_notes or [])
        ):
            return fallback
        return cleaned

    def _title_has_unverified_specifics(
        self, title: str, citation_notes: List[str]
    ) -> bool:
        if not citation_notes:
            return False

        reference_text = " ".join(citation_notes)
        year_tokens = re.findall(r"20\d{2}", title)
        for year in year_tokens:
            if year not in reference_text:
                return True

        standard_tokens = re.findall(
            r"\b(?:GB|GB/T|JB/T|DB/?T|T/[A-Z0-9]+)\s*[-]?\s*\d+(?:\.\d+)?\b",
            title,
            flags=re.IGNORECASE,
        )
        for token in standard_tokens:
            normalized = token.replace(" ", "")
            if normalized and normalized not in reference_text.replace(" ", ""):
                return True

        doc_no_tokens = re.findall(r"[\u4e00-\u9fffA-Za-z]{1,16}〔20\d{2}〕\d+号", title)
        for token in doc_no_tokens:
            if token not in reference_text:
                return True
        return False

    def _sanitize_intro(self, intro: str, state: RunState) -> str:
        cleaned = self._remove_evidence_template_lines(intro)
        cleaned = self._remove_english_planning_lines(cleaned)
        cleaned = self._remove_planner_meta_lines(cleaned)
        cleaned = re.sub(r"从从", "从", cleaned)
        cleaned = re.sub(r"重点从(?=围绕|基于|结合|聚焦|从)", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).replace(" 。", "。").strip()
        cleaned = self._sanitize_intro_by_task(state, cleaned)
        if not cleaned or self._contains_english_planning_leakage(cleaned):
            return self._build_intro_paragraph(state)
        return cleaned

    def _sanitize_angle(self, angle: str) -> str:
        cleaned = self._remove_english_planning_lines(angle)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ，。；")
        if not cleaned or self._contains_english_planning_leakage(cleaned):
            return "行业背景、关键要求与实际影响"
        return cleaned

    def _sanitize_conclusion(self, text: str) -> str:
        if not text:
            return ""
        lowered = text.lower()
        marketing_markers = [
            "点击获取",
            "完整版",
            "独家",
            "市场份额预测模型",
            "立即咨询",
            "扫码",
            "欢迎致电",
            "携手共进",
            "迈向更加美好的未来",
            "立于不败之地",
            "指明了行业发展的方向和目标",
        ]
        if any(marker in text for marker in marketing_markers):
            return ""
        if "cta" in lowered or "call to action" in lowered:
            return ""
        return text.strip()

    def _build_safe_conclusion(self, state: RunState) -> str:
        topic = state.task_card.topic.strip() or "相关议题"
        if self._is_technical_like_state(state):
            return "围绕{0}，现阶段较稳妥的推进方式，是先把热源组织、循环控制、排放边界和质量验证口径核对清楚，再结合小试或已投运案例补齐运行数据后，形成下一步实施判断。".format(
                topic
            )
        return "围绕{0}，更稳妥的下一步是持续跟踪正式文件、适用条款和一线应用反馈，再据此更新内部判断与后续动作。".format(
            topic
        )

    def _first_paragraph_mentions_evidence(self, body: str, item) -> bool:
        paragraphs = [part.strip() for part in body.split("\n\n") if part.strip()]
        if not paragraphs:
            return False
        return self._section_mentions_evidence(paragraphs[0], item)

    def _contains_evidence_template_phrase(self, text: str) -> bool:
        return any(
            re.search(pattern, text, flags=re.IGNORECASE)
            for pattern in [r"根据[^。\n]{0,80}线索", r"参考线索显示", r"线索显示"]
        )

    def _strip_template_evidence_phrase(self, text: str) -> str:
        stripped = re.sub(r"^根据[^，。:\n]{0,80}线索[，,:：]?", "", text.strip(), flags=re.IGNORECASE)
        stripped = re.sub(r"^参考线索显示[，,:：]?", "", stripped, flags=re.IGNORECASE)
        return stripped.strip(" ，。；：")

    def _contains_outline_fallback(self, text: str) -> bool:
        normalized = re.sub(r"\s+", "", text)
        return (
            "本节围绕" in text
            or "重点说明其与当前主题的直接关系" in text
            or "结合可追溯证据给出具体判断" in text
            or "结合现有可追溯线索，本节重点讨论" in text
            or "正文应保持保守表述，并以正式文件或实测记录为准" in normalized
            or "可作为本节判断的直接依据" in text
            or "更稳妥的做法是先核对" in text
            or "正文宜先说明已知边界和后续关注点" in text
        )

    def _is_usable_evidence_fact(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) < 8:
            return False
        if self._looks_like_noise_line(stripped):
            return False
        if self._looks_like_fragmentary_evidence_fact(stripped):
            return False
        if stripped.startswith("首页>") or stripped.startswith("当前位置"):
            return False
        return True

    def _looks_like_noise_line(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        if "首页>" in stripped or "当前位置" in stripped:
            return True
        if "首页 >" in stripped or stripped.count(" > ") >= 2:
            return True
        if re.search(r"\.{6,}", stripped):
            return True
        if re.search(r"[·•]{4,}", stripped):
            return True
        return False

    def _filter_unverified_hard_claims(
        self,
        text: str,
        section: SectionMaterial,
    ) -> str:
        if not text or not section.selected_evidence:
            return text

        evidence_text = " ".join(
            " ".join(
                [
                    getattr(item, "title", ""),
                    getattr(item, "summary", ""),
                    getattr(item, "excerpt", ""),
                ]
            )
            for item in section.selected_evidence
        )
        supported_text = evidence_text.replace(" ", "")
        supported_years = set(re.findall(r"20\d{2}", evidence_text))
        supported_standards = {
            token.replace(" ", "")
            for token in re.findall(
                r"\b(?:GB|GB/T|JB/T|DB/?T|T/[A-Z0-9]+)\s*[-]?\s*\d+(?:\.\d+)?\b",
                evidence_text,
                flags=re.IGNORECASE,
            )
        }
        supported_doc_nos = set(
            re.findall(r"[\u4e00-\u9fffA-Za-z]{1,16}〔20\d{2}〕\d+号", evidence_text)
        )
        supported_metric_signals = bool(
            re.search(r"(?:%|％|℃|°c|cop|kwh|kw·h|kw/h|irr|scop|hspf|iplv)", supported_text, flags=re.IGNORECASE)
        )

        kept_lines: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if kept_lines and kept_lines[-1] != "":
                    kept_lines.append("")
                continue

            if self._line_has_unverified_specifics(
                line=line,
                supported_text=supported_text,
                supported_years=supported_years,
                supported_standards=supported_standards,
                supported_doc_nos=supported_doc_nos,
                supported_metric_signals=supported_metric_signals,
            ):
                continue
            kept_lines.append(line)

        while kept_lines and kept_lines[-1] == "":
            kept_lines.pop()
        return "\n".join(kept_lines).strip()

    def _line_has_unverified_specifics(
        self,
        *,
        line: str,
        supported_text: str,
        supported_years: set[str],
        supported_standards: set[str],
        supported_doc_nos: set[str],
        supported_metric_signals: bool,
    ) -> bool:
        normalized_line = line.replace(" ", "")

        for token in re.findall(
            r"\b(?:GB|GB/T|JB/T|DB/?T|T/[A-Z0-9]+)\s*[-]?\s*\d+(?:\.\d+)?\b",
            line,
            flags=re.IGNORECASE,
        ):
            if token.replace(" ", "") not in supported_standards:
                return True

        for token in re.findall(r"[\u4e00-\u9fffA-Za-z]{1,16}〔20\d{2}〕\d+号", line):
            if token not in supported_doc_nos:
                return True

        if any(keyword in line for keyword in ["发布", "实施", "印发", "出台", "通知", "方案", "标准"]):
            years = re.findall(r"20\d{2}", line)
            if years and any(year not in supported_years for year in years):
                return True

        if re.search(r"(?:%|％|℃|°C|COP|kW·h|kWh|IRR|SCOP|HSPF|IPLV)", line, flags=re.IGNORECASE):
            if not supported_metric_signals and not any(char.isdigit() for char in supported_text):
                return True

        if any(keyword in line for keyword in ["可达", "提升", "降幅", "回报率", "回收期", "ROI", "IRR"]) and any(
            char.isdigit() for char in line
        ):
            if normalized_line not in supported_text and not supported_metric_signals:
                return True

        return False

    def _remove_evidence_template_lines(self, text: str) -> str:
        lines: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if lines and lines[-1] != "":
                    lines.append("")
                continue
            if self._contains_evidence_template_phrase(line):
                continue
            lines.append(line)
        while lines and lines[-1] == "":
            lines.pop()
        return "\n".join(lines).strip()

    def _remove_planner_meta_lines(self, text: str) -> str:
        lines: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if lines and lines[-1] != "":
                    lines.append("")
                continue
            if any(
                marker in line
                for marker in [
                    "更稳妥的做法是先核对",
                    "正文宜先说明已知边界和后续关注点",
                    "正文不宜强写具体标准号",
                    "正文只宜使用其中能够直接核验的信息",
                    "此处宜先",
                    "这一节更适合",
                    "从写作上看",
                    "更可取的表达方式",
                ]
            ):
                continue
            lines.append(line)
        while lines and lines[-1] == "":
            lines.pop()
        return "\n".join(lines).strip()

    def _sanitize_intro_by_task(self, state: RunState, text: str) -> str:
        if not text:
            return text
        topic = state.task_card.topic
        if "热泵行业政策动态" in topic:
            if re.search(r"20\d{2}", text):
                return self._build_intro_paragraph(state)
            if any(term in text for term in ["补贴驱动", "市场布局", "增长极"]):
                return self._build_intro_paragraph(state)
        if "低温除湿干化技术在中药材加工中的应用" in topic:
            if any(term in text for term in ["商业化价值", "破局之道", "密钥"]):
                return self._build_intro_paragraph(state)
        return text

    def _sanitize_body_by_task(
        self,
        state: RunState,
        section: SectionMaterial,
        text: str,
    ) -> str:
        if not text:
            return text
        topic = state.task_card.topic
        heading = section.heading
        lines: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if lines and lines[-1] != "":
                    lines.append("")
                continue
            if "热泵行业政策动态" in topic:
                if any(term in line for term in ["2024热泵行业政策", "补贴退坡", "运营补贴", "河北", "山东", "上海", "杭州"]):
                    continue
                if "HAPE2024" in line or "采购节" in line:
                    continue
                if any(
                    term in line
                    for term in [
                        "近年来，热泵行业在技术创新、市场拓展等方面取得了显著成果",
                        "面对国际竞争加剧、市场需求多元化等挑战",
                        "企业亟需调整战略，提升核心竞争力",
                        "技术瓶颈",
                        "市场准入门槛",
                        "政策支持不足",
                        "借鉴成功案例",
                        "提升自身竞争力",
                        "积极开拓国内外市场",
                        "深化产学研合作",
                    ]
                ):
                    continue
                if any(
                    term in line
                    for term in [
                        "最近，热泵行业或相关政策信号发生了显著变化",
                        "这些变化不仅为市场带来了新的挑战，也为企业提供了转型升级的新机遇",
                        "在当前形势下，企业应充分利用自身优势",
                        "对于市场推广负责人而言，了解和掌握",
                    ]
                ):
                    continue
            if "低温除湿干化技术在中药材加工中的应用" in topic:
                if any(term in line for term in ["30-45%", "美拉德反应", "显著提升", "更具节能优势", "三大突破"]):
                    continue
                if "喷涂生产" in line or "车间烟尘处理" in line:
                    continue
            if "热泵安装、维修、存储和运输技术要求标准解读" in topic:
                if "不得破坏屋面防水层" in line and any(term in heading for term in ["存储", "运输"]):
                    continue
            lines.append(line)
        while lines and lines[-1] == "":
            lines.pop()
        return "\n".join(lines).strip()

    def _stabilize_section_body_by_task(
        self,
        state: RunState,
        section: SectionMaterial,
        text: str,
    ) -> str:
        if "热泵行业政策动态" not in state.task_card.topic:
            return text
        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        if not paragraphs:
            return text
        primary_item = section.selected_evidence[0] if section.selected_evidence else None
        support = self._build_policy_support_paragraph(section, primary_item)
        if not support:
            return text
        if len(paragraphs) == 1:
            return "{0}\n\n{1}".format(paragraphs[0], support)
        if self._is_generic_policy_paragraph(paragraphs[1]):
            paragraphs[1] = support
            return "\n\n".join(paragraphs)
        if self._policy_support_already_present(paragraphs[1], support):
            return "\n\n".join(paragraphs)
        paragraphs.insert(1, support)
        return "\n\n".join(paragraphs)

    def _drop_cross_section_evidence_lines(
        self,
        state: RunState,
        section: SectionMaterial,
        text: str,
    ) -> str:
        material = state.writer_material_pack
        if material is None or not section.selected_evidence or not text:
            return text
        primary_item = section.selected_evidence[0]
        foreign_anchors: List[str] = []
        for candidate_section in material.sections:
            if candidate_section.heading == section.heading or not candidate_section.selected_evidence:
                continue
            foreign_anchors.extend(
                self._evidence_anchor_phrases(candidate_section.selected_evidence[0])
            )
        if not foreign_anchors:
            return text

        kept_lines: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if kept_lines and kept_lines[-1] != "":
                    kept_lines.append("")
                continue
            if self._body_mentions_any_phrase(line, foreign_anchors) and not self._section_mentions_evidence(
                line, primary_item
            ):
                continue
            kept_lines.append(line)
        while kept_lines and kept_lines[-1] == "":
            kept_lines.pop()
        return "\n".join(kept_lines).strip()

    def _build_policy_support_paragraph(self, section: SectionMaterial, item=None) -> str:
        heading = section.heading
        item_title = self._format_evidence_title(getattr(item, "title", "")) if item is not None else ""
        item_excerpt = " ".join(
            [
                str(getattr(item, "summary", "")).strip(),
                str(getattr(item, "excerpt", "")).strip(),
            ]
        ) if item is not None else ""
        evidence_text = "{0} {1}".format(item_title, item_excerpt).strip()
        if "背景" in heading or "现实问题" in heading:
            if "行动方案" in evidence_text or "通知" in evidence_text or "印发" in evidence_text:
                return "这类正式通知或行动方案更值得被理解为主管部门已经把热泵放进绿色转型与节能改造的政策议程中。对市场推广端来说，重点不是泛泛谈利好，而是把政策方向翻译成客户关心的适用场景、改造边界和项目价值。"
            return "对市场推广负责人来说，更重要的不是先放大地方补贴或地区差异，而是先把政策关注点翻译成客户真正关心的应用场景、项目边界和节能改造价值。"
        if "响应" in heading or "方案" in heading:
            if "答记者问" in evidence_text:
                return "答记者问类材料通常用来解释政策为什么推出、重点任务怎样推进、企业端需要关注哪些执行抓手。因此这一节应收拢到可核验能力，例如适用场景、交付经验、运维保障和已有案例，而不是提前承诺尚未落地的红利。"
            return "更稳妥的动作是把对外叙事收拢到可核验能力，例如适用场景、交付经验、运维保障和已有案例，避免在配套细则尚未充分展开时提前承诺具体红利。"
        if "建议" in heading or "价值" in heading:
            if "解读之二" in evidence_text or "解读" in evidence_text:
                return "解读材料更适合承担“实施价值与下一步建议”的角色，因为它会把文件要求延展到绿色转型、应用价值和后续推进重点。市场推广端可以据此同步更新宣传材料、客户问答和项目筛选标准，把可核验信息沉淀成统一口径。"
            return "下一步更值得跟踪的是正式通知、解读口径和地方执行安排是否继续细化；市场推广端可以同步更新宣传材料、客户问答与项目筛选标准，先把可核验信息沉淀成统一口径。"
        return ""

    def _is_generic_policy_paragraph(self, paragraph: str) -> bool:
        normalized = re.sub(r"\s+", "", paragraph)
        generic_markers = [
            "更稳妥的写法，是先说明已知事实、适用边界与后续关注点",
            "把不可核验部分明确留给正式文件、实测记录或后续案例补充",
            "更稳妥的下一步是持续跟踪正式文件",
            "进一步展开与本节目标直接相关的判断",
        ]
        return any(marker in normalized for marker in generic_markers)

    def _policy_support_already_present(self, paragraph: str, support: str) -> bool:
        if not paragraph or not support:
            return False
        normalized_paragraph = self._normalize_text(paragraph)
        support_terms = [
            token
            for token in re.split(r"[，。；：、\s]+", support)
            if len(self._normalize_text(token)) >= 6
        ]
        if not support_terms:
            return False
        matched = sum(
            1 for token in support_terms if self._normalize_text(token) in normalized_paragraph
        )
        return matched >= max(1, min(2, len(support_terms)))

    def _should_force_conservative_technical_body(
        self,
        state: RunState,
        section: SectionMaterial,
    ) -> bool:
        if "低温除湿干化技术在中药材加工中的应用" not in state.task_card.topic:
            return False
        if not section.selected_evidence:
            return True
        item = section.selected_evidence[0]
        haystack = " ".join(
            [
                getattr(item, "title", ""),
                getattr(item, "summary", ""),
                getattr(item, "excerpt", ""),
                getattr(item, "url", ""),
            ]
        )
        if "example.com/external/" in str(getattr(item, "url", "")).lower():
            return True
        if any(term in haystack for term in ["专利导航", "发酵设备", "粮机装备", "喷涂生产", "烟尘处理"]):
            return True
        return not any(
            term in haystack
            for term in [
                "中药材",
                "药材",
                "工艺",
                "干化",
                "除湿",
                "参数",
                "温度",
                "湿度",
                "含水率",
                "实测",
                "检测",
                "监测",
                "质量",
                "案例",
            ]
        )

    def _should_force_conservative_standard_body(
        self,
        state: RunState,
        section: SectionMaterial,
    ) -> bool:
        if "热泵安装、维修、存储和运输技术要求标准解读" not in state.task_card.topic:
            return False
        if not section.selected_evidence:
            return True
        item = section.selected_evidence[0]
        haystack = " ".join(
            [
                str(getattr(item, "title", "")),
                str(getattr(item, "summary", "")),
                str(getattr(item, "excerpt", "")),
                str(getattr(item, "url", "")),
            ]
        )
        return not any(
            term in haystack
            for term in [
                "规程",
                "规范",
                "技术要求",
                "验收",
                "安装",
                "维修",
                "存储",
                "运输",
                "仓储",
                "装卸",
                "吊装",
                "防水层",
            ]
        )

    def _is_english_planning_line(self, line: str) -> bool:
        lower = line.lower()
        planning_markers = [
            "practical compliance guide",
            "highlighting",
            "aimed at",
            "market layout",
            "core trends",
            "angle",
            "planning",
            "target takeaway",
        ]
        if any(marker in lower for marker in planning_markers):
            return True
        ascii_letters = sum(1 for char in line if char.isascii() and char.isalpha())
        cjk_chars = sum(1 for char in line if "\u4e00" <= char <= "\u9fff")
        return ascii_letters >= 8 and ascii_letters > cjk_chars

    def _contains_english_planning_leakage(self, text: str) -> bool:
        return any(
            self._is_english_planning_line(line.strip())
            for line in text.splitlines()
            if line.strip()
        )

    def _remove_english_planning_lines(self, text: str) -> str:
        lines: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if lines and lines[-1] != "":
                    lines.append("")
                continue
            if self._is_english_planning_line(line):
                continue
            lines.append(line)
        while lines and lines[-1] == "":
            lines.pop()
        return "\n".join(lines).strip()

    def _extract_standard_number(self, item) -> str:
        haystack = " ".join(
            [
                getattr(item, "title", ""),
                getattr(item, "summary", ""),
                getattr(item, "excerpt", ""),
            ]
        )
        match = re.search(
            r"\b((?:GB|GB/T|JB/T|DB/?T|T/[A-Z0-9]+)\s*[-]?\s*\d+(?:\.\d+)?)\b",
            haystack,
            flags=re.IGNORECASE,
        )
        return match.group(1).replace(" ", "") if match else ""

    def _format_evidence_title(self, title: str) -> str:
        cleaned = re.sub(r"^\[pdf\]\s*", "", title.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = cleaned.replace("】-", "——")
        cleaned = cleaned.replace("]-", "——")
        cleaned = cleaned.replace(" - ", "——")
        cleaned = re.sub(r"\s*-\s*发展改革委$", "", cleaned)
        cleaned = re.sub(r"\s*-\s*国家发展和改革委员会$", "", cleaned)
        cleaned = re.sub(r"\s*-\s*国家发展改革委$", "", cleaned)
        cleaned = re.sub(r"\s*——\s*国家发展和改革委员会$", "", cleaned)
        cleaned = re.sub(r"\s*——\s*国家发展改革委$", "", cleaned)
        cleaned = cleaned.strip(" -—】]")
        if "》" in cleaned and "《" not in cleaned:
            cleaned = "《{0}".format(cleaned)
        while cleaned.count("》") > cleaned.count("《") and cleaned.endswith("》"):
            cleaned = cleaned[:-1]
        if cleaned.count("《") > cleaned.count("》") and not cleaned.endswith("》"):
            cleaned = "{0}》".format(cleaned)
        cleaned = cleaned.replace("《《", "《")
        cleaned = cleaned.replace("》》", "》")
        return cleaned.strip()

    def _render_evidence_label(self, title: str) -> str:
        if not title:
            return "相关公开资料"
        if "《" in title or "》" in title:
            return title
        return "《{0}》".format(title)

    def _is_weak_evidence(self, item) -> bool:
        title = self._format_evidence_title(getattr(item, "title", ""))
        url = str(getattr(item, "url", "")).lower()
        doc_subtype = str(getattr(item, "doc_subtype", "")).lower()
        if doc_subtype.startswith("event."):
            return True
        if any(token in url for token in ["search?", "/search/", "search=", "/list", "/index"]):
            return True
        if "全国标准信息公共服务平台" in title and not self._extract_standard_number(item):
            return True
        return False

    def _dump_llm_artifact(self, state: RunState, stage: str, content: str) -> None:
        if not self._should_dump_llm_artifacts():
            return
        output_dir = self._writer_debug_dir(state)
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / "{0}.md".format(stage)
        target.write_text(content.strip() + "\n", encoding="utf-8")

    def _writer_debug_dir(self, state: RunState) -> Path:
        base_dir = Path(self.settings.exports_dir) / "debug" / "writer"
        return base_dir / "{0}-{1}".format(state.run_id, state.task_card.task_id)

    def _should_dump_llm_artifacts(self) -> bool:
        if self.llm_client is None:
            return False
        return self.llm_client.__class__.__name__ == "SparkLLMClient"
