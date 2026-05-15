"""Reviewer agent with rule checks plus optional LLM quality assessment."""

import json
import re
from typing import Dict, List, Optional

from app.agents.base import AgentResult, BaseAgent
from app.agents.query_intent import infer_query_intent
from app.llm.base import BaseLLMClient, LLMMessage
from app.schemas.article import ReviewReport
from app.schemas.task_card import RunState, TaskStatus


class ReviewerAgent(BaseAgent):
    """Review a draft article and decide whether it passes."""

    def __init__(self, llm_client: Optional[BaseLLMClient] = None) -> None:
        super().__init__(
            name="reviewer",
            description="Perform rule-based review on the current draft article.",
        )
        self.llm_client = llm_client

    async def run(self, state: RunState) -> AgentResult:
        if not state.draft_article:
            raise ValueError("ReviewerAgent requires draft_article before review.")

        report, mode = await self._review(state)

        state.review_report = report
        state.reviewer_mode = mode
        state.used_llm = state.used_llm or mode == "spark"
        state.review_feedback = report.revision_actions or report.issues

        if report.passed:
            state.advance(next_node="reviewer", status=TaskStatus.FINALIZED)
            next_node = "finalize"
        else:
            state.iteration_count += 1
            state.advance(next_node="reviewer", status=TaskStatus.WRITING)
            next_node = "writer"

        return AgentResult(
            agent_name=self.name,
            success=True,
            updated_fields=[
                "review_report",
                "review_feedback",
                "iteration_count",
                "status",
                "current_node",
            ],
            messages=[
                "Review completed with score {0}; passed={1}; mode={2}.".format(
                    report.score, report.passed, mode
                )
            ],
            next_node=next_node,
        )

    async def _review(self, state: RunState) -> tuple[ReviewReport, str]:
        rule_report = self._review_rules(state)
        if self.llm_client is None:
            return rule_report, "rules"

        try:
            llm_report = await self._review_with_llm(state)
            return self._merge_reports(rule_report, llm_report), "spark"
        except Exception as exc:
            state.runtime_warnings.append(
                "Reviewer Spark call failed and fell back to rules mode: {0}".format(exc)
            )
            return rule_report, "rules"

    def _review_rules(self, state: RunState) -> ReviewReport:
        draft = state.draft_article or ""
        issues: List[str] = []
        revision_actions: List[str] = []
        strengths: List[str] = []
        score = 100

        if draft.startswith("# "):
            strengths.append("文章包含明确标题。")
        else:
            issues.append("缺少主标题。")
            revision_actions.append("补充醒目的一级标题。")
            score -= 20

        if draft.count("## ") >= 4:
            strengths.append("文章结构较完整，包含多个分节。")
        else:
            issues.append("文章分节不足，结构不够清晰。")
            revision_actions.append("至少补充导入、主体分节和结语。")
            score -= 20

        if "## 结语" in draft:
            strengths.append("文章包含结语收束。")
        else:
            issues.append("缺少结语，文章收束不完整。")
            revision_actions.append("补充结语并强调行动建议。")
            score -= 15

        if self._has_actionable_references(draft):
            strengths.append("文章保留了参考线索，具备基础可追溯性。")
        else:
            issues.append("缺少参考线索，文章证据链不完整。")
            revision_actions.append("补充参考线索或显式引用检索到的证据。")
            score -= 20

        if len(draft) >= 400:
            strengths.append("文章长度达到最小草稿要求。")
        else:
            issues.append("文章内容偏短，信息密度不足。")
            revision_actions.append("扩写主体内容，补充更多问题分析和证据说明。")
            score -= 15

        if "参考" in draft or "线索" in draft:
            strengths.append("草稿已体现一定的证据意识。")
        else:
            issues.append("草稿缺少明显的证据表达。")
            revision_actions.append("在各节中加入更明确的证据描述。")
            score -= 10

        section_issues = self._review_section_evidence_alignment(state)
        if not section_issues:
            if state.writer_material_pack and state.writer_material_pack.sections:
                strengths.append("章节正文与已分配证据基本保持一致。")
        else:
            issues.extend(section_issues)
            for issue in section_issues:
                if "遗漏" in issue:
                    revision_actions.append("补回各章节已分配的主证据，不要只保留提纲表达。")
                if "越界" in issue:
                    revision_actions.append("移除章节中不属于本节的证据表述，避免跨节混用。")
            score -= min(20, len(section_issues) * 10)

        hard_issues = self._review_hard_constraints(state)
        if hard_issues:
            issues.extend(hard_issues)
            for issue in hard_issues:
                if "时间线" in issue:
                    revision_actions.append("统一标题、正文与参考线索中的时间线；删除未被证据支持的年份。")
                if "标准号" in issue or "文号" in issue:
                    revision_actions.append("删除未被证据支持的标准号或文号，仅保留可核验标识。")
                if "检索页" in issue or "目录页" in issue or "失效" in issue:
                    revision_actions.append("移除检索页、目录页或失效链接，替换为可直接访问的原文页面。")
                if "在编标准" in issue or "未来文件" in issue:
                    revision_actions.append("将未来文件或在编标准降级为背景信息，不得作为现行依据。")
                if "参数" in issue or "收益率" in issue or "节能率" in issue or "回收期" in issue:
                    revision_actions.append("删除未被证据支持的量化指标；仅保留方法边界或可核验数据。")
                if "强制" in issue or "必须" in issue or "应当" in issue:
                    revision_actions.append("删除缺少现行规范支撑的强制性措辞，改为保守表述。")
            score -= min(30, len(hard_issues) * 8)

        style_issues = self._review_style_and_coverage_constraints(state)
        if style_issues:
            issues.extend(style_issues)
            for issue in style_issues:
                if "重复" in issue:
                    revision_actions.append("重新拆开各章节职责，避免场景、优势、选型建议反复写成同一层内容。")
                if "模板" in issue:
                    revision_actions.append("删除保守模板句，改写成针对本节主证据的具体判断。")
                if "外部证据" in issue:
                    revision_actions.append("补入至少一条外部行业/政策/案例证据，避免企业优势题只靠内部宣传页支撑。")
                if "怎么写" in issue or "技术事实" in issue:
                    revision_actions.append("删除“这一节更适合/这意味着正文”之类元写作句，直接改写成可展示的事实、边界和实施判断。")
            score -= min(36, len(style_issues) * 12)

        revision_actions = list(dict.fromkeys(revision_actions))

        score = max(score, 0)
        blocking_style_issue = any(
            marker in issue
            for issue in issues
            for marker in ["正文仍在解释该怎么写", "缺少可展示的主证据", "无法核验"]
        )
        passed = score >= 70 and len(issues) <= 1 and not blocking_style_issue

        return ReviewReport(
            passed=passed,
            score=score,
            strengths=strengths,
            issues=issues,
            revision_actions=revision_actions,
        )

    def _review_style_and_coverage_constraints(self, state: RunState) -> List[str]:
        issues: List[str] = []
        draft = state.draft_article or ""
        bodies = self._extract_section_bodies(
            draft,
            [section.heading for section in state.writer_material_pack.sections] if state.writer_material_pack else [],
        )
        if len(bodies) >= 2:
            normalized = [
                self._normalize_text(re.sub(r"[，。；：、“”‘’（）()\-—\s]", "", body))
                for body in bodies.values()
                if body.strip()
            ]
            for i in range(len(normalized)):
                for j in range(i + 1, len(normalized)):
                    if normalized[i] and normalized[i] == normalized[j]:
                        issues.append("两个章节正文几乎重复，章节分工没有真正拉开。")
                        break
                else:
                    continue
                break

        if "更稳妥的写法，是先说明已知事实、适用边界与后续关注点" in draft:
            issues.append("正文残留通用保守模板句，章节判断不够具体。")
        if draft.count("更稳妥的做法，是先把") >= 2:
            issues.append("技术题多个章节重复使用同一类保守兜底句，正文仍偏空话化。")
        if self._is_technical_task(state):
            meta_writing_markers = [
                "这一节更适合",
                "从写作上看",
                "这意味着正文在解释原理时",
                "更可取的表达方式",
                "正文在解释原理时",
            ]
            meta_hits = sum(draft.count(marker) for marker in meta_writing_markers)
            if meta_hits >= 2:
                issues.append("技术题正文仍在解释该怎么写，而不是直接输出可展示的技术事实与实施判断。")
            for heading, body in bodies.items():
                first_paragraph = next((part.strip() for part in body.split("\n\n") if part.strip()), "")
                if self._looks_like_fragmentary_first_paragraph(first_paragraph):
                    issues.append("技术题章节《{0}》首段仍是脏片段或导航残句，主证据没有被整理成可展示的事实句。".format(heading))

        merged = " ".join(
            [state.task_card.topic, state.task_card.goal, " ".join(state.task_card.keywords)]
        )
        if any(token in merged for token in ["设备优势", "方案优势", "产品优势", "核心优势", "设备特点"]):
            if len(state.external_context) == 0:
                issues.append("企业优势题没有外部证据，当前论证仍过度依赖内部宣传页。")
        if self._is_technical_task(state) and state.task_card.require_external_research and len(state.external_context) == 0:
            issues.append("技术题要求外部研究，但当前没有保留下可直接使用的外部案例或行业线索。")
        if self._is_technical_task(state) and len(state.external_context) > 0:
            referenced_external = [
                item for item in state.external_context if self._section_mentions_evidence(draft, item)
            ]
            if not referenced_external:
                issues.append("技术题虽然拿到了外部证据，但正文没有真正落下任何一条外部线索。")

        return list(dict.fromkeys(issues))

    def _review_hard_constraints(self, state: RunState) -> List[str]:
        issues: List[str] = []
        draft = state.draft_article or ""
        body_without_refs = draft.split("## 参考线索", 1)[0]
        references = draft.split("## 参考线索", 1)[-1] if "## 参考线索" in draft else ""
        title = self._extract_title(draft)
        title_years = set(re.findall(r"20\d{2}", title))
        body_years = set(re.findall(r"20\d{2}", body_without_refs))
        reference_years = set(re.findall(r"20\d{2}", references))

        if title_years and not title_years.intersection(body_years | reference_years):
            issues.append("标题与正文时间线冲突：标题年份未被正文或参考线索支持。")

        title_standards = self._extract_standard_tokens(title)
        title_doc_nos = self._extract_doc_no_tokens(title)
        body_standards = self._extract_standard_tokens(body_without_refs + "\n" + references)
        body_doc_nos = self._extract_doc_no_tokens(body_without_refs + "\n" + references)
        if title_standards and not title_standards.intersection(body_standards):
            issues.append("标题与正文标准号冲突：标题中的标准号未被正文或参考线索支持。")
        if title_doc_nos and not title_doc_nos.intersection(body_doc_nos):
            issues.append("标题与正文文号冲突：标题中的文号未被正文或参考线索支持。")

        invalid_reference_markers = ["search?", "/search/", "search=", "/list", "/index"]
        for line in references.splitlines():
            stripped = line.strip()
            if not stripped.startswith("- "):
                continue
            lowered = stripped.lower()
            if any(marker in lowered for marker in invalid_reference_markers):
                issues.append("参考线索包含检索页或目录页，不能作为原文依据。")
                break

        if re.search(r"(20\d{2})\s*[—\-至]\s*(20\d{2})", body_without_refs):
            issues.append("正文存在未来文件或规划期文件被当作既定事实引用。")

        if "启动会" in body_without_refs and any(
            token in body_without_refs for token in ["必须", "应当", "现行要求", "强制要求", "执行条款"]
        ):
            issues.append("在编标准或启动会信息被当作现行要求使用。")

        if self._contains_outline_or_template_residue(body_without_refs):
            issues.append("正文仍残留提纲句、占位句或检索腔模板句。")

        if self._is_technical_task(state) and self._has_unverified_metric_claims(state, body_without_refs):
            issues.append("技术题存在未被证据支持的参数、收益率、节能率或回收期。")
        if self._is_technical_task(state) and self._has_unsupported_technical_method_claims(state, body_without_refs):
            issues.append("技术题在缺少可核验主证据时，仍写入了具体工艺机理、质量控制或实施方案。")

        if self._is_standard_task(state) and self._has_unsupported_mandatory_claims(state, body_without_refs):
            issues.append("标准题出现“强制/必须/应当”等表述，但缺少现行规范支撑。")
        if self._is_standard_task(state) and self._has_unsupported_standard_detail_claims(state):
            issues.append("标准题在缺少现行主证据时，仍写入了具体安装、维修、存储或运输要求。")

        if self._is_technical_task(state) and self._looks_like_placeholder_conservative_draft(state):
            issues.append("技术题虽然保持了保守表述，但仍缺少可展示的主证据与实质信息。")
        if self._is_standard_task(state) and self._looks_like_placeholder_conservative_draft(state):
            issues.append("标准题虽然保持了保守表述，但仍缺少可展示的主证据与现行依据。")

        return list(dict.fromkeys(issues))

    async def _review_with_llm(self, state: RunState) -> ReviewReport:
        material = state.writer_material_pack
        task = state.task_card
        evidence_summary = []
        if material is not None:
            for section in material.sections[:5]:
                evidence_summary.append(
                    {
                        "heading": section.heading,
                        "primary_evidence": (
                            section.selected_evidence[0].title if section.selected_evidence else ""
                        ),
                        "source_preference": section.source_preference.value,
                    }
                )

        system_prompt = (
            "你是企业内容质量评审Agent。请严格输出JSON，不要输出Markdown代码块。"
            "你要评估一篇公众号文章是否满足：标题与主题相关、正文逻辑清晰、技术/政策表述准确、"
            "证据使用克制且专业、整体适合企业市场推广场景。"
            "如果草稿存在硬性结构或证据缺陷，不要放宽标准。"
            "只输出一个JSON对象，字段固定为 passed, score, strengths, issues, revision_actions。"
            "不要嵌套在 review、review_report、result、evaluation 等外层字段中。"
        )
        user_prompt = json.dumps(
            {
                "task": {
                    "topic": task.topic,
                    "audience": task.audience,
                    "goal": task.goal,
                    "keywords": task.keywords,
                },
                "draft_article": state.draft_article,
                "content_plan_title": state.content_plan.proposed_title if state.content_plan else "",
                "evidence_summary": evidence_summary,
                "output_contract": "只返回JSON：{passed:boolean, score:int, strengths:[string], issues:[string], revision_actions:[string]}",
            },
            ensure_ascii=False,
        )
        response = await self.llm_client.generate(
            [
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=user_prompt),
            ]
        )
        return self._parse_review_report_response(response.content)

    def _parse_review_report_response(self, content: str) -> ReviewReport:
        cleaned = self._strip_code_fence(content)
        candidates = [cleaned]

        extracted = self._extract_outer_json_object(cleaned)
        if extracted and extracted not in candidates:
            candidates.append(extracted)

        last_error: Optional[Exception] = None
        for candidate in candidates:
            try:
                return self._coerce_review_report(json.loads(candidate))
            except Exception as exc:
                last_error = exc

            salvaged = self._salvage_truncated_json(candidate)
            if salvaged and salvaged != candidate:
                try:
                    return self._coerce_review_report(json.loads(salvaged))
                except Exception as exc:
                    last_error = exc

        if last_error is not None:
            raise last_error
        raise ValueError("Reviewer failed to parse review JSON.")

    def _coerce_review_report(self, payload) -> ReviewReport:
        normalized = self._find_review_payload(payload)
        if normalized is None:
            raise ValueError("Reviewer failed to locate a valid review payload.")

        strengths = self._coerce_string_list(normalized.get("strengths"))
        issues = self._coerce_string_list(normalized.get("issues"))
        revision_actions = self._coerce_string_list(normalized.get("revision_actions"))

        passed = self._coerce_bool_value(
            normalized.get("passed"),
            normalized.get("is_passed"),
            normalized.get("pass"),
            normalized.get("是否通过"),
            normalized.get("结论"),
        )
        score = self._coerce_int_value(
            normalized.get("score"),
            normalized.get("评分"),
            normalized.get("得分"),
            normalized.get("分数"),
            normalized.get("总分"),
        )

        if (not isinstance(passed, bool) or not isinstance(score, int)) and (
            strengths or issues or revision_actions
        ):
            inferred_passed = all(
                self._is_low_signal_llm_feedback(text)
                for text in issues + revision_actions
            )
            passed = inferred_passed if not isinstance(passed, bool) else passed
            score = (95 if passed else 70) if not isinstance(score, int) else score

        if not isinstance(passed, bool) or not isinstance(score, int):
            raise ValueError("Reviewer payload is missing required passed/score fields.")

        return ReviewReport(
            passed=passed,
            score=max(0, min(100, score)),
            strengths=strengths,
            issues=issues,
            revision_actions=revision_actions,
        )

    def _find_review_payload(self, payload):
        if isinstance(payload, dict):
            if {"passed", "score"}.issubset(payload.keys()):
                return payload
            for key in ["review_report", "review", "result", "evaluation"]:
                value = payload.get(key)
                if isinstance(value, dict) and {"passed", "score"}.issubset(value.keys()):
                    return value
            for value in payload.values():
                found = self._find_review_payload(value)
                if found is not None:
                    return found
        if isinstance(payload, list):
            for value in payload:
                found = self._find_review_payload(value)
                if found is not None:
                    return found
        return None

    def _coerce_string_list(self, value) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    def _coerce_bool_value(self, *values):
        for value in values:
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in {"true", "passed", "yes", "通过", "合格"}:
                    return True
                if lowered in {"false", "failed", "no", "不通过", "未通过"}:
                    return False
        return None

    def _coerce_int_value(self, *values):
        for value in values:
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                match = re.search(r"\d{1,3}", value)
                if match:
                    return int(match.group(0))
        return None

    def _merge_reports(self, rule_report: ReviewReport, llm_report: ReviewReport) -> ReviewReport:
        strengths = list(dict.fromkeys(rule_report.strengths + llm_report.strengths))
        llm_issues = [
            issue
            for issue in llm_report.issues
            if not self._should_drop_llm_feedback(rule_report, issue)
        ]
        llm_actions = [
            action
            for action in llm_report.revision_actions
            if not self._should_drop_llm_feedback(rule_report, action)
        ]
        issues = list(dict.fromkeys(rule_report.issues + llm_issues))
        revision_actions = list(dict.fromkeys(rule_report.revision_actions + llm_actions))
        if rule_report.passed and not issues:
            score = max(rule_report.score, llm_report.score)
            return ReviewReport(
                passed=True,
                score=max(0, min(100, score)),
                strengths=strengths,
                issues=[],
                revision_actions=revision_actions,
            )
        low_signal_override = (
            rule_report.passed
            and not llm_issues
            and not llm_actions
            and self._llm_report_is_low_signal(llm_report)
        )
        if low_signal_override:
            score = max(rule_report.score, llm_report.score)
            passed = score >= 70
        else:
            score = max(0, min(100, round((rule_report.score + llm_report.score) / 2)))
            passed = rule_report.passed and llm_report.passed and score >= 70
        return ReviewReport(
            passed=passed,
            score=score,
            strengths=strengths,
            issues=issues,
            revision_actions=revision_actions,
        )

    def _should_drop_llm_feedback(
        self,
        rule_report: ReviewReport,
        text: str,
    ) -> bool:
        if not text:
            return False
        if rule_report.passed and self._is_low_signal_llm_feedback(text):
            return True
        if not any(
            marker in " ".join(rule_report.issues + rule_report.revision_actions)
            for marker in [
                "未被证据支持",
                "缺少可核验主证据",
                "工艺机理",
                "质量控制",
                "实施方案",
                "安装、维修、存储或运输要求",
            ]
        ):
            return False
        return any(
            marker in text
            for marker in [
                "缺乏具体的实施步骤",
                "缺乏具体的实施细节",
                "需要补充详细信息",
                "增加说服力",
                "案例分析",
                "操作指南",
                "实施步骤",
                "预期效果评估",
            ]
        )

    def _llm_report_is_low_signal(self, report: ReviewReport) -> bool:
        feedback = report.issues + report.revision_actions
        return bool(feedback) and all(self._is_low_signal_llm_feedback(text) for text in feedback)

    def _is_low_signal_llm_feedback(self, text: str) -> bool:
        normalized = text.strip()
        if not normalized:
            return True
        low_signal_markers = [
            "没有明显的缺陷",
            "整体上没有明显的缺陷",
            "需要进一步校对",
            "进一步核实",
            "信息需要进一步核实",
            "建议进一步校对和修正",
            "存在一些硬性结构",
            "标题与主题相关度",
            "正文逻辑清晰度",
            "补充实测数据",
            "工艺资料",
            "更细化的技术判断",
            "不够具体",
            "明确细节",
            "较为笼统",
            "具体的操作步骤",
            "具体操作步骤",
            "具体的策略",
            "更具体的操作步骤或策略",
            "持续跟踪正式文件",
            "适用条款和一线应用反馈",
            "更新内部判断与后续动作",
            "描述过于宽泛",
            "缺少具体的实施建议",
            "缺少具体的实施建议和操作步骤",
            "缺少具体的操作步骤",
            "明确后续动作和跟踪方法",
            "完善结语部分",
        ]
        return any(marker in normalized for marker in low_signal_markers)

    def _strip_code_fence(self, text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)
        return cleaned.strip()

    def _extract_outer_json_object(self, content: str) -> str:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return content.strip()
        return content[start : end + 1].strip()

    def _salvage_truncated_json(self, content: str) -> str:
        candidate = content.rstrip()
        if not candidate:
            return ""

        repaired = self._close_json_structures(candidate)
        if repaired.count("{") == 0:
            return ""
        try:
            json.loads(repaired)
            return repaired
        except Exception:
            return ""

    def _close_json_structures(self, content: str) -> str:
        stack: List[str] = []
        in_string = False
        escaped = False

        for char in content:
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char in "{[":
                stack.append(char)
            elif char == "}" and stack and stack[-1] == "{":
                stack.pop()
            elif char == "]" and stack and stack[-1] == "[":
                stack.pop()

        repaired = content
        if in_string:
            repaired += '"'
            repaired = re.sub(r',?\s*"[^"]*"\s*$', "", repaired).rstrip()

        repaired = re.sub(r",\s*$", "", repaired)
        if re.search(r'"\s*:\s*$', repaired):
            repaired = re.sub(r',?\s*"[^"]*"\s*:\s*$', "", repaired).rstrip()
        elif re.search(r'"\s*$', repaired) and repaired.count(":") < repaired.count('"') // 2:
            repaired = re.sub(r',?\s*"[^"]*"\s*$', "", repaired).rstrip()

        for opener in reversed(stack):
            repaired += "}" if opener == "{" else "]"
        return repaired

    def _review_section_evidence_alignment(self, state: RunState) -> List[str]:
        material = state.writer_material_pack
        draft = state.draft_article or ""
        if material is None or not material.sections or not draft:
            return []

        section_bodies = self._extract_section_bodies(
            draft, [section.heading for section in material.sections]
        )
        issues: List[str] = []

        for section in material.sections:
            body = section_bodies.get(section.heading, "")
            if not body:
                continue
            local_anchors = set()
            for item in section.selected_evidence:
                local_anchors.update(self._evidence_anchor_phrases(item))

            primary_item = section.selected_evidence[0] if section.selected_evidence else None
            if primary_item is not None and not self._section_mentions_evidence(body, primary_item):
                issues.append("章节《{0}》遗漏了已分配的主证据。".format(section.heading))

            for other in material.sections:
                if other.heading == section.heading:
                    continue
                for item in other.selected_evidence:
                    if any(
                        self._same_evidence_identity(item, local_item)
                        for local_item in section.selected_evidence
                    ):
                        continue
                    foreign_anchors = set(self._cross_section_anchor_phrases(item))
                    distinctive_anchors = [
                        anchor
                        for anchor in foreign_anchors
                        if anchor not in local_anchors
                        and not any(
                            anchor in local_anchor or local_anchor in anchor
                            for local_anchor in local_anchors
                        )
                    ]
                    if distinctive_anchors and self._body_mentions_any_phrase(body, distinctive_anchors):
                        issues.append(
                            "章节《{0}》越界引用了不属于本节的证据《{1}》。".format(
                                section.heading, item.title
                            )
                        )
                        break
                else:
                    continue
                break

        return list(dict.fromkeys(issues))

    def _extract_section_bodies(
        self, draft: str, headings: List[str]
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

    def _looks_like_fragmentary_first_paragraph(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        if "首页" in stripped or "当前位置" in stripped:
            return True
        if stripped.startswith("##") or stripped.startswith("#"):
            return True
        if "这一节更适合" in stripped or "从写作上看" in stripped or "更可取的表达方式" in stripped:
            return True
        if len(stripped) <= 18 and not re.search(r"[，。；：]", stripped):
            return True
        return False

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
            if (
                len(normalized) >= 4
                and normalized not in seen
                and not self._is_generic_anchor_phrase(normalized)
            ):
                phrases.append(normalized)
                seen.add(normalized)
            for piece in re.split(r"[，。；：、\n\r\t\s\-\|（）()]+", str(value)):
                normalized_piece = self._normalize_text(piece)
                if (
                    len(normalized_piece) < 4
                    or normalized_piece in seen
                    or self._is_generic_anchor_phrase(normalized_piece)
                ):
                    continue
                phrases.append(normalized_piece)
                seen.add(normalized_piece)
        return phrases[:10]

    def _cross_section_anchor_phrases(self, item) -> List[str]:
        title = str(getattr(item, "title", "")).strip()
        summary = str(getattr(item, "summary", "")).strip()
        phrases: List[str] = []
        seen = set()
        raw_pieces = [title, *re.split(r"[，。；：、\n\r\t\s\-\|（）()]+", title)]
        if summary:
            raw_pieces.extend([summary, *re.split(r"[，。；：、\n\r\t\s\-\|（）()]+", summary)])
        for piece in raw_pieces:
            normalized_piece = self._normalize_text(piece)
            if (
                len(normalized_piece) < 6
                or normalized_piece in seen
                or self._is_generic_anchor_phrase(normalized_piece)
                or self._is_cross_section_weak_anchor(normalized_piece)
            ):
                continue
            phrases.append(normalized_piece)
            seen.add(normalized_piece)
        return phrases[:8]

    def _is_cross_section_weak_anchor(self, value: str) -> bool:
        weak_markers = [
            "推动热泵行业高质量发展行动方案",
            "热泵行业高质量发展",
            "热泵绿色低碳产业",
            "国家发展改革委",
            "发展改革委",
        ]
        return any(marker in value for marker in weak_markers)

    def _normalize_text(self, value: str) -> str:
        return re.sub(r"\s+", "", value).strip().lower()

    def _is_generic_anchor_phrase(self, value: str) -> bool:
        generic_phrases = {
            "通知",
            "标准",
            "指南",
            "方案",
            "意见",
            "公告",
            "pdf",
            "localkb",
            "国家标准全文公开",
            "国家标准全文公开通知",
        }
        return value in generic_phrases

    def _same_evidence_identity(self, left, right) -> bool:
        left_url = self._normalize_text(str(getattr(left, "url", "")))
        right_url = self._normalize_text(str(getattr(right, "url", "")))
        if left_url and right_url and left_url == right_url:
            return True

        left_title = self._normalize_text(str(getattr(left, "title", "")))
        right_title = self._normalize_text(str(getattr(right, "title", "")))
        return bool(left_title and right_title and left_title == right_title)

    def _extract_title(self, draft: str) -> str:
        for line in draft.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return ""

    def _extract_standard_tokens(self, text: str) -> set[str]:
        return {
            token.replace(" ", "")
            for token in re.findall(
                r"\b(?:GB|GB/T|JB/T|DB/?T|T/[A-Z0-9]+)\s*[-]?\s*\d+(?:\.\d+)?\b",
                text,
                flags=re.IGNORECASE,
            )
        }

    def _extract_doc_no_tokens(self, text: str) -> set[str]:
        return set(re.findall(r"[\u4e00-\u9fffA-Za-z]{1,16}〔20\d{2}〕\d+号", text))

    def _contains_outline_or_template_residue(self, text: str) -> bool:
        markers = [
            "可作为本节判断的直接依据",
            "正文表述应以其中可核验的信息为准",
            "本节围绕",
            "重点说明其与当前主题的直接关系",
            "参考线索显示",
            "根据XX线索",
        ]
        return any(marker in text for marker in markers)

    def _is_technical_task(self, state: RunState) -> bool:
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
        return any(keyword in merged for keyword in ["技术", "工艺", "参数", "干化", "中药材", "温湿度", "能耗", "检测"])

    def _is_standard_task(self, state: RunState) -> bool:
        merged = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                " ".join(state.task_card.keywords),
            ]
        )
        return any(keyword in merged for keyword in ["标准", "规范", "规程", "技术要求"])

    def _has_unverified_metric_claims(self, state: RunState, body: str) -> bool:
        evidence_text = self._writer_pack_evidence_text(state)
        supported_metrics = bool(
            re.search(r"(?:%|％|℃|°C|COP|kW·h|kWh|IRR|回收期|节能率|收益率)", evidence_text, flags=re.IGNORECASE)
        )
        body_metrics = bool(
            re.search(r"(?:%|％|℃|°C|COP|kW·h|kWh|IRR|回收期|节能率|收益率)", body, flags=re.IGNORECASE)
        )
        return body_metrics and not supported_metrics

    def _has_unsupported_mandatory_claims(self, state: RunState, body: str) -> bool:
        if not any(token in body for token in ["强制", "必须", "应当"]):
            return False
        evidence_text = self._writer_pack_evidence_text(state)
        return not any(token in evidence_text for token in ["GB", "GB/T", "规程", "规范", "技术要求", "验收"])

    def _has_unsupported_standard_detail_claims(self, state: RunState) -> bool:
        material = state.writer_material_pack
        if material is None or not material.sections:
            return False
        section_bodies = self._extract_section_bodies(
            state.draft_article or "",
            [section.heading for section in material.sections],
        )
        for section in material.sections:
            section_text = " ".join([section.heading, section.objective] + section.key_points)
            if not any(token in section_text for token in ["标准", "安装", "维修", "存储", "运输", "实施影响"]):
                continue
            if section.selected_evidence and self._standard_section_has_grounded_evidence(section):
                continue
            body_text = section_bodies.get(section.heading, "")
            if any(
                token in body_text
                for token in [
                    "位置选择",
                    "管道连接",
                    "电气接线",
                    "维修流程",
                    "保质期限",
                    "包装",
                    "装卸搬运",
                    "组织培训",
                    "完善制度",
                    "加强监管",
                ]
            ):
                return True
        return False

    def _standard_section_has_grounded_evidence(self, section) -> bool:
        for item in section.selected_evidence:
            haystack = " ".join(
                [
                    str(getattr(item, "title", "")),
                    str(getattr(item, "summary", "")),
                    str(getattr(item, "excerpt", "")),
                    str(getattr(item, "url", "")),
                ]
            )
            if any(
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
            ):
                return True
        return False

    def _has_unsupported_technical_method_claims(self, state: RunState, body: str) -> bool:
        material = state.writer_material_pack
        if material is None or not material.sections:
            return False
        section_bodies = self._extract_section_bodies(
            state.draft_article or "",
            [section.heading for section in material.sections],
        )
        for section in material.sections:
            section_text = " ".join([section.heading, section.objective] + section.key_points)
            if not any(token in section_text for token in ["技术", "工艺", "参数", "质量", "实施", "验证"]):
                continue
            if section.selected_evidence and self._technical_section_has_grounded_evidence(section):
                continue
            body_text = section_bodies.get(section.heading, "")
            if any(
                token in body_text
                for token in [
                    "核心在于",
                    "通过控制",
                    "实时监控",
                    "预处理",
                    "质量检验",
                    "选择合适的设备",
                    "培训操作人员",
                    "建立质量管理体系",
                ]
            ):
                return True
        return False

    def _technical_section_has_grounded_evidence(self, section) -> bool:
        for item in section.selected_evidence:
            haystack = " ".join(
                [
                    str(getattr(item, "title", "")),
                    str(getattr(item, "summary", "")),
                    str(getattr(item, "excerpt", "")),
                    str(getattr(item, "url", "")),
                ]
            )
            if "example.com/external/" in str(getattr(item, "url", "")).lower():
                continue
            if any(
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
            ):
                return True
        return False

    def _writer_pack_evidence_text(self, state: RunState) -> str:
        material = state.writer_material_pack
        if material is None:
            return ""
        chunks: List[str] = []
        for section in material.sections:
            for item in section.selected_evidence:
                chunks.extend(
                    [
                        str(getattr(item, "title", "")),
                        str(getattr(item, "summary", "")),
                        str(getattr(item, "excerpt", "")),
                    ]
                )
        return "\n".join(chunks)

    def _has_actionable_references(self, draft: str) -> bool:
        if "## 参考线索" not in draft:
            return False
        reference_block = draft.split("## 参考线索", 1)[-1]
        lines = [
            line.strip()
            for line in reference_block.splitlines()
            if line.strip().startswith("- ")
        ]
        if not lines:
            return False
        return not all("暂无可用参考线索" in line for line in lines)

    def _looks_like_placeholder_conservative_draft(self, state: RunState) -> bool:
        draft = state.draft_article or ""
        if not draft:
            return False
        marker_count = sum(
            draft.count(marker)
            for marker in [
                "现有公开线索还不足以支撑",
                "现阶段能够直接核验的公开证据仍然有限",
                "待补齐实测数据或工艺资料后",
                "待补齐正式发布且已生效的规范原文后",
                "以正式文件原文或标准条款为准",
            ]
        )
        return marker_count >= 2 and not self._has_actionable_references(draft)
