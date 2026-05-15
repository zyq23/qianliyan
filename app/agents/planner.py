"""Planner agent with optional Spark-driven planning.

The Phase 2 version does not depend on an LLM yet. It turns the routed task
into a structured content plan so downstream retrieval and writing nodes can
work with explicit objectives instead of re-parsing the raw task.
"""

import ast
import json
import re
from typing import List, Optional

from app.agents.base import AgentResult, BaseAgent
from app.agents.query_intent import infer_query_intent, intent_terms_for
from app.llm.base import BaseLLMClient, LLMMessage
from app.schemas.content import SectionSource
from app.schemas.task_card import (
    ContentPlan,
    PlannedSection,
    RouteStrategy,
    RunState,
    TaskStatus,
)


class PlannerAgent(BaseAgent):
    """Create a structured writing plan from the current task state."""

    def __init__(self, llm_client: Optional[BaseLLMClient] = None) -> None:
        super().__init__(
            name="planner",
            description="Convert a routed task into a structured content plan.",
        )
        self.llm_client = llm_client

    async def run(self, state: RunState) -> AgentResult:
        if state.route_decision is None:
            raise ValueError("PlannerAgent requires route_decision before planning.")

        plan, mode = await self._build_plan(state)
        strategy = state.route_decision.strategy

        state.content_plan = plan
        state.planner_mode = mode
        state.used_llm = state.used_llm or mode == "spark"
        state.advance(next_node="planner", status=TaskStatus.RESEARCHING)

        next_node = (
            state.route_decision.next_nodes[0]
            if state.route_decision.next_nodes
            else "synthesize"
        )

        return AgentResult(
            agent_name=self.name,
            success=True,
            updated_fields=["content_plan", "status", "current_node"],
            messages=[
                "Generated a structured content plan with {0} sections using {1} strategy via {2}.".format(
                    len(plan.outline), strategy.value, mode
                )
            ],
            next_node=next_node,
        )

    async def _build_plan(self, state: RunState):
        if self.llm_client is not None:
            try:
                return await self._build_plan_with_llm(state), "spark"
            except Exception as exc:
                state.runtime_warnings.append(
                    "Planner Spark call failed and fell back to rules mode: {0}".format(exc)
                )

        return self._build_plan_deterministic(state), "rules"

    def _build_plan_deterministic(self, state: RunState) -> ContentPlan:
        task = state.task_card
        return ContentPlan(
            angle=self._build_angle(state),
            target_takeaway=(
                "让{0}理解“{1}”与其业务目标“{2}”之间的直接价值。".format(
                    task.audience, task.topic, task.goal
                )
            ),
            proposed_title=self._build_title(state),
            outline=self._build_outline(state),
            retrieval_queries=self._build_queries(state),
            call_to_action=self._build_call_to_action(state),
        )

    async def _build_plan_with_llm(self, state: RunState) -> ContentPlan:
        task = state.task_card
        route = state.route_decision
        assert route is not None

        system_prompt = (
            "你是企业内容策划Agent。请严格输出JSON，不要输出Markdown代码块。"
            "你需要为企业公众号文章生成结构化内容计划。"
        )
        user_prompt = json.dumps(
            {
                "task": task.model_dump(),
                "route": route.model_dump(),
                "required_schema": {
                    "angle": "string",
                    "target_takeaway": "string",
                    "proposed_title": "string",
                    "outline": [
                        {
                            "heading": "string",
                            "objective": "string",
                            "source_preference": "internal|external|hybrid",
                            "key_points": ["string"],
                        }
                    ],
                    "retrieval_queries": ["string"],
                    "call_to_action": "string",
                },
            },
            ensure_ascii=False,
        )
        response = await self.llm_client.generate(
            [LLMMessage(role="system", content=system_prompt), LLMMessage(role="user", content=user_prompt)]
        )
        return self._parse_content_plan_response(state, response.content)

    def _strip_json_fence(self, content: str) -> str:
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            if stripped.startswith("json"):
                stripped = stripped[4:]
        return stripped.strip()

    def _parse_content_plan_response(self, state: RunState, content: str) -> ContentPlan:
        cleaned = self._strip_json_fence(content)
        candidates = [cleaned]

        extracted = self._extract_outer_json_object(cleaned)
        if extracted and extracted not in candidates:
            candidates.append(extracted)

        last_error: Optional[Exception] = None
        for candidate in candidates:
            try:
                return self._model_validate_content_plan_payload(
                    state,
                    self._load_plan_payload(candidate),
                )
            except Exception as exc:
                last_error = exc

            salvaged = self._salvage_truncated_json(candidate)
            if salvaged and salvaged != candidate:
                try:
                    return self._model_validate_content_plan_payload(
                        state,
                        self._load_plan_payload(salvaged),
                    )
                except Exception as exc:
                    last_error = exc

        if last_error is not None:
            raise last_error
        raise ValueError("Planner failed to parse content plan JSON.")

    def _load_plan_payload(self, content: str) -> dict:
        try:
            return json.loads(content)
        except Exception:
            pass

        repaired = self._repair_relaxed_json(content)
        if repaired:
            try:
                return json.loads(repaired)
            except Exception:
                pass

        python_like = self._repair_python_literal_payload(content)
        if python_like:
            parsed = ast.literal_eval(python_like)
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("Planner failed to decode content plan payload.")

    def _repair_relaxed_json(self, content: str) -> str:
        candidate = self._extract_outer_json_object(content)
        if not candidate:
            return ""
        candidate = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', candidate)
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        return candidate

    def _repair_python_literal_payload(self, content: str) -> str:
        candidate = self._extract_outer_json_object(content)
        if not candidate:
            return ""
        candidate = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', candidate)
        candidate = re.sub(r"\btrue\b", "True", candidate)
        candidate = re.sub(r"\bfalse\b", "False", candidate)
        candidate = re.sub(r"\bnull\b", "None", candidate)
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        return candidate

    def _extract_outer_json_object(self, content: str) -> str:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return content.strip()
        return content[start : end + 1].strip()

    def _salvage_truncated_json(self, content: str) -> str:
        base = self._extract_outer_json_object(content).rstrip()
        if not base:
            return ""

        cut_points = [len(base)]
        for index in range(len(base) - 1, -1, -1):
            if base[index] in {",", "\n", "}", "]"}:
                cut_points.append(index)

        seen = set()
        for cut in cut_points:
            if cut in seen:
                continue
            seen.add(cut)
            candidate = base[:cut].rstrip()
            candidate = re.sub(r",\s*$", "", candidate)
            repaired = self._close_json_structures(candidate)
            if repaired.count("{") == 0:
                continue
            try:
                json.loads(repaired)
                return repaired
            except Exception:
                continue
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

    def _model_validate_content_plan_payload(
        self,
        state: RunState,
        payload: dict,
    ) -> ContentPlan:
        fallback = self._build_plan_deterministic(state)
        merged = {
            "angle": payload.get("angle") or fallback.angle,
            "target_takeaway": payload.get("target_takeaway") or fallback.target_takeaway,
            "proposed_title": payload.get("proposed_title") or fallback.proposed_title,
            "outline": payload.get("outline") or [item.model_dump() for item in fallback.outline],
            "retrieval_queries": payload.get("retrieval_queries") or fallback.retrieval_queries,
            "call_to_action": payload.get("call_to_action") or fallback.call_to_action,
        }
        plan = ContentPlan.model_validate(merged)
        return self._normalize_content_plan(state, plan)

    def _normalize_content_plan(self, state: RunState, plan: ContentPlan) -> ContentPlan:
        fallback = self._build_plan_deterministic(state)
        task = state.task_card
        query_intent = infer_query_intent(task)
        technical_priority = self._should_use_technical_priority(task, query_intent)

        outline = plan.outline
        if query_intent in {"policy_general", "policy_standard"} or technical_priority:
            outline = fallback.outline

        proposed_title = plan.proposed_title.strip() or fallback.proposed_title
        if query_intent == "policy_general" and re.search(r"20\d{2}", proposed_title):
            proposed_title = fallback.proposed_title
        if technical_priority and any(
            marker in proposed_title for marker in ["三大突破", "秘籍", "密钥", "大揭秘", "增长密码"]
        ):
            proposed_title = fallback.proposed_title
        if query_intent == "policy_standard" and any(
            marker in proposed_title for marker in ["GB/", "GB ", "必备", "黄金六步法", "智能决策树"]
        ):
            proposed_title = fallback.proposed_title

        retrieval_queries = plan.retrieval_queries or fallback.retrieval_queries
        if query_intent in {"policy_general", "policy_standard"} or technical_priority:
            retrieval_queries = fallback.retrieval_queries

        angle = plan.angle.strip() or fallback.angle
        if technical_priority:
            angle = "围绕技术原理、参数边界与落地应用组织内容。"

        return ContentPlan(
            angle=angle,
            target_takeaway=plan.target_takeaway,
            proposed_title=proposed_title,
            outline=outline,
            retrieval_queries=retrieval_queries,
            call_to_action=plan.call_to_action or fallback.call_to_action,
        )

    def _build_angle(self, state: RunState) -> str:
        task = state.task_card
        strategy = state.route_decision.strategy
        query_intent = infer_query_intent(task)

        if self._should_use_technical_priority(task, query_intent):
            return "围绕技术原理、参数边界与落地应用组织内容。"

        if query_intent.startswith("policy_"):
            return "围绕政策文件的关键信号、核心要求与落地建议组织内容。"
        if query_intent == "company_advantage":
            return "围绕设备定位、核心优势与选型建议组织内容。"
        if query_intent == "company_technology":
            return "围绕技术路线、关键模块与应用边界组织内容。"
        if query_intent == "company_case":
            return "围绕案例背景、实施过程与复制价值组织内容。"
        if query_intent in {"company_intro", "company_capability", "company_service"}:
            return "围绕企业定位、产品体系与客户价值组织内容。"

        if strategy == RouteStrategy.INTERNAL_ONLY:
            return "突出企业方案能力，并围绕客户价值组织内容。"
        if strategy == RouteStrategy.EXTERNAL_ONLY:
            return "从行业趋势与政策变化切入，再沉淀出对读者的可执行洞察。"
        return "将企业方案与外部行业证据结合，形成兼具专业度与说服力的内容。"

    def _build_title(self, state: RunState) -> str:
        task = state.task_card
        strategy = state.route_decision.strategy
        query_intent = infer_query_intent(task)

        if self._should_use_technical_priority(task, query_intent):
            return "{0}：技术原理、应用边界与实施建议".format(task.topic)
        if query_intent == "policy_standard":
            return "{0}：关键要求、适用范围与落地建议".format(task.topic)
        if query_intent == "policy_notice":
            return "{0}：核心通知信息与执行关注点".format(task.topic)
        if query_intent == "policy_bid":
            return "{0}：招采要求、参与门槛与关注重点".format(task.topic)
        if query_intent == "policy_guide":
            return "{0}：政策导向、实施重点与应用启示".format(task.topic)
        if query_intent == "policy_general":
            return "{0}：关键信号、现实影响与应对建议".format(task.topic)
        if query_intent == "company_advantage":
            return "{0}：核心优势、适用场景与选型建议".format(task.topic)
        if query_intent == "company_technology":
            return "{0}：技术路线、关键能力与应用边界".format(task.topic)
        if query_intent == "company_case":
            return "{0}：项目场景、实施过程与案例启示".format(task.topic)
        if query_intent in {"company_intro", "company_capability", "company_service"}:
            return "{0}：企业定位、产品体系与客户价值".format(task.topic)

        if strategy == RouteStrategy.EXTERNAL_ONLY:
            return "聚焦{0}：面向{1}的趋势解读与实践启发".format(
                task.topic, task.audience
            )
        if strategy == RouteStrategy.INTERNAL_ONLY:
            return "{0}如何服务{1}：从方案优势到业务价值".format(
                task.topic, task.audience
            )
        return "{0}新观察：行业趋势与企业方案如何共同支撑{1}".format(
            task.topic, task.goal
        )

    def _build_outline(self, state: RunState) -> List[PlannedSection]:
        strategy = state.route_decision.strategy
        task = state.task_card
        query_intent = infer_query_intent(task)

        if self._should_use_technical_priority(task, query_intent):
            return self._build_technical_outline()

        if query_intent == "policy_standard":
            return self._build_policy_outline(query_intent)

        if strategy == RouteStrategy.INTERNAL_ONLY and query_intent.startswith("policy_"):
            return self._build_policy_outline(query_intent)

        if query_intent.startswith("company_"):
            return self._build_company_outline(query_intent)

        if strategy == RouteStrategy.INTERNAL_ONLY:
            return [
                PlannedSection(
                    heading="问题场景与客户需求",
                    objective="明确读者当前最关心的业务问题。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "当前业务场景中的典型痛点",
                        "目标受众为何需要新的解决方案",
                    ],
                ),
                PlannedSection(
                    heading="企业方案与核心优势",
                    objective="介绍企业的产品、技术或服务优势。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "方案核心能力",
                        "相较传统方式的改进点",
                        "适配行业场景的原因",
                    ],
                ),
                PlannedSection(
                    heading="应用价值与合作建议",
                    objective="收束文章，强化转化价值。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "可量化业务价值",
                        "适合进一步沟通的客户类型",
                    ],
                ),
            ]

        if strategy == RouteStrategy.EXTERNAL_ONLY:
            return [
                PlannedSection(
                    heading="行业背景与最新变化",
                    objective="快速建立文章的时效性与必要性。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=[
                        "近期政策、联盟或协会动态",
                        "行业变化背后的原因",
                    ],
                ),
                PlannedSection(
                    heading="趋势解读与关键启示",
                    objective="把资讯转化为读者能吸收的观点。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=[
                        "趋势对企业经营意味着什么",
                        "读者应重点关注的决策点",
                    ],
                ),
                PlannedSection(
                    heading="行动建议",
                    objective="给出实用建议，增强文章价值。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=[
                        "近期可执行动作",
                        "后续值得持续观察的方向",
                    ],
                ),
            ]

        return [
            PlannedSection(
                heading="行业背景与现实问题",
                objective="用外部变化建立文章切入点。",
                source_preference=SectionSource.EXTERNAL,
                key_points=[
                    "最近行业或政策信号",
                    "这些变化对读者带来的新挑战",
                ],
            ),
            PlannedSection(
                heading="企业方案如何响应这些变化",
                objective="把外部趋势与企业能力建立连接。",
                source_preference=SectionSource.HYBRID,
                key_points=[
                    "企业方案与行业需求的对应关系",
                    "内部能力如何解决外部问题",
                ],
            ),
            PlannedSection(
                heading="落地价值与下一步建议",
                objective="强化说服力并收束全文。",
                source_preference=SectionSource.HYBRID,
                key_points=[
                    "读者可获得的业务价值",
                    "下一步了解或合作建议",
                ],
            ),
        ]

    def _build_company_outline(self, query_intent: str) -> List[PlannedSection]:
        if query_intent == "company_advantage":
            return [
                PlannedSection(
                    heading="设备定位与适用场景",
                    objective="先说明设备适合哪些污泥处理场景，以及对应的现场痛点。",
                    source_preference=SectionSource.HYBRID,
                    key_points=[
                        "典型污泥类型与处理场景",
                        "高含水率、能耗、减量化等现场痛点",
                    ],
                ),
                PlannedSection(
                    heading="核心优势与关键能力",
                    objective="提炼设备在热源组织、系统设计和运行控制上的可核验优势。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "热泵/余热路线与系统组织能力",
                        "一体化设计、闭式循环、智能控制等关键能力",
                    ],
                ),
                PlannedSection(
                    heading="实施价值与选型建议",
                    objective="收束到适用客户类型、实施价值和选型核查项。",
                    source_preference=SectionSource.HYBRID,
                    key_points=[
                        "适合优先评估的客户类型与工况",
                        "热源条件、污泥性质、验证资料等选型核查项",
                    ],
                ),
            ]

        if query_intent == "company_technology":
            return [
                PlannedSection(
                    heading="技术路线与核心原理",
                    objective="明确技术创新的基本路线和工作原理。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "高温热源与除湿冷源协同原理",
                        "低温干化与闭式循环机制",
                    ],
                ),
                PlannedSection(
                    heading="关键模块与方案能力",
                    objective="落到设备构成、能源类型和方案能力。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "电能型与余热型方案差异",
                        "机组系列与场景适配能力",
                    ],
                ),
                PlannedSection(
                    heading="应用边界与落地建议",
                    objective="说明技术适用边界和后续实施建议。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "适用工况与行业场景",
                        "验证与落地建议",
                    ],
                ),
            ]

        if query_intent == "technical_general":
            return self._build_technical_outline()

        if query_intent == "company_case":
            return [
                PlannedSection(
                    heading="案例背景与项目场景",
                    objective="先说明案例来自什么客户和项目场景。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "项目名称与行业背景",
                        "客户面临的处理需求",
                    ],
                ),
                PlannedSection(
                    heading="方案配置与实施过程",
                    objective="说明项目采用了什么方案、怎么落地。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "方案配置与实施时间",
                        "关键交付与实施环节",
                    ],
                ),
                PlannedSection(
                    heading="案例启示与复制价值",
                    objective="收束到可复制的客户价值。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "案例带来的业务启示",
                        "适合复制到哪些客户类型",
                    ],
                ),
            ]

        if query_intent in {"company_intro", "company_capability", "company_service"}:
            return [
                PlannedSection(
                    heading="企业背景与业务定位",
                    objective="说明公司定位、成立背景和主营方向。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "企业成立背景与团队积累",
                        "聚焦的核心业务方向",
                    ],
                ),
                PlannedSection(
                    heading="产品体系与核心能力",
                    objective="介绍产品线、方案能力和适用场景。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "主要机组或方案体系",
                        "适用行业与场景能力",
                    ],
                ),
                PlannedSection(
                    heading="客户价值与合作建议",
                    objective="总结企业价值并给出合作导向。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "客户可获得的核心价值",
                        "适合进一步沟通的方向",
                    ],
                ),
            ]

        return []

    def _build_technical_outline(self) -> List[PlannedSection]:
        return [
            PlannedSection(
                heading="工艺场景与现实问题",
                objective="说明当前场景中的质量、能耗与过程控制问题。",
                source_preference=SectionSource.HYBRID,
                key_points=[
                    "传统工艺的现实痛点",
                    "为什么需要更可控的技术路径",
                ],
            ),
            PlannedSection(
                heading="技术原理与参数边界",
                objective="解释核心技术机理，并明确参数只能写到可核验边界。",
                source_preference=SectionSource.HYBRID,
                key_points=[
                    "核心工艺与关键模块",
                    "温湿度、能耗、质量指标的可核验边界",
                ],
            ),
            PlannedSection(
                heading="质量控制与实施建议",
                objective="收束到小试验证、质量控制与落地建议。",
                source_preference=SectionSource.INTERNAL,
                key_points=[
                    "质量控制与验证方法",
                    "实施路径与下一步建议",
                ],
            ),
        ]

    def _build_policy_outline(self, query_intent: str) -> List[PlannedSection]:
        if query_intent == "policy_standard":
            return [
                PlannedSection(
                    heading="标准背景与适用范围",
                    objective="说明标准启动背景、适用对象与关注场景。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "标准启动或发布背景",
                        "适用对象与业务场景",
                    ],
                ),
                PlannedSection(
                    heading="关键要求与实施影响",
                    objective="提炼标准核心要求，并说明对行业实践的影响。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "需要重点关注的技术要求",
                        "对安装、维修、存储、运输环节的影响",
                    ],
                ),
                PlannedSection(
                    heading="落地建议与后续关注点",
                    objective="给出实施建议，并提示后续值得跟踪的工作。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "企业内部可优先开展的准备动作",
                        "后续标准编制与实施进度",
                    ],
                ),
            ]

        if query_intent == "policy_notice":
            return [
                PlannedSection(
                    heading="通知背景与适用对象",
                    objective="说明通知的发布背景与适用范围。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "通知面向的主体",
                        "本次通知回应了什么变化",
                    ],
                ),
                PlannedSection(
                    heading="关键要求与执行重点",
                    objective="提炼通知中的重点要求与时间节点。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "需要立即关注的要求",
                        "执行节奏与关键节点",
                    ],
                ),
                PlannedSection(
                    heading="应对建议",
                    objective="帮助读者转化为后续动作。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "近期建议动作",
                        "后续持续关注点",
                    ],
                ),
            ]

        if query_intent == "policy_bid":
            return [
                PlannedSection(
                    heading="项目背景与招采范围",
                    objective="说明项目背景与招采关注范围。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "项目目标与范围",
                        "参与主体最关心的基本信息",
                    ],
                ),
                PlannedSection(
                    heading="门槛要求与评估重点",
                    objective="提炼准入条件和评估关注点。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "资质、技术或交付要求",
                        "影响参与决策的关键条件",
                    ],
                ),
                PlannedSection(
                    heading="投标准备建议",
                    objective="收束信息并给出准备建议。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=[
                        "优先准备事项",
                        "后续跟踪动作",
                    ],
                ),
            ]

        return [
            PlannedSection(
                heading="政策背景与导向",
                objective="说明政策提出的背景和导向。",
                source_preference=SectionSource.INTERNAL,
                key_points=[
                    "政策关注的重点问题",
                    "政策释放的方向性信号",
                ],
            ),
            PlannedSection(
                heading="重点内容与行业影响",
                objective="提炼文件重点并解释其行业意义。",
                source_preference=SectionSource.INTERNAL,
                key_points=[
                    "值得关注的核心要求",
                    "对行业实践的实际影响",
                ],
            ),
            PlannedSection(
                heading="落地建议",
                objective="给出读者可以直接参考的后续动作。",
                source_preference=SectionSource.INTERNAL,
                key_points=[
                    "近期可执行动作",
                    "后续值得持续跟踪的方向",
                ],
            ),
        ]

    def _build_queries(self, state: RunState) -> List[str]:
        task = state.task_card
        strategy = state.route_decision.strategy
        query_intent = infer_query_intent(task)
        intent_terms = intent_terms_for(query_intent)
        queries = [task.topic]

        if self._should_use_technical_priority(task, query_intent):
            queries.extend(
                [
                    "{0} 工艺 参数 质量".format(task.topic),
                    "{0} 温湿度 能耗 案例".format(task.topic),
                    "{0} 检测 实测 应用".format(task.topic),
                ]
            )
            return queries[:4]

        if query_intent == "policy_general":
            queries.extend(
                [
                    "{0} 政策 文件 解读".format(task.topic),
                    "{0} 通知 指南 标准".format(task.topic),
                    "{0} 行业 影响 应对".format(task.topic),
                ]
            )
            return queries[:4]

        if query_intent == "policy_standard":
            queries.append("{0} 现行标准 规程 适用范围".format(task.topic))
            queries.append("{0} 安装 维修 存储 运输 规程".format(task.topic))
            queries.append("{0} 应用技术规程 施工验收".format(task.topic))
            return queries[:4]
        if query_intent == "policy_notice":
            queries.append("{0} 通知 执行重点 时间节点".format(task.topic))
            queries.append("{0} 适用对象 后续动作".format(task.topic))
            return queries[:4]
        if query_intent == "policy_bid":
            queries.append("{0} 招标 采购 要求 条件".format(task.topic))
            queries.append("{0} 投标 门槛 评估重点".format(task.topic))
            return queries[:4]
        if query_intent == "policy_guide":
            queries.append("{0} 指南 导向 实施重点".format(task.topic))
            queries.append("{0} 落地建议 应用启示".format(task.topic))
            return queries[:4]
        if query_intent == "company_advantage":
            queries.append("{0} 设备优势 核心能力".format(task.topic))
            queries.append("{0} 高效节能 智能可控".format(task.topic))
            queries.append("{0} 适用场景 选型建议".format(task.topic))
            queries.append("{0} 行业应用 政策导向 污泥减量化".format(task.topic))
            return queries[:4]
        if query_intent == "company_technology":
            queries.append("{0} 技术创新 核心技术".format(task.topic))
            queries.append("{0} 低温干化 闭式循环".format(task.topic))
            queries.append("{0} 电能型 余热型 应用场景".format(task.topic))
            return queries[:4]
        if query_intent == "technical_general":
            queries.append("{0} 技术原理 工艺 参数".format(task.topic))
            queries.append("{0} 应用场景 质量控制".format(task.topic))
            queries.append("{0} 实施建议 检测 验证".format(task.topic))
            return queries[:4]
        if query_intent == "company_case":
            queries.append("{0} 客户案例 项目案例".format(task.topic))
            queries.append("{0} 项目实施 应用场景".format(task.topic))
            queries.append("{0} 案例价值 落地经验".format(task.topic))
            return queries[:4]
        if query_intent in {"company_intro", "company_capability", "company_service"}:
            queries.append("{0} 企业介绍 核心能力".format(task.topic))
            queries.append("{0} 产品体系 应用场景".format(task.topic))
            queries.append("{0} 客户价值 合作方向".format(task.topic))
            return queries[:4]

        queries.extend(
            [
                "{0} {1}".format(task.topic, task.goal),
                "{0} {1} 痛点".format(task.topic, task.audience),
            ]
        )

        if strategy in (RouteStrategy.EXTERNAL_ONLY, RouteStrategy.HYBRID):
            queries.append("{0} 最新 政策 行业 动态".format(task.topic))

        if strategy in (RouteStrategy.INTERNAL_ONLY, RouteStrategy.HYBRID):
            queries.append("{0} 企业 方案 优势 案例".format(task.topic))
            if intent_terms:
                queries.append("{0} {1}".format(task.topic, " ".join(intent_terms[:2])))

        return queries[:4]

    def _build_call_to_action(self, state: RunState) -> str:
        task = state.task_card
        return "如果你也在关注{0}，欢迎进一步交流“{1}”的落地路径。".format(
            task.goal, task.topic
        )

    def _is_technical_like_task(self, task) -> bool:
        merged = " ".join(
            [
                task.topic,
                task.goal,
                " ".join(task.keywords),
            ]
        )
        return any(
            keyword in merged
            for keyword in ["技术", "工艺", "参数", "干化", "中药材", "农产品", "温湿度", "能耗", "检测"]
        )

    def _should_use_technical_priority(self, task, query_intent: str) -> bool:
        if not self._is_technical_like_task(task):
            return False
        if query_intent == "policy_standard":
            return False
        if query_intent in {"company_advantage", "company_case", "company_intro"}:
            return False
        merged = " ".join([task.topic, task.goal, " ".join(task.keywords)])
        if "吉康" in merged:
            return False
        if any(keyword in merged for keyword in ["产品", "优势", "服务"]) and all(
            marker not in merged for marker in ["工艺", "干化", "农产品", "中药材", "温湿度", "参数"]
        ):
            return False
        return True
