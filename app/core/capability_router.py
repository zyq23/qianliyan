"""Route one natural-language message to a direct tool or workflow."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional

from app.capabilities import CapabilityRegistry, build_builtin_capability_registry
from app.capabilities.models import (
    CapabilityExecutionMode,
    CapabilityKind,
    CapabilityMatch,
    CapabilitySpec,
)
from app.agents.query_intent import (
    build_query_hints,
    infer_internal_doc_types,
    infer_query_intent,
    intent_terms_for,
)
from app.schemas.conversation import (
    ConversationIntent,
    ConversationExecutionMode,
    ConversationIntentType,
    ConversationRouteDecision,
    DirectToolParams,
    SessionState,
)
from app.schemas.task_card import TaskCard


def normalize_topic_for_query_intent(
    *,
    topic: str,
    user_message: str,
    query_intent: str,
) -> str:
    normalized_topic = str(topic).strip()
    if not normalized_topic:
        return normalized_topic
    if query_intent == "technical_general":
        cleaned = normalized_topic
        cleaned = re.sub(
            r"^(现在|请|帮我|麻烦你)?\s*(发一篇|写一篇|生成一篇|做一篇|输出一篇|来一篇)",
            "",
            cleaned,
        ).strip()
        cleaned = re.sub(r"^(关于|围绕)", "", cleaned).strip()
        cleaned = re.sub(
            r"[：:]\s*(技术原理、应用边界与实施建议|技术原理、参数边界与落地应用|技术方案|技术科普文章)$",
            "",
            cleaned,
        ).strip()
        cleaned = re.sub(r"\s+", " ", cleaned).strip("，。；：: ")
        return cleaned or normalized_topic
    if not query_intent.startswith("company_"):
        return normalized_topic
    company_name = ""
    for candidate in ("吉康环境", "广东吉康", "吉康"):
        if candidate in user_message:
            company_name = candidate
            break
    cleaned = normalized_topic
    cleaned = re.sub(r"(有哪些|有什么|是什么|如何|怎么|介绍一下|介绍|了解一下)$", "", cleaned).strip()
    cleaned = re.sub(r"(的核心优势|核心优势|优势|的技术创新|技术创新|客户案例|工程案例|案例|解读)$", "", cleaned).strip()
    if not company_name:
        company_name = cleaned or normalized_topic
    if query_intent == "company_advantage":
        if company_name.endswith("优势") or company_name.endswith("核心优势"):
            return company_name
        if any(token in company_name for token in ("设备", "系统", "机组", "方案")):
            return "{0} 优势".format(company_name).strip()
        return "{0} 核心优势".format(company_name).strip()
    if query_intent == "company_technology":
        if company_name.endswith("技术创新"):
            return company_name
        return "{0} 技术创新".format(company_name).strip()
    if query_intent == "company_case":
        if company_name.endswith("客户案例"):
            return company_name
        return "{0} 客户案例".format(company_name).strip()
    if query_intent == "company_intro":
        return company_name
    if query_intent == "company_service":
        return "{0} 服务能力".format(company_name).strip()
    if query_intent == "company_capability":
        return "{0} 方案能力".format(company_name).strip()
    return cleaned or normalized_topic


class CapabilityRouter:
    """Thin lexical router that sits above the capability registry."""

    SUPPORTED_DIRECT_TOOLS = {"local_kb_search", "tavily_external_search"}
    SEARCH_HINTS = ("看看", "查", "查询", "搜索", "检索", "找", "搜", "有没有", "资料", "案例")
    WORKFLOW_HINTS = ("发一篇", "写", "生成", "输出", "做一篇", "来一篇", "做一期", "文章", "稿", "公众号", "小红书")
    FOLLOW_UP_HINTS = ("再", "继续", "那就", "然后", "顺便", "也", "另外", "还是")
    SHORT_READ_ONLY_HINTS = ("怎么路由的", "命中啥能力了", "会话状态呢", "上下文呢")

    def __init__(self, registry: Optional[CapabilityRegistry] = None) -> None:
        self.registry = registry or build_builtin_capability_registry()

    def route(
        self,
        user_text: str,
        session_state: Optional[SessionState] = None,
        conversation_intent: Optional[ConversationIntent] = None,
    ) -> ConversationRouteDecision:
        """Decide whether the message should trigger a tool or workflow."""

        matches = self.registry.match_capabilities(user_text, top_k=5)
        selected = self._select_capability(
            user_text,
            matches,
            session_state=session_state,
            conversation_intent=conversation_intent,
        )
        matched_capabilities = [item.capability.name for item in matches]

        if selected is None:
            capability = self.registry.get("content_creation_workflow")
            assert capability is not None
            workflow_task_card = self._build_task_card(
                user_text, workflow_mode=True, session_state=session_state
            )
            return ConversationRouteDecision(
                capability_name=capability.name,
                capability_kind=capability.kind,
                execution_mode=self._execution_mode_for(capability),
                matched_capabilities=matched_capabilities,
                confidence=0.2,
                workflow_task_card=workflow_task_card,
                reason="No strong capability keyword was matched, so the router falls back to the default content workflow.",
            )

        execution_mode = self._execution_mode_for(selected.capability)
        direct_tool_params = None
        workflow_task_card = None
        if execution_mode == ConversationExecutionMode.DIRECT_TOOL:
            direct_tool_params = self._build_direct_tool_params(
                capability_name=selected.capability.name,
                user_text=user_text,
                session_state=session_state,
            )
        elif (
            not selected.capability.requires_active_session_plan
            and not selected.capability.is_read_only_session_capability
        ):
            workflow_task_card = self._build_task_card(
                user_text, workflow_mode=True, session_state=session_state
            )
        return ConversationRouteDecision(
            capability_name=selected.capability.name,
            capability_kind=selected.capability.kind,
            execution_mode=execution_mode,
            matched_capabilities=matched_capabilities,
            matched_keywords=selected.matched_keywords,
            confidence=selected.score,
            direct_tool_params=direct_tool_params,
            workflow_task_card=workflow_task_card,
            reason=self._build_reason(
                user_text=user_text,
                selected=selected,
                execution_mode=execution_mode,
                conversation_intent=conversation_intent,
            ),
        )

    def _select_capability(
        self,
        user_text: str,
        matches: List[CapabilityMatch],
        *,
        session_state: Optional[SessionState] = None,
        conversation_intent: Optional[ConversationIntent] = None,
    ) -> Optional[CapabilityMatch]:
        hint_match = self._match_conversation_intent(
            matches,
            session_state=session_state,
            conversation_intent=conversation_intent,
        )
        if hint_match is not None:
            return hint_match

        if not matches:
            if (
                session_state is not None
                and session_state.capability_context.follow_up_enabled
                and self._looks_like_follow_up(user_text)
            ):
                capability = self.registry.get(session_state.capability_context.capability_name)
                if capability is not None:
                    return CapabilityMatch(capability=capability, score=0.5, matched_keywords=[])
            return None

        workflow_match = self._find_capability(matches, "content_creation_workflow")
        tool_match = self._find_first_supported_tool(matches)
        workflow_intent = self._looks_like_workflow_request(user_text)
        search_intent = self._looks_like_search_request(user_text)

        if workflow_intent and workflow_match is not None:
            return workflow_match
        if search_intent and tool_match is not None:
            return tool_match
        if self._looks_like_short_read_only_request(user_text):
            return None
        if matches[0].capability.kind == CapabilityKind.WORKFLOW:
            return matches[0]
        if matches[0].capability.kind == CapabilityKind.TOOL and tool_match is not None:
            return matches[0]
        if workflow_match is not None:
            return workflow_match
        return tool_match or matches[0]

    def _execution_mode_for(
        self, capability: CapabilitySpec
    ) -> ConversationExecutionMode:
        if capability.default_execution_mode == CapabilityExecutionMode.DIRECT_TOOL:
            return ConversationExecutionMode.DIRECT_TOOL
        return ConversationExecutionMode.WORKFLOW

    def _match_conversation_intent(
        self,
        matches: List[CapabilityMatch],
        *,
        session_state: Optional[SessionState],
        conversation_intent: Optional[ConversationIntent],
    ) -> Optional[CapabilityMatch]:
        if conversation_intent is None or not conversation_intent.capability_hint:
            return None
        capability = self.registry.get(conversation_intent.capability_hint)
        if capability is None:
            return None
        matched = self._find_capability(matches, capability.name)
        if matched is not None:
            return matched
        return CapabilityMatch(
            capability=capability,
            score=max(conversation_intent.confidence, 0.5),
            matched_keywords=conversation_intent.matched_keywords,
        )

    def _find_capability(
        self, matches: Iterable[CapabilityMatch], name: str
    ) -> Optional[CapabilityMatch]:
        for item in matches:
            if item.capability.name == name:
                return item
        return None

    def _find_first_supported_tool(
        self, matches: Iterable[CapabilityMatch]
    ) -> Optional[CapabilityMatch]:
        for item in matches:
            if (
                item.capability.kind == CapabilityKind.TOOL
                and item.capability.name in self.SUPPORTED_DIRECT_TOOLS
            ):
                return item
        return None

    def _looks_like_search_request(self, user_text: str) -> bool:
        normalized = str(user_text).strip()
        return any(hint in normalized for hint in self.SEARCH_HINTS)

    def _looks_like_workflow_request(self, user_text: str) -> bool:
        normalized = str(user_text).strip()
        return any(hint in normalized for hint in self.WORKFLOW_HINTS)

    def _looks_like_follow_up(self, user_text: str) -> bool:
        normalized = str(user_text).strip()
        return any(hint in normalized for hint in self.FOLLOW_UP_HINTS)

    def _looks_like_short_read_only_request(self, user_text: str) -> bool:
        normalized = str(user_text).strip()
        return any(hint in normalized for hint in self.SHORT_READ_ONLY_HINTS)

    def _build_direct_tool_params(
        self,
        *,
        capability_name: str,
        user_text: str,
        session_state: Optional[SessionState],
    ) -> DirectToolParams:
        task_card = self._build_task_card(
            user_text, workflow_mode=False, session_state=session_state
        )
        exclude_urls = (
            [item.url for item in session_state.retrieved_evidence if item.url]
            if session_state is not None
            else []
        )
        return DirectToolParams(
            tool_name=capability_name,
            task_card=task_card,
            queries=self._build_queries(task_card, user_message=user_text),
            query_hints=build_query_hints(task_card),
            doc_types=infer_internal_doc_types(task_card)
            if capability_name == "local_kb_search"
            else [],
            exclude_urls=exclude_urls,
        )

    def _build_task_card(
        self,
        user_message: str,
        *,
        workflow_mode: bool,
        session_state: Optional[SessionState],
    ) -> TaskCard:
        previous_task = session_state.task_card if session_state is not None else None
        topic = self._merge_topic(
            current_topic=self._extract_topic(user_message),
            previous_topic=previous_task.topic if previous_task is not None else "",
            user_message=user_message,
        )
        keywords = self._merge_keywords(
            previous_keywords=previous_task.keywords if previous_task is not None else [],
            current_keywords=self._extract_keywords(user_message),
            user_message=user_message,
        )
        provisional = TaskCard(
            topic=topic,
            audience=previous_task.audience
            if workflow_mode and previous_task is not None and self._looks_like_follow_up(user_message)
            else ("行业从业者" if workflow_mode else "当前会话用户"),
            goal=previous_task.goal
            if workflow_mode and previous_task is not None and self._looks_like_follow_up(user_message)
            else (
                "输出一篇结构化内容文章"
                if workflow_mode
                else "响应用户查询并返回检索结果"
            ),
            keywords=keywords,
            require_internal_knowledge=workflow_mode,
            require_external_research=False,
        )
        query_intent = infer_query_intent(provisional)
        topic = self._normalize_retrieval_topic(
            topic=topic,
            user_message=user_message,
            query_intent=query_intent,
        )
        keywords = self._normalize_retrieval_keywords(
            keywords=keywords,
            user_message=user_message,
            query_intent=query_intent,
            topic=topic,
        )

        audience = provisional.audience
        goal = provisional.goal
        if query_intent == "policy_standard":
            goal = "输出一篇标准解读文章"
            audience = "行业从业者"
        elif query_intent in {"policy_notice", "policy_guide", "policy_bid", "policy_general"}:
            goal = "输出一篇政策解读文章"
            audience = "行业从业者"
        elif query_intent == "company_case":
            goal = "输出一篇企业案例介绍文章"
            audience = "潜在客户"
        elif query_intent == "company_advantage":
            goal = "输出一篇设备优势解读文章"
            audience = "潜在客户"
        elif query_intent == "company_technology":
            goal = "输出一篇企业技术介绍文章"
            audience = "潜在客户"
        elif query_intent == "technical_general":
            goal = "输出一篇技术科普文章"
            audience = "行业从业者"
        elif query_intent in {"company_capability", "company_service"}:
            goal = "输出一篇企业方案介绍文章"
            audience = "潜在客户"
        elif query_intent == "company_intro" or self._looks_like_company_intro_task(provisional):
            goal = "输出一篇企业介绍文章"
            audience = "潜在客户"
        elif query_intent.startswith("event_"):
            goal = "输出一篇活动解读文章"
            audience = "行业从业者"

        require_external = self._requires_external(user_message)
        require_internal = workflow_mode or "内部知识库" in user_message or "案例" in user_message
        if workflow_mode and query_intent == "technical_general":
            require_external = True

        if not workflow_mode:
            goal = "响应用户查询并返回检索结果"
            audience = "当前会话用户"
            require_internal = "外部" not in user_message and "联网" not in user_message
            require_external = self._requires_external(user_message)
        elif query_intent == "company_advantage":
            goal = "输出一篇设备优势解读文章"
            audience = "潜在客户"
        elif query_intent == "company_technology":
            goal = "输出一篇企业技术介绍文章"
            audience = "潜在客户"
        elif query_intent == "company_case":
            goal = "输出一篇企业案例介绍文章"
            audience = "潜在客户"
        elif query_intent == "technical_general":
            goal = "输出一篇技术科普文章"
            audience = "行业从业者"
        elif query_intent in {"company_capability", "company_service"}:
            goal = "输出一篇企业方案介绍文章"
            audience = "潜在客户"
        elif query_intent == "company_intro" or self._looks_like_company_intro_task(provisional):
            goal = "输出一篇企业介绍文章"
            audience = "潜在客户"

        return TaskCard(
            topic=topic,
            audience=audience,
            goal=goal,
            keywords=keywords,
            require_internal_knowledge=require_internal,
            require_external_research=require_external,
        )

    def _normalize_retrieval_topic(
        self,
        *,
        topic: str,
        user_message: str,
        query_intent: str,
    ) -> str:
        return normalize_topic_for_query_intent(
            topic=topic,
            user_message=user_message,
            query_intent=query_intent,
        )

    def _normalize_retrieval_keywords(
        self,
        *,
        keywords: List[str],
        user_message: str,
        query_intent: str,
        topic: str,
    ) -> List[str]:
        normalized: List[str] = []
        if topic:
            normalized.append(topic)
        if query_intent == "company_advantage":
            normalized.extend(["优势", "核心优势", "竞争力"])
        elif query_intent == "company_technology":
            normalized.extend(["技术创新", "核心技术", "技术原理"])
        elif query_intent == "company_case":
            normalized.extend(["客户案例", "工程案例", "项目案例"])
        elif query_intent == "technical_general":
            normalized.extend(["技术科普", "技术原理", "工艺", "参数"])
        elif query_intent == "company_intro":
            normalized.extend(["公司简介", "企业介绍"])

        for item in keywords:
            value = str(item).strip()
            if not value or value == user_message.strip():
                continue
            normalized.append(value)

        deduped: List[str] = []
        for item in normalized:
            if item and item not in deduped:
                deduped.append(item)
        return deduped[:5]

    def _build_queries(self, task_card: TaskCard, user_message: str = "") -> List[str]:
        candidates: List[str] = []
        query_intent = infer_query_intent(task_card)
        normalized_message = " ".join(str(user_message).split()).strip()
        if query_intent.startswith("company_") and normalized_message:
            candidates.append(normalized_message)
        if query_intent in {"company_intro", "company_capability", "company_service"}:
            candidates.append(task_card.topic)
        elif not query_intent.startswith("company_"):
            candidates.append(task_card.topic)
        intent_terms = intent_terms_for(query_intent)
        if intent_terms:
            candidates.append("{0} {1}".format(task_card.topic, " ".join(intent_terms[:2])).strip())
        if task_card.keywords:
            candidates.append(
                "{0} {1}".format(task_card.topic, " ".join(task_card.keywords[:3])).strip()
            )

        deduped: List[str] = []
        seen = set()
        for item in candidates:
            normalized = " ".join(str(item).split()).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        return deduped[:3]

    def _extract_topic(self, user_message: str) -> str:
        cleaned = str(user_message).strip()
        replacements = (
            "帮我",
            "请帮我",
            "请",
            "想要",
            "麻烦",
            "给我",
            "先",
            "一下",
            "做一期",
            "写一篇",
            "生成一篇",
            "输出一篇",
            "看看",
            "查查",
            "查一下",
            "再查",
            "再搜",
            "再看",
            "搜一下",
        )
        for phrase in replacements:
            cleaned = cleaned.replace(phrase, "")
        cleaned = cleaned.replace("内部知识库里", "")
        cleaned = cleaned.replace("内部知识库", "")
        cleaned = cleaned.replace("里有没有", "")
        cleaned = cleaned.replace("有没有", "")
        cleaned = re.sub(r"(公众号文章|公众号|文章|内容)$", "", cleaned).strip()
        cleaned = re.sub(r"[，。！？,.!?]+$", "", cleaned).strip()
        return cleaned or str(user_message).strip()

    def _extract_keywords(self, user_message: str) -> List[str]:
        candidates = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", user_message)
        keywords: List[str] = []
        stopwords = {
            "帮我",
            "请",
            "一下",
            "先",
            "看看",
            "查查",
            "生成",
            "输出",
            "一篇",
            "文章",
            "公众号文章",
        }
        for item in candidates:
            if item in stopwords or len(item) <= 1:
                continue
            if item == user_message.strip():
                continue
            if any(prefix in item for prefix in ("帮我生成一篇", "请帮我生成一篇", "输出一篇")):
                continue
            if item not in keywords:
                keywords.append(item)
        return keywords[:5]

    def _merge_topic(self, current_topic: str, previous_topic: str, user_message: str) -> str:
        current_topic = str(current_topic).strip()
        previous_topic = str(previous_topic).strip()
        if not previous_topic:
            return current_topic
        if not current_topic:
            return previous_topic
        if previous_topic in current_topic:
            return current_topic
        if current_topic in previous_topic and self._looks_like_follow_up(user_message):
            return previous_topic
        if self._looks_like_follow_up(user_message) or len(current_topic) <= 8:
            return "{0} {1}".format(previous_topic, current_topic).strip()
        return current_topic

    def _merge_keywords(
        self, previous_keywords: List[str], current_keywords: List[str], user_message: str
    ) -> List[str]:
        merged: List[str] = []
        source = list(previous_keywords) if self._looks_like_follow_up(user_message) else []
        source.extend(current_keywords)
        for item in source:
            normalized = str(item).strip()
            if normalized and normalized not in merged:
                merged.append(normalized)
        return merged[:6]

    def _requires_external(self, user_message: str) -> bool:
        return any(
            keyword in user_message
            for keyword in ("最新", "政策", "通知", "公告", "动态", "趋势", "联网")
        )

    def _looks_like_company_intro_task(self, task_card: TaskCard) -> bool:
        merged = " ".join([task_card.topic, task_card.goal, " ".join(task_card.keywords)])
        return any(keyword in merged for keyword in ("公司", "企业", "品牌", "产品", "方案", "能力", "优势", "服务", "吉康"))

    def _build_reason(
        self,
        *,
        user_text: str,
        selected: CapabilityMatch,
        execution_mode: ConversationExecutionMode,
        conversation_intent: Optional[ConversationIntent] = None,
    ) -> str:
        intent_label = "workflow" if execution_mode == ConversationExecutionMode.WORKFLOW else "direct tool"
        request_shape = (
            "inspect-plan-status"
            if conversation_intent is not None
            and conversation_intent.intent_type == ConversationIntentType.PUBLISH_PLAN_STATUS
            else "describe-plan"
            if conversation_intent is not None
            and conversation_intent.intent_type == ConversationIntentType.PUBLISH_PLAN_DESCRIBE
            else "execute-plan"
            if conversation_intent is not None
            and conversation_intent.intent_type == ConversationIntentType.PUBLISH_PLAN_EXECUTE
            else "publish-plan"
            if conversation_intent is not None
            and conversation_intent.intent_type == ConversationIntentType.PUBLISH_PLAN_CREATE
            else "content-generation"
            if (
                conversation_intent is not None
                and conversation_intent.intent_type == ConversationIntentType.CREATE_ARTICLE
            )
            or self._looks_like_workflow_request(user_text)
            else "search-oriented"
            if self._looks_like_search_request(user_text)
            else "generic"
        )
        if selected.matched_keywords:
            return (
                "Selected {0} via {1} routing because the message looks {2} and matched keywords [{3}].".format(
                    selected.capability.name,
                    intent_label,
                    request_shape,
                    ", ".join(selected.matched_keywords),
                )
            )
        return (
            "Selected {0} via {1} routing because it is the highest-ranked capability match for this {2} request.".format(
                selected.capability.name,
                intent_label,
                request_shape,
            )
        )
