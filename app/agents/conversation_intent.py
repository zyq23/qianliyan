"""Conversation intent classifier for ask vs create vs command."""

from __future__ import annotations

import re
from typing import Optional

from app.schemas.conversation import (
    ConversationIntent,
    ConversationIntentType,
    ConversationTargetRef,
    SessionState,
)


class ConversationIntentClassifier:
    """Small rule-based intent classifier for conversation entry."""

    CREATE_HINTS = (
        "发一篇",
        "写一篇",
        "生成",
        "输出一篇",
        "做一篇",
        "来一篇",
        "做一期",
        "文章",
        "公众号",
        "小红书",
        "报告",
        "草稿",
    )
    QUESTION_HINTS = (
        "？",
        "?",
        "啥",
        "什么",
        "了解",
        "介绍",
        "哪些",
        "如何",
        "怎么",
        "为什么",
        "是否",
        "影响",
        "要求",
        "范围",
        "背景",
        "建议",
    )
    STANDARD_HINTS = ("标准", "规范", "规程", "技术要求")
    KNOWLEDGE_HINTS = (
        "了解",
        "介绍",
        "是什么",
        "有哪些",
        "情况",
        "资料",
        "信息",
        "做什么",
    )
    FOLLOW_UP_HINTS = (
        "那",
        "那么",
        "那就",
        "继续",
        "另外",
        "还有",
        "那个",
        "这个",
        "实施影响",
        "适用范围",
        "后续关注点",
        "背景",
    )
    PRONOUN_FOLLOW_UP_HINTS = ("那个", "这个", "刚才那个", "上一个", "上一条")
    PLAN_CREATE_HINTS = (
        "发布计划",
        "内容计划",
        "排期",
        "安排下周",
        "内容排期",
        "下周一",
        "本周",
        "周一",
        "周二",
        "周三",
        "周四",
        "周五",
        "周六",
        "周日",
    )
    PLAN_DESCRIBE_HINTS = (
        "查看刚才的发布计划",
        "看看当前排期",
        "把刚才安排的计划列出来",
        "刚才安排了什么",
        "看看当前计划",
        "查看当前发布计划",
        "计划呢",
    )
    PLAN_EXECUTE_HINTS = (
        "执行刚才的发布计划",
        "按刚才的计划跑一下",
        "把当前计划执行掉",
        "执行当前发布计划",
        "跑一下",
    )
    PLAN_STATUS_HINTS = (
        "当前计划状态怎样",
        "刚才那个计划执行到哪了",
        "现在计划进度怎么样",
        "计划执行到哪了",
        "当前发布计划状态",
        "状态呢",
    )
    SESSION_ROUTE_HINTS = (
        "看看刚才是怎么路由的",
        "查看当前路由",
        "刚才命中了哪个 capability",
        "当前命中的能力是什么",
        "route 是什么",
        "怎么路由的",
        "命中啥能力了",
        "路由呢",
    )
    SESSION_STATE_HINTS = (
        "查看当前会话状态",
        "当前会话状态怎样",
        "看看当前 session 状态",
        "当前上下文是什么",
        "当前会话摘要",
        "会话状态呢",
        "上下文呢",
        "状态呢",
    )

    def classify(
        self, user_message: str, session_state: Optional[SessionState] = None
    ) -> ConversationIntent:
        normalized = str(user_message).strip()
        previous_subject = self._previous_subject(session_state)

        resolved_follow_up = self._resolve_follow_up_intent(normalized, session_state)
        if resolved_follow_up is not None:
            return resolved_follow_up

        if normalized.startswith(":"):
            return ConversationIntent(
                intent_type=ConversationIntentType.COMMAND_SESSION,
                confidence=1.0,
                reason="Session command detected by ':' prefix.",
            )

        publish_plan_intent = self._detect_publish_plan_intent(normalized, session_state)
        if publish_plan_intent is not None:
            return publish_plan_intent

        session_read_intent = self._detect_session_read_intent(normalized)
        if session_read_intent is not None:
            return session_read_intent

        if any(hint in normalized for hint in self.CREATE_HINTS):
            return ConversationIntent(
                intent_type=ConversationIntentType.CREATE_ARTICLE,
                subject=self._extract_standard_subject(
                    normalized, previous_subject=previous_subject
                ),
                capability_hint="content_creation_workflow",
                confidence=0.85,
                reason="Detected article-generation language.",
            )

        if self._looks_like_standard_question(normalized, session_state):
            subject = self._extract_standard_subject(normalized, previous_subject=previous_subject)
            facet = self._extract_standard_facet(normalized)
            return ConversationIntent(
                intent_type=ConversationIntentType.ASK_STANDARD,
                subject=subject,
                facet=facet,
                target_ref=ConversationTargetRef.CURRENT_SUBJECT,
                capability_hint="ask_standard_pipeline",
                matched_keywords=self._matched_keywords(normalized, self.STANDARD_HINTS),
                confidence=0.92 if subject else 0.75,
                reason="Detected a standard-related question, so the conversation should use ask.standard instead of article creation.",
            )

        if self._looks_like_generic_knowledge_request(normalized):
            capability_hint = (
                "tavily_external_search"
                if any(token in normalized for token in ("最新", "政策", "通知", "公告", "动态", "趋势", "联网"))
                else "local_kb_search"
            )
            return ConversationIntent(
                intent_type=ConversationIntentType.GENERAL,
                subject=self._extract_generic_subject(normalized, previous_subject=previous_subject),
                target_ref=ConversationTargetRef.CURRENT_SUBJECT if previous_subject else ConversationTargetRef.NONE,
                capability_hint=capability_hint,
                matched_keywords=self._matched_keywords(
                    normalized,
                    self.KNOWLEDGE_HINTS + self.QUESTION_HINTS,
                ),
                confidence=0.72,
                reason="Detected a knowledge-style request, so the conversation should answer via retrieval before considering article generation.",
            )

        return ConversationIntent(
            intent_type=ConversationIntentType.GENERAL,
            subject=previous_subject,
            target_ref=ConversationTargetRef.CURRENT_SUBJECT if previous_subject else ConversationTargetRef.NONE,
            confidence=0.4,
            reason="No strong ask/create signal was found.",
        )

    def _resolve_follow_up_intent(
        self,
        user_message: str,
        session_state: Optional[SessionState],
    ) -> Optional[ConversationIntent]:
        normalized = str(user_message).strip()
        if session_state is None or not normalized:
            return None
        previous_intent_type = self._previous_intent_type(session_state)
        previous_subject = self._previous_subject(session_state)

        if previous_intent_type == ConversationIntentType.ASK_STANDARD.value:
            facet = self._extract_standard_follow_up_facet(normalized)
            if facet:
                return ConversationIntent(
                    intent_type=ConversationIntentType.ASK_STANDARD,
                    subject=previous_subject,
                    facet=facet,
                    target_ref=ConversationTargetRef.CURRENT_SUBJECT,
                    capability_hint="ask_standard_pipeline",
                    confidence=0.9,
                    reason="Resolved ask.standard follow-up from session context.",
                )

        if previous_intent_type in {
            ConversationIntentType.PUBLISH_PLAN_CREATE.value,
            ConversationIntentType.PUBLISH_PLAN_DESCRIBE.value,
            ConversationIntentType.PUBLISH_PLAN_EXECUTE.value,
            ConversationIntentType.PUBLISH_PLAN_STATUS.value,
        }:
            if self._looks_like_publish_plan_describe_follow_up(normalized):
                return ConversationIntent(
                    intent_type=ConversationIntentType.PUBLISH_PLAN_DESCRIBE,
                    subject=self._active_publish_plan_subject(session_state),
                    facet="publish_plan_summary",
                    target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN,
                    capability_hint="describe_publish_plan",
                    confidence=0.9,
                    reason="Resolved publish-plan describe follow-up from session context.",
                )
            if self._looks_like_publish_plan_execute_follow_up(normalized):
                return ConversationIntent(
                    intent_type=ConversationIntentType.PUBLISH_PLAN_EXECUTE,
                    subject=self._active_publish_plan_subject(session_state),
                    facet="publish_plan_execute",
                    target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN,
                    capability_hint="execute_publish_plan",
                    confidence=0.9,
                    reason="Resolved publish-plan execute follow-up from session context.",
                )
            if self._looks_like_publish_plan_status_follow_up(normalized):
                return ConversationIntent(
                    intent_type=ConversationIntentType.PUBLISH_PLAN_STATUS,
                    subject=self._active_publish_plan_subject(session_state),
                    facet="publish_plan_status",
                    target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN,
                    capability_hint="inspect_publish_plan_status",
                    confidence=0.9,
                    reason="Resolved publish-plan status follow-up from session context.",
                )
        return None

    def _detect_publish_plan_intent(
        self,
        user_message: str,
        session_state: Optional[SessionState],
    ) -> Optional[ConversationIntent]:
        normalized = str(user_message).strip()
        if not normalized:
            return None

        if self._looks_like_publish_plan_status_request(normalized, session_state):
            return ConversationIntent(
                intent_type=ConversationIntentType.PUBLISH_PLAN_STATUS,
                subject=self._active_publish_plan_subject(session_state),
                facet="publish_plan_status",
                target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN,
                capability_hint="inspect_publish_plan_status",
                matched_keywords=self._matched_keywords(normalized, self.PLAN_STATUS_HINTS),
                confidence=0.96,
                reason="Detected a publish-plan status request.",
            )
        if any(hint in normalized for hint in self.PLAN_DESCRIBE_HINTS):
            return ConversationIntent(
                intent_type=ConversationIntentType.PUBLISH_PLAN_DESCRIBE,
                subject=self._active_publish_plan_subject(session_state),
                facet="publish_plan_summary",
                target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN,
                capability_hint="describe_publish_plan",
                matched_keywords=self._matched_keywords(normalized, self.PLAN_DESCRIBE_HINTS),
                confidence=0.95,
                reason="Detected a publish-plan describe request.",
            )
        if any(hint in normalized for hint in self.PLAN_EXECUTE_HINTS):
            return ConversationIntent(
                intent_type=ConversationIntentType.PUBLISH_PLAN_EXECUTE,
                subject=self._active_publish_plan_subject(session_state),
                facet="publish_plan_execute",
                target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN,
                capability_hint="execute_publish_plan",
                matched_keywords=self._matched_keywords(normalized, self.PLAN_EXECUTE_HINTS),
                confidence=0.95,
                reason="Detected a publish-plan execute request.",
            )
        if self._looks_like_publish_plan_create(normalized):
            return ConversationIntent(
                intent_type=ConversationIntentType.PUBLISH_PLAN_CREATE,
                subject=self._extract_publish_plan_subject(normalized),
                target_ref=ConversationTargetRef.NONE,
                capability_hint="publish_plan_workflow",
                matched_keywords=self._matched_keywords(normalized, self.PLAN_CREATE_HINTS),
                confidence=0.88,
                reason="Detected a publish-plan creation request.",
            )
        return None

    def _looks_like_publish_plan_status_request(
        self,
        user_message: str,
        session_state: Optional[SessionState],
    ) -> bool:
        normalized = str(user_message).strip()
        if not any(hint in normalized for hint in self.PLAN_STATUS_HINTS):
            return False
        if "会话" in normalized or "session" in normalized or "上下文" in normalized:
            return False
        if "状态呢" in normalized and "计划" not in normalized and "发布" not in normalized:
            return session_state is not None and session_state.active_publish_plan is not None
        return True

    def _detect_session_read_intent(self, user_message: str) -> Optional[ConversationIntent]:
        normalized = str(user_message).strip()
        if any(hint in normalized for hint in self.SESSION_ROUTE_HINTS):
            return ConversationIntent(
                intent_type=ConversationIntentType.SESSION_ROUTE,
                capability_hint="describe_session_route",
                matched_keywords=self._matched_keywords(normalized, self.SESSION_ROUTE_HINTS),
                confidence=0.94,
                reason="Detected a session route-inspection request.",
            )
        if any(hint in normalized for hint in self.SESSION_STATE_HINTS):
            return ConversationIntent(
                intent_type=ConversationIntentType.SESSION_STATE,
                capability_hint="describe_session_state",
                matched_keywords=self._matched_keywords(normalized, self.SESSION_STATE_HINTS),
                confidence=0.94,
                reason="Detected a session state-inspection request.",
            )
        return None

    def _looks_like_standard_question(
        self, user_message: str, session_state: Optional[SessionState]
    ) -> bool:
        has_standard = any(hint in user_message for hint in self.STANDARD_HINTS)
        has_question = any(hint in user_message for hint in self.QUESTION_HINTS)
        previous_is_standard = (
            session_state is not None
            and self._previous_intent_type(session_state) == ConversationIntentType.ASK_STANDARD.value
        )
        follow_up = self._looks_like_follow_up(user_message)
        return (has_standard and has_question) or (previous_is_standard and follow_up)

    def _looks_like_generic_knowledge_request(self, user_message: str) -> bool:
        normalized = str(user_message).strip()
        if not normalized:
            return False
        if any(hint in normalized for hint in self.CREATE_HINTS):
            return False
        if any(hint in normalized for hint in self.PLAN_CREATE_HINTS + self.PLAN_DESCRIBE_HINTS):
            return False
        if self._looks_like_standard_question(normalized, session_state=None):
            return False
        has_knowledge_signal = any(hint in normalized for hint in self.KNOWLEDGE_HINTS)
        has_question_signal = any(hint in normalized for hint in self.QUESTION_HINTS)
        return has_knowledge_signal or has_question_signal

    def _extract_generic_subject(self, user_message: str, *, previous_subject: str = "") -> str:
        cleaned = str(user_message).strip()
        for item in (
            "我想了解",
            "想了解",
            "帮我了解",
            "帮我介绍一下",
            "帮我介绍",
            "介绍一下",
            "介绍",
            "请问",
            "请",
            "一下",
            "比如",
            "方面的",
            "方面",
            "是什么",
            "有哪些",
            "情况",
            "资料",
            "信息",
            "呢",
            "吗",
        ):
            cleaned = cleaned.replace(item, " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip("，。？！? ")
        if not cleaned or len(cleaned) <= 2:
            return previous_subject
        return cleaned

    def _extract_standard_subject(self, user_message: str, *, previous_subject: str = "") -> str:
        normalized = str(user_message).strip()
        for pattern in (r"(.+?(?:标准|规范|规程))", r"(.+?技术要求)"):
            match = re.search(pattern, normalized)
            if match:
                return match.group(1).strip("，。？！? 的")

        cleaned = normalized
        patterns = (
            "核心要求是什么",
            "关键要求是什么",
            "核心要求",
            "关键要求",
            "实施影响",
            "适用范围",
            "背景",
            "落地建议",
            "后续关注点",
            "是什么",
            "有哪些",
            "呢",
            "吗",
            "？",
            "?",
        )
        for item in patterns:
            cleaned = cleaned.replace(item, "")
        cleaned = cleaned.strip("，。？！? 的")

        if not cleaned or len(cleaned) <= 6 or self._looks_like_follow_up(normalized):
            return previous_subject
        return cleaned

    def _extract_standard_facet(self, user_message: str) -> str:
        normalized = str(user_message).strip()
        if any(item in normalized for item in ("实施影响", "影响", "会带来什么变化")):
            return "implementation_impact"
        if any(item in normalized for item in ("适用范围", "适用对象", "哪些场景")):
            return "scope"
        if any(item in normalized for item in ("背景", "为什么制定", "启动背景")):
            return "background"
        if any(item in normalized for item in ("落地建议", "建议", "怎么做", "后续关注点")):
            return "recommendations"
        if any(item in normalized for item in ("核心要求", "关键要求", "要求是什么")):
            return "core_requirements"
        return "overview"

    def _looks_like_follow_up(self, user_message: str) -> bool:
        normalized = str(user_message).strip()
        return any(hint in normalized for hint in self.FOLLOW_UP_HINTS) or len(normalized) <= 12

    def _extract_standard_follow_up_facet(self, user_message: str) -> str:
        normalized = str(user_message).strip()
        if any(item in normalized for item in ("影响呢", "实施影响", "影响")):
            return "implementation_impact"
        if any(item in normalized for item in ("范围呢", "适用范围", "适用对象")):
            return "scope"
        if any(item in normalized for item in ("背景呢", "背景")):
            return "background"
        if any(item in normalized for item in ("建议呢", "后续关注点", "建议")):
            return "recommendations"
        if any(item in normalized for item in ("要求呢", "核心要求", "关键要求")):
            return "core_requirements"
        return ""

    def _looks_like_publish_plan_describe_follow_up(self, user_message: str) -> bool:
        normalized = str(user_message).strip()
        return normalized in {"计划呢", "那个呢", "这个呢"} or any(
            hint in normalized for hint in self.PLAN_DESCRIBE_HINTS
        )

    def _looks_like_publish_plan_execute_follow_up(self, user_message: str) -> bool:
        normalized = str(user_message).strip()
        return normalized in {"跑一下", "执行一下", "那个跑一下"} or any(
            hint in normalized for hint in self.PLAN_EXECUTE_HINTS
        )

    def _looks_like_publish_plan_status_follow_up(self, user_message: str) -> bool:
        normalized = str(user_message).strip()
        if normalized in {"状态呢", "那个状态呢", "这个状态呢"}:
            return True
        return self._looks_like_publish_plan_status_request(normalized, session_state=None)

    def _previous_subject(self, session_state: Optional[SessionState]) -> str:
        if session_state is None:
            return ""
        if session_state.capability_context.subject:
            return session_state.capability_context.subject
        if session_state.current_subject:
            return session_state.current_subject
        if session_state.task_card is not None:
            return session_state.task_card.topic
        return ""

    def _previous_intent_type(self, session_state: Optional[SessionState]) -> str:
        if session_state is None:
            return ""
        if session_state.capability_context.intent_type:
            return session_state.capability_context.intent_type
        return session_state.current_intent_type

    def _active_publish_plan_subject(self, session_state: Optional[SessionState]) -> str:
        if session_state is None or session_state.active_publish_plan is None:
            return ""
        return session_state.active_publish_plan.name

    def _looks_like_publish_plan_create(self, user_message: str) -> bool:
        normalized = str(user_message).strip()
        if any(hint in normalized for hint in self.PLAN_DESCRIBE_HINTS + self.PLAN_EXECUTE_HINTS + self.PLAN_STATUS_HINTS):
            return False
        if "发一篇" in normalized and any(
            hint in normalized for hint in ("下周", "本周", "周一", "周二", "周三", "周四", "周五", "周六", "周日")
        ):
            return True
        return any(hint in normalized for hint in self.PLAN_CREATE_HINTS)

    def _extract_publish_plan_subject(self, user_message: str) -> str:
        cleaned = str(user_message).strip()
        for phrase in ("帮我", "请", "安排", "做个", "做一个", "给我", "内容排期", "发布计划", "内容计划"):
            cleaned = cleaned.replace(phrase, "")
        return cleaned.strip("，。！？,!? ")

    def _matched_keywords(self, user_message: str, hints: tuple[str, ...]) -> list[str]:
        return sorted({hint for hint in hints if hint in user_message})
