"""Tests for conversation intent classification."""

from app.agents.conversation_intent import ConversationIntentClassifier
from app.schemas.conversation import (
    ConversationIntentType,
    ConversationTargetRef,
    SessionCapabilityContext,
    SessionState,
)


def test_classifier_detects_standard_question_as_ask_standard() -> None:
    intent = ConversationIntentClassifier().classify(
        "热泵安装、维修、存储和运输技术要求标准的核心要求是什么？"
    )

    assert intent.intent_type == ConversationIntentType.ASK_STANDARD
    assert "热泵安装、维修、存储和运输技术要求标准" in intent.subject
    assert intent.facet == "core_requirements"


def test_classifier_uses_previous_subject_for_standard_follow_up() -> None:
    session = SessionState(
        current_subject="热泵安装、维修、存储和运输技术要求标准",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
    )

    intent = ConversationIntentClassifier().classify("那实施影响呢？", session_state=session)

    assert intent.intent_type == ConversationIntentType.ASK_STANDARD
    assert intent.subject == "热泵安装、维修、存储和运输技术要求标准"
    assert intent.facet == "implementation_impact"


def test_classifier_maps_follow_up_attention_points_to_recommendations() -> None:
    session = SessionState(
        current_subject="热泵安装、维修、存储和运输技术要求标准",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
    )

    intent = ConversationIntentClassifier().classify("再说说后续关注点", session_state=session)

    assert intent.intent_type == ConversationIntentType.ASK_STANDARD
    assert intent.subject == "热泵安装、维修、存储和运输技术要求标准"
    assert intent.facet == "recommendations"


def test_classifier_detects_publish_plan_describe_intent() -> None:
    intent = ConversationIntentClassifier().classify("把刚才安排的计划列出来")

    assert intent.intent_type == ConversationIntentType.PUBLISH_PLAN_DESCRIBE
    assert intent.capability_hint == "describe_publish_plan"
    assert intent.target_ref == ConversationTargetRef.ACTIVE_PUBLISH_PLAN


def test_classifier_detects_publish_plan_execute_intent() -> None:
    intent = ConversationIntentClassifier().classify("按刚才的计划跑一下")

    assert intent.intent_type == ConversationIntentType.PUBLISH_PLAN_EXECUTE
    assert intent.capability_hint == "execute_publish_plan"


def test_classifier_detects_publish_plan_status_intent() -> None:
    intent = ConversationIntentClassifier().classify("现在计划进度怎么样")

    assert intent.intent_type == ConversationIntentType.PUBLISH_PLAN_STATUS
    assert intent.capability_hint == "inspect_publish_plan_status"


def test_classifier_uses_capability_context_for_standard_follow_up() -> None:
    session = SessionState(
        capability_context=SessionCapabilityContext(
            capability_name="ask_standard_pipeline",
            intent_type=ConversationIntentType.ASK_STANDARD.value,
            execution_mode="direct_tool",
            subject="热泵安装、维修、存储和运输技术要求标准",
            facet="core_requirements",
            target_ref=ConversationTargetRef.CURRENT_SUBJECT.value,
            follow_up_enabled=True,
        )
    )

    intent = ConversationIntentClassifier().classify("背景是什么", session_state=session)

    assert intent.intent_type == ConversationIntentType.ASK_STANDARD
    assert intent.subject == "热泵安装、维修、存储和运输技术要求标准"
    assert intent.facet == "background"


def test_classifier_detects_session_route_intent() -> None:
    intent = ConversationIntentClassifier().classify("刚才命中了哪个 capability")

    assert intent.intent_type == ConversationIntentType.SESSION_ROUTE
    assert intent.capability_hint == "describe_session_route"


def test_classifier_detects_short_session_route_intent() -> None:
    intent = ConversationIntentClassifier().classify("怎么路由的")

    assert intent.intent_type == ConversationIntentType.SESSION_ROUTE
    assert intent.capability_hint == "describe_session_route"


def test_classifier_detects_route_ne_short_intent() -> None:
    intent = ConversationIntentClassifier().classify("路由呢")

    assert intent.intent_type == ConversationIntentType.SESSION_ROUTE
    assert intent.capability_hint == "describe_session_route"


def test_classifier_detects_session_state_intent() -> None:
    intent = ConversationIntentClassifier().classify("当前会话状态怎样")

    assert intent.intent_type == ConversationIntentType.SESSION_STATE
    assert intent.capability_hint == "describe_session_state"


def test_classifier_detects_short_session_state_intent() -> None:
    intent = ConversationIntentClassifier().classify("上下文呢")

    assert intent.intent_type == ConversationIntentType.SESSION_STATE
    assert intent.capability_hint == "describe_session_state"


def test_classifier_detects_session_state_short_intent_with_context_term() -> None:
    intent = ConversationIntentClassifier().classify("会话状态呢")

    assert intent.intent_type == ConversationIntentType.SESSION_STATE
    assert intent.capability_hint == "describe_session_state"


def test_classifier_resolves_short_standard_follow_up_from_session_context() -> None:
    session = SessionState(
        capability_context=SessionCapabilityContext(
            capability_name="ask_standard_pipeline",
            intent_type=ConversationIntentType.ASK_STANDARD.value,
            execution_mode="direct_tool",
            subject="热泵安装、维修、存储和运输技术要求标准",
            facet="core_requirements",
            target_ref=ConversationTargetRef.CURRENT_SUBJECT.value,
            follow_up_enabled=True,
        )
    )

    intent = ConversationIntentClassifier().classify("影响呢", session_state=session)

    assert intent.intent_type == ConversationIntentType.ASK_STANDARD
    assert intent.subject == "热泵安装、维修、存储和运输技术要求标准"
    assert intent.facet == "implementation_impact"


def test_classifier_resolves_publish_plan_follow_up_shortcuts_from_session_context() -> None:
    session = SessionState(
        active_publish_plan={"name": "热泵发布计划", "audience": "行业从业者", "goal": "执行发布计划", "items": []},
        capability_context=SessionCapabilityContext(
            capability_name="describe_publish_plan",
            intent_type=ConversationIntentType.PUBLISH_PLAN_DESCRIBE.value,
            execution_mode="workflow",
            subject="热泵发布计划",
            facet="publish_plan_summary",
            target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN.value,
            follow_up_enabled=True,
        ),
    )

    describe_intent = ConversationIntentClassifier().classify("那个呢", session_state=session)
    execute_intent = ConversationIntentClassifier().classify("跑一下", session_state=session)
    status_intent = ConversationIntentClassifier().classify("状态呢", session_state=session)

    assert describe_intent.intent_type == ConversationIntentType.PUBLISH_PLAN_DESCRIBE
    assert execute_intent.intent_type == ConversationIntentType.PUBLISH_PLAN_EXECUTE
    assert status_intent.intent_type == ConversationIntentType.PUBLISH_PLAN_STATUS
