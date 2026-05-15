"""Tests for conversation-level capability routing."""

from datetime import datetime

from app.agents.conversation_intent import ConversationIntentClassifier
from app.core.capability_router import CapabilityRouter
from app.schemas.conversation import (
    ConversationExecutionMode,
    ConversationIntentType,
    SessionCapabilityContext,
    SessionState,
)
from app.schemas.evidence import EvidenceItem, EvidenceSourceType
from app.schemas.publish_plan import ContentTaskType, PublishPlan, PublishPlanItem


def test_capability_router_routes_internal_kb_query_to_direct_tool() -> None:
    decision = CapabilityRouter().route("先看看内部知识库里有没有热泵标准解读案例")

    assert decision.execution_mode == ConversationExecutionMode.DIRECT_TOOL
    assert decision.capability_name == "local_kb_search"
    assert "内部知识库" in decision.matched_keywords
    assert decision.direct_tool_params is not None
    assert decision.direct_tool_params.tool_name == "local_kb_search"
    assert decision.direct_tool_params.task_card.topic == "热泵标准解读案例"
    assert decision.direct_tool_params.doc_types == ["policy.standard", "policy", "news"]


def test_capability_router_routes_article_request_to_workflow() -> None:
    intent = ConversationIntentClassifier().classify("帮我生成一篇热泵标准解读公众号文章")
    decision = CapabilityRouter().route("帮我生成一篇热泵标准解读公众号文章", conversation_intent=intent)

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "content_creation_workflow"
    assert decision.workflow_task_card is not None
    assert decision.workflow_task_card.goal == "输出一篇标准解读文章"


def test_capability_router_routes_latest_policy_request_to_external_tool() -> None:
    decision = CapabilityRouter().route("查一下最新热泵政策通知")

    assert decision.execution_mode == ConversationExecutionMode.DIRECT_TOOL
    assert decision.capability_name == "tavily_external_search"
    assert decision.direct_tool_params is not None
    assert decision.direct_tool_params.tool_name == "tavily_external_search"
    assert decision.direct_tool_params.task_card.require_external_research is True


def test_capability_router_reuses_session_context_for_follow_up_search() -> None:
    session = SessionState(
        task_card={
            "topic": "热泵标准解读",
            "audience": "行业从业者",
            "goal": "输出一篇标准解读文章",
            "keywords": ["热泵", "标准"],
        },
        capability_context=SessionCapabilityContext(
            capability_name="tavily_external_search",
            intent_type=ConversationIntentType.GENERAL.value,
            execution_mode="direct_tool",
            subject="热泵标准解读",
            facet="",
            target_ref="current_subject",
            follow_up_enabled=True,
        ),
        retrieved_evidence=[
            EvidenceItem(
                item_id="e1",
                title="旧证据",
                summary="旧证据摘要",
                source_type=EvidenceSourceType.INTERNAL,
                source_name="Local KB",
                query="热泵标准解读",
                url="kb://old-doc",
            )
        ],
    )

    decision = CapabilityRouter().route("再查最新通知", session_state=session)

    assert decision.execution_mode == ConversationExecutionMode.DIRECT_TOOL
    assert decision.direct_tool_params is not None
    assert decision.direct_tool_params.task_card.topic == "热泵标准解读 最新通知"
    assert decision.direct_tool_params.exclude_urls == ["kb://old-doc"]


def test_capability_router_routes_publish_plan_request_to_publish_plan_workflow() -> None:
    intent = ConversationIntentClassifier().classify("给我做个下周内容排期")
    decision = CapabilityRouter().route("给我做个下周内容排期", conversation_intent=intent)

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "publish_plan_workflow"
    assert decision.workflow_task_card is not None


def test_capability_router_routes_execute_publish_plan_request_to_execute_capability() -> None:
    session = SessionState(
        active_publish_plan=PublishPlan(
            name="热泵发布计划",
            audience="行业从业者",
            goal="执行发布计划",
            items=[
                PublishPlanItem(
                    topic="热泵政策解读",
                    scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
                    content_type=ContentTaskType.POLICY,
                )
            ],
        )
    )

    intent = ConversationIntentClassifier().classify("按刚才的计划跑一下", session_state=session)
    decision = CapabilityRouter().route(
        "按刚才的计划跑一下",
        session_state=session,
        conversation_intent=intent,
    )

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "execute_publish_plan"
    assert decision.workflow_task_card is None


def test_capability_router_routes_describe_publish_plan_request_without_active_plan() -> None:
    intent = ConversationIntentClassifier().classify("刚才安排了什么")
    decision = CapabilityRouter().route("刚才安排了什么", conversation_intent=intent)

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "describe_publish_plan"
    assert decision.workflow_task_card is None


def test_capability_router_routes_describe_publish_plan_request_with_active_plan() -> None:
    session = SessionState(
        active_publish_plan=PublishPlan(
            name="热泵发布计划",
            audience="行业从业者",
            goal="执行发布计划",
            items=[
                PublishPlanItem(
                    topic="热泵政策解读",
                    scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
                    content_type=ContentTaskType.POLICY,
                )
            ],
        )
    )

    intent = ConversationIntentClassifier().classify("看看当前排期", session_state=session)
    decision = CapabilityRouter().route(
        "看看当前排期",
        session_state=session,
        conversation_intent=intent,
    )

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "describe_publish_plan"
    assert decision.workflow_task_card is None


def test_capability_router_routes_inspect_publish_plan_status_without_active_plan() -> None:
    intent = ConversationIntentClassifier().classify("现在计划进度怎么样")
    decision = CapabilityRouter().route("现在计划进度怎么样", conversation_intent=intent)

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "inspect_publish_plan_status"
    assert decision.workflow_task_card is None


def test_capability_router_routes_inspect_publish_plan_status_with_active_plan() -> None:
    session = SessionState(
        active_publish_plan=PublishPlan(
            name="热泵发布计划",
            audience="行业从业者",
            goal="执行发布计划",
            items=[
                PublishPlanItem(
                    topic="热泵政策解读",
                    scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
                    content_type=ContentTaskType.POLICY,
                )
            ],
        )
    )

    intent = ConversationIntentClassifier().classify("刚才那个计划执行到哪了", session_state=session)
    decision = CapabilityRouter().route(
        "刚才那个计划执行到哪了",
        session_state=session,
        conversation_intent=intent,
    )

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "inspect_publish_plan_status"
    assert decision.workflow_task_card is None


def test_capability_router_routes_session_route_request() -> None:
    intent = ConversationIntentClassifier().classify("刚才命中了哪个 capability")
    decision = CapabilityRouter().route("刚才命中了哪个 capability", conversation_intent=intent)

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "describe_session_route"
    assert decision.workflow_task_card is None


def test_capability_router_routes_session_state_request() -> None:
    intent = ConversationIntentClassifier().classify("当前会话状态怎样")
    decision = CapabilityRouter().route("当前会话状态怎样", conversation_intent=intent)

    assert decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert decision.capability_name == "describe_session_state"
    assert decision.workflow_task_card is None


def test_capability_router_routes_short_session_route_request() -> None:
    intent = ConversationIntentClassifier().classify("怎么路由的")
    decision = CapabilityRouter().route("怎么路由的", conversation_intent=intent)

    assert decision.capability_name == "describe_session_route"
    assert decision.workflow_task_card is None


def test_capability_router_routes_short_session_state_request() -> None:
    intent = ConversationIntentClassifier().classify("上下文呢")
    decision = CapabilityRouter().route("上下文呢", conversation_intent=intent)

    assert decision.capability_name == "describe_session_state"
    assert decision.workflow_task_card is None


def test_capability_router_routes_publish_plan_follow_up_shortcuts() -> None:
    session = SessionState(
        active_publish_plan=PublishPlan(
            name="热泵发布计划",
            audience="行业从业者",
            goal="执行发布计划",
            items=[],
        ),
        capability_context=SessionCapabilityContext(
            capability_name="describe_publish_plan",
            intent_type=ConversationIntentType.PUBLISH_PLAN_DESCRIBE.value,
            execution_mode="workflow",
            subject="热泵发布计划",
            facet="publish_plan_summary",
            target_ref="active_publish_plan",
            follow_up_enabled=True,
        ),
    )

    describe_intent = ConversationIntentClassifier().classify("那个呢", session_state=session)
    execute_intent = ConversationIntentClassifier().classify("跑一下", session_state=session)
    status_intent = ConversationIntentClassifier().classify("状态呢", session_state=session)

    describe_decision = CapabilityRouter().route("那个呢", session_state=session, conversation_intent=describe_intent)
    execute_decision = CapabilityRouter().route("跑一下", session_state=session, conversation_intent=execute_intent)
    status_decision = CapabilityRouter().route("状态呢", session_state=session, conversation_intent=status_intent)

    assert describe_decision.capability_name == "describe_publish_plan"
    assert execute_decision.capability_name == "execute_publish_plan"
    assert status_decision.capability_name == "inspect_publish_plan_status"
