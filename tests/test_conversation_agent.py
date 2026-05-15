"""Tests for the conversation entry agent."""

import asyncio
import json
from pathlib import Path
from datetime import datetime

from pydantic import BaseModel

from app.agents.conversation import ConversationAgent
from app.agents.query_intent import infer_query_intent
from app.config import Settings
from app.core.orchestrator import WorkflowExecutionResult
from app.scheduler import PublishPlanBuilder, SchedulerService
from app.schemas.conversation import ConversationExecutionMode, SessionState
from app.schemas.publish_plan import PlannedTask
from app.schemas.task_card import RunState, TaskCard, TaskStatus
from app.tools.base import BaseTool, ToolResult


class FakeInternalSearchTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Fake internal search for conversation tests.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "热泵标准解读案例",
                        "summary": "来自内部知识库的标准案例。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": kwargs["queries"][0],
                        "url": "kb://policy-standard",
                        "tags": ["标准", "案例"],
                    }
                ],
                "count": 1,
            },
        )


class FakeExternalSearchTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("tavily_external_search", "Fake external search for conversation tests.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "external-1",
                        "title": "热泵最新政策通知",
                        "summary": "来自外部搜索的通知结果。",
                        "source_type": "external",
                        "source_name": "Tavily Search",
                        "query": kwargs["queries"][0],
                        "url": "https://example.com/policy-notice",
                        "tags": ["政策", "通知"],
                    }
                ],
                "count": 1,
            },
        )


class FakeWorkflowResult(BaseModel):
    state: RunState


class FakeOrchestrator:
    async def run(self, state: RunState) -> FakeWorkflowResult:
        state.draft_article = "# 热泵标准解读\n\n这是一篇工作流生成的草稿。"
        return FakeWorkflowResult(state=state)


class FakeSchedulerOrchestrator:
    async def run(self, state: RunState) -> WorkflowExecutionResult:
        state.draft_article = "# 标题\n\n计划触发后的自动生成内容。"
        return WorkflowExecutionResult(state=state, trace=[])


class FakeFailingWorkflowOrchestrator:
    async def run(self, state: RunState) -> WorkflowExecutionResult:
        state.errors.append("SynthesizeAgent requires evidence before synthesis.")
        state.advance(next_node="synthesizer", status=TaskStatus.FAILED)
        return WorkflowExecutionResult(state=state, trace=[])


def test_conversation_agent_handles_direct_internal_search() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("先看看内部知识库里有没有热泵标准解读案例"))

    assert session.route_decision is not None
    assert session.route_decision.execution_mode == ConversationExecutionMode.DIRECT_TOOL
    assert session.route_decision.capability_name == "local_kb_search"
    assert len(session.retrieved_evidence) == 1
    assert session.direct_answer is not None
    assert "内部知识库检索" in session.direct_answer.answer
    assert session.direct_answer.evidence[0].url == "kb://policy-standard"
    assert session.retrieved_evidence[0].title == "热泵标准解读案例"
    assert "证据：" in session.response_text
    assert "kb://policy-standard" in session.response_text
    assert session.turns
    assert session.turns[0].direct_answer is not None
    assert internal_tool.calls[0]["queries"][0] == "热泵标准解读案例"


def test_conversation_agent_uses_ask_standard_pipeline_for_standard_question() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(
        agent.run("热泵安装、维修、存储和运输技术要求标准的核心要求是什么？")
    )

    assert session.conversation_intent is not None
    assert session.conversation_intent.intent_type.value == "ask.standard"
    assert session.route_decision is not None
    assert session.route_decision.capability_name == "ask_standard_pipeline"
    assert session.workflow_state is None
    assert session.direct_answer is not None
    assert "核心要求" in session.direct_answer.answer
    assert session.current_subject == "热泵安装、维修、存储和运输技术要求标准"
    assert session.current_question_facet == "core_requirements"
    assert session.capability_context.capability_name == "ask_standard_pipeline"
    assert session.capability_context.subject == "热泵安装、维修、存储和运输技术要求标准"
    assert session.capability_context.facet == "core_requirements"
    assert internal_tool.calls[0]["doc_types"][0] == "policy.standard"


def test_conversation_agent_enters_workflow_for_article_request() -> None:
    agent = ConversationAgent(tools=[FakeInternalSearchTool()], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("帮我生成一篇热泵安装技术要求标准解读公众号文章"))

    assert session.route_decision is not None
    assert session.route_decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert session.task_card is not None
    assert session.task_card.goal == "输出一篇标准解读文章"
    assert session.task_card.require_internal_knowledge is True
    assert session.workflow_state is not None
    assert session.workflow_state.draft_article is not None
    assert "热泵标准解读" in session.response_text
    assert len(session.turns) == 1


def test_conversation_agent_normalizes_technical_workflow_topic_from_imperative_phrase() -> None:
    agent = ConversationAgent(tools=[FakeInternalSearchTool()], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("现在发一篇低温干化技术方案：技术原理、应用边界与实施建议"))

    assert session.task_card is not None
    assert session.task_card.topic == "低温干化技术方案"
    assert session.task_card.goal == "输出一篇技术科普文章"


def test_conversation_agent_workflow_failure_returns_readable_message() -> None:
    agent = ConversationAgent(
        tools=[FakeInternalSearchTool()],
        orchestrator=FakeFailingWorkflowOrchestrator(),
    )

    session = asyncio.run(agent.run("帮我生成一篇污泥低温干化设备优势解读文章"))

    assert session.route_decision is not None
    assert session.route_decision.execution_mode == ConversationExecutionMode.WORKFLOW
    assert session.workflow_state is not None
    assert session.workflow_state.status == TaskStatus.FAILED
    assert "没有拿到足够可写的证据" in session.response_text


def test_conversation_agent_routes_generic_knowledge_request_to_retrieval_first() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("我想了解吉康环境这家公司"))

    assert session.route_decision is not None
    assert session.route_decision.execution_mode == ConversationExecutionMode.DIRECT_TOOL
    assert session.route_decision.capability_name == "local_kb_search"
    assert session.direct_answer is not None
    assert session.workflow_state is None


def test_conversation_agent_company_case_query_prefers_case_doc_types() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    asyncio.run(agent.run("吉康环境有哪些客户案例"))

    assert internal_tool.calls
    assert internal_tool.calls[0]["doc_types"][0] == "internal"


def test_conversation_agent_company_advantage_query_prefers_advantage_doc_types() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    asyncio.run(agent.run("吉康环境有哪些核心优势"))

    assert internal_tool.calls
    assert internal_tool.calls[0]["query_hints"]["query_intent"] == "company_advantage"
    assert internal_tool.calls[0]["doc_types"][0] == "about.organization"


def test_conversation_agent_company_technology_query_prefers_technology_doc_types() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    asyncio.run(agent.run("吉康环境的技术创新是什么"))

    assert internal_tool.calls
    assert internal_tool.calls[0]["query_hints"]["query_intent"] == "company_technology"
    assert internal_tool.calls[0]["doc_types"][0] == "about.organization"


def test_conversation_agent_device_advantage_query_prefers_company_advantage_intent() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    asyncio.run(agent.run("污泥低温干化设备优势是什么"))

    assert internal_tool.calls
    assert internal_tool.calls[0]["query_hints"]["query_intent"] == "company_advantage"


def test_enterprise_device_advantage_topic_is_not_misclassified_as_policy() -> None:
    task = TaskCard(
        topic="污泥低温干化设备优势解读",
        audience="潜在客户",
        goal="输出一篇企业方案介绍文章",
        keywords=["污泥低温干化", "设备优势"],
    )

    assert infer_query_intent(task) == "company_advantage"


def test_company_case_intro_topic_maps_to_company_case_intent() -> None:
    task = TaskCard(
        topic="吉康环境客户案例介绍",
        audience="潜在客户",
        goal="输出一篇企业案例介绍文章",
        keywords=["吉康环境", "客户案例"],
    )

    assert infer_query_intent(task) == "company_case"


def test_conversation_agent_blocks_unsupported_out_of_domain_workflow_topic() -> None:
    agent = ConversationAgent(tools=[FakeInternalSearchTool()], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("帮我生成一篇药企行业介绍公众号文章"))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "content_creation_workflow"
    assert session.workflow_state is None
    assert "暂不支持直接生成这个主题" in session.response_text
    assert session.errors


def test_conversation_agent_refuses_low_relevance_direct_answer() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("我想了解药企，比如制药方面的"))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "local_kb_search"
    assert "没有检索到与该问题足够相关" in session.response_text


def test_conversation_agent_accumulates_turns_and_reuses_context() -> None:
    internal_tool = FakeInternalSearchTool()
    external_tool = FakeExternalSearchTool()
    agent = ConversationAgent(
        tools=[internal_tool, external_tool],
        orchestrator=FakeOrchestrator(),
    )

    session = asyncio.run(agent.run("先看看内部知识库里有没有热泵标准解读案例"))
    session = asyncio.run(agent.run("再查最新通知", session_state=session))

    assert len(session.turns) == 2
    assert session.route_decision is not None
    assert session.route_decision.execution_mode == ConversationExecutionMode.DIRECT_TOOL
    assert session.route_decision.capability_name == "tavily_external_search"
    assert session.task_card is not None
    assert session.task_card.topic == "热泵标准解读案例 最新通知"
    assert session.direct_answer is not None
    assert "外部检索" in session.direct_answer.answer
    assert "https://example.com/policy-notice" in session.response_text
    assert external_tool.calls
    assert external_tool.calls[0]["queries"][0] == "热泵标准解读案例 最新通知"


def test_conversation_agent_reuses_subject_for_standard_follow_up_question() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(
        agent.run("热泵安装、维修、存储和运输技术要求标准的核心要求是什么？")
    )
    session = asyncio.run(agent.run("那实施影响呢？", session_state=session))

    assert session.conversation_intent is not None
    assert session.conversation_intent.intent_type.value == "ask.standard"
    assert session.current_subject == "热泵安装、维修、存储和运输技术要求标准"
    assert session.current_question_facet == "implementation_impact"
    assert session.route_decision is not None
    assert session.route_decision.capability_name == "ask_standard_pipeline"
    assert session.task_card is not None
    assert session.task_card.topic == "热泵安装、维修、存储和运输技术要求标准"
    assert "实施影响" in session.direct_answer.answer
    assert internal_tool.calls[1]["doc_types"][0] == "policy.guide"


def test_conversation_agent_uses_local_kb_by_default_when_available(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "热泵安装技术要求标准解读",
                "summary": "围绕热泵安装标准与技术要求展开。",
                "content": "文章介绍热泵安装技术要求、标准规范与实施要点。",
                "doc_type": "policy",
                "doc_subtype": "policy.standard",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["标准", "技术要求"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir), VECTOR_STORE_DIR=str(tmp_path / "vector_store"))
    agent = ConversationAgent(settings=settings, orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("热泵安装技术要求标准的核心要求是什么？"))

    assert "local_kb_search" in agent.tool_map
    assert session.route_decision is not None
    assert session.route_decision.capability_name == "ask_standard_pipeline"
    assert session.direct_answer is not None
    assert "Jikang Knowledge Base" not in session.response_text
    assert any(item.source_name == "Local KB" for item in session.retrieved_evidence)


def test_conversation_agent_handles_publish_plan_workflow_request() -> None:
    builder = PublishPlanBuilder(base_time=datetime.fromisoformat("2026-04-23T08:00:00+08:00"))
    scheduler_service = SchedulerService(orchestrator=FakeSchedulerOrchestrator())
    agent = ConversationAgent(
        tools=[FakeInternalSearchTool()],
        orchestrator=FakeOrchestrator(),
        scheduler_service=scheduler_service,
        publish_plan_builder=builder,
    )

    session = asyncio.run(
        agent.run("下周一 09:00 发一篇热泵政策解读公众号文章；下周三 10:30 做一期低温除湿干化技术方案文章")
    )

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "publish_plan_workflow"
    assert "已创建发布计划" in session.response_text
    assert "共拆分 2 个计划任务" in session.response_text
    assert "当前没有到点任务" in session.response_text
    assert session.capability_context.capability_name == "publish_plan_workflow"
    assert session.capability_context.subject == session.active_publish_plan.name
    assert len(session.turns) == 1


def test_conversation_agent_executes_active_publish_plan_via_natural_language() -> None:
    builder = PublishPlanBuilder(base_time=datetime.fromisoformat("2026-04-23T08:00:00+08:00"))
    scheduler_service = SchedulerService(orchestrator=FakeSchedulerOrchestrator())
    agent = ConversationAgent(
        tools=[FakeInternalSearchTool()],
        orchestrator=FakeOrchestrator(),
        scheduler_service=scheduler_service,
        publish_plan_builder=builder,
    )

    session = asyncio.run(agent.run("下周一 09:00 发一篇热泵政策解读公众号文章"))
    session = asyncio.run(agent.run("按刚才的计划跑一下", session_state=session))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "execute_publish_plan"
    assert session.response_text is not None
    assert "本轮已触发并执行 1 个到点任务" in session.response_text
    assert "success=true" in session.response_text
    assert session.workflow_state is not None
    assert session.capability_context.capability_name == "execute_publish_plan"
    assert session.capability_context.facet == "publish_plan_execute"
    assert len(session.turns) == 2


def test_conversation_agent_describes_active_publish_plan_via_natural_language() -> None:
    builder = PublishPlanBuilder(base_time=datetime.fromisoformat("2026-04-23T08:00:00+08:00"))
    scheduler_service = SchedulerService(orchestrator=FakeSchedulerOrchestrator())
    agent = ConversationAgent(
        tools=[FakeInternalSearchTool()],
        orchestrator=FakeOrchestrator(),
        scheduler_service=scheduler_service,
        publish_plan_builder=builder,
    )

    session = asyncio.run(agent.run("下周一 09:00 发一篇热泵政策解读公众号文章"))
    session = asyncio.run(agent.run("把刚才安排的计划列出来", session_state=session))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "describe_publish_plan"
    assert session.response_text is not None
    assert "热泵政策解读发布计划" in session.response_text
    assert "共拆分 1 个计划任务" in session.response_text
    assert "本轮已触发并执行" not in session.response_text
    assert session.current_question_facet == "publish_plan_summary"
    assert session.capability_context.capability_name == "describe_publish_plan"
    assert len(session.turns) == 2


def test_conversation_agent_returns_read_only_message_when_no_publish_plan_exists() -> None:
    agent = ConversationAgent(tools=[FakeInternalSearchTool()], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("查看刚才的发布计划"))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "describe_publish_plan"
    assert session.response_text == "当前会话里还没有可查看的发布计划。"
    assert session.active_publish_plan is None
    assert not session.planned_tasks


def test_conversation_agent_inspects_active_publish_plan_status_via_natural_language() -> None:
    builder = PublishPlanBuilder(base_time=datetime.fromisoformat("2026-04-23T08:00:00+08:00"))
    scheduler_service = SchedulerService(orchestrator=FakeSchedulerOrchestrator())
    agent = ConversationAgent(
        tools=[FakeInternalSearchTool()],
        orchestrator=FakeOrchestrator(),
        scheduler_service=scheduler_service,
        publish_plan_builder=builder,
    )

    session = asyncio.run(agent.run("下周一 09:00 发一篇热泵政策解读公众号文章"))
    session = asyncio.run(agent.run("执行刚才的发布计划", session_state=session))
    session = asyncio.run(agent.run("刚才那个计划执行到哪了", session_state=session))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "inspect_publish_plan_status"
    assert "当前发布计划状态《热泵政策解读发布计划》" in session.response_text
    assert "计划任务总数：1" in session.response_text
    assert "completed=1" in session.response_text
    assert "最近一次 workflow_status=" in session.response_text
    assert "待执行任务数：0" in session.response_text
    assert session.current_question_facet == "publish_plan_status"
    assert session.capability_context.capability_name == "inspect_publish_plan_status"


def test_conversation_agent_uses_capability_context_for_standard_background_follow_up() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(
        agent.run("热泵安装、维修、存储和运输技术要求标准的核心要求是什么？")
    )
    session = asyncio.run(agent.run("背景是什么", session_state=session))

    assert session.conversation_intent is not None
    assert session.conversation_intent.intent_type.value == "ask.standard"
    assert session.current_subject == "热泵安装、维修、存储和运输技术要求标准"
    assert session.current_question_facet == "background"
    assert session.capability_context.capability_name == "ask_standard_pipeline"
    assert session.capability_context.facet == "background"


def test_conversation_agent_returns_read_only_status_message_when_no_publish_plan_exists() -> None:
    agent = ConversationAgent(tools=[FakeInternalSearchTool()], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("当前计划状态怎样"))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "inspect_publish_plan_status"
    assert session.response_text == "当前会话里还没有可查看状态的发布计划。"
    assert session.active_publish_plan is None
    assert not session.planned_tasks


def test_conversation_agent_describes_latest_route_via_natural_language() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("先看看内部知识库里有没有热泵标准解读案例"))
    session = asyncio.run(agent.run("刚才命中了哪个 capability", session_state=session))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "describe_session_route"
    assert "当前路由结果：" in session.response_text
    assert "capability=local_kb_search" in session.response_text
    assert session.capability_context.capability_name == "local_kb_search"


def test_conversation_agent_describes_session_state_via_natural_language() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("先看看内部知识库里有没有热泵标准解读案例"))
    session = asyncio.run(agent.run("当前会话状态怎样", session_state=session))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "describe_session_state"
    assert "当前会话状态：" in session.response_text
    assert "active_capability=local_kb_search" in session.response_text
    assert session.capability_context.capability_name == "local_kb_search"


def test_conversation_agent_read_only_session_capability_preserves_context() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(agent.run("先看看内部知识库里有没有热泵标准解读案例"))
    previous_context = session.capability_context.model_copy(deep=True)
    session = asyncio.run(agent.run("上下文呢", session_state=session))

    assert session.route_decision is not None
    assert session.route_decision.capability_name == "describe_session_state"
    assert session.capability_context.capability_name == "local_kb_search"
    assert session.current_subject == "热泵标准解读案例"
    assert agent._session_context_preserved(session, previous_context)


def test_conversation_agent_resolves_publish_plan_follow_up_shortcuts() -> None:
    builder = PublishPlanBuilder(base_time=datetime.fromisoformat("2026-04-23T08:00:00+08:00"))
    scheduler_service = SchedulerService(orchestrator=FakeSchedulerOrchestrator())
    agent = ConversationAgent(
        tools=[FakeInternalSearchTool()],
        orchestrator=FakeOrchestrator(),
        scheduler_service=scheduler_service,
        publish_plan_builder=builder,
    )

    session = asyncio.run(agent.run("下周一 09:00 发一篇热泵政策解读公众号文章"))
    session = asyncio.run(agent.run("那个呢", session_state=session))
    assert session.route_decision is not None
    assert session.route_decision.capability_name == "describe_publish_plan"

    session = asyncio.run(agent.run("跑一下", session_state=session))
    assert session.route_decision is not None
    assert session.route_decision.capability_name == "execute_publish_plan"

    session = asyncio.run(agent.run("状态呢", session_state=session))
    assert session.route_decision is not None
    assert session.route_decision.capability_name == "inspect_publish_plan_status"


def test_conversation_agent_resolves_short_standard_follow_up_facets() -> None:
    internal_tool = FakeInternalSearchTool()
    agent = ConversationAgent(tools=[internal_tool], orchestrator=FakeOrchestrator())

    session = asyncio.run(
        agent.run("热泵安装、维修、存储和运输技术要求标准的核心要求是什么？")
    )
    session = asyncio.run(agent.run("影响呢", session_state=session))
    assert session.route_decision is not None
    assert session.route_decision.capability_name == "ask_standard_pipeline"
    assert session.current_question_facet == "implementation_impact"

    session = asyncio.run(agent.run("范围呢", session_state=session))
    assert session.current_question_facet == "scope"
