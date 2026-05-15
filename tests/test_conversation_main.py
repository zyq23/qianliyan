"""Tests for the conversation CLI entry helpers."""

import asyncio
from datetime import datetime

from app.conversation_main import _run_session_loop, build_parser
from app.schemas.publish_plan import ContentTaskType, PlannedTask, PublishPlan, PublishPlanItem, PlannedTaskStatus
from app.schemas.conversation import (
    ConversationExecutionMode,
    ConversationRouteDecision,
    ConversationTurn,
    SessionState,
)


class FakeConversationAgent:
    async def run(self, user_message: str, session_state: SessionState | None = None) -> SessionState:
        session = session_state or SessionState()
        session.latest_user_message = user_message
        session.route_decision = ConversationRouteDecision(
            capability_name="local_kb_search",
            capability_kind="tool",
            execution_mode=ConversationExecutionMode.DIRECT_TOOL,
            matched_capabilities=["local_kb_search"],
            matched_keywords=["知识库"],
            confidence=1.0,
            reason="fake route",
        )
        if "计划" in user_message:
            session.active_publish_plan = PublishPlan(
                name="测试发布计划",
                audience="行业从业者",
                goal="执行计划",
                items=[
                    PublishPlanItem(
                        topic="政策解读任务",
                        scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
                        content_type=ContentTaskType.POLICY,
                    )
                ],
            )
            session.planned_tasks = [
                PlannedTask(
                    plan_id=session.active_publish_plan.plan_id,
                    plan_name=session.active_publish_plan.name,
                    sequence=1,
                    scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
                    content_type=ContentTaskType.POLICY,
                    topic="政策解读任务",
                    task_card={
                        "topic": "政策解读任务",
                        "audience": "行业从业者",
                        "goal": "输出一篇公众号政策解读推文",
                    },
                )
            ]
        session.response_text = "fake response for {0}".format(user_message)
        session.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=session.response_text,
                route_decision=session.route_decision,
            )
        )
        return session

    def describe_active_publish_plan(self, session_state: SessionState) -> str:
        if session_state.active_publish_plan is None:
            return "No publish plan is available yet."
        return "plan={0}; tasks={1}".format(
            session_state.active_publish_plan.name,
            len(session_state.planned_tasks),
        )

    async def execute_active_publish_plan(
        self,
        session_state: SessionState,
        *,
        force_all: bool = False,
    ) -> SessionState:
        for task in session_state.planned_tasks:
            task.status = PlannedTaskStatus.COMPLETED
        session_state.response_text = "runplan force_all={0}".format(str(force_all).lower())
        return session_state


def test_build_parser_accepts_session_mode_without_message() -> None:
    args = build_parser().parse_args(["--session"])

    assert args.session is True
    assert args.message is None
    assert args.route_view == "concise"


def test_run_session_loop_uses_concise_view_by_default() -> None:
    prompts = iter(["第一轮查询", "第二轮查询", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="concise",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "turn=1" in rendered
    assert "turn=2" in rendered
    assert "mode=direct_tool; capability=local_kb_search" in rendered
    assert "route_decision=" not in rendered
    assert "fake response for 第二轮查询" in rendered


def test_run_session_loop_prints_detailed_route_decision_when_requested() -> None:
    prompts = iter(["第一轮查询", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="detailed",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "route_decision=" in rendered
    assert "\"capability_name\": \"local_kb_search\"" in rendered


def test_run_session_loop_supports_help_route_and_state_commands() -> None:
    prompts = iter(["第一轮查询", ":route", ":state", ":help", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="concise",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "mode=direct_tool; capability=local_kb_search" in rendered
    assert "session_id=" in rendered
    assert "turns=0" not in rendered
    assert "Session commands:" in rendered


def test_run_session_loop_reports_missing_state_before_first_turn() -> None:
    prompts = iter([":route", ":state", ":plan", ":runplan", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="concise",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "No route_decision is available yet." in rendered
    assert "No session state is available yet." in rendered
    assert "No publish plan is ready to execute." in rendered


def test_run_session_loop_can_switch_route_view_inside_session() -> None:
    prompts = iter(["第一轮查询", ":view detailed", ":route", ":view concise", ":route", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="concise",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "route_view=detailed" in rendered
    assert "route_view=concise" in rendered
    assert "\"capability_name\": \"local_kb_search\"" in rendered
    assert rendered.count("mode=direct_tool; capability=local_kb_search") >= 2


def test_run_session_loop_reports_invalid_view_command() -> None:
    prompts = iter([":view verbose", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="concise",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "Usage: :view concise|detailed" in rendered


def test_run_session_loop_supports_plan_and_runplan_commands() -> None:
    prompts = iter(["创建计划", ":plan", ":runplan all", ":state", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="concise",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "plan=测试发布计划; tasks=1" in rendered
    assert "runplan force_all=true" in rendered
    assert "publish_plan=测试发布计划" in rendered


def test_run_session_loop_supports_natural_language_route_and_state_queries() -> None:
    prompts = iter(["第一轮查询", "刚才命中了哪个 capability", "当前会话状态怎样", "exit"])
    outputs = []

    def fake_input(_: str) -> str:
        return next(prompts)

    asyncio.run(
        _run_session_loop(
            agent=FakeConversationAgent(),
            json_mode=False,
            route_view="concise",
            input_func=fake_input,
            output_func=outputs.append,
        )
    )

    rendered = "\n".join(outputs)
    assert "fake response for 刚才命中了哪个 capability" in rendered
    assert "fake response for 当前会话状态怎样" in rendered
