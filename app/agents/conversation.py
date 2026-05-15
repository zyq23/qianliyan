"""Conversation entry agent that routes natural-language messages."""

from __future__ import annotations
from collections import Counter
from datetime import datetime
from pathlib import Path
import re
from typing import List, Optional

from app.agents.ask_pipeline import AskPipeline
from app.agents.conversation_intent import ConversationIntentClassifier
from app.capabilities import CapabilityRegistry, build_builtin_capability_registry
from app.capabilities.models import CapabilityKind
from app.config import Settings, get_settings
from app.core.capability_router import CapabilityRouter
from app.core.orchestrator import ContentWorkflowOrchestrator
from app.scheduler import PublishPlanBuilder, SchedulerService
from app.schemas.conversation import (
    ConversationIntent,
    ConversationRouteDecision,
    ConversationIntentType,
    ConversationExecutionMode,
    ConversationTargetRef,
    ConversationTurn,
    DirectAnswer,
    DirectAnswerEvidence,
    SessionCapabilityContext,
    SessionState,
)
from app.schemas.evidence import EvidenceItem
from app.schemas.task_card import RunState, TaskStatus
from app.tools.base import BaseTool, ToolResult
from app.tools.mock_retrieval import MockExternalSearchTool, MockInternalKnowledgeTool
from app.tools.real_retrieval import LocalKnowledgeBaseSearchTool, TavilyExternalSearchTool


class ConversationAgent:
    """Handle one user message with capability routing first."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        registry: Optional[CapabilityRegistry] = None,
        capability_router: Optional[CapabilityRouter] = None,
        orchestrator: Optional[ContentWorkflowOrchestrator] = None,
        scheduler_service: Optional[SchedulerService] = None,
        publish_plan_builder: Optional[PublishPlanBuilder] = None,
        tools: Optional[List[BaseTool]] = None,
        enable_llm: bool = False,
        enable_real_tools: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or build_builtin_capability_registry()
        self.intent_classifier = ConversationIntentClassifier()
        self.capability_router = capability_router or CapabilityRouter(self.registry)
        self.orchestrator = orchestrator or ContentWorkflowOrchestrator(
            settings=self.settings,
            enable_llm=enable_llm,
            enable_real_tools=enable_real_tools,
        )
        self.scheduler_service = scheduler_service or SchedulerService(orchestrator=self.orchestrator)
        self.publish_plan_builder = publish_plan_builder or PublishPlanBuilder()
        self.tools = tools or self._build_tools(enable_real_tools=enable_real_tools)
        self.tool_map = {tool.name: tool for tool in self.tools}
        self.ask_pipeline = AskPipeline(tools=self.tools)

    async def run(
        self, user_message: str, session_state: Optional[SessionState] = None
    ) -> SessionState:
        """Route and execute one conversation turn."""

        state = session_state or SessionState()
        previous_route_decision = state.route_decision.model_copy(deep=True) if state.route_decision is not None else None
        state.latest_user_message = user_message
        state.response_text = ""
        state.direct_answer = None
        state.messages = []
        state.errors = []
        state.conversation_intent = self.intent_classifier.classify(user_message, session_state=state)

        if state.conversation_intent.intent_type == ConversationIntentType.ASK_STANDARD:
            ask_result = await self.ask_pipeline.run(state.conversation_intent, session_state=state)
            route = ConversationRouteDecision(
                capability_name="ask_standard_pipeline",
                capability_kind=CapabilityKind.SKILL,
                execution_mode=ConversationExecutionMode.DIRECT_TOOL,
                matched_capabilities=["ask_standard_pipeline", ask_result.direct_tool_params.tool_name],
                matched_keywords=state.conversation_intent.matched_keywords,
                confidence=state.conversation_intent.confidence,
                direct_tool_params=ask_result.direct_tool_params,
                reason=state.conversation_intent.reason,
            )
            state.route_decision = route
            state.task_card = ask_result.task_card
            state.retrieved_evidence = ask_result.evidence
            state.direct_answer = ask_result.direct_answer
            state.workflow_state = None
            self._update_capability_context(
                state,
                capability_name="ask_standard_pipeline",
                intent=state.conversation_intent,
                execution_mode=ConversationExecutionMode.DIRECT_TOOL,
                subject=state.conversation_intent.subject,
                facet=state.conversation_intent.facet,
                target_ref=ConversationTargetRef.CURRENT_SUBJECT.value,
                follow_up_enabled=True,
            )
            state.response_text = self._render_direct_answer(state.direct_answer)
            state.messages.append(route.reason)
            state.messages.append(
                "Ask pipeline returned {0} evidence items.".format(len(ask_result.evidence))
            )
            state.turns.append(
                ConversationTurn(
                    user_message=user_message,
                    assistant_response=state.response_text,
                    route_decision=route,
                    conversation_intent=state.conversation_intent,
                    direct_answer=state.direct_answer,
                    task_card=state.task_card,
                    evidence_count=len(ask_result.evidence),
                )
            )
            return state

        route = self.capability_router.route(
            user_message,
            session_state=state,
            conversation_intent=state.conversation_intent,
        )
        state.route_decision = route
        state.messages.append(route.reason)

        if route.capability_name == "inspect_publish_plan_status":
            return await self._run_inspect_publish_plan_status(user_message=user_message, state=state)

        if route.capability_name == "describe_publish_plan":
            return await self._run_describe_publish_plan(user_message=user_message, state=state)

        if route.capability_name == "describe_session_route":
            return await self._run_describe_session_route(
                user_message=user_message,
                state=state,
                previous_route_decision=previous_route_decision,
            )

        if route.capability_name == "describe_session_state":
            return await self._run_describe_session_state(user_message=user_message, state=state)

        if route.capability_name == "execute_publish_plan":
            return await self._run_execute_publish_plan(user_message=user_message, state=state)

        if route.capability_name == "publish_plan_workflow":
            return await self._run_publish_plan_workflow(user_message=user_message, state=state)

        if route.execution_mode == ConversationExecutionMode.DIRECT_TOOL:
            assert route.direct_tool_params is not None
            result = await self._run_direct_tool(route.direct_tool_params)
            if not result.success:
                state.errors.append(result.error)
                state.response_text = result.error
                state.turns.append(
                    ConversationTurn(
                        user_message=user_message,
                        assistant_response=state.response_text,
                        route_decision=route,
                        conversation_intent=state.conversation_intent,
                        direct_answer=state.direct_answer,
                        task_card=route.direct_tool_params.task_card,
                    )
                )
                return state

            evidence = [EvidenceItem.model_validate(item) for item in result.data.get("items", [])]
            state.task_card = route.direct_tool_params.task_card
            state.retrieved_evidence = evidence
            state.workflow_state = None
            state.direct_answer = self._build_direct_answer(
                user_message=user_message,
                tool_name=route.direct_tool_params.tool_name,
                evidence=evidence,
            )
            self._update_capability_context(
                state,
                capability_name=route.capability_name,
                intent=state.conversation_intent,
                execution_mode=route.execution_mode,
                subject=state.task_card.topic,
                facet="",
                target_ref=ConversationTargetRef.CURRENT_SUBJECT.value,
                follow_up_enabled=True,
            )
            state.response_text = self._render_direct_answer(state.direct_answer)
            state.messages.append(
                "Direct tool returned {0} evidence items.".format(len(evidence))
            )
            state.turns.append(
                ConversationTurn(
                    user_message=user_message,
                    assistant_response=state.response_text,
                    route_decision=route,
                    conversation_intent=state.conversation_intent,
                    direct_answer=state.direct_answer,
                    task_card=state.task_card,
                    evidence_count=len(evidence),
                )
            )
            return state

        assert route.workflow_task_card is not None
        task_card = route.workflow_task_card
        if not self._workflow_topic_is_supported(task_card.topic):
            state.task_card = task_card
            state.retrieved_evidence = []
            state.direct_answer = None
            state.workflow_state = None
            state.response_text = (
                "当前工作流暂不支持直接生成这个主题的内容。"
                "请将主题限定在吉康环境、低温除湿干化、热泵，或相关政策/标准/技术/活动范围内。"
            )
            state.errors.append(state.response_text)
            state.messages.append("Workflow blocked by topic-domain guard.")
            state.turns.append(
                ConversationTurn(
                    user_message=user_message,
                    assistant_response=state.response_text,
                    route_decision=route,
                    conversation_intent=state.conversation_intent,
                    direct_answer=None,
                    task_card=state.task_card,
                )
            )
            return state
        workflow_state = RunState(task_card=task_card)
        workflow_result = await self.orchestrator.run(workflow_state)

        state.task_card = task_card
        state.retrieved_evidence = []
        state.direct_answer = None
        state.workflow_state = workflow_result.state
        self._update_capability_context(
            state,
            capability_name=route.capability_name,
            intent=state.conversation_intent,
            execution_mode=route.execution_mode,
            subject=state.task_card.topic,
            facet="",
            target_ref=ConversationTargetRef.CURRENT_SUBJECT.value,
            follow_up_enabled=True,
        )
        if workflow_result.state.status == TaskStatus.FAILED:
            state.response_text = self._render_workflow_failure_message(workflow_result.state)
        else:
            state.response_text = workflow_result.state.draft_article or ""
        state.messages.append(
            "Workflow completed with status {0}.".format(workflow_result.state.status.value)
        )
        state.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=state.response_text,
                route_decision=route,
                conversation_intent=state.conversation_intent,
                direct_answer=None,
                task_card=state.task_card,
                workflow_status=workflow_result.state.status.value,
            )
        )
        return state

    def _render_workflow_failure_message(self, workflow_state: RunState) -> str:
        latest_error = workflow_state.errors[-1] if workflow_state.errors else ""
        if "requires evidence before synthesis" in latest_error.lower():
            return (
                "这次内容工作流没有拿到足够可写的证据，暂时无法稳定生成文章。"
                "请把主题收窄到吉康环境、具体设备型号/方案，或补充更明确的标准/政策关键词后重试。"
            )
        if latest_error:
            return "这次内容工作流执行失败：{0}".format(latest_error)
        return "这次内容工作流执行失败，当前没有返回可用草稿。"

    async def _run_direct_tool(self, params) -> ToolResult:
        if params.tool_name == "local_kb_search":
            tool = self._resolve_tool("local_kb_search", "mock_internal_kb")
            kwargs = {"queries": params.queries}
            if tool.name == "local_kb_search":
                kwargs.update(
                    {
                        "query_hints": params.query_hints,
                        "doc_types": params.doc_types,
                        "top_k": params.top_k,
                        "max_unique_docs": params.max_unique_docs,
                        "exclude_urls": params.exclude_urls,
                    }
                )
            return await tool.run(**kwargs)

        if params.tool_name == "tavily_external_search":
            tool = self._resolve_tool("tavily_external_search", "mock_external_search")
            kwargs = {"queries": params.queries}
            if tool.name == "tavily_external_search":
                kwargs.update(
                    {
                        "query_hints": params.query_hints,
                        "max_results": params.max_results,
                    }
                )
            return await tool.run(**kwargs)

        return ToolResult(
            tool_name=params.tool_name,
            success=False,
            error="Capability '{0}' is not yet supported as a direct conversation tool.".format(
                params.tool_name
            ),
        )

    async def _run_publish_plan_workflow(
        self,
        *,
        user_message: str,
        state: SessionState,
    ) -> SessionState:
        now = self.publish_plan_builder.base_time or __import__("datetime").datetime.now().astimezone()
        plan = self.publish_plan_builder.build_from_message(user_message)
        tasks, results = await self.scheduler_service.run_plan(plan, now=now)

        if tasks:
            state.task_card = tasks[0].task_card
            if state.route_decision is not None:
                state.route_decision.workflow_task_card = tasks[0].task_card
        state.active_publish_plan = plan
        state.planned_tasks = tasks
        state.retrieved_evidence = []
        state.direct_answer = None
        state.workflow_state = (
            results[-1].workflow_result.state
            if results and results[-1].workflow_result is not None
            else None
        )
        self._update_capability_context(
            state,
            capability_name="publish_plan_workflow",
            intent=state.conversation_intent,
            execution_mode=ConversationExecutionMode.WORKFLOW,
            subject=plan.name,
            facet="",
            target_ref=ConversationTargetRef.NONE.value,
            follow_up_enabled=True,
        )
        state.response_text = self._render_publish_plan_summary(plan=plan, tasks=tasks, results=results)
        state.messages.append(
            "Publish plan split into {0} tasks and executed {1} due tasks.".format(
                len(tasks),
                len(results),
            )
        )
        state.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=state.response_text,
                route_decision=state.route_decision,
                conversation_intent=state.conversation_intent,
                direct_answer=None,
                task_card=state.task_card,
                workflow_status=state.workflow_state.status.value if state.workflow_state else "",
            )
        )
        return state

    async def execute_active_publish_plan(
        self,
        state: SessionState,
        *,
        force_all: bool = False,
    ) -> SessionState:
        """Execute the current session's publish plan."""

        if state.active_publish_plan is None or not state.planned_tasks:
            raise ValueError("No publish plan is available in the current session.")

        now = (
            max(task.scheduled_for for task in state.planned_tasks)
            if force_all
            else datetime.now().astimezone()
        )
        results = await self.scheduler_service.run_due_tasks(state.planned_tasks, now=now)
        state.workflow_state = (
            results[-1].workflow_result.state
            if results and results[-1].workflow_result is not None
            else state.workflow_state
        )
        state.response_text = self._render_publish_plan_summary(
            plan=state.active_publish_plan,
            tasks=state.planned_tasks,
            results=results,
        )
        self._update_capability_context(
            state,
            capability_name="execute_publish_plan",
            intent=state.conversation_intent
            or ConversationIntent(intent_type=ConversationIntentType.PUBLISH_PLAN_EXECUTE),
            execution_mode=ConversationExecutionMode.WORKFLOW,
            subject=state.active_publish_plan.name,
            facet="publish_plan_execute",
            target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN.value,
            follow_up_enabled=True,
        )
        state.messages.append(
            "Executed {0} due tasks from the active publish plan.".format(len(results))
        )
        return state

    async def _run_execute_publish_plan(
        self,
        *,
        user_message: str,
        state: SessionState,
    ) -> SessionState:
        if state.active_publish_plan is None or not state.planned_tasks:
            state.response_text = "当前会话里还没有可执行的发布计划。"
            state.errors.append(state.response_text)
            self._update_capability_context(
                state,
                capability_name="execute_publish_plan",
                intent=state.conversation_intent,
                execution_mode=ConversationExecutionMode.WORKFLOW,
                subject="",
                facet="publish_plan_execute",
                target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN.value,
                follow_up_enabled=False,
            )
            state.turns.append(
                ConversationTurn(
                    user_message=user_message,
                    assistant_response=state.response_text,
                    route_decision=state.route_decision,
                    conversation_intent=state.conversation_intent,
                    direct_answer=None,
                    task_card=state.task_card,
                    workflow_status=state.workflow_state.status.value if state.workflow_state else "",
                )
            )
            return state

        state = await self.execute_active_publish_plan(state, force_all=True)
        state.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=state.response_text,
                route_decision=state.route_decision,
                conversation_intent=state.conversation_intent,
                direct_answer=None,
                task_card=state.task_card,
                workflow_status=state.workflow_state.status.value if state.workflow_state else "",
            )
        )
        return state

    async def _run_describe_publish_plan(
        self,
        *,
        user_message: str,
        state: SessionState,
    ) -> SessionState:
        if state.active_publish_plan is None or not state.planned_tasks:
            state.response_text = "当前会话里还没有可查看的发布计划。"
            state.errors.append(state.response_text)
            self._update_capability_context(
                state,
                capability_name="describe_publish_plan",
                intent=state.conversation_intent,
                execution_mode=ConversationExecutionMode.WORKFLOW,
                subject="",
                facet="publish_plan_summary",
                target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN.value,
                follow_up_enabled=False,
            )
            state.turns.append(
                ConversationTurn(
                    user_message=user_message,
                    assistant_response=state.response_text,
                    route_decision=state.route_decision,
                    conversation_intent=state.conversation_intent,
                    direct_answer=None,
                    task_card=state.task_card,
                    workflow_status=state.workflow_state.status.value if state.workflow_state else "",
                )
            )
            return state

        state.response_text = self.describe_active_publish_plan(state)
        self._update_capability_context(
            state,
            capability_name="describe_publish_plan",
            intent=state.conversation_intent
            or ConversationIntent(intent_type=ConversationIntentType.PUBLISH_PLAN_DESCRIBE),
            execution_mode=ConversationExecutionMode.WORKFLOW,
            subject=state.active_publish_plan.name,
            facet="publish_plan_summary",
            target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN.value,
            follow_up_enabled=True,
        )
        state.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=state.response_text,
                route_decision=state.route_decision,
                conversation_intent=state.conversation_intent,
                direct_answer=None,
                task_card=state.task_card,
                workflow_status=state.workflow_state.status.value if state.workflow_state else "",
            )
        )
        return state

    async def _run_inspect_publish_plan_status(
        self,
        *,
        user_message: str,
        state: SessionState,
    ) -> SessionState:
        if state.active_publish_plan is None or not state.planned_tasks:
            state.response_text = "当前会话里还没有可查看状态的发布计划。"
            state.errors.append(state.response_text)
            self._update_capability_context(
                state,
                capability_name="inspect_publish_plan_status",
                intent=state.conversation_intent,
                execution_mode=ConversationExecutionMode.WORKFLOW,
                subject="",
                facet="publish_plan_status",
                target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN.value,
                follow_up_enabled=False,
            )
            state.turns.append(
                ConversationTurn(
                    user_message=user_message,
                    assistant_response=state.response_text,
                    route_decision=state.route_decision,
                    conversation_intent=state.conversation_intent,
                    direct_answer=None,
                    task_card=state.task_card,
                    workflow_status=state.workflow_state.status.value if state.workflow_state else "",
                )
            )
            return state

        state.response_text = self.summarize_active_publish_plan_status(state)
        self._update_capability_context(
            state,
            capability_name="inspect_publish_plan_status",
            intent=state.conversation_intent
            or ConversationIntent(intent_type=ConversationIntentType.PUBLISH_PLAN_STATUS),
            execution_mode=ConversationExecutionMode.WORKFLOW,
            subject=state.active_publish_plan.name,
            facet="publish_plan_status",
            target_ref=ConversationTargetRef.ACTIVE_PUBLISH_PLAN.value,
            follow_up_enabled=True,
        )
        state.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=state.response_text,
                route_decision=state.route_decision,
                conversation_intent=state.conversation_intent,
                direct_answer=None,
                task_card=state.task_card,
                workflow_status=state.workflow_state.status.value if state.workflow_state else "",
            )
        )
        return state

    async def _run_describe_session_route(
        self,
        *,
        user_message: str,
        state: SessionState,
        previous_route_decision: Optional[ConversationRouteDecision],
    ) -> SessionState:
        response = self.describe_latest_route_decision(
            state,
            route_decision=previous_route_decision,
        )
        state.response_text = response
        state.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=state.response_text,
                route_decision=state.route_decision,
                conversation_intent=state.conversation_intent,
                direct_answer=None,
                task_card=state.task_card,
                workflow_status=state.workflow_state.status.value if state.workflow_state else "",
            )
        )
        return state

    async def _run_describe_session_state(
        self,
        *,
        user_message: str,
        state: SessionState,
    ) -> SessionState:
        state.response_text = self.summarize_session_state(state)
        state.turns.append(
            ConversationTurn(
                user_message=user_message,
                assistant_response=state.response_text,
                route_decision=state.route_decision,
                conversation_intent=state.conversation_intent,
                direct_answer=None,
                task_card=state.task_card,
                workflow_status=state.workflow_state.status.value if state.workflow_state else "",
            )
        )
        return state

    def _session_context_preserved(
        self,
        state: SessionState,
        previous_context: SessionCapabilityContext,
    ) -> bool:
        return (
            state.capability_context.capability_name == previous_context.capability_name
            and state.capability_context.subject == previous_context.subject
            and state.current_subject == previous_context.subject
            and state.current_question_facet == previous_context.facet
        )

    def describe_active_publish_plan(self, state: SessionState) -> str:
        """Render the current session's publish plan."""

        if state.active_publish_plan is None or not state.planned_tasks:
            return "当前会话里还没有可查看的发布计划。"
        return self._render_publish_plan_summary(
            plan=state.active_publish_plan,
            tasks=state.planned_tasks,
            results=[],
        )

    def summarize_active_publish_plan_status(self, state: SessionState) -> str:
        """Render a concise status summary for the current session's publish plan."""

        if state.active_publish_plan is None or not state.planned_tasks:
            return "当前会话里还没有可查看状态的发布计划。"

        counts = Counter(task.status.value for task in state.planned_tasks)
        workflow_status = (
            state.workflow_state.status.value if state.workflow_state is not None else "unknown"
        )
        remaining_tasks = sum(
            1 for task in state.planned_tasks if task.status.value not in {"completed", "failed"}
        )
        return "\n".join(
            [
                "当前发布计划状态《{0}》".format(state.active_publish_plan.name),
                "计划任务总数：{0}".format(len(state.planned_tasks)),
                "planned={0}; triggered={1}; completed={2}; failed={3}".format(
                    counts.get("planned", 0),
                    counts.get("triggered", 0),
                    counts.get("completed", 0),
                    counts.get("failed", 0),
                ),
                "最近一次 workflow_status={0}".format(workflow_status),
                "待执行任务数：{0}".format(remaining_tasks),
            ]
        )

    def describe_latest_route_decision(
        self,
        state: SessionState,
        *,
        route_decision: Optional[ConversationRouteDecision] = None,
    ) -> str:
        """Render the latest route decision in a read-only natural-language form."""

        decision = route_decision or state.route_decision
        if decision is None:
            return "当前会话里还没有可查看的路由结果。"
        return "\n".join(
            [
                "当前路由结果：",
                "mode={0}".format(decision.execution_mode.value),
                "capability={0}".format(decision.capability_name),
                "reason={0}".format(decision.reason),
            ]
        )

    def summarize_session_state(self, state: SessionState) -> str:
        """Render a concise session summary in natural language."""

        return "\n".join(
            [
                "当前会话状态：",
                "session_id={0}".format(state.session_id),
                "turns={0}".format(len(state.turns)),
                "latest_user_message={0}".format(state.latest_user_message or ""),
                "current_subject={0}".format(state.current_subject or ""),
                "current_facet={0}".format(state.current_question_facet or ""),
                "current_intent_type={0}".format(state.current_intent_type or ""),
                "active_capability={0}".format(state.capability_context.capability_name or ""),
                "publish_plan={0}".format(
                    state.active_publish_plan.name if state.active_publish_plan is not None else ""
                ),
                "planned_tasks={0}".format(len(state.planned_tasks)),
                "evidence_count={0}".format(len(state.retrieved_evidence)),
            ]
        )

    def _update_capability_context(
        self,
        state: SessionState,
        *,
        capability_name: str,
        intent: Optional[ConversationIntent],
        execution_mode: ConversationExecutionMode,
        subject: str,
        facet: str,
        target_ref: str,
        follow_up_enabled: bool,
    ) -> None:
        intent_type = intent.intent_type.value if intent is not None else ""
        state.capability_context = SessionCapabilityContext(
            capability_name=capability_name,
            intent_type=intent_type,
            execution_mode=execution_mode.value,
            subject=subject,
            facet=facet,
            target_ref=target_ref,
            follow_up_enabled=follow_up_enabled,
        )
        state.current_subject = subject
        state.current_question_facet = facet
        state.current_intent_type = intent_type

    def _resolve_tool(self, preferred_name: str, fallback_name: str) -> BaseTool:
        if preferred_name in self.tool_map:
            return self.tool_map[preferred_name]
        if fallback_name in self.tool_map:
            return self.tool_map[fallback_name]
        raise KeyError("Neither '{0}' nor '{1}' is registered.".format(preferred_name, fallback_name))

    def _build_tools(self, enable_real_tools: bool) -> List[BaseTool]:
        tools: List[BaseTool] = [MockInternalKnowledgeTool(), MockExternalSearchTool()]
        use_external_real = enable_real_tools or self.settings.agent_use_real_tools

        # Local KB is part of the repo runtime and should be used by default when present.
        if self._local_kb_available():
            tools.append(LocalKnowledgeBaseSearchTool(settings=self.settings))
        if use_external_real and self.settings.tavily_api_key:
            tools.append(TavilyExternalSearchTool(settings=self.settings))
        return tools

    def _local_kb_available(self) -> bool:
        kb_dir = Path(self.settings.kb_processed_dir)
        return kb_dir.exists() and any(kb_dir.rglob("*.json"))

    def _build_direct_answer(
        self,
        *,
        user_message: str,
        tool_name: str,
        evidence: List[EvidenceItem],
    ) -> DirectAnswer:
        if not evidence:
            if tool_name == "local_kb_search":
                return DirectAnswer(
                    answer=(
                        "当前知识库里没有检索到与该问题足够相关、可直接回答的证据。"
                        "请把问题进一步限定到吉康环境、低温除湿干化、热泵，或相关政策/标准/技术/活动范围。"
                    )
                )
            return DirectAnswer(
                answer=(
                    "当前外部检索没有拿到可直接回答该问题的稳定证据。"
                    "建议改成更具体的政策、标准、技术或企业主题后再检索。"
                )
            )
        if not self._has_sufficient_direct_answer_relevance(user_message, evidence):
            return DirectAnswer(
                answer=(
                    "当前知识库里没有检索到与该问题足够相关、可直接回答的证据。"
                    "请把问题进一步限定到吉康环境、低温除湿干化、热泵，或相关政策/标准/技术/活动范围。"
                )
            )

        cited = [
            DirectAnswerEvidence(
                title=item.title,
                source_name=item.source_name,
                source_type=item.source_type.value,
                summary=item.summary,
                url=item.url,
            )
            for item in evidence[:3]
        ]

        top = cited[0]
        enterprise_answer = self._build_enterprise_direct_answer(
            user_message=user_message,
            tool_name=tool_name,
            cited=cited,
        )
        if enterprise_answer is not None:
            return DirectAnswer(
                answer=enterprise_answer,
                evidence=cited,
                citation_urls=[item.url for item in cited if item.url],
            )

        if tool_name == "local_kb_search":
            answer = (
                "根据当前内部知识库检索，已找到 {0} 条相关线索，最相关的是《{1}》。"
                " 从 {2} 的内容看，{3}"
            ).format(
                len(cited),
                top.title,
                top.source_name,
                top.summary,
            )
        else:
            answer = (
                "根据当前外部检索，已找到 {0} 条相关线索，最相关的是《{1}》。"
                " 从 {2} 的结果看，{3}"
            ).format(
                len(cited),
                top.title,
                top.source_name,
                top.summary,
            )

        citation_urls: List[str] = []
        for item in cited:
            if item.url and item.url not in citation_urls:
                citation_urls.append(item.url)

        return DirectAnswer(
            answer=answer,
            evidence=cited,
            citation_urls=citation_urls,
        )

    def _build_enterprise_direct_answer(
        self,
        *,
        user_message: str,
        tool_name: str,
        cited: List[DirectAnswerEvidence],
    ) -> str | None:
        if tool_name != "local_kb_search" or not cited:
            return None
        normalized = str(user_message).strip().lower()
        top = cited[0]
        summary = top.summary.strip()
        is_company_named = any(term in normalized for term in ("吉康", "公司", "企业"))
        is_device_like = any(
            term in normalized
            for term in ("设备", "机组", "系统", "方案", "低温干化", "污泥低温干化", "低温除湿")
        )
        if not is_company_named and not is_device_like:
            return None

        if any(term in normalized for term in ("案例", "客户案例", "工程案例", "项目案例")):
            return (
                "根据当前内部知识库检索，吉康环境的客户案例主要来自《{0}》。"
                " 当前可直接核验的案例包括：{1}"
            ).format(top.title, summary)

        if any(term in normalized for term in ("优势", "核心优势", "亮点", "竞争力", "卖点")):
            if is_device_like and not is_company_named:
                return (
                    "根据当前内部知识库检索，这类设备/方案优势主要可从《{0}》中直接核验。"
                    " 从已检索内容看，{1}"
                ).format(top.title, summary)
            return (
                "根据当前内部知识库检索，吉康环境的核心优势主要体现在《{0}》中。"
                " 从已检索内容看，{1}"
            ).format(top.title, summary)

        if any(term in normalized for term in ("技术创新", "核心技术", "技术原理", "技术")):
            if is_device_like and not is_company_named:
                return (
                    "根据当前内部知识库检索，这类设备/方案的技术线索主要来自《{0}》。"
                    " 当前能直接落到的技术要点是：{1}"
                ).format(top.title, summary)
            return (
                "根据当前内部知识库检索，吉康环境的技术创新重点来自《{0}》。"
                " 当前能直接落到的技术要点是：{1}"
            ).format(top.title, summary)

        if any(term in normalized for term in ("介绍", "简介", "这家公司", "企业介绍", "公司情况")):
            return (
                "根据当前内部知识库检索，吉康环境的公司介绍主要来自《{0}》。"
                " 从已检索内容看，{1}"
            ).format(top.title, summary)

        return None

    def _render_direct_answer(self, direct_answer: DirectAnswer) -> str:
        lines = [direct_answer.answer]
        if direct_answer.evidence:
            lines.append("")
            lines.append("证据：")
            for index, item in enumerate(direct_answer.evidence, start=1):
                lines.append(
                    "{0}. {1} | {2} | {3}".format(
                        index,
                        item.title,
                        item.source_name,
                        item.url,
                    )
                )
        return "\n".join(lines)

    def _has_sufficient_direct_answer_relevance(
        self,
        user_message: str,
        evidence: List[EvidenceItem],
    ) -> bool:
        normalized = str(user_message).strip().lower()
        blocked_terms = ("药企", "制药", "医药", "生物医药")
        if any(term in normalized for term in blocked_terms):
            return False

        topic_terms = self._extract_direct_answer_terms(normalized)
        if not topic_terms:
            return True

        top_evidence = evidence[:2]
        for item in top_evidence:
            haystack = " ".join(
                [item.title, item.summary, item.excerpt, " ".join(item.tags)]
            ).lower()
            hits = sum(1 for term in topic_terms if term in haystack)
            if self._is_device_question_with_device_evidence(normalized, haystack):
                return True
            if hits > 0:
                return True
        return False

    def _is_device_question_with_device_evidence(self, normalized: str, haystack: str) -> bool:
        device_terms = ("设备", "机组", "系统", "方案", "低温干化", "污泥低温干化", "低温除湿")
        advantage_terms = ("优势", "核心优势", "亮点", "竞争力", "卖点")
        evidence_terms = ("高效节能", "一体化设计", "智能可控", "低温干化", "余热", "压缩机")
        return (
            any(term in normalized for term in device_terms)
            and any(term in normalized for term in advantage_terms + ("技术", "技术原理", "技术创新"))
            and any(term in haystack for term in evidence_terms)
        )

    def _extract_direct_answer_terms(self, normalized: str) -> List[str]:
        split_terms = [
            token.strip()
            for token in re.split(
                r"[、，,：:\s和的在与及比如方面这家是什么有哪些了解介绍再查查一下搜一下看看（）()\-]+",
                normalized,
            )
            if len(token.strip()) >= 2
        ]
        query_tokens: List[str] = []
        compact = "".join(normalized.split())
        if len(compact) >= 2:
            for token in ("政策", "通知", "公告", "动态", "最新", "标准", "要求", "影响", "建议", "热泵", "吉康"):
                if token in compact:
                    query_tokens.append(token)
        terms: List[str] = []
        seen = set()
        for term in split_terms + query_tokens:
            value = term.strip()
            if not value or value in seen:
                continue
            terms.append(value)
            seen.add(value)
        return terms

    def _render_publish_plan_summary(self, *, plan, tasks, results) -> str:
        lines = [
            "已创建发布计划《{0}》。".format(plan.name),
            "共拆分 {0} 个计划任务。".format(len(tasks)),
        ]
        for task in tasks:
            lines.append(
                "- {0} | {1} | {2}".format(
                    task.scheduled_for.isoformat(),
                    task.content_type.value,
                    task.topic,
                )
            )
        if results:
            lines.append("")
            lines.append("本轮已触发并执行 {0} 个到点任务：".format(len(results)))
            for result in results:
                workflow_status = (
                    result.workflow_result.state.status.value
                    if result.workflow_result is not None
                    else "failed"
                )
                lines.append(
                    "- planned_task={0} | success={1} | workflow_status={2}".format(
                        result.planned_task_id,
                        str(result.success).lower(),
                        workflow_status,
                    )
                )
        else:
            lines.append("")
            lines.append("当前没有到点任务，计划已准备就绪。")
        return "\n".join(lines)

    def _workflow_topic_is_supported(self, topic: str) -> bool:
        normalized = str(topic).strip()
        if not normalized:
            return False
        supported_terms = (
            "吉康",
            "热泵",
            "低温除湿",
            "干化",
            "烘干",
            "除湿",
            "中药材",
            "粮食",
            "制冷剂",
            "政策",
            "标准",
            "通知",
            "指南",
            "论坛",
            "年会",
            "活动",
        )
        blocked_terms = ("药企", "制药", "医药", "生物医药")
        if any(term in normalized for term in blocked_terms) and not any(
            term in normalized for term in ("中药材", "热泵", "低温除湿", "干化")
        ):
            return False
        return any(term in normalized for term in supported_terms)
