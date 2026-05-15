"""Workflow orchestrator for the content generation pipeline."""

from typing import List, Optional

from pydantic import BaseModel, Field

from app.agents.base import AgentResult
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.agents.finalizer import FinalizeAgent
from app.agents.reviewer import ReviewerAgent
from app.agents.synthesizer import SynthesizeAgent
from app.agents.writer import WriterAgent
from app.capabilities import CapabilityRegistry, build_builtin_capability_registry
from app.config import Settings, get_settings
from app.core.router import Router
from app.llm.base import BaseLLMClient
from app.llm.spark_client import SparkLLMClient
from app.schemas.task_card import RunState, TaskStatus


class WorkflowExecutionResult(BaseModel):
    """Final workflow state plus intermediate execution trace."""

    state: RunState = Field(..., description="Final workflow state.")
    trace: List[AgentResult] = Field(
        default_factory=list, description="Ordered node execution results."
    )


class ContentWorkflowOrchestrator:
    """Coordinate the full multi-agent workflow."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm_client: Optional[BaseLLMClient] = None,
        enable_llm: bool = False,
        enable_real_tools: bool = False,
        max_review_loops: int = 1,
    ) -> None:
        self.settings = settings or get_settings()
        self.enable_llm_requested = enable_llm or llm_client is not None
        self.enable_real_tools_requested = enable_real_tools
        self.llm_client = llm_client or self._build_llm_client(
            self.settings, enable_llm=self.enable_llm_requested
        )
        self.max_review_loops = max_review_loops
        self.capability_registry: CapabilityRegistry = build_builtin_capability_registry()

        self.router = Router()
        self.planner = PlannerAgent(llm_client=self.llm_client)
        self.researcher = ResearcherAgent(
            settings=self.settings, enable_real_tools=enable_real_tools
        )
        self.synthesizer = SynthesizeAgent()
        self.writer = WriterAgent(llm_client=self.llm_client, settings=self.settings)
        self.reviewer = ReviewerAgent(llm_client=self.llm_client)
        self.finalizer = FinalizeAgent(settings=self.settings)

    async def run(self, state: RunState) -> WorkflowExecutionResult:
        trace: List[AgentResult] = []
        state.requested_use_llm = self.enable_llm_requested
        state.requested_use_real_tools = self.enable_real_tools_requested
        state.runtime_warnings = []
        if self.enable_llm_requested and self.llm_client is None:
            state.runtime_warnings.append(
                "Requested Spark content generation mode, but credentials or runtime are unavailable; planner/writer/reviewer may fall back to rules mode."
            )
        if self.enable_real_tools_requested and not self.settings.tavily_api_key:
            state.runtime_warnings.append(
                "Requested real external tools, but TAVILY_API_KEY is missing; external search may fall back to mock mode."
            )

        self.router.route(state)
        trace.append(
            AgentResult(
                agent_name="router",
                success=True,
                updated_fields=["route_decision", "status", "current_node"],
                messages=["Routing completed."],
                next_node="planner",
            )
        )

        try:
            trace.append(await self.planner.run(state))
            trace.append(await self.researcher.run(state))
            trace.append(await self.synthesizer.run(state))
            trace.append(await self.writer.run(state))
            review_result = await self.reviewer.run(state)
            trace.append(review_result)

            while review_result.next_node == "writer" and state.iteration_count <= self.max_review_loops:
                trace.append(await self.writer.run(state))
                review_result = await self.reviewer.run(state)
                trace.append(review_result)

            if review_result.next_node == "finalize":
                try:
                    trace.append(await self.finalizer.run(state))
                except Exception as exc:
                    state.errors.append(str(exc))
                    state.runtime_warnings.append(str(exc))
                    state.advance(next_node="finalizer", status=TaskStatus.FAILED)
                    trace.append(
                        AgentResult(
                            agent_name="finalizer",
                            success=False,
                            updated_fields=["errors", "runtime_warnings", "status", "current_node"],
                            messages=[str(exc)],
                            next_node=None,
                        )
                    )
            elif state.review_report is not None and not state.review_report.passed:
                failure_message = (
                    state.evidence_gap_reason
                    or "Review did not pass and the workflow has exhausted its rewrite budget."
                )
                state.errors.append(failure_message)
                state.runtime_warnings.append(failure_message)
                state.advance(next_node="reviewer", status=TaskStatus.FAILED)
                trace.append(
                    AgentResult(
                        agent_name="reviewer",
                        success=False,
                        updated_fields=[
                            "errors",
                            "runtime_warnings",
                            "status",
                            "current_node",
                        ],
                        messages=[failure_message],
                        next_node=None,
                    )
                )
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            state.errors.append(message)
            state.runtime_warnings.append(message)
            state.advance(next_node=state.current_node or "workflow", status=TaskStatus.FAILED)
            trace.append(
                AgentResult(
                    agent_name=state.current_node or "workflow",
                    success=False,
                    updated_fields=["errors", "runtime_warnings", "status", "current_node"],
                    messages=[message],
                    next_node=None,
                )
            )

        return WorkflowExecutionResult(state=state, trace=trace)

    def _build_llm_client(
        self, settings: Settings, enable_llm: bool = False
    ) -> Optional[BaseLLMClient]:
        # Spark must stay opt-in in local/server workflows because this project
        # often keeps real credentials in .env for later phases.
        if enable_llm and settings.spark_enabled:
            return SparkLLMClient(settings)
        return None
