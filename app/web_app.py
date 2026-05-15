"""FastAPI app for the frontend workbench."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import AsyncIterator, Dict

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse

from app.agents.conversation import ConversationAgent
from app.config import Settings, get_settings
from app.scheduler import PublishPlanStore, RunHistoryStore, SchedulerService
from app.web_runtime import (
    SessionRegistry,
    build_plan_status_summary,
    build_runtime_risk_summary,
    build_session_summary,
    get_plan_detail,
    get_result_detail,
    list_persisted_plans,
    list_recent_results,
)
from app.web_schemas import (
    ApiEvent,
    ConversationStreamRequest,
    ExecutePlanRequest,
    PlanFromConversationRequest,
    PlansListResponse,
    ResultsListResponse,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Qianliyan Web API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    session_registry = SessionRegistry()
    plan_store_dir = settings.publish_store_dir

    def _conversation_agent(*, use_spark: bool, use_real_tools: bool) -> ConversationAgent:
        return ConversationAgent(
            settings=settings,
            enable_llm=use_spark,
            enable_real_tools=use_real_tools,
            scheduler_service=SchedulerService(
                publish_plan_store=PublishPlanStore(plan_store_dir),
                run_history_store=RunHistoryStore(plan_store_dir),
            ),
        )

    def _latest_matching_task(record, results) -> list:
        if not results:
            return []
        matched = []
        for result in results:
            task = next(
                (
                    item
                    for item in record.tasks
                    if item.planned_task_id == result.planned_task_id
                ),
                None,
            )
            if task is not None:
                matched.append(task)
        return matched

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/conversation/stream")
    async def conversation_stream(payload: ConversationStreamRequest) -> StreamingResponse:
        async def event_stream() -> AsyncIterator[str]:
            agent = _conversation_agent(
                use_spark=payload.use_spark,
                use_real_tools=payload.use_real_tools,
            )
            existing_session = session_registry.get(payload.session_id)
            route_event: Dict[str, object] = {}
            session = None
            latest_package = None
            yield _sse(
                ApiEvent(
                    event="session_started",
                    data={
                        "session_id": payload.session_id or "",
                        "has_existing_session": existing_session is not None,
                        "use_spark": payload.use_spark,
                        "use_real_tools": payload.use_real_tools,
                    },
                )
            )
            try:
                session = await agent.run(payload.message, session_state=existing_session)
                session_registry.save(session)

                if session.route_decision is not None:
                    route_event = session.route_decision.model_dump(mode="json")
                    yield _sse(
                        ApiEvent(
                            event="route_decision",
                            data={"route_decision": route_event},
                        )
                    )
                    if session.route_decision.execution_mode.value == "direct_tool":
                        direct_tool_name = (
                            session.route_decision.direct_tool_params.tool_name
                            if session.route_decision.direct_tool_params is not None
                            else ""
                        )
                        yield _sse(
                            ApiEvent(
                                event="direct_tool_started",
                                data={
                                    "capability": session.route_decision.capability_name,
                                    "tool_name": direct_tool_name,
                                    "topic": (
                                        session.task_card.topic
                                        if session.task_card is not None
                                        else ""
                                    ),
                                },
                            )
                        )
                    if session.route_decision.execution_mode.value == "workflow":
                        yield _sse(
                            ApiEvent(
                                event="workflow_started",
                                data={
                                    "capability": session.route_decision.capability_name,
                                    "topic": (
                                        session.task_card.topic if session.task_card is not None else ""
                                    ),
                                },
                            )
                        )

                for note in session.messages:
                    yield _sse(ApiEvent(event="message_note", data={"message": note}))

                if (
                    session.route_decision is not None
                    and session.route_decision.execution_mode.value == "direct_tool"
                ):
                    yield _sse(
                        ApiEvent(
                            event="direct_tool_completed",
                            data={
                                "capability": session.route_decision.capability_name,
                                "tool_name": (
                                    session.route_decision.direct_tool_params.tool_name
                                    if session.route_decision.direct_tool_params is not None
                                    else ""
                                ),
                                "evidence_count": len(session.retrieved_evidence),
                            },
                        )
                    )

                if session.active_publish_plan is not None:
                    PublishPlanStore(plan_store_dir).save_plan(
                        session.active_publish_plan,
                        session.planned_tasks,
                        now=datetime.now().astimezone(),
                    )
                    yield _sse(
                        ApiEvent(
                            event="publish_plan_updated",
                            data={
                                "plan_id": session.active_publish_plan.plan_id,
                                "plan_name": session.active_publish_plan.name,
                                "planned_tasks": len(session.planned_tasks),
                            },
                        )
                    )

                workflow_state = session.workflow_state
                if workflow_state is not None:
                    yield _sse(
                        ApiEvent(
                            event="workflow_completed",
                            data={
                                "status": workflow_state.status.value,
                                "run_id": workflow_state.run_id,
                            },
                        )
                    )

                latest_package = (
                    workflow_state.generated_package if workflow_state is not None else None
                )
                if workflow_state is not None:
                    yield _sse(
                        ApiEvent(
                            event="runtime_risk",
                            data={
                                "runtime_risk_summary": build_runtime_risk_summary(
                                    package=latest_package,
                                    workflow_state=workflow_state,
                                )
                            },
                        )
                    )
                if latest_package is not None:
                    yield _sse(
                        ApiEvent(
                            event="result_ready",
                            data={
                                "result_id": latest_package.package_id,
                                "result_detail_url": "/results/{0}".format(latest_package.package_id),
                                "title": latest_package.title,
                                "score": latest_package.evaluation.score,
                                "passed": latest_package.evaluation.passed,
                            },
                        )
                    )
            except Exception as exc:
                yield _sse(
                    ApiEvent(
                        event="error",
                        data={
                            "message": str(exc),
                            "error_type": exc.__class__.__name__,
                        },
                    )
                )
            finally:
                if session is not None:
                    yield _sse(
                        ApiEvent(
                            event="done",
                            data={
                                "response_text": session.response_text,
                                "session_summary": build_session_summary(session).model_dump(mode="json"),
                                "latest_route_decision": route_event,
                                "result_id": (
                                    latest_package.package_id if latest_package is not None else ""
                                ),
                                "result_detail_url": (
                                    "/results/{0}".format(latest_package.package_id)
                                    if latest_package is not None
                                    else ""
                                ),
                            },
                        )
                    )
                else:
                    yield _sse(
                        ApiEvent(
                            event="done",
                            data={
                                "response_text": "",
                                "session_summary": None,
                                "latest_route_decision": route_event,
                                "result_id": "",
                                "result_detail_url": "",
                            },
                        )
                    )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/api/results", response_model=ResultsListResponse)
    async def results_list() -> ResultsListResponse:
        return ResultsListResponse(items=list_recent_results(settings))

    @app.get("/api/results/{result_id}")
    async def result_detail(result_id: str) -> JSONResponse:
        try:
            package, _ = get_result_detail(settings, result_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=package.model_dump(mode="json"))

    @app.get("/api/results/{result_id}/html")
    async def result_html(result_id: str, redirect: bool = Query(default=False)) -> Response:
        try:
            package, _ = get_result_detail(settings, result_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        html_path = package.export_paths.get("display_html", "")
        if not html_path or not Path(html_path).exists():
            raise HTTPException(status_code=404, detail="display_html artifact was not found.")
        if redirect:
            return RedirectResponse(url=html_path)
        return FileResponse(html_path, media_type="text/html")

    @app.get("/api/results/{result_id}/artifact")
    async def result_artifact(
        result_id: str,
        artifact: str = Query(pattern="^(markdown|json|cover_svg|display_html)$"),
    ) -> Response:
        try:
            package, _ = get_result_detail(settings, result_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        target = package.export_paths.get(artifact, "")
        if not target or not Path(target).exists():
            raise HTTPException(status_code=404, detail="artifact {0} was not found.".format(artifact))
        return FileResponse(target)

    @app.get("/api/plans", response_model=PlansListResponse)
    async def plans_list() -> PlansListResponse:
        return PlansListResponse(items=list_persisted_plans(plan_store_dir))

    @app.get("/api/plans/{plan_id}")
    async def plan_detail(plan_id: str) -> JSONResponse:
        try:
            detail = get_plan_detail(plan_store_dir, plan_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=detail.model_dump(mode="json"))

    @app.get("/api/plans/{plan_id}/status")
    async def plan_status(plan_id: str) -> JSONResponse:
        plan_store = PublishPlanStore(plan_store_dir)
        history_store = RunHistoryStore(plan_store_dir)
        record = plan_store.get_plan(plan_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Plan {0} was not found.".format(plan_id))
        latest_history = history_store.list_entries(plan_id=plan_id, limit=1)
        summary = build_plan_status_summary(record, latest_history[0] if latest_history else None)
        return JSONResponse(content=summary.model_dump(mode="json"))

    @app.post("/api/plans/from-conversation")
    async def create_plan_from_conversation(payload: PlanFromConversationRequest) -> JSONResponse:
        agent = _conversation_agent(
            use_spark=payload.use_spark,
            use_real_tools=payload.use_real_tools,
        )
        session = await agent.run(payload.message)
        session_registry.save(session)
        if session.active_publish_plan is None:
            raise HTTPException(status_code=400, detail="The message did not create a publish plan.")
        PublishPlanStore(plan_store_dir).save_plan(
            session.active_publish_plan,
            session.planned_tasks,
            now=datetime.now().astimezone(),
        )
        detail = get_plan_detail(plan_store_dir, session.active_publish_plan.plan_id)
        return JSONResponse(
            content={
                "session_summary": build_session_summary(session).model_dump(mode="json"),
                "plan_detail": detail.model_dump(mode="json"),
            }
        )

    @app.post("/api/plans/{plan_id}/execute")
    async def execute_plan(plan_id: str, payload: ExecutePlanRequest) -> JSONResponse:
        plan_store = PublishPlanStore(plan_store_dir)
        history_store = RunHistoryStore(plan_store_dir)
        record = plan_store.get_plan(plan_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Plan {0} was not found.".format(plan_id))

        scheduler = SchedulerService(
            orchestrator=_conversation_agent(
                use_spark=payload.use_spark,
                use_real_tools=payload.use_real_tools,
            ).orchestrator,
            publish_plan_store=plan_store,
            run_history_store=history_store,
        )
        now = (
            max(task.scheduled_for for task in record.tasks)
            if payload.force_all and record.tasks
            else __import__("datetime").datetime.now().astimezone()
        )
        results = await scheduler.run_due_tasks(record.tasks, now=now)
        record.updated_at = now
        plan_store.save_record(record)
        for task, result in zip(_latest_matching_task(record, results), results):
            history_store.append(
                scheduler._build_run_history_entry(task=task, result=result, finished_at=now)
            )
        detail = get_plan_detail(plan_store_dir, plan_id)
        return JSONResponse(
            content={
                "executed_count": len(results),
                "plan_detail": detail.model_dump(mode="json"),
            }
        )

    return app


def _sse(event: ApiEvent) -> str:
    return "event: {0}\ndata: {1}\n\n".format(
        event.event,
        json.dumps(event.data, ensure_ascii=False),
    )
