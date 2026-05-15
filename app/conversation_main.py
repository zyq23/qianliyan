"""CLI entry point for the conversation-style capability router."""

import argparse
import asyncio
import json
from typing import Callable, Optional

from app.agents.conversation import ConversationAgent
from app.schemas.conversation import SessionState


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the qianliyan conversation entry.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--message", help="Natural-language user request.")
    mode_group.add_argument(
        "--session",
        action="store_true",
        help="Start an interactive multi-turn session CLI.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full session state as JSON.",
    )
    parser.add_argument(
        "--use-spark",
        action="store_true",
        help="Explicitly enable Spark-driven planner/writer inside workflow mode.",
    )
    parser.add_argument(
        "--use-real-tools",
        action="store_true",
        help="Explicitly enable real retrieval tools when available.",
    )
    parser.add_argument(
        "--route-view",
        choices=["concise", "detailed"],
        default="concise",
        help="How much route-decision detail to display in CLI output.",
    )
    return parser


async def _run(args: argparse.Namespace) -> None:
    agent = ConversationAgent(
        enable_llm=args.use_spark,
        enable_real_tools=args.use_real_tools,
    )

    if args.session:
        await _run_session_loop(
            agent=agent,
            json_mode=args.json,
            route_view=args.route_view,
        )
        return

    assert args.message is not None
    session = await agent.run(args.message)

    if args.json:
        print(json.dumps(session.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return

    _print_single_turn(session, route_view=args.route_view)


async def _run_session_loop(
    agent: ConversationAgent,
    *,
    json_mode: bool = False,
    route_view: str = "concise",
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> Optional[SessionState]:
    output_func("Session CLI started. Enter `exit` or `quit` to stop. Use `:help` for commands.")
    session_state: Optional[SessionState] = None
    turn_index = 0
    current_route_view = route_view

    while True:
        try:
            user_message = input_func("user> ").strip()
        except EOFError:
            output_func("Session CLI ended.")
            return session_state

        if not user_message:
            continue
        if user_message.lower() in {"exit", "quit"}:
            output_func("Session CLI ended.")
            return session_state
        if user_message.startswith(":"):
            current_route_view, session_state = await _handle_session_command(
                agent=agent,
                command=user_message,
                session_state=session_state,
                route_view=current_route_view,
                json_mode=json_mode,
                output_func=output_func,
            )
            continue

        turn_index += 1
        session_state = await agent.run(user_message, session_state=session_state)
        _print_session_turn(
            session_state=session_state,
            turn_index=turn_index,
            json_mode=json_mode,
            route_view=current_route_view,
            output_func=output_func,
        )


def _print_single_turn(session: SessionState, *, route_view: str = "concise") -> None:
    if session.route_decision is not None:
        if route_view == "detailed":
            print(
                "mode={0}; capability={1}".format(
                    session.route_decision.execution_mode.value,
                    session.route_decision.capability_name,
                )
            )
            print(session.route_decision.reason)
        else:
            print(_build_concise_route_summary(session))
        print("")
    print(session.response_text)
    runtime_summary = _build_workflow_runtime_summary(session)
    if runtime_summary:
        print(runtime_summary)


async def _handle_session_command(
    agent: ConversationAgent,
    *,
    command: str,
    session_state: Optional[SessionState],
    route_view: str,
    json_mode: bool,
    output_func: Callable[[str], None],
) -> tuple[str, Optional[SessionState]]:
    normalized = command.strip().lower()
    if normalized == ":help":
        output_func(_build_session_help_text())
        return route_view, session_state
    if normalized.startswith(":view"):
        target_view = _parse_view_command(normalized)
        if target_view is None:
            output_func("Usage: :view concise|detailed")
            return route_view, session_state
        output_func("route_view={0}".format(target_view))
        return target_view, session_state
    if normalized == ":route":
        if session_state is None or session_state.route_decision is None:
            output_func("No route_decision is available yet.")
            return route_view, session_state
        if json_mode or route_view == "detailed":
            output_func("route_decision=")
            output_func(
                json.dumps(
                    session_state.route_decision.model_dump(mode="json"),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return route_view, session_state
        output_func(_build_concise_route_summary(session_state))
        return route_view, session_state
    if normalized == ":state":
        if session_state is None:
            output_func("No session state is available yet.")
            return route_view, session_state
        output_func(_build_session_state_summary(session_state))
        return route_view, session_state
    if normalized == ":plan":
        if session_state is None:
            output_func("No session state is available yet.")
            return route_view, session_state
        if json_mode and session_state.active_publish_plan is not None:
            output_func("publish_plan=")
            output_func(
                json.dumps(
                    {
                        "plan": session_state.active_publish_plan.model_dump(mode="json"),
                        "planned_tasks": [
                            item.model_dump(mode="json") for item in session_state.planned_tasks
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return route_view, session_state
        output_func(agent.describe_active_publish_plan(session_state))
        return route_view, session_state
    if normalized.startswith(":runplan"):
        if session_state is None or session_state.active_publish_plan is None:
            output_func("No publish plan is ready to execute.")
            return route_view, session_state
        parts = normalized.split()
        force_all = len(parts) == 2 and parts[1] == "all"
        if len(parts) > 2 or (len(parts) == 2 and parts[1] != "all"):
            output_func("Usage: :runplan [all]")
            return route_view, session_state
        session_state = await agent.execute_active_publish_plan(
            session_state,
            force_all=force_all,
        )
        output_func(session_state.response_text)
        return route_view, session_state
    output_func("Unknown command: {0}. Use `:help`.".format(command))
    return route_view, session_state


def _parse_view_command(command: str) -> Optional[str]:
    parts = command.split()
    if len(parts) != 2 or parts[1] not in {"concise", "detailed"}:
        return None
    return parts[1]


def _print_session_turn(
    *,
    session_state: SessionState,
    turn_index: int,
    json_mode: bool,
    route_view: str,
    output_func: Callable[[str], None],
) -> None:
    output_func("turn={0}".format(turn_index))
    if json_mode:
        output_func(json.dumps(session_state.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return

    if route_view == "detailed":
        route_decision = (
            session_state.route_decision.model_dump(mode="json")
            if session_state.route_decision is not None
            else {}
        )
        output_func("route_decision=")
        output_func(json.dumps(route_decision, ensure_ascii=False, indent=2))
    else:
        output_func(_build_concise_route_summary(session_state))
    output_func("response=")
    output_func(session_state.response_text)
    runtime_summary = _build_workflow_runtime_summary(session_state)
    if runtime_summary:
        output_func(runtime_summary)


def _build_concise_route_summary(session_state: SessionState) -> str:
    route = session_state.route_decision
    if route is None:
        return "mode=unknown; capability=unknown"

    parts = [
        "mode={0}".format(route.execution_mode.value),
        "capability={0}".format(route.capability_name),
    ]
    if route.execution_mode.value == "direct_tool" and route.direct_tool_params is not None:
        parts.append("topic={0}".format(route.direct_tool_params.task_card.topic))
        parts.append("tool={0}".format(route.direct_tool_params.tool_name))
        parts.append("queries={0}".format(len(route.direct_tool_params.queries)))
    elif route.workflow_task_card is not None:
        parts.append("topic={0}".format(route.workflow_task_card.topic))
        parts.append("goal={0}".format(route.workflow_task_card.goal))
    return "; ".join(parts)


def _build_session_state_summary(session_state: SessionState) -> str:
    task_topic = session_state.task_card.topic if session_state.task_card is not None else ""
    workflow_status = (
        session_state.workflow_state.status.value
        if session_state.workflow_state is not None
        else ""
    )
    return "\n".join(
        [
            "session_id={0}".format(session_state.session_id),
            "turns={0}".format(len(session_state.turns)),
            "latest_user_message={0}".format(session_state.latest_user_message or ""),
            "task_topic={0}".format(task_topic),
            "publish_plan={0}".format(
                session_state.active_publish_plan.name
                if session_state.active_publish_plan is not None
                else ""
            ),
            "planned_tasks={0}".format(len(session_state.planned_tasks)),
            "evidence_count={0}".format(len(session_state.retrieved_evidence)),
            "workflow_status={0}".format(workflow_status),
        ]
    )


def _build_workflow_runtime_summary(session_state: SessionState) -> str:
    workflow_state = session_state.workflow_state
    if workflow_state is None:
        return ""

    lines = [
        "runtime: planner={0}; writer={1}; reviewer={2}; internal={3}; external={4}; used_llm={5}; used_real_tools={6}".format(
            workflow_state.planner_mode or "rules",
            workflow_state.writer_mode or "rules",
            workflow_state.reviewer_mode or "rules",
            workflow_state.internal_retrieval_mode or "none",
            workflow_state.external_retrieval_mode or "none",
            str(workflow_state.used_llm).lower(),
            str(workflow_state.used_real_tools).lower(),
        )
    ]
    for warning in _collect_runtime_warnings(workflow_state):
        lines.append("warning: {0}".format(warning))
    if workflow_state.generated_package is not None:
        summary = workflow_state.generated_package.presentation_summary
        lines.append(
            "presentation: mode={0}; score={1}; covered_sources={2}; display_html={3}".format(
                summary.mode_badge,
                workflow_state.generated_package.evaluation.score,
                summary.evidence_summary.source_coverage_count,
                workflow_state.generated_package.export_paths.get("display_html", ""),
            )
        )
        lines.append(
            "exports: markdown={0}; json={1}; cover_svg={2}; display_markdown={3}; display_html={4}".format(
                workflow_state.export_paths.get("markdown", ""),
                workflow_state.export_paths.get("json", ""),
                workflow_state.export_paths.get("cover_svg", ""),
                workflow_state.export_paths.get("display_markdown", ""),
                workflow_state.export_paths.get("display_html", ""),
            )
        )
        coverage_lines = workflow_state.generated_package.evidence_digest.coverage_report_lines
        if coverage_lines:
            lines.append("external_coverage:")
            lines.extend("- {0}".format(line) for line in coverage_lines)
    return "\n".join(lines)


def _build_session_help_text() -> str:
    return "\n".join(
        [
            "Session commands:",
            ":help  show available session commands",
            ":route show the latest route decision",
            ":state show the current session summary",
            ":plan  show the current publish plan",
            ":runplan [all] execute due tasks in the current publish plan",
            ":view  switch route display: concise|detailed",
            "exit   quit the session CLI",
        ]
    )


def _collect_runtime_warnings(workflow_state) -> list[str]:
    warnings = list(workflow_state.runtime_warnings)
    if workflow_state.generated_package is not None:
        warnings.extend(workflow_state.generated_package.runtime_summary.warnings)
    return list(dict.fromkeys(warnings))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
