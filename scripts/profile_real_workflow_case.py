"""Profile one real workflow case step by step."""

from __future__ import annotations

import argparse
import asyncio
import time

from app.agents.finalizer import FinalizeAgent
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.agents.reviewer import ReviewerAgent
from app.agents.synthesizer import SynthesizeAgent
from app.agents.writer import WriterAgent
from app.config import get_settings
from app.core.router import Router
from app.llm.spark_client import SparkLLMClient
from app.schemas.task_card import RunState, TaskCard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile one real workflow run.")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--audience", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--keywords", nargs="*", default=[])
    parser.add_argument("--require-internal", action="store_true")
    parser.add_argument("--require-external", action="store_true")
    return parser


async def timed_step(name: str, coro):
    started = time.perf_counter()
    result = await coro
    elapsed = time.perf_counter() - started
    print("step={0}; elapsed_seconds={1:.2f}".format(name, elapsed), flush=True)
    return result


async def main_async(args: argparse.Namespace) -> None:
    settings = get_settings()
    llm_client = SparkLLMClient(settings)
    state = RunState(
        task_card=TaskCard(
            topic=args.topic,
            audience=args.audience,
            goal=args.goal,
            keywords=args.keywords,
            require_internal_knowledge=args.require_internal,
            require_external_research=args.require_external,
        )
    )
    state.requested_use_llm = True
    state.requested_use_real_tools = True

    router = Router()
    planner = PlannerAgent(llm_client=llm_client)
    researcher = ResearcherAgent(settings=settings, enable_real_tools=True)
    synthesizer = SynthesizeAgent()
    writer = WriterAgent(llm_client=llm_client)
    reviewer = ReviewerAgent(llm_client=llm_client)
    finalizer = FinalizeAgent(settings=settings)

    started = time.perf_counter()
    router.route(state)
    print("step=router; elapsed_seconds=0.00", flush=True)
    await timed_step("planner", planner.run(state))
    await timed_step("researcher", researcher.run(state))
    await timed_step("synthesizer", synthesizer.run(state))
    await timed_step("writer", writer.run(state))
    review_result = await timed_step("reviewer", reviewer.run(state))
    max_review_loops = 1
    while review_result.next_node == "writer" and state.iteration_count <= max_review_loops:
        await timed_step("writer_rewrite", writer.run(state))
        review_result = await timed_step("reviewer_rerun", reviewer.run(state))
    if state.review_report is not None and state.review_report.passed:
        await timed_step("finalizer", finalizer.run(state))
    total = time.perf_counter() - started
    print(
        "summary: planner={0}; writer={1}; reviewer={2}; used_llm={3}; used_real_tools={4}; total_seconds={5:.2f}".format(
            state.planner_mode or "rules",
            state.writer_mode or "rules",
            state.reviewer_mode or "rules",
            str(state.used_llm).lower(),
            str(state.used_real_tools).lower(),
            total,
        ),
        flush=True,
    )
    if state.review_report is not None:
        print(
            "review: passed={0}; score={1}".format(
                state.review_report.passed,
                state.review_report.score,
            ),
            flush=True,
        )
        if state.review_report.issues:
            print(
                "review_issues={0}".format(" | ".join(state.review_report.issues[:5])),
                flush=True,
            )
    if state.draft_article:
        print("draft_excerpt_start", flush=True)
        print(state.draft_article[:1500], flush=True)
        print("draft_excerpt_end", flush=True)
    if state.export_paths:
        print("export_json={0}".format(state.export_paths.get("json", "")), flush=True)


def main() -> None:
    args = build_parser().parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
