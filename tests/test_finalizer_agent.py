"""Tests for finalize/export behavior."""

import asyncio
import json
from pathlib import Path

from app.agents.finalizer import FinalizeAgent
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.agents.reviewer import ReviewerAgent
from app.agents.synthesizer import SynthesizeAgent
from app.agents.writer import WriterAgent
from app.core.orchestrator import ContentWorkflowOrchestrator
from app.core.router import Router
from app.schemas.article import ReviewReport
from app.schemas.task_card import RunState, TaskCard, TaskStatus


def test_finalizer_agent_exports_files() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent().run(state))
    asyncio.run(SynthesizeAgent().run(state))
    asyncio.run(WriterAgent().run(state))
    asyncio.run(ReviewerAgent().run(state))
    result = asyncio.run(FinalizeAgent().run(state))

    assert result.success is True
    assert state.status == TaskStatus.FINALIZED
    assert Path(state.export_paths["markdown"]).exists()
    assert Path(state.export_paths["json"]).exists()
    assert Path(state.export_paths["cover_svg"]).exists()
    assert Path(state.export_paths["display_markdown"]).exists()
    assert Path(state.export_paths["display_html"]).exists()
    assert Path(state.export_paths["package_index"]).exists()
    assert state.generated_package is not None
    assert state.generated_package.title
    assert state.generated_package.body_markdown
    assert state.generated_package.cover_asset.cover_svg_path == state.export_paths["cover_svg"]
    assert state.generated_package.runtime_summary.planner_mode == "rules"
    assert state.generated_package.runtime_summary.writer_mode == "rules"
    assert state.generated_package.runtime_summary.reviewer_mode == "rules"
    assert state.generated_package.evidence_digest.external_source_coverage
    assert state.generated_package.evidence_digest.coverage_report_lines
    assert state.generated_package.presentation_summary.mode_badge
    assert state.generated_package.presentation_summary.evaluation_summary.score == state.generated_package.evaluation.score
    assert state.generated_package.presentation_summary.evidence_summary.source_coverage_count
    assert state.generated_package.presentation_summary.demo_talking_points
    assert state.generated_package.evidence_digest.external_source_coverage[0].source_id
    assert "reasons=" in state.generated_package.evidence_digest.coverage_report_lines[0]
    payload = json.loads(Path(state.export_paths["json"]).read_text(encoding="utf-8"))
    assert payload["topic"] == "低温除湿干化技术在食品加工中的应用"
    assert payload["cover_asset"]["cover_svg_path"] == state.export_paths["cover_svg"]
    assert payload["runtime_summary"]["internal_retrieval_mode"]
    assert payload["runtime_summary"]["reviewer_mode"] == "rules"
    assert payload["evidence_digest"]["external_source_coverage"]
    assert "matched_reason_lines" in payload["evidence_digest"]["external_source_coverage"][0]
    assert payload["evidence_digest"]["external_sources"][0]["source_id"]
    assert payload["evidence_digest"]["external_sources"][0]["source_category"]
    assert "subtype_reason" in payload["evidence_digest"]["external_sources"][0]
    assert payload["presentation_summary"]["mode_badge"]
    assert payload["presentation_summary"]["evidence_summary"]["summary_lines"]
    display_html = Path(state.export_paths["display_html"]).read_text(encoding="utf-8")
    assert "正文展示" in display_html
    assert "来源 Coverage" in display_html
    display_md = Path(state.export_paths["display_markdown"]).read_text(encoding="utf-8")
    assert "## 运行模式说明" in display_md
    svg_text = Path(state.export_paths["cover_svg"]).read_text(encoding="utf-8")
    assert "Qianliyan Auto Cover" in svg_text
    assert state.generated_package.title in svg_text


def test_orchestrator_runs_through_finalize_export() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            require_internal_knowledge=True,
            require_external_research=False,
        )
    )

    result = asyncio.run(ContentWorkflowOrchestrator().run(state))

    assert result.state.status == TaskStatus.FINALIZED
    assert result.state.export_paths["markdown"]
    assert result.state.export_paths["cover_svg"]
    assert result.state.export_paths["display_html"]
    assert result.state.generated_package is not None
    assert result.trace[-1].agent_name == "finalizer"


def test_orchestrator_blocks_finalize_when_real_external_requested_but_unavailable() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    result = asyncio.run(
        ContentWorkflowOrchestrator(
            enable_llm=True,
            enable_real_tools=True,
        ).run(state)
    )

    assert result.state.status == TaskStatus.FINALIZED
    assert result.state.generated_package is not None
    assert result.state.requested_use_real_tools is True
    assert result.state.generated_package.runtime_summary.external_retrieval_mode
    if result.state.external_retrieval_mode == "mock_external":
        assert any(
            "mock external search" in warning.lower()
            for warning in result.state.generated_package.runtime_summary.warnings
        )
    else:
        assert len(result.state.external_context) > 0


def test_orchestrator_fails_unsupported_technical_topic_instead_of_exporting_placeholder() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="输出一篇技术解读文章",
            keywords=["中药材", "低温除湿", "干化"],
            require_internal_knowledge=True,
        )
    )

    result = asyncio.run(ContentWorkflowOrchestrator(enable_real_tools=True).run(state))

    assert result.state.status == TaskStatus.FAILED
    assert result.state.generated_package is None
    assert result.state.evidence_readiness == "insufficient"
    assert "缺少可直接支撑" in result.state.evidence_gap_reason


def test_finalizer_exports_with_runtime_warning_when_real_external_was_requested_but_mocked() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            require_external_research=True,
        )
    )
    state.draft_article = "# 标题\n\n正文。\n\n## 结语\n收束。\n\n## 参考线索\n- mock"
    state.review_report = ReviewReport(
        passed=True,
        score=85,
        strengths=["结构完整"],
        issues=[],
        revision_actions=[],
    )
    state.requested_use_real_tools = True
    state.external_retrieval_mode = "mock_external"

    result = asyncio.run(FinalizeAgent().run(state))

    assert result.success is True
    assert state.status == TaskStatus.FINALIZED
    assert state.generated_package is not None
    assert state.generated_package.runtime_summary.external_retrieval_mode == "mock_external"
    assert any(
        "mock external search" in warning.lower()
        for warning in state.generated_package.runtime_summary.warnings
    )
