"""Tests for package demo rendering entrypoints."""

import json
from datetime import datetime
from pathlib import Path

from app.presentation.indexes import (
    render_acceptance_index,
    render_exports_index,
    render_package_artifacts,
    render_plan_index,
)
from app.scheduler.store import PublishPlanStore, RunHistoryEntry, RunHistoryStore
from app.schemas.package import (
    CoverAssetPackage,
    EvidenceDigest,
    GeneratedArticlePackage,
    PresentationEvidenceSummary,
    PresentationSummary,
    RuntimeSummary,
)
from app.schemas.publish_plan import (
    ContentTaskType,
    ContentChannel,
    PlannedTask,
    PlannedTaskStatus,
    PublishPlan,
    PublishPlanItem,
)
from app.schemas.task_card import TaskCard


def _package(tmp_path: Path) -> GeneratedArticlePackage:
    cover_path = tmp_path / "demo.cover.svg"
    cover_path.write_text("<svg></svg>", encoding="utf-8")
    return GeneratedArticlePackage(
        run_id="run-1",
        task_id="task-1",
        topic="热泵行业政策动态",
        channel="wechat",
        audience="市场推广负责人",
        title="测试标题",
        body_markdown="# 测试标题\n\n正文内容。",
        body_plaintext_excerpt="正文内容。",
        cover_asset=CoverAssetPackage(
            cover_svg_path=str(cover_path),
            cover_title="测试标题",
            visual_direction="稳重政务风",
            palette=["#0F2747", "#1E4E8C", "#DCE8F7"],
            layout_notes=["主标题清晰"],
            image_prompt="prompt",
        ),
        evaluation={
            "passed": True,
            "score": 88,
            "strengths": ["结构清晰"],
            "issues": [],
            "revision_actions": ["补一条行业数据"],
        },
        evidence_digest=EvidenceDigest(source_coverage_count=3),
        runtime_summary=RuntimeSummary(planner_mode="spark", writer_mode="spark", reviewer_mode="spark"),
        presentation_summary=PresentationSummary(
            mode_badge="真实模式",
            mode_explanation_lines=["planner=spark; writer=spark; reviewer=spark"],
            evidence_summary=PresentationEvidenceSummary(
                internal_source_count=2,
                external_source_count=3,
                source_coverage_count=3,
                summary_lines=["内部证据 2 条，外部证据 3 条，coverage 命中来源 3 个。"],
            ),
            demo_talking_points=["本次已导出答辩展示页。"],
        ),
        export_paths={
            "json": str(tmp_path / "demo.json"),
            "display_markdown": str(tmp_path / "demo.display.md"),
            "display_html": str(tmp_path / "demo.display.html"),
            "cover_svg": str(cover_path),
        },
    )


def test_render_package_artifacts_writes_display_files(tmp_path: Path) -> None:
    package = _package(tmp_path)
    package_path = Path(package.export_paths["json"])
    package_path.write_text(package.model_dump_json(indent=2), encoding="utf-8")

    payload = render_package_artifacts(str(package_path))

    assert Path(payload["display_markdown"]).exists()
    assert Path(payload["display_html"]).exists()
    assert Path(payload["package_index"]).exists()
    assert "正文展示" in Path(payload["display_html"]).read_text(encoding="utf-8")


def test_render_exports_index_lists_package_cards(tmp_path: Path) -> None:
    package = _package(tmp_path)
    Path(package.export_paths["json"]).write_text(package.model_dump_json(indent=2), encoding="utf-8")
    Path(package.export_paths["display_html"]).write_text("<html></html>", encoding="utf-8")

    index_path = render_exports_index(str(tmp_path))

    rendered = Path(index_path).read_text(encoding="utf-8")
    assert "文章包展示索引" in rendered
    assert "测试标题" in rendered


def test_render_acceptance_index_links_to_display_pages(tmp_path: Path) -> None:
    display_html = tmp_path / "demo.display.html"
    display_html.write_text("<html></html>", encoding="utf-8")
    payload = {
        "generated_at": "2026-05-07T12:00:00",
        "cases": [
            {
                "slug": "policy-trend",
                "topic": "热泵行业政策动态",
                "runtime_summary": {
                    "planner_mode": "spark",
                    "writer_mode": "spark",
                    "reviewer_mode": "spark",
                },
                "review_report": {"passed": True, "score": 86},
                "acceptance_failures": [],
                "generated_package": {
                    "presentation_summary": {
                        "mode_badge": "真实模式",
                        "evidence_summary": {"source_coverage_count": 3},
                    }
                },
                "export_paths": {"display_html": str(display_html)},
            }
        ],
    }
    acceptance_json = tmp_path / "acceptance.json"
    acceptance_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    output_path = render_acceptance_index(str(acceptance_json))

    rendered = Path(output_path).read_text(encoding="utf-8")
    assert "三题验收展示索引" in rendered
    assert "热泵行业政策动态" in rendered


def test_render_plan_index_uses_latest_display_html(tmp_path: Path) -> None:
    plan_store = PublishPlanStore(tmp_path)
    history_store = RunHistoryStore(tmp_path)
    plan = PublishPlan(
        name="测试计划",
        audience="行业从业者",
        goal="执行公众号发布计划并自动生成市场推广内容",
        items=[
            PublishPlanItem(
                topic="政策解读任务",
                scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
                content_type=ContentTaskType.POLICY,
            )
        ],
    )
    task = PlannedTask(
        topic="政策解读任务",
        scheduled_for=datetime.fromisoformat("2026-04-23T09:00:00+08:00"),
        plan_id=plan.plan_id,
        plan_name=plan.name,
        sequence=1,
        content_type=ContentTaskType.POLICY,
        status=PlannedTaskStatus.COMPLETED,
        task_card=TaskCard(
            topic="政策解读任务",
            audience=plan.audience,
            goal=plan.goal,
            channel=ContentChannel.WECHAT,
        ),
    )
    plan_store.save_plan(plan, [task])
    history_store.append(
        RunHistoryEntry(
            plan_id=plan.plan_id,
            plan_name=plan.name,
            planned_task_id=task.planned_task_id,
            topic=task.topic,
            scheduled_for=task.scheduled_for,
            triggered_at=task.scheduled_for,
            finished_at=task.scheduled_for,
            success=True,
            workflow_status="finalized",
            result_title="测试标题",
            export_paths={"display_html": str(tmp_path / "demo.display.html")},
        )
    )

    output_path = render_plan_index(str(tmp_path))

    rendered = Path(output_path).read_text(encoding="utf-8")
    assert "计划状态展示索引" in rendered
    assert "测试计划" in rendered
