"""Tests for workflow CLI summary helpers."""

from app.main import (
    _collect_runtime_warnings,
    build_failure_summary,
    build_external_coverage_summary,
    build_presentation_summary,
)
from app.schemas.package import (
    CoverAssetPackage,
    EvidenceDigest,
    ExternalCoverageEntry,
    GeneratedArticlePackage,
    PresentationEvidenceSummary,
    PresentationSummary,
    RuntimeSummary,
)
from app.schemas.task_card import RunState, TaskCard


def test_build_external_coverage_summary_renders_demo_friendly_lines() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
        )
    )
    state.generated_package = GeneratedArticlePackage(
        run_id=state.run_id,
        task_id=state.task_card.task_id,
        topic=state.task_card.topic,
        channel=state.task_card.channel.value,
        audience=state.task_card.audience,
        title="测试标题",
        body_markdown="# 测试标题",
        body_plaintext_excerpt="测试摘要",
        cover_asset=CoverAssetPackage(
            cover_title="测试标题",
            visual_direction="稳重政务风",
            palette=["#000000"],
            layout_notes=[],
            image_prompt="prompt",
        ),
        evaluation={
            "passed": True,
            "score": 100,
            "strengths": [],
            "issues": [],
            "revision_actions": [],
        },
        evidence_digest=EvidenceDigest(
            external_source_coverage=[
                ExternalCoverageEntry(
                    source_id="gov_cn_policy",
                    source_name="中国政府网政策",
                    source_category="policy",
                    selected_domains=["gov.cn"],
                    coverage_hit=True,
                    matched_items=2,
                    matched_doc_subtypes=["policy.notice"],
                    matched_reason_lines=[
                        "关于推进热泵示范应用的通知 => policy.notice (title_notice_term=通知)"
                    ],
                )
            ],
            coverage_report_lines=[
                "gov_cn_policy [policy] hit; matched_items=2; subtypes=policy.notice; reasons=关于推进热泵示范应用的通知 => policy.notice (title_notice_term=通知); domains=gov.cn"
            ],
            source_coverage_count=1,
        ),
        runtime_summary=RuntimeSummary(),
        presentation_summary=PresentationSummary(
            mode_badge="真实模式",
            mode_explanation_lines=["planner=spark; writer=spark; reviewer=spark"],
            evidence_summary=PresentationEvidenceSummary(
                source_coverage_count=1,
            ),
        ),
        export_paths={"display_html": "/tmp/demo.html"},
    )

    rendered = build_external_coverage_summary(state)

    assert rendered.startswith("- gov_cn_policy [policy] hit;")
    assert "matched_items=2" in rendered
    assert "title_notice_term=通知" in rendered

    presentation = build_presentation_summary(state)
    assert "mode=真实模式" in presentation
    assert "covered_sources=1" in presentation
    assert "display_html=/tmp/demo.html" in presentation


def test_collect_runtime_warnings_includes_package_runtime_warnings() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
        ),
        runtime_warnings=["外部检索可能回退。"],
    )
    state.generated_package = GeneratedArticlePackage(
        run_id=state.run_id,
        task_id=state.task_card.task_id,
        topic=state.task_card.topic,
        channel=state.task_card.channel.value,
        audience=state.task_card.audience,
        title="测试标题",
        body_markdown="# 测试标题",
        body_plaintext_excerpt="测试摘要",
        cover_asset=CoverAssetPackage(
            cover_title="测试标题",
            visual_direction="稳重政务风",
            palette=["#000000"],
            layout_notes=[],
            image_prompt="prompt",
        ),
        evaluation={
            "passed": True,
            "score": 100,
            "strengths": [],
            "issues": [],
            "revision_actions": [],
        },
        evidence_digest=EvidenceDigest(),
        runtime_summary=RuntimeSummary(
            warnings=["Spark writing was requested, but the writer fell back to rules mode."]
        ),
        presentation_summary=PresentationSummary(mode_badge="部分降级"),
    )

    warnings = _collect_runtime_warnings(state)

    assert "外部检索可能回退。" in warnings
    assert any("writer fell back to rules mode" in item for item in warnings)


def test_collect_runtime_warnings_preserves_researcher_mock_fallbacks() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
        ),
        runtime_warnings=[
            "Real external retrieval was requested, but the run fell back to mock external search.",
            "Real internal retrieval was requested, but the run fell back to mock internal search.",
        ],
    )

    warnings = _collect_runtime_warnings(state)

    assert any("mock external search" in item for item in warnings)
    assert any("mock internal search" in item for item in warnings)


def test_build_failure_summary_prefers_evidence_gap_reason() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="输出一篇技术解读文章",
        ),
        errors=["placeholder"],
        evidence_gap_reason="当前知识库和外部保留证据中，缺少可直接支撑“中药材/药材加工”主题的技术主证据。",
    )

    rendered = build_failure_summary(state)

    assert "当前未生成可交付文章" in rendered
    assert "缺少可直接支撑" in rendered
