"""Tests for the FastAPI web app."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.agents.conversation import ConversationAgent
from app.config import Settings
from app.web_app import create_app


def _write_package_json(exports_dir: Path, *, package_id: str = "pkg-demo") -> Path:
    payload = {
        "package_id": package_id,
        "run_id": "run-001",
        "task_id": "task-001",
        "topic": "热泵政策解读",
        "channel": "wechat",
        "audience": "市场推广负责人",
        "title": "热泵政策解读：关键信号与落地建议",
        "body_markdown": "# 标题\n\n正文内容。",
        "body_plaintext_excerpt": "热泵政策解读摘要",
        "cover_asset": {
            "cover_svg_path": str(exports_dir / "demo.cover.svg"),
            "cover_title": "热泵政策解读：关键信号与落地建议",
            "visual_direction": "政务专业风",
            "palette": ["#17324D", "#3A6A8F", "#D7E2EC"],
            "layout_notes": ["policy", "heat pump"],
            "image_prompt": "demo prompt",
        },
        "evaluation": {
            "passed": True,
            "score": 92,
            "strengths": ["结构清晰"],
            "issues": [],
            "revision_actions": [],
        },
        "evidence_digest": {
            "internal_sources": [],
            "external_sources": [],
            "external_source_coverage": [],
            "coverage_report_lines": ["gov_cn_policy [policy] hit; matched_items=2"],
            "primary_citations": [],
            "source_coverage_count": 1,
        },
        "runtime_summary": {
            "planner_mode": "spark",
            "writer_mode": "spark",
            "reviewer_mode": "spark",
            "internal_retrieval_mode": "faiss",
            "external_retrieval_mode": "mock_external",
            "used_real_tools": True,
            "used_llm": True,
            "requested_use_real_tools": True,
            "requested_use_llm": True,
            "warnings": [],
        },
        "presentation_summary": {
            "mode_badge": "真实模式",
            "mode_explanation_lines": ["planner=spark"],
            "evaluation_summary": {
                "passed": True,
                "score": 92,
                "strengths": ["结构清晰"],
                "issues": [],
                "revision_actions": [],
            },
            "evidence_summary": {
                "internal_source_count": 1,
                "external_source_count": 1,
                "source_coverage_count": 1,
                "primary_citation_titles": [],
                "summary_lines": ["coverage=1"],
            },
            "coverage_highlights": [],
            "demo_talking_points": ["demo"],
        },
        "export_paths": {
            "json": str(exports_dir / "demo.json"),
            "markdown": str(exports_dir / "demo.md"),
            "cover_svg": str(exports_dir / "demo.cover.svg"),
            "display_html": str(exports_dir / "demo.display.html"),
            "display_markdown": str(exports_dir / "demo.display.md"),
        },
    }
    (exports_dir / "demo.md").write_text("# 标题\n\n正文内容。", encoding="utf-8")
    (exports_dir / "demo.cover.svg").write_text("<svg></svg>", encoding="utf-8")
    (exports_dir / "demo.display.html").write_text("<html>demo</html>", encoding="utf-8")
    (exports_dir / "demo.display.md").write_text("# demo", encoding="utf-8")
    path = exports_dir / "demo.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_results_endpoints_list_and_detail(tmp_path: Path) -> None:
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    _write_package_json(exports_dir)
    from app.web_app import create_app as create_configured_app

    configured = create_configured_app(Settings(EXPORTS_DIR=str(exports_dir)))
    configured_client = TestClient(configured)

    response = configured_client.get("/api/results")
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    assert items[0]["result_id"] == "pkg-demo"
    assert items[0]["runtime_summary"]["external_retrieval_mode"] == "mock_external"
    assert items[0]["has_warnings"] is True
    assert items[0]["trust_level"] == "low"
    assert any("mock_external" in item for item in items[0]["warning_reasons"])

    detail = configured_client.get("/api/results/pkg-demo")
    assert detail.status_code == 200
    assert detail.json()["title"] == "热泵政策解读：关键信号与落地建议"

    html = configured_client.get("/api/results/pkg-demo/html")
    assert html.status_code == 200
    assert "text/html" in html.headers["content-type"]

    artifact = configured_client.get("/api/results/pkg-demo/artifact?artifact=json")
    assert artifact.status_code == 200


def test_conversation_stream_returns_done_event() -> None:
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/api/conversation/stream",
        json={
            "message": "先看看内部知识库里有没有热泵标准解读案例",
            "use_spark": False,
            "use_real_tools": False,
        },
    )

    assert response.status_code == 200
    text = response.text
    assert "event: session_started" in text
    assert "event: route_decision" in text
    assert "event: direct_tool_started" in text
    assert "event: direct_tool_completed" in text
    assert "event: done" in text
    assert "response_text" in text


def test_conversation_stream_emits_workflow_events() -> None:
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/api/conversation/stream",
        json={
            "message": "帮我生成一篇热泵政策解读公众号文章",
            "use_spark": False,
            "use_real_tools": False,
        },
    )

    assert response.status_code == 200
    text = response.text
    assert "event: route_decision" in text
    assert "event: workflow_started" in text
    assert "event: workflow_completed" in text
    assert "event: runtime_risk" in text
    assert "event: done" in text


def test_plan_creation_endpoint_persists_plan(tmp_path: Path) -> None:
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    publish_dir = tmp_path / "publish_scheduler"
    app = create_app(
        Settings(
            EXPORTS_DIR=str(exports_dir),
            PUBLISH_STORE_DIR=str(publish_dir),
        )
    )
    client = TestClient(app)

    response = client.post(
        "/api/plans/from-conversation",
        json={
            "message": "下周一 09:00 发一篇热泵政策解读公众号文章",
            "use_spark": False,
            "use_real_tools": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["plan_detail"]["plan"]["name"]
    assert payload["session_summary"]["has_active_publish_plan"] is True
    assert publish_dir.exists()
    plans_response = client.get("/api/plans")
    assert plans_response.status_code == 200
    assert len(plans_response.json()["items"]) == 1


def test_conversation_stream_emits_publish_plan_updated(tmp_path: Path) -> None:
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    publish_dir = tmp_path / "publish_scheduler"
    app = create_app(
        Settings(
            EXPORTS_DIR=str(exports_dir),
            PUBLISH_STORE_DIR=str(publish_dir),
        )
    )
    client = TestClient(app)

    response = client.post(
        "/api/conversation/stream",
        json={
            "message": "下周一 09:00 发一篇热泵政策解读公众号文章",
            "use_spark": False,
            "use_real_tools": False,
        },
    )

    assert response.status_code == 200
    text = response.text
    assert "event: publish_plan_updated" in text
    assert "下周一" in text or "发布计划" in text


def test_conversation_stream_emits_error_event_on_agent_failure(monkeypatch) -> None:
    async def _boom(self, user_message, session_state=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(ConversationAgent, "run", _boom)
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/api/conversation/stream",
        json={
            "message": "测试异常路径",
            "use_spark": False,
            "use_real_tools": False,
        },
    )

    assert response.status_code == 200
    text = response.text
    assert "event: error" in text
    assert "boom" in text
    assert "event: done" in text
