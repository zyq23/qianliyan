"""Tests for the presentation pack CLI helpers."""

import json
from pathlib import Path

from app.presentation_pack_main import build_presentation_pack, render_presentation_pack_report


def test_build_presentation_pack_collects_latest_assets(tmp_path: Path) -> None:
    exports_dir = tmp_path / "exports"
    acceptance_dir = tmp_path / "acceptance"
    publish_dir = tmp_path / "publish_scheduler"
    exports_dir.mkdir(parents=True, exist_ok=True)
    acceptance_dir.mkdir(parents=True, exist_ok=True)
    publish_dir.mkdir(parents=True, exist_ok=True)

    (exports_dir / "20260511-120000-demo.json").write_text("{}", encoding="utf-8")
    (exports_dir / "20260511-120000-demo.display.html").write_text("<html></html>", encoding="utf-8")
    (acceptance_dir / "20260511-120000-real-llm-acceptance.json").write_text(
        json.dumps({"cases": []}, ensure_ascii=False),
        encoding="utf-8",
    )

    payload = build_presentation_pack(
        exports_dir=str(exports_dir),
        acceptance_dir=str(acceptance_dir),
        publish_store_dir=str(publish_dir),
    )

    assert payload["latest_assets"]["latest_package_json"].endswith("20260511-120000-demo.json")
    assert payload["latest_assets"]["latest_display_html"].endswith("20260511-120000-demo.display.html")
    assert payload["latest_assets"]["exports_index"].endswith("index.html")
    assert payload["latest_assets"]["acceptance_index"].endswith("acceptance_index.html")
    assert payload["screenshot_targets"]


def test_render_presentation_pack_report_contains_main_paths() -> None:
    report = render_presentation_pack_report(
        {
            "latest_assets": {
                "latest_package_json": "/tmp/demo.json",
                "latest_display_html": "/tmp/demo.display.html",
                "exports_index": "/tmp/index.html",
                "plan_index": "/tmp/plan_index.html",
                "latest_acceptance_json": "/tmp/acceptance.json",
                "acceptance_index": "/tmp/acceptance_index.html",
            },
            "recommended_demo_order": ["工作台", "结果页"],
            "screenshot_targets": [{"name": "result_page", "target": "/tmp/demo.display.html"}],
        }
    )

    assert "presentation_pack=READY" in report
    assert "latest_package_json=/tmp/demo.json" in report
    assert "- 工作台" in report
