"""Tests for the demo smoke validation CLI helpers."""

from app.demo_smoke_main import render_demo_smoke_report, run_demo_smoke


def test_run_demo_smoke_covers_three_mainlines() -> None:
    payload = run_demo_smoke(use_spark=False, use_real_tools=False)

    assert payload["ok"] is True
    assert payload["checks"]["workflow_chain_ok"] is True
    assert payload["checks"]["plan_create_ok"] is True
    assert payload["checks"]["plan_status_ok"] is True
    assert payload["checks"]["plan_execute_ok"] is True
    assert payload["checks"]["ask_chain_ok"] is True
    assert payload["plan"]["plan_id"]
    assert int(payload["plan"]["executed_count"]) >= 1


def test_render_demo_smoke_report_contains_summary_lines() -> None:
    report = render_demo_smoke_report(
        {
            "ok": True,
            "requested_modes": {"use_spark": False, "use_real_tools": False},
            "checks": {
                "workflow_chain_ok": True,
                "plan_create_ok": True,
                "plan_status_ok": True,
                "plan_execute_ok": True,
                "ask_chain_ok": True,
            },
            "workflow": {
                "missing_events": [],
                "has_result_ready": True,
                "real_workflow_failed_honestly": False,
            },
            "plan": {
                "plan_id": "plan-demo",
                "task_count": 1,
                "executed_count": 1,
                "latest_result_title": "热泵政策解读：关键信号、现实影响与应对建议",
            },
            "ask": {"missing_events": []},
        }
    )

    assert "demo_smoke=PASS" in report
    assert "plan_id=plan-demo" in report
    assert "ask_chain_ok=True" in report
