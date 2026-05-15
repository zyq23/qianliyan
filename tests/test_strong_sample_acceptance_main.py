"""Tests for the strong-sample acceptance CLI helpers."""

import json
from pathlib import Path

from app.strong_sample_acceptance_main import (
    render_acceptance_report,
    run_strong_sample_acceptance,
)


def test_run_strong_sample_acceptance_outputs_cases_and_index(tmp_path: Path) -> None:
    payload = run_strong_sample_acceptance(
        case_names=["policy"],
        use_spark=False,
        use_real_tools=False,
        acceptance_dir=str(tmp_path),
    )

    assert payload["cases"]
    case = payload["cases"][0]
    assert case["case_name"] == "policy"
    assert "route_decision" in case
    assert "retrieval_summary" in case
    assert "section_evidence_mapping" in case
    assert "review_report" in case
    assert "export_paths" in case
    assert Path(payload["output_path"]).exists()
    assert Path(payload["acceptance_index"]).exists()

    persisted = json.loads(Path(payload["output_path"]).read_text(encoding="utf-8"))
    assert persisted["cases"][0]["topic"] == case["topic"]


def test_render_acceptance_report_contains_case_summary() -> None:
    report = render_acceptance_report(
        {
            "requested_modes": {"use_spark": False, "use_real_tools": False},
            "output_path": "/tmp/acceptance.json",
            "acceptance_index": "/tmp/acceptance_index.html",
            "cases": [
                {
                    "case_name": "technical",
                    "topic": "低温除湿干化技术在食品加工中的应用",
                    "status": "finalized",
                    "review_report": {"passed": True, "score": 88},
                    "retrieval_summary": {"external_count": 1, "source_coverage_count": 2},
                    "acceptance_failures": [],
                    "section_evidence_mapping": [
                        {
                            "heading": "技术原理与参数边界",
                            "evidence_count": 1,
                            "primary_evidence": {
                                "title": "技术创新-广东吉康",
                                "source_id": "gdjikang_technical",
                                "doc_subtype": "internal.technical",
                            },
                        }
                    ],
                }
            ],
        }
    )

    assert "strong_sample_acceptance=PASS" in report
    assert "[technical] 低温除湿干化技术在食品加工中的应用" in report
    assert "section=技术原理与参数边界" in report
