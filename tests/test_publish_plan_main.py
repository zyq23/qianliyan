"""Tests for the publish-plan CLI entry helpers."""

import asyncio
import json
from pathlib import Path

from app.publish_plan_main import _run, build_parser


def test_publish_plan_main_parser_accepts_message_mode() -> None:
    args = build_parser().parse_args(["--message", "帮我做一个发布计划"])

    assert args.message == "帮我做一个发布计划"
    assert args.prepare_only is False


def test_publish_plan_main_renders_prepare_summary() -> None:
    outputs = []
    args = build_parser().parse_args(
        [
            "--message",
            "下周一 09:00 发一篇热泵政策解读公众号文章；下周三 10:30 做一期低温除湿干化技术方案文章",
            "--prepare-only",
            "--now",
            "2026-04-23T08:00:00+08:00",
        ]
    )

    asyncio.run(_run(args, output_func=outputs.append))

    rendered = "\n".join(outputs)
    assert "计划《" in rendered
    assert "共拆分 2 个任务" in rendered
    assert "当前准备就绪的到点任务数: 0" in rendered


def test_publish_plan_main_supports_inline_json_mode() -> None:
    outputs = []
    args = build_parser().parse_args(
        [
            "--plan-json",
            json.dumps(
                {
                    "name": "测试计划",
                    "audience": "行业从业者",
                    "goal": "执行公众号发布计划并自动生成市场推广内容",
                    "items": [
                        {
                            "topic": "政策解读任务",
                            "scheduled_for": "2026-04-23T09:00:00+08:00",
                            "content_type": "policy",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            "--prepare-only",
            "--json",
            "--now",
            "2026-04-23T08:00:00+08:00",
        ]
    )

    asyncio.run(_run(args, output_func=outputs.append))

    payload = json.loads(outputs[0])
    assert payload["plan"]["name"] == "测试计划"
    assert payload["planned_tasks"][0]["content_type"] == "policy"


def test_publish_plan_main_can_persist_and_list_plans(tmp_path: Path) -> None:
    persist_outputs = []
    persist_args = build_parser().parse_args(
        [
            "--message",
            "今天发一篇热泵行业政策动态公众号文章",
            "--prepare-only",
            "--persist-plan",
            "--store-dir",
            str(tmp_path),
            "--json",
            "--now",
            "2026-04-23T08:00:00+08:00",
        ]
    )

    asyncio.run(_run(persist_args, output_func=persist_outputs.append))

    payload = json.loads(persist_outputs[0])
    assert payload["plan"]["name"]
    assert payload["planned_tasks"]

    list_outputs = []
    list_args = build_parser().parse_args(
        [
            "--list-plans",
            "--store-dir",
            str(tmp_path),
            "--json",
        ]
    )

    asyncio.run(_run(list_args, output_func=list_outputs.append))

    listed = json.loads(list_outputs[0])
    assert listed["summary"]["plan_count"] == 1
    assert listed["plan_index_path"]
    assert len(listed["plans"]) == 1
    assert listed["plans"][0]["task_summary"]["planned"] == 1
    assert listed["plans"][0]["tasks"][0]["topic"] == payload["planned_tasks"][0]["topic"]


def test_publish_plan_main_list_plans_skips_invalid_store_files_with_warning(tmp_path: Path) -> None:
    plans_dir = tmp_path / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    (plans_dir / "broken.json").write_text("{not-valid-json", encoding="utf-8")

    outputs = []
    args = build_parser().parse_args(
        [
            "--list-plans",
            "--store-dir",
            str(tmp_path),
            "--json",
        ]
    )

    asyncio.run(_run(args, output_func=outputs.append))

    payload = json.loads(outputs[0])
    assert payload["summary"]["plan_count"] == 0
    assert payload["plans"] == []
    assert payload["warnings"]
    assert "ignored invalid publish plan file broken.json" in payload["warnings"][0]


def test_publish_plan_main_tick_json_uses_compact_results_by_default(tmp_path: Path) -> None:
    persist_args = build_parser().parse_args(
        [
            "--message",
            "今天发一篇热泵行业政策动态公众号文章",
            "--prepare-only",
            "--persist-plan",
            "--store-dir",
            str(tmp_path),
            "--json",
            "--now",
            "2026-04-23T08:00:00+08:00",
        ]
    )
    asyncio.run(_run(persist_args, output_func=lambda _: None))

    outputs = []
    tick_args = build_parser().parse_args(
        [
            "--tick",
            "--store-dir",
            str(tmp_path),
            "--json",
            "--now",
            "2026-04-23T12:00:00+08:00",
        ]
    )

    asyncio.run(_run(tick_args, output_func=outputs.append))

    payload = json.loads(outputs[0])
    assert payload["tick_summary"]["triggered_count"] == 1
    assert len(payload["tick_results"]) == 1
    assert payload["tick_results"][0]["planned_task_id"]
    assert payload["tick_results"][0]["workflow_status"]
    assert payload["tick_results"][0]["result_title"]
    assert payload["plans"][0]["task_summary"]["completed"] == 1
    assert "tasks" not in payload["plans"][0]
    assert "tick_results_full" not in payload


def test_publish_plan_main_tick_json_can_include_full_results(tmp_path: Path) -> None:
    persist_args = build_parser().parse_args(
        [
            "--message",
            "今天发一篇热泵行业政策动态公众号文章",
            "--prepare-only",
            "--persist-plan",
            "--store-dir",
            str(tmp_path),
            "--json",
            "--now",
            "2026-04-23T08:00:00+08:00",
        ]
    )
    asyncio.run(_run(persist_args, output_func=lambda _: None))

    outputs = []
    tick_args = build_parser().parse_args(
        [
            "--tick",
            "--store-dir",
            str(tmp_path),
            "--json",
            "--full-json",
            "--now",
            "2026-04-23T12:00:00+08:00",
        ]
    )

    asyncio.run(_run(tick_args, output_func=outputs.append))

    payload = json.loads(outputs[0])
    assert payload["tick_results_full"]
    assert payload["plans_full"][0]["tasks"]


def test_publish_plan_main_renders_display_html_path_in_list_summary(tmp_path: Path) -> None:
    persist_args = build_parser().parse_args(
        [
            "--message",
            "今天发一篇热泵行业政策动态公众号文章",
            "--prepare-only",
            "--persist-plan",
            "--store-dir",
            str(tmp_path),
            "--json",
            "--now",
            "2026-04-23T08:00:00+08:00",
        ]
    )
    asyncio.run(_run(persist_args, output_func=lambda _: None))

    outputs = []
    list_args = build_parser().parse_args(
        [
            "--list-plans",
            "--store-dir",
            str(tmp_path),
        ]
    )

    asyncio.run(_run(list_args, output_func=outputs.append))

    rendered = "\n".join(outputs)
    assert "display_html=" in rendered
    assert "plan_index=" in rendered
