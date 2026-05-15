"""Build a lightweight presentation pack for debate/demo prep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.package_demo_main import render_acceptance_index, render_exports_index, render_plan_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a presentation pack that summarizes the latest demo assets."
    )
    parser.add_argument("--exports-dir", default="./data/exports")
    parser.add_argument("--acceptance-dir", default="./data/acceptance")
    parser.add_argument("--publish-store-dir", default="./data/publish_scheduler")
    parser.add_argument(
        "--output",
        default="./data/presentation_pack.json",
        help="Where to write the generated presentation pack JSON.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON payload.")
    return parser


def _latest_file(directory: Path, pattern: str) -> str:
    matches = sorted(directory.glob(pattern))
    if not matches:
        return ""
    return str(matches[-1])


def build_presentation_pack(
    *,
    exports_dir: str,
    acceptance_dir: str,
    publish_store_dir: str,
) -> dict[str, Any]:
    exports_root = Path(exports_dir)
    acceptance_root = Path(acceptance_dir)
    publish_root = Path(publish_store_dir)

    latest_package_json = _latest_file(exports_root, "*.json")
    if latest_package_json.endswith("latest.json"):
        latest_package_json = _latest_file(exports_root, "20*.json")
    latest_display_html = _latest_file(exports_root, "*.display.html")
    latest_acceptance_json = _latest_file(acceptance_root, "*-real-llm-acceptance.json")

    exports_index = render_exports_index(str(exports_root))
    plan_index = render_plan_index(str(publish_root)) if publish_root.exists() else ""
    acceptance_index = (
        render_acceptance_index(latest_acceptance_json)
        if latest_acceptance_json
        else str(acceptance_root / "acceptance_index.html")
    )

    screenshot_targets = [
        {
            "name": "web_workbench_top",
            "target": "前端工作台顶部 Demo Status + 阶段总览",
        },
        {
            "name": "web_plan_panel",
            "target": "前端发布计划面板：任务计数、最近运行、执行按钮",
        },
        {
            "name": "web_result_spotlight",
            "target": "前端结果中心主结果卡：标题、模式、score、coverage",
        },
        {
            "name": "result_page",
            "target": latest_display_html or "最新 display_html 结果页",
        },
        {
            "name": "acceptance_index",
            "target": acceptance_index or "data/acceptance/acceptance_index.html",
        },
        {
            "name": "plan_index",
            "target": plan_index or "data/publish_scheduler/plan_index.html",
        },
    ]

    return {
        "latest_assets": {
            "latest_package_json": latest_package_json,
            "latest_display_html": latest_display_html,
            "exports_index": exports_index,
            "plan_index": plan_index,
            "latest_acceptance_json": latest_acceptance_json,
            "acceptance_index": acceptance_index,
        },
        "recommended_demo_order": [
            "工作台顶部 Demo Status",
            "工作台阶段总览与执行时间线",
            "发布计划面板",
            "结果中心主结果卡",
            "结果页 display_html",
            "acceptance_index 或 exports index",
        ],
        "screenshot_targets": screenshot_targets,
    }


def render_presentation_pack_report(payload: dict[str, Any]) -> str:
    assets = payload["latest_assets"]
    lines = [
        "presentation_pack=READY",
        "latest_package_json={0}".format(assets.get("latest_package_json", "") or "-"),
        "latest_display_html={0}".format(assets.get("latest_display_html", "") or "-"),
        "exports_index={0}".format(assets.get("exports_index", "") or "-"),
        "plan_index={0}".format(assets.get("plan_index", "") or "-"),
        "latest_acceptance_json={0}".format(assets.get("latest_acceptance_json", "") or "-"),
        "acceptance_index={0}".format(assets.get("acceptance_index", "") or "-"),
        "",
        "recommended_demo_order:",
    ]
    lines.extend("- {0}".format(item) for item in payload.get("recommended_demo_order", []))
    lines.extend(["", "screenshot_targets:"])
    lines.extend(
        "- {0}: {1}".format(item["name"], item["target"])
        for item in payload.get("screenshot_targets", [])
    )
    return "\n".join(lines)


def main() -> None:
    args = build_parser().parse_args()
    payload = build_presentation_pack(
        exports_dir=args.exports_dir,
        acceptance_dir=args.acceptance_dir,
        publish_store_dir=args.publish_store_dir,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(render_presentation_pack_report(payload))
    print("presentation_pack_json={0}".format(output_path))


if __name__ == "__main__":
    main()
