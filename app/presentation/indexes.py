"""Pure helper functions for rendering package/acceptance/plan indexes."""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.presentation.rendering import build_display_html, build_display_markdown, build_index_html
from app.schemas.package import GeneratedArticlePackage


def render_package_artifacts(package_json: str) -> dict[str, str]:
    package = GeneratedArticlePackage.model_validate_json(Path(package_json).read_text(encoding="utf-8"))
    display_md = build_display_markdown(package)
    display_html = build_display_html(package)

    export_paths = dict(package.export_paths)
    md_path = export_paths.get("display_markdown") or str(Path(package_json).with_suffix(".display.md"))
    html_path = export_paths.get("display_html") or str(Path(package_json).with_suffix(".display.html"))
    package_index_path = str(Path(package_json).parent / "index.html")

    Path(md_path).write_text(display_md, encoding="utf-8")
    Path(html_path).write_text(display_html, encoding="utf-8")
    export_paths["display_markdown"] = md_path
    export_paths["display_html"] = html_path
    export_paths["package_index"] = package_index_path
    Path(package_json).write_text(
        package.model_copy(update={"export_paths": export_paths}).model_dump_json(indent=2),
        encoding="utf-8",
    )
    render_exports_index(str(Path(package_json).parent))
    return {
        "display_markdown": md_path,
        "display_html": html_path,
        "package_index": package_index_path,
    }


def render_exports_index(exports_dir: str) -> str:
    export_root = Path(exports_dir)
    cards = []
    for path in sorted(export_root.glob("*.json"), reverse=True):
        if path.name == "latest.json":
            continue
        try:
            package = GeneratedArticlePackage.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        href = _rel(export_root / "index.html", package.export_paths.get("display_html", ""))
        cards.append(
            {
                "eyebrow": package.presentation_summary.mode_badge,
                "title": package.title,
                "summary": package.body_plaintext_excerpt,
                "href": href,
                "meta_items": [
                    {"label": "review", "value": "score={0}".format(package.evaluation.score)},
                    {
                        "label": "coverage",
                        "value": str(package.presentation_summary.evidence_summary.source_coverage_count),
                    },
                    {"label": "topic", "value": package.topic},
                ],
            }
        )
    html = build_index_html(
        title="文章包展示索引",
        subtitle="统一基于 GeneratedArticlePackage 渲染单题答辩展示页，便于快速切换最新导出结果。",
        cards=cards,
    )
    index_path = export_root / "index.html"
    index_path.write_text(html, encoding="utf-8")
    return str(index_path)


def render_acceptance_index(acceptance_json: str) -> str:
    payload = json.loads(Path(acceptance_json).read_text(encoding="utf-8"))
    base_dir = Path(acceptance_json).parent
    cards = []
    for item in payload.get("cases", []):
        generated_package = item.get("generated_package", {})
        presentation_summary = generated_package.get("presentation_summary", {})
        export_paths = item.get("export_paths", {})
        href = _rel(base_dir / "acceptance_index.html", export_paths.get("display_html", ""))
        failures = item.get("acceptance_failures", [])
        cards.append(
            {
                "eyebrow": presentation_summary.get("mode_badge", item.get("slug", "")),
                "title": item.get("topic", ""),
                "summary": "；".join(failures[:3]) if failures else "该题已具备可展示的 acceptance 汇总结果。",
                "href": href,
                "meta_items": [
                    {
                        "label": "runtime",
                        "value": "planner={0}; writer={1}; reviewer={2}".format(
                            item.get("runtime_summary", {}).get("planner_mode", ""),
                            item.get("runtime_summary", {}).get("writer_mode", ""),
                            item.get("runtime_summary", {}).get("reviewer_mode", ""),
                        ),
                    },
                    {
                        "label": "review",
                        "value": "passed={0}; score={1}".format(
                            item.get("review_report", {}).get("passed", False),
                            item.get("review_report", {}).get("score", ""),
                        ),
                    },
                    {
                        "label": "coverage",
                        "value": str(
                            generated_package.get("presentation_summary", {})
                            .get("evidence_summary", {})
                            .get("source_coverage_count", 0)
                        ),
                    },
                ],
            }
        )
    html = build_index_html(
        title="三题验收展示索引",
        subtitle="汇总 acceptance 运行模式、分数、降级原因和单题展示页链接，适合答辩第一屏使用。",
        cards=cards,
    )
    output_path = base_dir / "acceptance_index.html"
    output_path.write_text(html, encoding="utf-8")
    return str(output_path)


def render_plan_index(store_dir: str) -> str:
    from app.scheduler.store import PublishPlanStore, RunHistoryStore

    base_dir = Path(store_dir)
    plan_store = PublishPlanStore(base_dir)
    run_history_store = RunHistoryStore(base_dir)
    plans, _ = plan_store.list_plans_with_warnings()
    cards = []
    for record in plans:
        history, _ = run_history_store.list_entries_with_warnings(plan_id=record.plan.plan_id, limit=5)
        latest = history[0] if history else None
        href = _rel(base_dir / "plan_index.html", latest.export_paths.get("display_html", "")) if latest else ""
        cards.append(
            {
                "eyebrow": record.plan.plan_id,
                "title": record.plan.name,
                "summary": "最近任务标题：{0}".format(latest.result_title if latest else "暂无执行结果"),
                "href": href,
                "meta_items": [
                    {"label": "planned_tasks", "value": str(len(record.tasks))},
                    {
                        "label": "latest_status",
                        "value": latest.workflow_status if latest is not None else "none",
                    },
                    {
                        "label": "latest_exports",
                        "value": latest.export_paths.get("display_html", "") if latest is not None else "",
                    },
                ],
            }
        )
    html = build_index_html(
        title="计划状态展示索引",
        subtitle="复用持久化计划与运行历史，展示计划状态、最新标题、导出路径和结果展示页链接。",
        cards=cards,
    )
    output_path = base_dir / "plan_index.html"
    output_path.write_text(html, encoding="utf-8")
    return str(output_path)


def _rel(from_path: Path, to_path: str) -> str:
    if not to_path:
        return ""
    try:
        return os.path.relpath(to_path, start=str(from_path.parent))
    except Exception:
        return to_path
