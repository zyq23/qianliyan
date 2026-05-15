"""In-memory session registry and file-backed resource helpers for the web app."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional

from app.config import Settings
from app.scheduler import PublishPlanStore, RunHistoryStore
from app.schemas.conversation import SessionState
from app.schemas.package import GeneratedArticlePackage
from app.web_schemas import (
    PlanDetailResponse,
    PlanListItem,
    PlanStatusSummary,
    ResultListItem,
    SessionSummary,
)


class SessionRegistry:
    """Process-local session registry for the frontend shell."""

    def __init__(self) -> None:
        self._sessions: Dict[str, SessionState] = {}

    def get(self, session_id: str) -> Optional[SessionState]:
        if not session_id:
            return None
        return self._sessions.get(session_id)

    def save(self, session: SessionState) -> SessionState:
        self._sessions[session.session_id] = session
        return session


def build_session_summary(session: SessionState) -> SessionSummary:
    workflow_state = session.workflow_state
    package = workflow_state.generated_package if workflow_state is not None else None
    result_id = package.package_id if package is not None else ""
    runtime_risk_summary = build_runtime_risk_summary(
        package=package,
        workflow_state=workflow_state,
    )
    return SessionSummary(
        session_id=session.session_id,
        turns=len(session.turns),
        latest_user_message=session.latest_user_message,
        current_subject=session.current_subject,
        current_facet=session.current_question_facet,
        active_capability=session.capability_context.capability_name,
        planned_tasks=len(session.planned_tasks),
        has_active_publish_plan=session.active_publish_plan is not None,
        has_workflow_result=package is not None,
        latest_result_id=result_id,
        latest_result_title=package.title if package is not None else "",
        latest_result_detail_url="/results/{0}".format(result_id) if result_id else "",
        runtime_risk_summary=runtime_risk_summary,
    )


def build_runtime_risk_summary(*, package, workflow_state) -> Dict[str, object]:
    if package is None:
        return {
            "trust_level": "unknown",
            "has_warnings": False,
            "warning_reasons": [],
            "coverage_count": 0,
            "external_retrieval_mode": "",
            "used_real_tools": False,
            "used_llm": False,
        }

    runtime_summary = package.runtime_summary.model_dump(mode="json")
    coverage_count = package.presentation_summary.evidence_summary.source_coverage_count
    external_mode = str(runtime_summary.get("external_retrieval_mode", "")).strip().lower()
    warning_reasons: List[str] = []
    if coverage_count <= 0:
        warning_reasons.append("当前结果没有命中任何可展示的外部来源 coverage。")
    if external_mode == "none":
        warning_reasons.append("本轮没有执行外部检索，无法证明内容结合了真实外部信息。")
    elif external_mode == "mock_external":
        warning_reasons.append("本轮外部检索仍是 mock_external，外部证据不是真实采集结果。")
    if not package.evaluation.passed:
        warning_reasons.append("评审结果未通过，正文仍需修改后再用于演示。")
    for item in runtime_summary.get("warnings", []):
        text = str(item).strip()
        if text and text not in warning_reasons:
            warning_reasons.append(text)

    trust_level = "high"
    if warning_reasons:
        trust_level = "medium"
    if coverage_count <= 0 or external_mode in {"none", "mock_external"}:
        trust_level = "low"

    return {
        "trust_level": trust_level,
        "has_warnings": bool(warning_reasons),
        "warning_reasons": warning_reasons,
        "coverage_count": coverage_count,
        "external_retrieval_mode": external_mode,
        "used_real_tools": bool(runtime_summary.get("used_real_tools", False)),
        "used_llm": bool(runtime_summary.get("used_llm", False)),
    }


def list_recent_results(settings: Settings) -> List[ResultListItem]:
    packages = _load_packages(Path(settings.exports_dir))
    items: List[ResultListItem] = []
    for package, path in packages:
        items.append(_result_list_item(package, path))
    return items


def get_result_detail(settings: Settings, result_id: str) -> tuple[GeneratedArticlePackage, Path]:
    for package, path in _load_packages(Path(settings.exports_dir)):
        if package.package_id == result_id:
            return package, path
    raise FileNotFoundError("Result {0} was not found.".format(result_id))


def list_persisted_plans(store_dir: str | Path) -> List[PlanListItem]:
    plan_store = PublishPlanStore(store_dir)
    history_store = RunHistoryStore(store_dir)
    records = plan_store.list_plans()
    items: List[PlanListItem] = []
    for record in records:
        history = history_store.list_entries(plan_id=record.plan.plan_id, limit=1)
        latest = history[0] if history else None
        completed = sum(1 for task in record.tasks if task.status.value == "completed")
        failed = sum(1 for task in record.tasks if task.status.value == "failed")
        items.append(
            PlanListItem(
                plan_id=record.plan.plan_id,
                name=record.plan.name,
                audience=record.plan.audience,
                goal=record.plan.goal,
                planned_tasks=len(record.tasks),
                completed_tasks=completed,
                failed_tasks=failed,
                updated_at=record.updated_at.isoformat(),
                detail_url="/api/plans/{0}".format(record.plan.plan_id),
                latest_result_title=latest.result_title if latest is not None else "",
                latest_result_detail_url=_result_detail_url_from_exports(
                    latest.export_paths if latest is not None else {}
                ),
            )
        )
    return items


def get_plan_detail(store_dir: str | Path, plan_id: str) -> PlanDetailResponse:
    plan_store = PublishPlanStore(store_dir)
    history_store = RunHistoryStore(store_dir)
    record = plan_store.get_plan(plan_id)
    if record is None:
        raise FileNotFoundError("Plan {0} was not found.".format(plan_id))
    history = history_store.list_entries(plan_id=plan_id, limit=20)
    status_summary = build_plan_status_summary(record, history[0] if history else None)
    task_summary = {
        "planned": sum(1 for task in record.tasks if task.status.value == "planned"),
        "triggered": sum(1 for task in record.tasks if task.status.value == "triggered"),
        "completed": sum(1 for task in record.tasks if task.status.value == "completed"),
        "failed": sum(1 for task in record.tasks if task.status.value == "failed"),
    }
    return PlanDetailResponse(
        plan=record.plan.model_dump(mode="json"),
        task_summary=task_summary,
        tasks=[task.model_dump(mode="json") for task in record.tasks],
        run_history=[entry.model_dump(mode="json") for entry in history],
        status_summary=status_summary,
    )


def build_plan_status_summary(record, latest_history) -> PlanStatusSummary:
    planned = sum(1 for task in record.tasks if task.status.value == "planned")
    triggered = sum(1 for task in record.tasks if task.status.value == "triggered")
    completed = sum(1 for task in record.tasks if task.status.value == "completed")
    failed = sum(1 for task in record.tasks if task.status.value == "failed")
    latest_detail_url = _result_detail_url_from_exports(
        latest_history.export_paths if latest_history is not None else {}
    )
    return PlanStatusSummary(
        plan_id=record.plan.plan_id,
        plan_name=record.plan.name,
        task_count=len(record.tasks),
        planned=planned,
        triggered=triggered,
        completed=completed,
        failed=failed,
        latest_workflow_status=latest_history.workflow_status if latest_history is not None else "",
        remaining_tasks=planned + triggered,
        latest_result_title=latest_history.result_title if latest_history is not None else "",
        latest_result_detail_url=latest_detail_url,
    )


def _load_packages(exports_dir: Path) -> List[tuple[GeneratedArticlePackage, Path]]:
    packages: List[tuple[GeneratedArticlePackage, Path]] = []
    for path in sorted(exports_dir.glob("*.json"), reverse=True):
        if path.name == "latest.json":
            continue
        try:
            package = GeneratedArticlePackage.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        packages.append((package, path))
    return packages


def _result_list_item(package: GeneratedArticlePackage, path: Path) -> ResultListItem:
    updated_at = datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat()
    runtime_summary = package.runtime_summary.model_dump(mode="json")
    risk_summary = build_runtime_risk_summary(package=package, workflow_state=None)
    return ResultListItem(
        result_id=package.package_id,
        package_id=package.package_id,
        topic=package.topic,
        title=package.title,
        score=package.evaluation.score,
        passed=package.evaluation.passed,
        mode_badge=package.presentation_summary.mode_badge,
        source_coverage_count=int(risk_summary.get("coverage_count", 0)),
        runtime_summary=runtime_summary,
        has_warnings=bool(risk_summary.get("has_warnings", False)),
        warning_reasons=list(risk_summary.get("warning_reasons", [])),
        trust_level=str(risk_summary.get("trust_level", "high")),
        updated_at=updated_at,
        detail_url="/results/{0}".format(package.package_id),
        display_html_url="/api/results/{0}/html".format(package.package_id),
    )


def _result_detail_url_from_exports(export_paths: Dict[str, str]) -> str:
    json_path = export_paths.get("json", "")
    if not json_path:
        return ""
    try:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        package_id = str(payload.get("package_id", "")).strip()
        if package_id:
            return "/results/{0}".format(package_id)
    except Exception:
        return ""
    return ""
