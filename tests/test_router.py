"""Minimal tests for the deterministic router."""

from app.core.router import Router
from app.schemas.task_card import RouteStrategy, RunState, TaskCard, TaskStatus


def test_router_prefers_explicit_hybrid_requirements() -> None:
    task = TaskCard(
        topic="低温除湿干化设备在食品加工中的应用",
        audience="制造业客户",
        goal="生成一篇兼顾企业方案与行业趋势的公众号文章",
        require_internal_knowledge=True,
        require_external_research=True,
    )
    state = RunState(task_card=task)

    decision = Router().route(state)

    assert decision.strategy == RouteStrategy.HYBRID
    assert decision.use_internal_knowledge is True
    assert decision.use_external_search is True
    assert state.status == TaskStatus.ROUTED
    assert state.route_decision is not None


def test_router_detects_external_signal_keywords() -> None:
    task = TaskCard(
        topic="2026 热泵与工业节能最新政策动态",
        audience="行业从业者",
        goal="梳理协会、联盟和政策趋势，输出热点解读",
        keywords=["政策", "行业", "最新"],
    )
    state = RunState(task_card=task)

    decision = Router().route(state)

    assert decision.strategy == RouteStrategy.EXTERNAL_ONLY
    assert decision.use_external_search is True
    assert decision.use_internal_knowledge is False
    assert "query_external_sources" in decision.next_nodes


def test_router_detects_internal_signal_keywords() -> None:
    task = TaskCard(
        topic="吉康低温除湿干化方案的核心优势",
        audience="潜在客户",
        goal="突出公司产品能力与客户价值",
        keywords=["吉康", "产品", "优势"],
    )
    state = RunState(task_card=task)

    decision = Router().route(state)

    assert decision.strategy == RouteStrategy.INTERNAL_ONLY
    assert decision.use_internal_knowledge is True
    assert decision.use_external_search is False
    assert decision.next_nodes[0] == "query_internal_kb"
