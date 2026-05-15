"""Tests for the minimal capability registry layer."""

import pytest

from app.capabilities import (
    CapabilityExecutionMode,
    CapabilityKind,
    CapabilityRegistry,
    CapabilitySpec,
    build_builtin_capability_registry,
)
from app.core.orchestrator import ContentWorkflowOrchestrator


def test_registry_rejects_duplicate_capability_names() -> None:
    registry = CapabilityRegistry()
    capability = CapabilitySpec(
        name="local_kb_search",
        kind=CapabilityKind.TOOL,
        description="test",
    )

    registry.register(capability)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(capability)


def test_builtin_registry_lists_enabled_capabilities_by_kind() -> None:
    registry = build_builtin_capability_registry()

    tool_names = [item.name for item in registry.list_capabilities(kind=CapabilityKind.TOOL)]
    workflow_names = [
        item.name for item in registry.list_capabilities(kind=CapabilityKind.WORKFLOW)
    ]

    assert "local_kb_search" in tool_names
    assert "tavily_external_search" in tool_names
    assert workflow_names == [
        "content_creation_workflow",
        "describe_publish_plan",
        "describe_session_route",
        "describe_session_state",
        "execute_publish_plan",
        "inspect_publish_plan_status",
        "publish_plan_workflow",
    ]


def test_builtin_registry_matches_internal_kb_request() -> None:
    registry = build_builtin_capability_registry()

    matches = registry.match_capabilities("先看看内部知识库里有没有热泵标准解读案例", top_k=3)

    assert matches
    assert matches[0].capability.name == "local_kb_search"
    assert "内部知识库" in matches[0].matched_keywords


def test_builtin_registry_matches_content_workflow_request() -> None:
    registry = build_builtin_capability_registry()

    matches = registry.match_capabilities("帮我生成一篇热泵标准解读公众号文章", top_k=3)

    assert matches
    assert matches[0].capability.name == "content_creation_workflow"


def test_builtin_registry_exposes_conversation_metadata_for_primary_capabilities() -> None:
    registry = build_builtin_capability_registry()

    ask = registry.get("ask_standard_pipeline")
    describe_plan = registry.get("describe_publish_plan")
    execute_plan = registry.get("execute_publish_plan")

    assert ask is not None
    assert ask.conversation_group == "ask.standard"
    assert ask.default_execution_mode == CapabilityExecutionMode.DIRECT_TOOL
    assert ask.requires_active_session_plan is False

    assert describe_plan is not None
    assert describe_plan.conversation_group == "publish_plan"
    assert describe_plan.default_execution_mode == CapabilityExecutionMode.WORKFLOW
    assert describe_plan.requires_active_session_plan is True

    assert execute_plan is not None
    assert execute_plan.conversation_group == "publish_plan"
    assert execute_plan.default_execution_mode == CapabilityExecutionMode.WORKFLOW
    assert execute_plan.requires_active_session_plan is True

    describe_route = registry.get("describe_session_route")
    describe_state = registry.get("describe_session_state")
    assert describe_route is not None
    assert describe_route.conversation_group == "session_read_only"
    assert describe_route.is_read_only_session_capability is True
    assert describe_state is not None
    assert describe_state.conversation_group == "session_read_only"
    assert describe_state.is_read_only_session_capability is True


def test_orchestrator_exposes_builtin_capability_registry() -> None:
    orchestrator = ContentWorkflowOrchestrator()

    capability_names = [
        item.name for item in orchestrator.capability_registry.list_capabilities()
    ]

    assert "content_creation_workflow" in capability_names
    assert "reviewer_agent" in capability_names
