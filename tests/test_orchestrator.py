"""Integration tests for the workflow orchestrator and LLM-upgraded agents."""

import asyncio
import json
from pathlib import Path

from app.config import Settings
from app.core.orchestrator import ContentWorkflowOrchestrator
from app.llm.base import BaseLLMClient, LLMMessage, LLMResponse
from app.schemas.task_card import RunState, TaskCard, TaskStatus


class FakeLLMClient(BaseLLMClient):
    """Simple fake client used to verify planner/writer LLM paths."""

    async def generate(self, messages):
        combined = "\n".join(message.content for message in messages)

        if "质量评审Agent" in combined:
            review = {
                "passed": True,
                "score": 88,
                "strengths": ["内容专业度较好。", "标题与主题相关性较强。"],
                "issues": [],
                "revision_actions": ["进一步补充一处更具体的行业数据。"],
            }
            return LLMResponse(content=json.dumps(review, ensure_ascii=False))

        if "required_schema" in combined:
            plan = {
                "angle": "从行业升级与企业方案协同的角度切入。",
                "target_takeaway": "让读者理解行业变化与企业方案的结合价值。",
                "proposed_title": "低温除湿干化技术新观察：趋势与方案协同",
                "outline": [
                    {
                        "heading": "行业变化",
                        "objective": "说明行业背景和变化。",
                        "source_preference": "external",
                        "key_points": ["政策变化", "趋势升级"],
                    },
                    {
                        "heading": "企业响应",
                        "objective": "说明企业方案如何响应需求。",
                        "source_preference": "hybrid",
                        "key_points": ["方案能力", "场景价值"],
                    },
                    {
                        "heading": "行动建议",
                        "objective": "给出落地建议。",
                        "source_preference": "hybrid",
                        "key_points": ["实施建议", "合作方向"],
                    },
                ],
                "retrieval_queries": [
                    "低温除湿干化 行业 趋势",
                    "低温除湿干化 企业 方案",
                ],
                "call_to_action": "欢迎进一步交流低温除湿干化方案的落地路径。",
            }
            return LLMResponse(content=json.dumps(plan, ensure_ascii=False))

        payload = json.loads(messages[-1].content)
        material = payload.get("writer_material_pack", payload)
        article_lines = [
            "# {0}".format(material["proposed_title"]),
            "",
            "围绕行业变化与企业方案协同，本文尝试给出面向企业负责人的结构化观察，重点说明政策、场景与落地动作之间的关系。",
            "",
        ]
        for section in material["sections"]:
            article_lines.append("## {0}".format(section["heading"]))
            selected = section.get("selected_evidence", [])
            if selected:
                primary = selected[0]
                article_lines.append(
                    "《{0}》显示，{1}".format(
                        primary["title"],
                        primary["summary"],
                    )
                )
            else:
                article_lines.append("本节以保守表述说明当前公开信息仍待补充。")
            article_lines.append(
                "围绕{0}，进一步补充与本节目标直接相关的业务判断和落地动作。".format(
                    "、".join(section["key_points"][:2]) if section["key_points"] else section["heading"]
                )
            )
            article_lines.append("")
        article_lines.extend(
            [
                "## 结语",
                "欢迎进一步交流低温除湿干化方案的落地路径。",
                "",
                "## 参考线索",
                "- 行业动态 -> https://example.com/external/1",
                "- 吉康内部知识 -> kb://jikang/1",
            ]
        )
        article = "\n".join(article_lines)
        return LLMResponse(content=article)


class FailingLLMClient(BaseLLMClient):
    """Fail fast so fallback warnings stay observable in tests."""

    async def generate(self, messages):
        raise RuntimeError("simulated spark failure")


def test_orchestrator_runs_full_workflow_deterministically() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    result = asyncio.run(ContentWorkflowOrchestrator().run(state))

    assert result.state.draft_article is not None
    assert result.state.review_report is not None
    assert result.state.status == TaskStatus.FINALIZED
    assert result.state.generated_package is not None
    assert result.state.generated_package.runtime_summary.planner_mode == "rules"
    assert result.state.generated_package.runtime_summary.writer_mode == "rules"
    assert result.state.generated_package.runtime_summary.reviewer_mode == "rules"
    assert result.state.generated_package.runtime_summary.external_retrieval_mode
    assert result.state.generated_package.runtime_summary.used_llm is False
    assert result.trace[0].agent_name == "router"
    assert result.trace[-1].agent_name == "finalizer"


def test_orchestrator_uses_llm_upgraded_planner_and_writer() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    orchestrator = ContentWorkflowOrchestrator(llm_client=FakeLLMClient())
    result = asyncio.run(orchestrator.run(state))

    assert result.state.content_plan is not None
    assert result.state.content_plan.proposed_title == "低温除湿干化技术新观察：趋势与方案协同"
    assert result.state.draft_article is not None
    assert result.state.planner_mode == "spark"
    assert result.state.writer_mode == "spark"
    assert result.state.reviewer_mode == "spark"
    assert result.state.external_retrieval_mode
    assert result.state.used_llm is True
    assert "低温除湿干化技术新观察：趋势与方案协同" in result.state.draft_article
    assert any("via spark" in " ".join(item.messages) for item in result.trace if item.agent_name == "planner")
    assert any("via spark" in " ".join(item.messages) for item in result.trace if item.agent_name == "writer")


def test_orchestrator_marks_mock_runtime_when_real_tools_requested_but_unavailable(
    tmp_path: Path,
) -> None:
    settings = Settings(
        KB_PROCESSED_DIR=str(tmp_path / "empty_kb"),
        EXPORTS_DIR=str(tmp_path / "exports"),
        TAVILY_API_KEY="",
    )
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="行业从业者",
            goal="产出趋势解读",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    orchestrator = ContentWorkflowOrchestrator(
        settings=settings,
        enable_real_tools=True,
    )
    result = asyncio.run(orchestrator.run(state))

    assert result.state.generated_package is not None
    assert result.state.status == TaskStatus.FINALIZED
    assert result.state.external_retrieval_mode == "mock_external"
    assert result.state.used_real_tools is False
    assert result.state.requested_use_real_tools is True
    assert any("mock external search" in item for item in result.state.runtime_warnings)
    assert any(
        "mock external search" in item.lower()
        for item in result.state.generated_package.runtime_summary.warnings
    )


def test_orchestrator_exposes_llm_fallback_reasons() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="产出一篇公众号趋势解读稿",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    orchestrator = ContentWorkflowOrchestrator(llm_client=FailingLLMClient())
    result = asyncio.run(orchestrator.run(state))

    assert result.state.planner_mode == "rules"
    assert result.state.writer_mode == "rules"
    assert result.state.reviewer_mode == "rules"
    assert result.state.used_llm is False
    assert any("Planner Spark call failed" in item for item in result.state.runtime_warnings)
    assert any("Writer Spark call failed" in item for item in result.state.runtime_warnings)
    assert any("Reviewer Spark call failed" in item for item in result.state.runtime_warnings)
