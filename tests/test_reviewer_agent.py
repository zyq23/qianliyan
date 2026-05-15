"""Minimal tests for the ReviewerAgent."""

import asyncio
import json

from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.agents.reviewer import ReviewerAgent
from app.agents.synthesizer import SynthesizeAgent
from app.agents.writer import WriterAgent
from app.core.router import Router
from app.llm.base import BaseLLMClient, LLMResponse
from app.schemas.article import SectionMaterial, WriterMaterialPack
from app.schemas.content import SectionSource
from app.schemas.evidence import EvidenceItem
from app.schemas.task_card import RunState, TaskCard, TaskStatus


class FakeReviewLLMClient(BaseLLMClient):
    async def generate(self, messages):
        review = {
            "passed": True,
            "score": 86,
            "strengths": ["标题相关性较强。", "表达更接近公众号成稿。"],
            "issues": ["建议再补一个更明确的行动建议。"],
            "revision_actions": ["在结语前增加一条更具体的落地建议。"],
        }
        return LLMResponse(content=json.dumps(review, ensure_ascii=False))


class TruncatedReviewLLMClient(BaseLLMClient):
    async def generate(self, messages):
        return LLMResponse(
            content='{"passed": true, "score": 84, "strengths": ["结构清晰"], "issues": ["建议补一条动作建议"], "revision_actions": ["补充结语动作建议"]',
            raw={},
        )


class LowSignalFailingReviewLLMClient(BaseLLMClient):
    async def generate(self, messages):
        review = {
            "passed": False,
            "score": 54,
            "strengths": ["结构完整。"],
            "issues": ["文章存在一些硬性结构，如标题、内容和结尾部分，但整体上没有明显的缺陷。"],
            "revision_actions": ["部分信息需要进一步核实，以确保准确性和可靠性。"],
        }
        return LLMResponse(content=json.dumps(review, ensure_ascii=False))


def test_reviewer_agent_flags_company_advantage_repetition_template_and_missing_external_support() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="污泥低温干化设备优势",
            audience="潜在客户",
            goal="输出一篇设备优势解读文章",
            keywords=["污泥低温干化", "设备优势"],
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="污泥低温干化设备优势：核心优势、适用场景与选型建议",
            angle="围绕设备定位、核心优势与选型建议组织内容。",
            target_takeaway="帮助潜在客户理解设备适配边界与选型重点。",
            audience="潜在客户",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="设备定位与适用场景",
                    objective="先说明设备适合哪些污泥处理场景，以及对应的现场痛点。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["场景", "痛点"],
                    selected_evidence=[],
                    writing_hint="",
                ),
                SectionMaterial(
                    heading="核心优势与关键能力",
                    objective="提炼设备在热源组织、系统设计和运行控制上的可核验优势。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["能力", "控制"],
                    selected_evidence=[],
                    writing_hint="",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="欢迎进一步交流。",
        ),
        draft_article="# 标题\n\n## 设备定位与适用场景\n更稳妥的写法，是先说明已知事实、适用边界与后续关注点，把不可核验部分明确留给正式文件、实测记录或后续案例补充。\n\n## 核心优势与关键能力\n更稳妥的写法，是先说明已知事实、适用边界与后续关注点，把不可核验部分明确留给正式文件、实测记录或后续案例补充。\n\n## 结语\n欢迎进一步交流。\n\n## 参考线索\n- 暂无可用参考线索。\n",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert state.review_report.passed is False
    assert any("重复" in issue for issue in state.review_report.issues)
    assert any("模板" in issue for issue in state.review_report.issues)
    assert any("外部证据" in issue for issue in state.review_report.issues)


def test_reviewer_agent_flags_repeated_technical_fallback_style() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温干化技术方案",
            audience="行业从业者",
            goal="输出一篇技术科普文章",
            keywords=["低温干化", "技术方案"],
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温干化技术方案：技术原理、应用边界与实施建议",
            angle="围绕技术原理、参数边界与落地应用组织内容。",
            target_takeaway="帮助读者理解技术路径。",
            audience="行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="工艺场景与现实问题",
                    objective="说明场景问题。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["场景", "痛点"],
                    selected_evidence=[],
                    writing_hint="",
                ),
                SectionMaterial(
                    heading="技术原理与参数边界",
                    objective="说明原理边界。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["原理", "参数"],
                    selected_evidence=[],
                    writing_hint="",
                ),
                SectionMaterial(
                    heading="质量控制与实施建议",
                    objective="说明实施建议。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["质量控制", "实施建议"],
                    selected_evidence=[],
                    writing_hint="",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="持续跟踪。",
        ),
        draft_article="# 低温干化技术方案：技术原理、应用边界与实施建议\n\n## 工艺场景与现实问题\n更稳妥的做法，是先把传统工艺的现实痛点、为什么需要更可控的技术路径定义为待验证的观测项，明确样品范围、监测口径、质量指标和能耗记录方式，待补齐实测曲线、检测记录或案例资料后，再形成定量判断。\n\n## 技术原理与参数边界\n更稳妥的做法，是先把核心工艺与关键模块、温湿度、能耗、质量指标的可核验边界定义为待验证的观测项，明确样品范围、监测口径、质量指标和能耗记录方式，待补齐实测曲线、检测记录或案例资料后，再形成定量判断。\n\n## 质量控制与实施建议\n更稳妥的做法，是先把质量控制与验证方法、实施路径与下一步建议定义为待验证的观测项，明确样品范围、监测口径、质量指标和能耗记录方式，待补齐实测曲线、检测记录或案例资料后，再形成定量判断。\n\n## 结语\n持续跟踪。\n\n## 参考线索\n- 暂无可用参考线索。\n",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert state.review_report.passed is False
    assert any("空话化" in issue for issue in state.review_report.issues)


def test_reviewer_agent_blocks_meta_writing_style_for_technical_draft() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温干化技术方案",
            audience="行业从业者",
            goal="输出一篇技术科普文章",
            keywords=["低温干化", "技术方案"],
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温干化技术方案：技术原理、应用边界与实施建议",
            angle="围绕技术原理、参数边界与落地应用组织内容。",
            target_takeaway="帮助读者理解技术路径。",
            audience="行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="技术原理与参数边界",
                    objective="说明原理边界。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["原理", "参数"],
                    selected_evidence=[],
                    writing_hint="",
                ),
                SectionMaterial(
                    heading="质量控制与实施建议",
                    objective="说明实施建议。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["质量控制", "实施建议"],
                    selected_evidence=[],
                    writing_hint="",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=["技术创新-广东吉康 -> https://www.gdjikang.com/pages_14/"],
            call_to_action="持续跟踪。",
        ),
        draft_article="# 低温干化技术方案：技术原理、应用边界与实施建议\n\n## 技术原理与参数边界\n技术创新-广东吉康给出的技术路径比较清楚。这意味着正文在解释原理时，应重点交代热源组织、除湿路径和循环方式。\n\n## 质量控制与实施建议\n更可取的表达方式，是把判断收束到实施核查项。\n\n## 结语\n持续跟踪。\n\n## 参考线索\n- 技术创新-广东吉康 -> https://www.gdjikang.com/pages_14/\n",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert state.review_report.passed is False
    assert state.review_report.score < 90
    assert any("怎么写" in issue for issue in state.review_report.issues)


def test_reviewer_agent_requires_external_line_to_land_in_technical_draft() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温干化技术方案",
            audience="行业从业者",
            goal="输出一篇技术科普文章",
            keywords=["低温干化", "技术方案"],
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温干化技术方案：技术原理、应用边界与实施建议",
            angle="围绕技术原理、参数边界与落地应用组织内容。",
            target_takeaway="帮助读者理解技术路径。",
            audience="行业从业者",
            tone="professional",
            sections=[],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="持续跟踪。",
        ),
        external_context=[
            EvidenceItem(
                item_id="external-1",
                title="低温干化应用改造案例",
                summary="公开案例提到天然气消耗量大、热效率低，项目因此启动节能改造。",
                excerpt="公开案例提到天然气消耗量大、热效率低，项目因此启动节能改造。",
                source_type="external",
                source_name="外部站点",
                query="低温干化 技术方案",
                url="https://example.com/tech-case",
                tags=["低温干化", "改造方案"],
            )
        ],
        draft_article="# 低温干化技术方案：技术原理、应用边界与实施建议\n\n## 技术原理与参数边界\n正文只写内部判断，没有外部线索。\n\n## 结语\n持续跟踪。\n\n## 参考线索\n- 暂无可用参考线索。\n",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert state.review_report.passed is False
    assert any("外部证据" in issue for issue in state.review_report.issues)


def test_reviewer_agent_flags_fragmentary_technical_first_paragraph() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温干化技术方案",
            audience="行业从业者",
            goal="输出一篇技术科普文章",
            keywords=["低温干化", "技术方案"],
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温干化技术方案：技术原理、应用边界与实施建议",
            angle="围绕技术原理、参数边界与落地应用组织内容。",
            target_takeaway="帮助读者理解技术路径。",
            audience="行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="工艺场景与现实问题",
                    objective="说明场景问题。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["场景", "痛点"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="external-1",
                            title="跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货-广东吉康",
                            summary="技术改造围绕降低天然气消耗与提升热效率展开。",
                            excerpt="技术改造围绕降低天然气消耗与提升热效率展开。",
                            source_type="external",
                            source_name="广东吉康",
                            query="低温干化技术方案 案例",
                            url="https://www.gdjikang.com/news_28/808.html",
                            tags=["低温干化", "案例"],
                            doc_type="internal",
                            doc_subtype="internal.technical",
                        )
                    ],
                    writing_hint="",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[
                "跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货-广东吉康 -> https://www.gdjikang.com/news_28/808.html"
            ],
            call_to_action="持续跟踪。",
        ),
        external_context=[
            EvidenceItem(
                item_id="external-1",
                title="跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货-广东吉康",
                summary="技术改造围绕降低天然气消耗与提升热效率展开。",
                excerpt="技术改造围绕降低天然气消耗与提升热效率展开。",
                source_type="external",
                source_name="广东吉康",
                query="低温干化技术方案 案例",
                url="https://www.gdjikang.com/news_28/808.html",
                tags=["低温干化", "案例"],
                doc_type="internal",
                doc_subtype="internal.technical",
            )
        ],
        draft_article="# 低温干化技术方案：技术原理、应用边界与实施建议\n\n## 工艺场景与现实问题\n《跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货-广东吉康》提到，##污泥低温干化处理设备。首页\n\n这一节更适合继续补充与本节目标直接相关且可核验的说明。\n\n## 结语\n持续跟踪。\n\n## 参考线索\n- 跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货-广东吉康 -> https://www.gdjikang.com/news_28/808.html\n",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert state.review_report.passed is False
    assert any("脏片段" in issue for issue in state.review_report.issues)


def test_reviewer_agent_passes_reasonable_draft() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent().run(state))
    asyncio.run(SynthesizeAgent().run(state))
    asyncio.run(WriterAgent().run(state))
    result = asyncio.run(ReviewerAgent().run(state))

    assert result.success is True
    assert result.agent_name == "reviewer"
    assert result.next_node == "finalize"
    assert state.status == TaskStatus.FINALIZED
    assert state.current_node == "reviewer"
    assert state.review_report is not None
    assert state.review_report.passed is True
    assert state.review_report.score >= 70
    assert state.reviewer_mode == "rules"


def test_reviewer_agent_requests_rewrite_for_weak_draft() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="行业从业者",
            goal="输出趋势解读",
        ),
        draft_article="# 草稿\n\n内容很短。",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    result = asyncio.run(ReviewerAgent().run(state))

    assert result.next_node == "writer"
    assert state.status == TaskStatus.WRITING
    assert state.review_report is not None
    assert state.review_report.passed is False
    assert state.iteration_count == 1
    assert len(state.review_feedback) > 0
    assert state.reviewer_mode == "rules"


def test_end_to_end_workflow_reaches_review_decision() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent().run(state))
    try:
        asyncio.run(SynthesizeAgent().run(state))
    except ValueError as exc:
        assert "缺少可直接支撑" in str(exc)
    else:
        raise AssertionError("Unsupported herb topic should be blocked before synthesis.")

    assert state.content_plan is not None
    assert state.evidence_readiness == "insufficient"
    assert "缺少可直接支撑" in state.evidence_gap_reason


def test_reviewer_agent_uses_llm_quality_review_when_available() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="产出一篇公众号趋势解读稿",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent().run(state))
    asyncio.run(SynthesizeAgent().run(state))
    asyncio.run(WriterAgent().run(state))
    result = asyncio.run(ReviewerAgent(llm_client=FakeReviewLLMClient()).run(state))

    assert result.success is True
    assert state.review_report is not None
    assert state.reviewer_mode == "spark"
    assert state.used_llm is True
    assert any("标题相关性较强。" in item for item in state.review_report.strengths)
    assert any("更具体的落地建议" in item for item in state.review_report.revision_actions)


def test_reviewer_agent_salvages_truncated_llm_json_review() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="产出一篇公众号趋势解读稿",
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent().run(state))
    asyncio.run(SynthesizeAgent().run(state))
    asyncio.run(WriterAgent().run(state))
    result = asyncio.run(ReviewerAgent(llm_client=TruncatedReviewLLMClient()).run(state))

    assert result.success is True
    assert state.review_report is not None
    assert state.review_report.score >= 82
    assert any("建议补一条动作建议" in item for item in state.review_report.issues)
    assert state.reviewer_mode == "spark"


def test_reviewer_agent_rejects_placeholder_conservative_draft_without_references() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇公众号技术解读稿",
            keywords=["低温除湿", "干化", "中药材", "工艺"],
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温除湿干化技术在中药材加工中的应用：技术原理、应用边界与实施建议",
            angle="围绕技术原理、参数边界与落地应用组织内容。",
            target_takeaway="帮助企业负责人理解证据不足时应保守降调。",
            audience="中药材加工企业负责人",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="工艺场景与现实问题",
                    objective="说明传统工艺痛点与观察重点。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["工艺边界", "验证方法"],
                    selected_evidence=[],
                    writing_hint="证据不足时保持保守。",
                ),
                SectionMaterial(
                    heading="技术原理与参数边界",
                    objective="说明当前可核验边界。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["参数边界", "观察重点"],
                    selected_evidence=[],
                    writing_hint="证据不足时保持保守。",
                ),
                SectionMaterial(
                    heading="质量控制与实施建议",
                    objective="说明质量控制边界与后续动作。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["质量控制", "实施建议"],
                    selected_evidence=[],
                    writing_hint="证据不足时保持保守。",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="持续跟踪。",
        ),
        draft_article="# 低温除湿干化技术在中药材加工中的应用：技术原理、应用边界与实施建议\n\n围绕“低温除湿干化技术在中药材加工中的应用”，本文面向中药材加工企业负责人展开分析，围绕技术原理、参数边界与落地应用组织内容，帮助读者把握关键信息并形成可执行判断。\n\n## 工艺场景与现实问题\n围绕传统工艺的现实痛点、为什么需要更可控的技术路径，现有公开线索还不足以支撑具体工艺细节或定量结论。此处宜先交代工艺边界、观测重点与验证方法，待补齐实测数据或工艺资料后，再形成更细化的技术判断。\n\n## 技术原理与参数边界\n围绕核心工艺与关键模块、温湿度、能耗、质量指标的可核验边界，现有公开线索还不足以支撑具体工艺细节或定量结论。此处宜先交代工艺边界、观测重点与验证方法，待补齐实测数据或工艺资料后，再形成更细化的技术判断。\n\n## 质量控制与实施建议\n围绕质量控制与验证方法、实施路径与下一步建议，现有公开线索还不足以支撑具体工艺细节或定量结论。此处宜先交代工艺边界、观测重点与验证方法，待补齐实测数据或工艺资料后，再形成更细化的技术判断。\n\n## 结语\n围绕低温除湿干化技术在中药材加工中的应用，更稳妥的下一步是持续跟踪正式文件、适用条款和一线应用反馈，再据此更新内部判断与后续动作。\n\n## 参考线索\n- 暂无可用参考线索。\n",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    result = asyncio.run(ReviewerAgent(llm_client=LowSignalFailingReviewLLMClient()).run(state))

    assert result.success is True
    assert state.review_report is not None
    assert state.review_report.passed is False
    assert state.review_report.score < 70
    assert any("缺少参考线索" in issue for issue in state.review_report.issues)
    assert any("缺少可展示的主证据" in issue for issue in state.review_report.issues)


def test_reviewer_agent_flags_missing_primary_section_evidence() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵安装、维修、存储和运输技术要求标准解读：关键要求、适用范围与落地建议",
            angle="围绕政策文件的关键信号、核心要求与落地建议组织内容。",
            target_takeaway="帮助读者理解标准背景与实施影响。",
            audience="热泵行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="标准背景与适用范围",
                    objective="说明标准启动背景、适用对象与关注场景。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["标准启动背景", "适用对象"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-1",
                            title="标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
                            summary="2025年10月16日下午，中国节能协会热泵专业委员会召开标准编制启动会。",
                            source_type="internal",
                            source_name="Local KB",
                            query="标准解读",
                            url="kb://policy-standard",
                            tags=["标准"],
                        )
                    ],
                    writing_hint="先说明背景，再结合证据展开。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=["标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard"],
            call_to_action="欢迎进一步交流。",
        ),
        draft_article="# 标题\n\n## 标准背景与适用范围\n先说明背景。\n\n## 结语\n欢迎交流。\n\n## 参考线索\n- 标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert state.review_report.passed is False
    assert any("遗漏了已分配的主证据" in issue for issue in state.review_report.issues)


def test_reviewer_agent_accepts_title_level_evidence_mentions() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵安装、维修、存储和运输技术要求标准解读：关键要求、适用范围与落地建议",
            angle="围绕政策文件的关键信号、核心要求与落地建议组织内容。",
            target_takeaway="帮助读者理解标准背景与实施影响。",
            audience="热泵行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="标准背景与适用范围",
                    objective="说明标准启动背景、适用对象与关注场景。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["标准启动背景", "适用对象"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-1",
                            title="标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
                            summary="中国节能协会热泵专业委员会召开标准编制启动会。",
                            source_type="internal",
                            source_name="Local KB",
                            query="标准解读",
                            url="kb://policy-standard",
                            tags=["标准"],
                        )
                    ],
                    writing_hint="先说明背景，再结合证据展开。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=["标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard"],
            call_to_action="欢迎进一步交流。",
        ),
        draft_article="# 标题\n\n## 标准背景与适用范围\n《标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制》意味着相关规则已进入明确化阶段。\n\n## 结语\n欢迎交流。\n\n## 参考线索\n- 标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert not any("遗漏了已分配的主证据" in issue for issue in state.review_report.issues)


def test_reviewer_agent_flags_cross_section_evidence_leakage() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵安装、维修、存储和运输技术要求标准解读：关键要求、适用范围与落地建议",
            angle="围绕政策文件的关键信号、核心要求与落地建议组织内容。",
            target_takeaway="帮助读者理解标准背景与实施影响。",
            audience="热泵行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="标准背景与适用范围",
                    objective="说明标准启动背景、适用对象与关注场景。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["标准启动背景", "适用对象"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-1",
                            title="标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
                            summary="中国节能协会热泵专业委员会召开标准编制启动会。",
                            source_type="internal",
                            source_name="Local KB",
                            query="标准解读",
                            url="kb://policy-standard",
                            tags=["标准"],
                        )
                    ],
                    writing_hint="先说明背景，再结合证据展开。",
                ),
                SectionMaterial(
                    heading="落地建议与后续关注点",
                    objective="给出实施建议，并提示后续值得跟踪的工作。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["准备动作", "后续进度"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-2",
                            title="鼓励应用高效热泵！五部委联合发布《关于开展零碳工厂建设工作的指导意见》的通知",
                            summary="五部门联合印发《关于开展零碳工厂建设工作的指导意见》。",
                            source_type="internal",
                            source_name="Local KB",
                            query="零碳工厂 指导意见",
                            url="kb://policy-notice",
                            tags=["通知"],
                        )
                    ],
                    writing_hint="先说明建议，再结合证据展开。",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[
                "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard",
                "鼓励应用高效热泵！五部委联合发布《关于开展零碳工厂建设工作的指导意见》的通知 -> kb://policy-notice",
            ],
            call_to_action="欢迎进一步交流。",
        ),
        draft_article="# 标题\n\n## 标准背景与适用范围\n参考线索显示：中国节能协会热泵专业委员会召开标准编制启动会。并且五部门联合印发《关于开展零碳工厂建设工作的指导意见》。\n\n## 落地建议与后续关注点\n参考线索显示：五部门联合印发《关于开展零碳工厂建设工作的指导意见》。\n\n## 结语\n欢迎交流。\n\n## 参考线索\n- 标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard\n- 鼓励应用高效热泵！五部委联合发布《关于开展零碳工厂建设工作的指导意见》的通知 -> kb://policy-notice",
        status=TaskStatus.REVIEWING,
        current_node="writer",
    )

    asyncio.run(ReviewerAgent().run(state))

    assert state.review_report is not None
    assert state.review_report.passed is False
    assert any("越界引用了不属于本节的证据" in issue for issue in state.review_report.issues)
