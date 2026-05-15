"""Minimal tests for the WriterAgent."""

import asyncio

from app.llm.base import BaseLLMClient, LLMResponse
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.agents.synthesizer import SynthesizeAgent
from app.agents.writer import WriterAgent
from app.core.router import Router
from app.schemas.article import SectionMaterial, WriterMaterialPack
from app.schemas.content import SectionSource
from app.schemas.evidence import EvidenceItem
from app.schemas.task_card import RunState, TaskCard, TaskStatus


class FakeLLMClient(BaseLLMClient):
    def __init__(self, content: str = "# fake draft") -> None:
        self.content = content
        self.messages = []

    async def generate(self, messages):
        self.messages = messages
        return LLMResponse(content=self.content, raw={})


class SequencedLLMClient(BaseLLMClient):
    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.calls = []

    async def generate(self, messages):
        self.calls.append(messages)
        content = self.contents.pop(0)
        return LLMResponse(content=content, raw={})


def test_writer_agent_generates_draft_article() -> None:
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
    result = asyncio.run(WriterAgent().run(state))

    assert result.success is True
    assert result.agent_name == "writer"
    assert result.next_node == "reviewer"
    assert state.status == TaskStatus.REVIEWING
    assert state.current_node == "writer"
    assert state.draft_article is not None
    assert state.writer_material_pack is not None
    assert state.writer_material_pack.proposed_title in state.draft_article
    assert "## 结语" in state.draft_article
    assert "## 参考线索" in state.draft_article


def test_writer_agent_requires_material_pack() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="行业从业者",
            goal="输出趋势解读",
            require_external_research=True,
        )
    )

    try:
        asyncio.run(WriterAgent().run(state))
    except ValueError as exc:
        assert "writer_material_pack" in str(exc)
    else:
        raise AssertionError("WriterAgent should require writer_material_pack first.")


def test_end_to_end_workflow_reaches_draft_article() -> None:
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
        raise AssertionError("Unsupported herb topic should be blocked before drafting.")


def test_writer_agent_prefers_first_section_evidence_in_rules_mode() -> None:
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
            target_takeaway="帮助读者快速理解标准背景与实施关注点。",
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
                            summary="标准编制启动会已经召开。",
                            source_type="internal",
                            source_name="Local KB",
                            query="标准解读",
                            url="kb://policy-standard",
                            tags=["标准"],
                        ),
                        EvidenceItem(
                            item_id="internal-2",
                            title="关于开展零碳工厂建设工作的指导意见的通知",
                            summary="五部委联合印发相关通知。",
                            source_type="internal",
                            source_name="Local KB",
                            query="标准解读 通知",
                            url="kb://policy-notice",
                            tags=["通知"],
                        ),
                    ],
                    writing_hint="先说明背景，再结合证据展开。",
                )
            ],
            global_writing_guidance=["先围绕提纲写作，再使用证据支撑关键判断。"],
            citation_notes=[
                "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard",
                "关于开展零碳工厂建设工作的指导意见的通知 -> kb://policy-notice",
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "标准编制启动会已经召开" in state.draft_article
    assert "五部委联合印发相关通知。" not in state.draft_article


def test_writer_agent_technical_rules_mode_renders_secondary_evidence_support() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            require_internal_knowledge=True,
            require_external_research=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温除湿干化技术在食品加工中的应用：技术原理、应用边界与实施建议",
            angle="围绕技术原理、参数边界与落地应用组织内容。",
            target_takeaway="帮助读者理解技术原理与实施边界。",
            audience="食品加工企业负责人",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="技术原理与参数边界",
                    objective="解释核心技术机理，并明确参数只能写到可核验边界。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["核心工艺与关键模块", "温湿度、能耗、质量指标的可核验边界"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="ext-1",
                            title="技术创新-广东吉康",
                            summary="介绍低温热泵干化的极干空气、闭式循环与热回收技术路径。",
                            excerpt="低温热泵干化通过极干空气和闭式循环，提高热量利用效率并控制干化品质。",
                            source_type="external",
                            source_name="广东吉康",
                            source_id="gdjikang_technical",
                            source_category="technical",
                            query="低温除湿干化技术在食品加工中的应用 技术创新",
                            url="https://www.gdjikang.com/pages_14/",
                            tags=["极干空气", "闭式循环"],
                            doc_type="internal",
                            doc_subtype="internal.technical",
                        ),
                        EvidenceItem(
                            item_id="internal-2",
                            title="从实验室到生产应用：吉康环境产学研融合破解低温干化设备能效评估难题",
                            summary="文章围绕标准污泥的实用性和低温干化机组能效测试流程提出技术改进建议。",
                            excerpt="围绕标准污泥的实用性和低温干化机组能效测试流程提出技术改进建议。",
                            source_type="internal",
                            source_name="Local KB",
                            source_id="local_kb",
                            source_category="internal",
                            query="低温除湿干化技术在食品加工中的应用",
                            url="kb://lab-to-production",
                            tags=["低温干化", "能效评估", "测试"],
                            doc_type="internal",
                            doc_subtype="internal.technical",
                        ),
                    ],
                    writing_hint="先说明技术原理，再说明参数边界。",
                ),
                SectionMaterial(
                    heading="质量控制与实施建议",
                    objective="收束到小试验证、质量控制与落地建议。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["质量控制与验证方法", "实施路径与下一步建议"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="ext-2",
                            title="跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货",
                            summary="此次与佛山某食品公司的合作，是吉康首次将低温干化技术应用于食品加工场景。",
                            excerpt="公开线索显示，项目围绕食品加工场景完成现场勘察、方案优化、工艺标准确认、质检与交付。",
                            source_type="external",
                            source_name="广东吉康",
                            source_id="gdjikang_technical",
                            source_category="technical",
                            query="低温除湿干化技术在食品加工中的应用 案例",
                            url="https://www.gdjikang.com/news_28/808.html",
                            tags=["低温干化", "改造方案", "质检", "交付"],
                            doc_type="internal",
                            doc_subtype="internal.technical",
                        ),
                        EvidenceItem(
                            item_id="internal-3",
                            title="发货快讯|吉康低温干化设备奔赴光大水务江苏项目！",
                            summary="订单落地后，吉康环境各部门凝心聚力、通力配合，以精细化管理把控生产全流程，既保障产品质量过硬，又精准满足客户交货期限要求，圆满完成阶段性交付。",
                            excerpt="订单落地后，吉康环境各部门凝心聚力、通力配合，以精细化管理把控生产全流程，既保障产品质量过硬，又精准满足客户交货期限要求，圆满完成阶段性交付。",
                            source_type="internal",
                            source_name="Local KB",
                            source_id="local_kb",
                            source_category="internal",
                            query="低温除湿干化技术在食品加工中的应用 发货 交付 质检",
                            url="https://www.gdjikang.com/news_28/807.html",
                            tags=["交付", "质检", "发货"],
                            doc_type="internal",
                            doc_subtype="internal.technical",
                        ),
                    ],
                    writing_hint="先说明质量控制，再说明实施建议。",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[
                "技术创新-广东吉康 -> https://www.gdjikang.com/pages_14/",
                "从实验室到生产应用：吉康环境产学研融合破解低温干化设备能效评估难题 -> kb://lab-to-production",
                "跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货 -> https://www.gdjikang.com/news_28/808.html",
                "发货快讯|吉康低温干化设备奔赴光大水务江苏项目！ -> https://www.gdjikang.com/news_28/807.html",
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "能效评估这些可核验指标" in state.draft_article
    assert "按工艺标准组织生产、落实质检，到按期交付和进入安装调试" in state.draft_article


def test_writer_agent_skips_navigation_style_evidence_fact_and_outline_fallback() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="输出一篇技术解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="中药材低温除湿干化技术解读",
            angle="围绕技术原理与落地参数展开。",
            target_takeaway="帮助读者快速理解关键工艺参数。",
            audience="中药材加工企业负责人",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="工艺参数与控制重点",
                    objective="说明关键参数与控制逻辑。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["温度", "湿度"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-1",
                            title="中药材低温除湿干化工艺要点",
                            summary="首页 > 政务公开 > 政策文件 > 文件发布 > 通知",
                            excerpt="................................................................................",
                            source_type="internal",
                            source_name="Local KB",
                            query="中药材 低温除湿 干化 工艺",
                            url="kb://technical-guide",
                            tags=["中药材", "干化", "工艺"],
                        )
                    ],
                    writing_hint="先说明工艺重点，再展开参数控制。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=["中药材低温除湿干化工艺要点 -> kb://technical-guide"],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "首页 >" not in state.draft_article
    assert "........" not in state.draft_article
    assert "本节围绕" not in state.draft_article


def test_writer_agent_drops_fragmentary_hash_prefixed_evidence_fact() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温干化技术方案",
            audience="行业从业者",
            goal="输出一篇技术解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温干化技术方案：技术原理、应用边界与实施建议",
            angle="围绕技术原理与落地场景展开。",
            target_takeaway="帮助读者理解技术场景与原理边界。",
            audience="行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="工艺场景与现实问题",
                    objective="说明工艺场景与现实问题。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["场景", "痛点"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="external-1",
                            title="跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货-广东吉康",
                            summary="##污泥低温干化处理设备。首页",
                            excerpt="##污泥低温干化处理设备。首页",
                            source_type="external",
                            source_name="广东吉康",
                            query="低温干化技术方案 案例",
                            url="https://www.gdjikang.com/news_28/808.html",
                            tags=["低温干化", "案例"],
                            doc_type="internal",
                            doc_subtype="internal.technical",
                        )
                    ],
                    writing_hint="先说明场景，再说明问题。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=[
                "跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货-广东吉康 -> https://www.gdjikang.com/news_28/808.html"
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "##污泥低温干化处理设备。首页" not in state.draft_article
    assert "首页" not in state.draft_article.split("## 参考线索", 1)[0]


def test_writer_agent_disables_contextual_fallback_when_technical_topic_has_no_direct_domain_anchor() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="输出一篇技术解读文章",
            require_internal_knowledge=True,
        ),
        internal_context=[
            EvidenceItem(
                item_id="internal-1",
                title="低温除湿干化设备工作原理",
                summary="通过闭式循环与除湿冷源形成低温干化环境。",
                excerpt="通过闭式循环与除湿冷源形成低温干化环境。",
                source_type="internal",
                source_name="Local KB",
                query="低温除湿 干化",
                url="kb://generic-drying",
                tags=["干化", "除湿", "工艺"],
            )
        ],
        writer_material_pack=WriterMaterialPack(
            proposed_title="低温除湿干化技术在中药材加工中的应用",
            angle="围绕技术原理与实施边界展开。",
            target_takeaway="帮助读者理解当前证据边界。",
            audience="中药材加工企业负责人",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="工艺场景与现实问题",
                    objective="说明当前场景与痛点。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["场景", "痛点"],
                    selected_evidence=[],
                    writing_hint="证据不足时保持保守。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "低温除湿干化设备工作原理" not in state.draft_article
    assert "现有公开线索还不足以支撑具体工艺细节或定量结论" in state.draft_article


def test_writer_agent_company_intro_rules_mode_renders_substantive_support() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康环境公司介绍",
            audience="潜在客户",
            goal="输出一篇企业介绍文章",
            keywords=["吉康环境", "公司", "介绍"],
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="吉康环境公司介绍：企业定位、产品体系与客户价值",
            angle="围绕企业定位、产品体系与客户价值组织内容。",
            target_takeaway="帮助潜在客户快速理解公司定位和方案能力。",
            audience="潜在客户",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="企业背景与业务定位",
                    objective="说明公司定位、成立背景和主营方向。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["企业成立背景与团队积累", "聚焦的核心业务方向"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-1",
                            title="荣达吉康品牌简介,污泥干化设备十大品牌,污泥处理设备,污泥烘干设备-广东吉康",
                            summary="广东吉康环境系统科技有限公司成立于2018年，由拥有30余年暖通制冷领域实战经验的核心团队牵头，联合环保资深专家共同出资组建，是一家集研发、生产、销售、售后服务为一体的技术驱动型服务企业。",
                            source_type="internal",
                            source_name="Local KB",
                            query="吉康环境 公司介绍",
                            url="https://www.gdjikang.com/pages_7/",
                            tags=["公司简介"],
                            doc_type="about",
                            doc_subtype="about.organization",
                        )
                    ],
                    writing_hint="先交代企业背景，再说明业务定位。",
                ),
                SectionMaterial(
                    heading="产品体系与核心能力",
                    objective="介绍产品线、方案能力和适用场景。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["主要机组或方案体系", "适用行业与场景能力"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-2",
                            title="污泥干化,污泥干化机,污泥干化机厂家-中小型涡旋式-广东吉康",
                            summary="设备整体精简，一体化设计，智能可控，适用于不同行业污泥干化减量场合。",
                            source_type="internal",
                            source_name="Local KB",
                            query="吉康环境 公司介绍",
                            url="https://www.gdjikang.com/pages_17/",
                            tags=["中小型", "智能可控"],
                            doc_type="internal",
                            doc_subtype="internal.technical",
                        )
                    ],
                    writing_hint="先说明产品体系，再说明核心能力。",
                ),
                SectionMaterial(
                    heading="客户价值与合作建议",
                    objective="总结企业价值并给出合作导向。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["客户可获得的核心价值", "适合进一步沟通的方向"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="internal-3",
                            title="市政、化工、医药、造纸、电镀、纺织 污泥处理工程案例,污泥干化应用,污泥干燥设备,低温污泥干燥机,污泥处理设备哪个牌子好-广东吉康",
                            summary="项目名称：山东京博中聚新材料有限公司。施工时间：2022年4月。",
                            source_type="internal",
                            source_name="Local KB",
                            query="吉康环境 公司介绍",
                            url="https://www.gdjikang.com/cases_21/",
                            tags=["案例", "项目"],
                            doc_type="internal",
                            doc_subtype="internal.case_collection",
                        )
                    ],
                    writing_hint="先说明客户价值，再说明合作建议。",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "四大系列机组" not in state.draft_article or "产品体系" in state.draft_article
    assert "一体化设计" in state.draft_article
    assert "智能可控" in state.draft_article
    assert "已经把方案落到市政、化工、医药、电镀、纺织等不同污泥处理案例中" in state.draft_article
    assert "更适合继续补充与本节目标直接相关且可核验的说明" not in state.draft_article


def test_writer_agent_strips_policy_breadcrumb_noise_from_evidence_fact() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="输出一篇政策解读文章",
            require_internal_knowledge=True,
            require_external_research=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵政策解读：关键信号、现实影响与应对建议",
            angle="围绕政策文件的关键信号、核心要求与落地建议组织内容。",
            target_takeaway="帮助读者理解热泵政策方向。",
            audience="市场推广负责人",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="行业背景与现实问题",
                    objective="解释政策背景与行业信号。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=["政策方向", "行业背景"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="external-1",
                            title="国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
                            summary="首页>政务公开>解读>政策解读。国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
                            excerpt="首页>政务公开>解读>政策解读。国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
                            source_type="external",
                            source_name="国家发改委",
                            source_id="ndrc_policy",
                            source_category="policy",
                            query="热泵行业政策动态",
                            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html",
                            doc_subtype="policy.guide",
                            tags=["行动方案", "政策解读"],
                        )
                    ],
                    writing_hint="先解释政策背景。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=[
                "国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》 -> https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html"
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "首页>" not in state.draft_article
    assert "政务公开>解读>政策解读" not in state.draft_article


def test_writer_agent_policy_sections_get_distinct_support_paragraphs() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="行业从业者",
            goal="输出一篇政策解读文章",
            require_internal_knowledge=True,
            require_external_research=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵政策解读：关键信号、现实影响与应对建议",
            angle="围绕政策文件的关键信号、核心要求与落地建议组织内容。",
            target_takeaway="帮助读者理解热泵政策方向、实施影响与下一步建议。",
            audience="行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="行业背景与现实问题",
                    objective="解释政策背景与行业信号。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=["政策方向", "行业背景"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="ext-1",
                            title="国家发展改革委等部门关于印发《推动热泵行业高质量发展行动方案》的通知",
                            summary="正式通知明确了热泵行业发展的重点方向。",
                            excerpt="通知围绕绿色转型、节能改造与重点任务作出部署。",
                            source_type="external",
                            source_name="国家发改委",
                            source_id="ndrc_policy",
                            source_category="policy",
                            query="热泵行业政策动态",
                            url="https://www.ndrc.gov.cn/notice",
                            doc_subtype="policy.notice",
                            tags=["通知", "行动方案"],
                        )
                    ],
                    writing_hint="先解释政策背景。",
                ),
                SectionMaterial(
                    heading="企业方案如何响应这些变化",
                    objective="解释企业响应与实施关注点。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=["执行抓手", "实施影响"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="ext-2",
                            title="国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
                            summary="答记者问解释政策背景、重点任务和执行抓手。",
                            excerpt="答记者问进一步解释政策推出原因与推进重点。",
                            source_type="external",
                            source_name="国家发改委",
                            source_id="ndrc_policy",
                            source_category="policy",
                            query="热泵行业政策动态",
                            url="https://www.ndrc.gov.cn/qa",
                            doc_subtype="policy.guide",
                            tags=["答记者问", "解读"],
                        )
                    ],
                    writing_hint="先解释企业如何响应。",
                ),
                SectionMaterial(
                    heading="落地价值与下一步建议",
                    objective="解释落地价值与后续建议。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=["应用价值", "下一步建议"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="ext-3",
                            title="推动热泵行业高质量发展行动方案解读之二",
                            summary="解读之二重点讨论绿色转型、应用价值和后续关注点。",
                            excerpt="解读之二将政策要求延展到绿色转型与应用价值。",
                            source_type="external",
                            source_name="国家发改委",
                            source_id="ndrc_policy",
                            source_category="policy",
                            query="热泵行业政策动态",
                            url="https://www.ndrc.gov.cn/guide2",
                            doc_subtype="policy.guide",
                            tags=["解读之二", "绿色转型"],
                        )
                    ],
                    writing_hint="先解释落地价值。",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[
                "国家发展改革委等部门关于印发《推动热泵行业高质量发展行动方案》的通知 -> https://www.ndrc.gov.cn/notice",
                "国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问 -> https://www.ndrc.gov.cn/qa",
                "推动热泵行业高质量发展行动方案解读之二 -> https://www.ndrc.gov.cn/guide2",
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "主管部门已经把热泵放进绿色转型与节能改造的政策议程中" in state.draft_article
    assert "答记者问类材料通常用来解释政策为什么推出" in state.draft_article
    assert "解读材料更适合承担“实施价值与下一步建议”的角色" in state.draft_article


def test_writer_agent_removes_policy_meta_lines_and_speculative_frames() -> None:
    llm_client = SequencedLLMClient(
        contents=[
            "\n".join(
                [
                    "# 2024热泵行业政策大揭秘：这些趋势将决定你的市场布局！",
                    "",
                    "围绕“热泵行业政策动态”，本文面向市场推广负责人展开分析，重点从2024年热泵行业政策风向切入。",
                    "",
                    "## 政策背景与导向",
                    "《推动热泵行业高质量发展行动方案》可作为本节判断的直接依据，正文表述应以其中可核验的信息为准。",
                    "围绕1. 河北、山东等地补贴额度，当前可直接核验的证据仍然有限。正文宜先说明已知边界和后续关注点，避免写成未经核验的确定性结论。",
                    "",
                    "## 结语",
                    "欢迎进一步交流。",
                    "",
                    "## 参考线索",
                    "- 推动热泵行业高质量发展行动方案 -> https://example.com/policy",
                ]
            )
        ]
    )
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            require_internal_knowledge=True,
            require_external_research=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵行业政策动态：关键信号、现实影响与应对建议",
            angle="围绕政策文件的关键信号、核心要求与落地建议组织内容。",
            target_takeaway="帮助读者把握热泵政策变化。",
            audience="市场推广负责人",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="政策背景与导向",
                    objective="说明政策提出的背景和导向。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=["政策导向", "行业信号"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="external-1",
                            title="推动热泵行业高质量发展行动方案",
                            summary="方案明确重点方向，并提出实施路径与重点任务。",
                            source_type="external",
                            source_name="国家发改委",
                            query="热泵行业政策动态",
                            url="https://example.com/policy",
                            tags=["政策"],
                        )
                    ],
                    writing_hint="先说明政策背景，再展开影响。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=["推动热泵行业高质量发展行动方案 -> https://example.com/policy"],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent(llm_client=llm_client).run(state))

    assert state.draft_article is not None
    assert "2024热泵行业政策大揭秘" not in state.draft_article
    assert "可作为本节判断的直接依据" not in state.draft_article
    assert "正文宜先说明已知边界和后续关注点" not in state.draft_article
    assert "河北、山东" not in state.draft_article


def test_writer_agent_llm_prompt_requires_section_local_evidence() -> None:
    llm_client = FakeLLMClient(
        content="\n".join(
            [
                "# 热泵标准解读",
                "",
                "## 结语",
                "欢迎进一步交流。",
                "",
                "## 参考线索",
                "- 暂无可用参考线索。",
            ]
        )
    )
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
            target_takeaway="帮助读者快速理解标准背景与实施关注点。",
            audience="热泵行业从业者",
            tone="professional",
            sections=[],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent(llm_client=llm_client).run(state))

    assert llm_client.messages
    assert "文末必须包含“## 参考线索”章节，并逐条列出可追溯线索" in llm_client.messages[0].content
    assert "禁止输出“根据XX线索”“参考线索显示”这类检索腔模板句" in llm_client.messages[0].content
    assert "每个章节的第一段就要消化该章节主证据" in llm_client.messages[0].content
    assert "禁止把英文 angle、planning 说明、audience 提示漏进标题、导语或正文" in llm_client.messages[0].content


def test_writer_agent_llm_enforces_contract_before_repair_if_possible() -> None:
    llm_client = SequencedLLMClient(
        contents=[
            "\n".join(
                [
                    "# 热泵标准解读",
                    "",
                    "写作原则上，将重点遵循：先围绕提纲写作。",
                    "",
                    "## 标准背景与适用范围",
                    "先说明“先说明背景，再结合证据展开。”",
                ]
            ),
            "\n".join(
                [
                    "# 热泵标准解读",
                    "",
                    "文章围绕标准背景与适用范围展开，重点说明标准启动背景和行业关注点。",
                    "",
                    "## 标准背景与适用范围",
                    "《标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制》显示，标准编制启动会已经召开，这意味着相关技术要求正在进入更明确的规则化阶段。",
                    "",
                    "## 结语",
                    "欢迎进一步交流。",
                    "",
                    "## 参考线索",
                    "- 标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard",
                ]
            ),
        ]
    )
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵标准解读",
            angle="围绕标准背景与适用范围展开。",
            target_takeaway="帮助读者快速理解标准背景。",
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
                            summary="标准编制启动会已经召开。",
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
            global_writing_guidance=["先围绕提纲写作，再使用证据支撑关键判断。"],
            citation_notes=[
                "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard"
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent(llm_client=llm_client).run(state))

    assert state.writer_mode == "spark"
    assert state.draft_article is not None
    assert "## 参考线索" in state.draft_article
    assert "写作原则上" not in state.draft_article
    assert "先说明“" not in state.draft_article
    assert "根据" not in state.draft_article.split("## 参考线索", 1)[0]
    assert "参考线索显示" not in state.draft_article
    assert "标准编制启动会已经召开" in state.draft_article
    assert len(llm_client.calls) == 1


def test_writer_agent_llm_enforces_missing_references_and_primary_evidence() -> None:
    llm_client = SequencedLLMClient(
        contents=[
            "# 标题\n\n## 标准背景与适用范围\n",
            "\n".join(
                [
                    "# 热泵标准解读",
                    "",
                    "围绕标准背景与适用范围展开，帮助读者快速理解标准背景。",
                    "",
                    "## 标准背景与适用范围",
                    "《标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制》显示，标准编制启动会已经召开。",
                    "",
                    "## 结语",
                    "欢迎进一步交流。",
                    "",
                    "## 参考线索",
                    "- 标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard",
                ]
            ),
        ]
    )
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵标准解读",
            angle="围绕标准背景与适用范围展开。",
            target_takeaway="帮助读者快速理解标准背景。",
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
                            summary="标准编制启动会已经召开。",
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
            citation_notes=[
                "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard"
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent(llm_client=llm_client).run(state))

    assert state.writer_mode == "spark"
    assert state.draft_article is not None
    assert "## 参考线索" in state.draft_article
    assert "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制提到" in state.draft_article
    assert "根据" not in state.draft_article.split("## 参考线索", 1)[0]
    assert not state.runtime_warnings


def test_writer_agent_company_advantage_fallback_avoids_generic_conservative_template() -> None:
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
                    key_points=["典型污泥类型与处理场景", "高含水率、能耗、减量化等现场痛点"],
                    selected_evidence=[],
                    writing_hint="先落场景边界，再说明适配问题。",
                ),
                SectionMaterial(
                    heading="核心优势与关键能力",
                    objective="提炼设备在热源组织、系统设计和运行控制上的可核验优势。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["热源组织方式", "闭式循环与运行控制"],
                    selected_evidence=[],
                    writing_hint="先写设备能力，再写能力边界。",
                ),
                SectionMaterial(
                    heading="实施价值与选型建议",
                    objective="收束到适用客户类型、实施价值和选型核查项。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["适合优先评估的客户类型与工况", "热源条件、污泥性质、验证资料等选型核查项"],
                    selected_evidence=[],
                    writing_hint="先写选型核查项，再写实施建议。",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "更稳妥的写法，是先说明已知事实、适用边界与后续关注点" not in state.draft_article
    assert "这类设备的讨论重点，不应停留在“设备好不好”这类泛化判断" in state.draft_article
    assert "这一节更适合把优势收束到可核验的系统能力" in state.draft_article


def test_writer_agent_technical_fallback_uses_different_detail_lines_by_section_role() -> None:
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
            target_takeaway="帮助读者理解技术路径与实施边界。",
            audience="行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="工艺场景与现实问题",
                    objective="说明场景痛点。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["传统工艺的现实痛点", "更可控的技术路径"],
                    selected_evidence=[],
                    writing_hint="",
                ),
                SectionMaterial(
                    heading="技术原理与参数边界",
                    objective="解释原理与参数边界。",
                    source_preference=SectionSource.HYBRID,
                    key_points=["核心工艺与关键模块", "温湿度与能耗边界"],
                    selected_evidence=[],
                    writing_hint="",
                ),
                SectionMaterial(
                    heading="质量控制与实施建议",
                    objective="说明验证与实施。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["质量控制与验证方法", "实施路径与下一步建议"],
                    selected_evidence=[],
                    writing_hint="",
                ),
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    assert "拆成物料特性、现有热源条件、处理目标和现场约束四类问题" in state.draft_article
    assert "收束到热源组织方式、循环路径、关键控制点和可核验参数边界" in state.draft_article
    assert "落到试验方案、监测口径、质检记录和实施核查项" in state.draft_article


def test_writer_agent_removes_english_planning_leakage_and_prepends_primary_evidence() -> None:
    llm_client = SequencedLLMClient(
        contents=[
            "\n".join(
                [
                    "# 热泵标准解读",
                    "",
                    "Practical compliance guide highlighting critical technical requirements.",
                    "",
                    "## 标准背景与适用范围",
                    "Practical compliance guide highlighting critical technical requirements.",
                    "标准启动背景值得关注。",
                    "",
                    "## 结语",
                    "欢迎进一步交流。",
                    "",
                    "## 参考线索",
                    "- 标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard",
                ]
            )
        ]
    )
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵标准解读",
            angle="Practical compliance guide highlighting critical technical requirements.",
            target_takeaway="帮助读者快速理解标准背景。",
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
                            summary="标准编制启动会已经召开。",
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
            citation_notes=[
                "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制 -> kb://policy-standard"
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent(llm_client=llm_client).run(state))

    assert state.draft_article is not None
    assert "Practical compliance guide" not in state.draft_article
    assert "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制提到" in state.draft_article
    section_body = state.draft_article.split("## 标准背景与适用范围", 1)[1].split("## 结语", 1)[0].strip()
    assert section_body.startswith("标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制提到")


def test_writer_agent_replaces_marketing_conclusion_with_safe_conclusion() -> None:
    llm_client = SequencedLLMClient(
        contents=[
            "\n".join(
                [
                    "# 热泵行业政策动态",
                    "",
                    "围绕热泵行业政策动态，本文面向市场推广负责人展开分析。",
                    "",
                    "## 政策背景与导向",
                    "《推动热泵行业高质量发展行动方案》显示，政策重点在于推广应用与产业升级。",
                    "",
                    "## 结语",
                    "点击获取完整版《2023-2025热泵政策影响评估报告》，内含独家市场份额预测模型",
                    "",
                    "## 参考线索",
                    "- 推动热泵行业高质量发展行动方案 -> https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html",
                ]
            )
        ]
    )
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            require_internal_knowledge=True,
            require_external_research=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵行业政策动态",
            angle="围绕政策文件的关键信号、核心要求与落地建议组织内容。",
            target_takeaway="帮助读者把握热泵政策变化与后续动作。",
            audience="市场推广负责人",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="政策背景与导向",
                    objective="说明政策背景与导向。",
                    source_preference=SectionSource.EXTERNAL,
                    key_points=["政策导向", "推广应用"],
                    selected_evidence=[
                        EvidenceItem(
                            item_id="external-1",
                            title="推动热泵行业高质量发展行动方案",
                            summary="政策重点在于推广应用与产业升级。",
                            source_type="external",
                            source_name="国家发改委",
                            query="热泵行业政策动态",
                            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html",
                            tags=["行动方案", "政策"],
                        )
                    ],
                    writing_hint="先说明政策背景，再展开影响。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=[
                "推动热泵行业高质量发展行动方案 -> https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html"
            ],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent(llm_client=llm_client).run(state))

    assert state.draft_article is not None
    conclusion = state.draft_article.split("## 结语", 1)[1].split("## 参考线索", 1)[0]
    assert "点击获取" not in conclusion
    assert "独家市场份额预测模型" not in conclusion
    assert "持续跟踪正式文件" in conclusion


def test_writer_agent_uses_natural_conservative_body_when_section_has_no_evidence() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="生成一篇公众号标准解读稿",
            require_internal_knowledge=True,
        ),
        writer_material_pack=WriterMaterialPack(
            proposed_title="热泵安装、维修、存储和运输技术要求标准解读",
            angle="围绕标准适用边界与实操风险展开。",
            target_takeaway="帮助读者理解当前证据边界。",
            audience="热泵行业从业者",
            tone="professional",
            sections=[
                SectionMaterial(
                    heading="安装与维修要求",
                    objective="说明安装与维修环节的关键要求。",
                    source_preference=SectionSource.INTERNAL,
                    key_points=["安装要求", "维修要求"],
                    selected_evidence=[],
                    writing_hint="围绕现行标准展开。",
                )
            ],
            global_writing_guidance=[],
            citation_notes=[],
            call_to_action="欢迎进一步交流。",
        ),
    )

    asyncio.run(WriterAgent().run(state))

    assert state.draft_article is not None
    section_body = state.draft_article.split("## 安装与维修要求", 1)[1].split("## 结语", 1)[0]
    assert "现有公开线索还不足以支撑现行条款层面的细化解读" in section_body
    assert "本节围绕" not in section_body
