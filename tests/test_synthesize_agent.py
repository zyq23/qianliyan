"""Minimal tests for the SynthesizeAgent."""

import asyncio

from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.agents.synthesizer import SynthesizeAgent
from app.core.router import Router
from app.schemas.evidence import EvidenceItem
from app.schemas.task_card import RunState, TaskCard, TaskStatus


def test_synthesize_agent_builds_writer_material_pack() -> None:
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
    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert result.agent_name == "synthesizer"
    assert result.next_node == "writer"
    assert state.status == TaskStatus.WRITING
    assert state.current_node == "synthesizer"
    assert state.writer_material_pack is not None
    assert state.writer_material_pack.proposed_title
    assert len(state.writer_material_pack.sections) == 3
    assert len(state.writer_material_pack.citation_notes) > 0
    assert any(
        section.selected_evidence for section in state.writer_material_pack.sections
    )


def test_synthesize_agent_requires_evidence() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="行业从业者",
            goal="输出趋势解读",
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))

    try:
        asyncio.run(SynthesizeAgent().run(state))
    except ValueError as exc:
        assert "evidence" in str(exc)
    else:
        raise AssertionError("SynthesizeAgent should require evidence before synthesis.")


def test_synthesize_agent_dedupes_duplicate_evidence_and_prefers_intent_matched_subtype() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            keywords=["标准", "技术要求", "安装"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
            summary="标准编制启动，涉及安装、维修、存储和运输环节。",
            source_type="internal",
            source_name="Local KB",
            query="热泵安装、维修、存储和运输技术要求标准解读",
            url="kb://policy-standard",
            tags=["标准", "技术要求"],
            score=3.0,
            excerpt="标准编制启动，涉及安装、维修、存储和运输环节。",
            doc_type="policy",
            doc_subtype="policy.standard",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
            summary="这是同一篇文档的重复召回。",
            source_type="internal",
            source_name="Local KB",
            query="热泵安装、维修、存储和运输技术要求标准解读 输出一篇标准解读文章",
            url="kb://policy-standard",
            tags=["标准", "技术要求"],
            score=2.5,
            excerpt="这是同一篇文档的重复召回。",
            doc_type="policy",
            doc_subtype="policy.standard",
        ),
        EvidenceItem(
            item_id="internal-3",
            title="关于开展零碳工厂建设工作的指导意见的通知",
            summary="政策通知，偏通知解读。",
            source_type="internal",
            source_name="Local KB",
            query="热泵安装、维修、存储和运输技术要求标准解读 通知",
            url="kb://policy-notice",
            tags=["通知", "政策"],
            score=2.7,
            excerpt="政策通知，偏通知解读。",
            doc_type="policy",
            doc_subtype="policy.notice",
        ),
        EvidenceItem(
            item_id="internal-4",
            title="国家能源局：鼓励用热（冷）需求旺盛的产业园区，通过热泵供热（制冷）等方式，打造以新能源为主体的多能耦合综合供能站。",
            summary="政策指导意见，偏实施影响与应用方向。",
            source_type="internal",
            source_name="Local KB",
            query="新能源供暖 热泵 指导意见",
            url="kb://policy-guide",
            tags=["指导意见", "供热", "应用"],
            score=2.6,
            excerpt="政策指导意见，偏实施影响与应用方向。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert [len(section.selected_evidence) for section in state.writer_material_pack.sections] == [1, 0, 0]
    assert state.writer_material_pack.sections[0].selected_evidence[0].url == "kb://policy-standard"


def test_synthesize_agent_policy_general_prefers_official_policy_over_event_signal() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="推动热泵行业高质量发展 | 2025中国热泵行业年会盛大召开",
            summary="年会推动相关政策落地实施。",
            source_type="internal",
            source_name="www.chpa.org.cn",
            source_id="chpa_industry",
            source_category="industry_news",
            query="热泵行业政策动态",
            url="https://www.chpa.org.cn/news/detail/8739.html",
            tags=["年会", "热泵"],
            score=3.2,
            excerpt="年会推动相关政策落地实施。",
            doc_type="news",
            doc_subtype="event.annual_meeting",
        )
    ]
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
            summary="方案明确重点方向，并提出实施路径与重点任务。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html",
            tags=["行动方案", "政策"],
            score=2.5,
            excerpt="方案明确重点方向，并提出实施路径与重点任务。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
        EvidenceItem(
            item_id="external-2",
            title="关于推进热泵示范应用的通知",
            summary="通知明确申报要求和支持方向。",
            source_type="external",
            source_name="中国政府网政策",
            source_id="gov_cn_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.gov.cn/zhengce/2026-04/02/content_123456.htm",
            tags=["通知", "申报"],
            score=2.4,
            excerpt="2026年4月2日发布通知，明确申报要求和支持方向。",
            doc_type="policy",
            doc_subtype="policy.notice",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    first_section = state.writer_material_pack.sections[0]
    second_section = state.writer_material_pack.sections[1]
    third_section = state.writer_material_pack.sections[2]
    assert first_section.selected_evidence
    assert second_section.selected_evidence
    assert third_section.selected_evidence
    assert first_section.selected_evidence[0].source_id == "ndrc_policy"
    assert second_section.selected_evidence[0].source_id in {"ndrc_policy", "gov_cn_policy"}
    assert second_section.selected_evidence[0].doc_subtype != "event.annual_meeting"
    assert third_section.selected_evidence[0].source_id in {"ndrc_policy", "gov_cn_policy"}
    assert not third_section.selected_evidence[0].doc_subtype.startswith("event.")


def test_synthesize_agent_policy_general_filters_industry_news_without_policy_signal() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="国家粮食和物资储备局：因地制宜推广热泵烘干，更好满足粮食干燥需求",
            summary="聚焦粮食烘干场景的行业报道。",
            source_type="internal",
            source_name="中国热泵行业资讯",
            source_id="chpa_industry",
            source_category="industry_news",
            query="热泵行业政策动态",
            url="https://www.chpa.org.cn/news/detail/7236.html",
            tags=["热泵", "粮食烘干"],
            score=3.4,
            excerpt="聚焦粮食烘干场景的行业报道。",
            doc_type="news",
            doc_subtype="industry.news",
        )
    ]
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
            summary="方案明确重点方向，并提出实施路径与重点任务。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html",
            tags=["行动方案", "政策"],
            score=2.5,
            excerpt="方案明确重点方向，并提出实施路径与重点任务。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
        EvidenceItem(
            item_id="external-2",
            title="关于推进热泵示范应用的通知",
            summary="通知明确申报要求和支持方向。",
            source_type="external",
            source_name="中国政府网政策",
            source_id="gov_cn_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.gov.cn/zhengce/2026-04/02/content_123456.htm",
            tags=["通知", "申报"],
            score=2.4,
            excerpt="2026年4月2日发布通知，明确申报要求和支持方向。",
            doc_type="policy",
            doc_subtype="policy.notice",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert all(
        section.selected_evidence and section.selected_evidence[0].source_id != "chpa_industry"
        for section in state.writer_material_pack.sections
    )


def test_synthesize_agent_policy_general_rejects_policy_noise_event_as_primary() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="热泵大讲堂第十一期｜二氧化碳热泵的样机开发与工程实践",
            summary="围绕政策导向与市场技术发展趋势开展线上宣讲活动。",
            source_type="internal",
            source_name="www.chpa.org.cn",
            source_id="chpa_industry",
            source_category="industry_news",
            query="热泵行业政策动态",
            url="https://www.chpa.org.cn/news/detail/lecture.html",
            tags=["大讲堂", "热泵"],
            score=3.6,
            excerpt="线上宣讲活动聚焦政策导向与技术趋势。",
            doc_type="news",
            doc_subtype="industry.news",
        )
    ]
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
            summary="方案明确重点方向，并提出实施路径与重点任务。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html",
            tags=["行动方案", "政策"],
            score=2.5,
            excerpt="方案明确重点方向，并提出实施路径与重点任务。",
            doc_type="policy",
            doc_subtype="policy.guide",
        )
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert all(
        section.selected_evidence and section.selected_evidence[0].source_id == "ndrc_policy"
        for section in state.writer_material_pack.sections
    )


def test_synthesize_agent_policy_general_prefers_official_source_over_policy_mirror() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = []
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="国家发展改革委等部门关于印发《推动热泵行业高质量发展行动方案》的通知",
            summary="转载正式文件内容，并概括到2030年的发展目标。",
            source_type="external",
            source_name="某地政务转载",
            source_id="local_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="http://xjq.nc.gov.cn/xjqrmzf/xjbmzwdt16/202504/e8dc1b0921934879967a107cf37ebd49.shtml",
            tags=["行动方案", "政策"],
            score=2.95,
            excerpt="国家发展改革委等部门关于印发《推动热泵行业高质量发展行动方案》的通知。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
        EvidenceItem(
            item_id="external-2",
            title="国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
            summary="从原站解读政策背景、重点任务和实施方向。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396972.html",
            tags=["行动方案", "解读"],
            score=2.75,
            excerpt="从政策背景、重点任务和后续推进方向进行权威解读。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert all(
        section.selected_evidence and section.selected_evidence[0].source_id == "ndrc_policy"
        for section in state.writer_material_pack.sections
    )


def test_synthesize_agent_policy_general_splits_notice_qa_and_interpretation_roles() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = []
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="关于印发《推动热泵行业高质量发展行动方案》的通知",
            summary="通知明确重点任务、推进节奏和到2030年的目标方向。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/zcfb/tz/202504/t20250402_1396954.html",
            tags=["行动方案", "通知"],
            score=2.9,
            excerpt="通知明确重点任务、推进节奏和到2030年的目标方向。",
            doc_type="policy",
            doc_subtype="policy.notice",
        ),
        EvidenceItem(
            item_id="external-2",
            title="国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
            summary="答记者问重点解释政策背景、重点任务和产业升级方向。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396972.html",
            tags=["答记者问", "解读"],
            score=2.8,
            excerpt="答记者问重点解释政策背景、重点任务和产业升级方向。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
        EvidenceItem(
            item_id="external-3",
            title="推动热泵行业高质量发展助力经济社会发展全面绿色转型——《推动热泵行业高质量发展行动方案》解读之二",
            summary="解读之二重点延展到应用价值、绿色转型意义和后续落地关注点。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397093.html",
            tags=["解读", "绿色转型"],
            score=2.7,
            excerpt="解读之二重点延展到应用价值、绿色转型意义和后续落地关注点。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    sections = state.writer_material_pack.sections
    assert sections[0].selected_evidence[0].url.endswith("1396954.html")
    assert sections[1].selected_evidence[0].url.endswith("1396972.html")
    assert sections[2].selected_evidence[0].url.endswith("1397093.html")


def test_synthesize_agent_policy_general_prefers_qa_over_other_interpretations_for_response_section() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = []
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
            summary="方案明确重点方向，并提出实施路径与重点任务。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html",
            tags=["行动方案", "政策"],
            score=2.5,
            excerpt="方案明确重点方向，并提出实施路径与重点任务。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
        EvidenceItem(
            item_id="external-2",
            title="国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
            summary="答记者问重点解释政策背景、重点任务和产业升级方向。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396972.html",
            tags=["答记者问", "解读"],
            score=2.8,
            excerpt="答记者问重点解释政策背景、重点任务和产业升级方向。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
        EvidenceItem(
            item_id="external-3",
            title="加快热泵技术推广应用培育热泵绿色低碳产业——《推动热泵行业高质量发展行动方案》解读之三",
            summary="解读之三延展到热泵推广应用与绿色低碳产业培育。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397092.html",
            tags=["解读之三", "应用推广"],
            score=2.85,
            excerpt="解读之三延展到热泵推广应用与绿色低碳产业培育。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
        EvidenceItem(
            item_id="external-4",
            title="推动热泵行业高质量发展助力经济社会发展全面绿色转型——《推动热泵行业高质量发展行动方案》解读之二",
            summary="解读之二重点延展到应用价值、绿色转型意义和后续落地关注点。",
            source_type="external",
            source_name="国家发改委",
            source_id="ndrc_policy",
            source_category="policy",
            query="热泵行业政策动态",
            url="https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397093.html",
            tags=["解读之二", "绿色转型"],
            score=2.7,
            excerpt="解读之二重点延展到应用价值、绿色转型意义和后续落地关注点。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    sections = state.writer_material_pack.sections
    assert sections[1].selected_evidence[0].url.endswith("1396972.html")
    assert sections[2].selected_evidence[0].url.endswith("1397093.html")


def test_synthesize_agent_technical_quality_section_drops_generic_crop_case_pdf() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇公众号技术解读稿",
            keywords=["低温除湿", "干化", "中药材", "工艺"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = []
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="[PDF] 第三批特色经济作物适宜品种全程机械化生产模式与典型案例",
            summary="青叶流量80～140kg/小时，杀青时间8～10秒。",
            source_type="external",
            source_name="农业农村部",
            source_id="gov_cn_policy",
            source_category="policy",
            query="低温除湿干化 中药材 工艺",
            url="https://njhs.moa.gov.cn/qcjxhtjxd/202312/P020231211544693500701.pdf",
            tags=["案例", "机械化"],
            score=3.1,
            excerpt="青叶流量80～140kg/小时，杀青时间8～10秒。",
            doc_type="policy",
            doc_subtype="policy.notice",
        )
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert state.writer_material_pack.sections[2].heading == "质量控制与实施建议"
    assert state.writer_material_pack.sections[2].selected_evidence == []


def test_synthesize_agent_standard_drops_non_current_standard_evidence() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="生成一篇公众号标准解读稿",
            keywords=["热泵", "标准", "安装", "维修"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
            summary="标准启动编制，重点讨论适用范围和人员资质。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="热泵标准解读",
            url="kb://startup-standard",
            tags=["标准", "启动会"],
            score=3.0,
            excerpt="标准启动编制，重点讨论适用范围和人员资质。",
            doc_type="policy",
            doc_subtype="policy.standard",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="《绿色低碳转型产业指导目录（2024 年版）》的解释说明",
            summary="对目录进行解释说明。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="热泵标准解读",
            url="kb://catalog-explainer",
            tags=["目录", "解释说明"],
            score=2.8,
            excerpt="对目录进行解释说明。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert state.writer_material_pack.sections[0].selected_evidence
    assert state.writer_material_pack.sections[0].selected_evidence[0].url == "kb://startup-standard"
    assert all(not section.selected_evidence for section in state.writer_material_pack.sections[1:])


def test_synthesize_agent_standard_rejects_zero_carbong_factory_policy_noise() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="生成一篇公众号标准解读稿",
            keywords=["热泵", "标准", "安装", "维修"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="鼓励应用高效热泵！五部委联合发布《关于开展零碳工厂建设工作的指导意见》的通知",
            summary="五部门联合印发指导意见，推动零碳工厂建设。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="热泵标准解读",
            url="kb://zero-carbon-guide",
            tags=["指导意见", "零碳工厂"],
            score=3.2,
            excerpt="五部门联合印发指导意见，推动零碳工厂建设。",
            doc_type="policy",
            doc_subtype="policy.guide",
        )
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert all(not section.selected_evidence for section in state.writer_material_pack.sections)


def test_synthesize_agent_standard_storage_section_rejects_installation_only_evidence() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="生成一篇公众号标准解读稿",
            keywords=["热泵", "标准", "安装", "维修"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="多联式空调（热泵）工程施工技术规程",
            summary="设备搬运、吊装及安装施工不得破坏屋面等处的防水层。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="热泵标准解读",
            url="kb://install-rule",
            tags=["安装", "施工"],
            score=3.0,
            excerpt="设备搬运、吊装及安装施工不得破坏屋面等处的防水层。",
            doc_type="policy",
            doc_subtype="policy.standard",
        )
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert not state.writer_material_pack.sections[-1].selected_evidence


def test_synthesize_agent_standard_prefers_formal_standard_signal_over_search_page() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装技术要求标准解读",
            audience="行业从业者",
            goal="输出标准解读",
            keywords=["热泵", "标准", "技术要求"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="行业标准 - 全国标准信息公共服务平台",
            summary="标准平台搜索结果页。",
            source_type="internal",
            source_name="Local KB",
            query="热泵 标准",
            url="https://example.com/search?q=heat-pump-standard",
            tags=["标准"],
            score=5.0,
            excerpt="标准平台搜索结果页。",
            doc_type="policy",
            doc_subtype="policy.standard",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="GB/T 0001-2026 热泵安装技术要求",
            summary="标准明确了安装前检查、场地布置和调试验收要求。",
            source_type="internal",
            source_name="Local KB",
            query="热泵 标准",
            url="kb://formal-standard",
            tags=["标准", "技术要求"],
            score=3.0,
            excerpt="标准明确了安装前检查、场地布置和调试验收要求。",
            doc_type="policy",
            doc_subtype="policy.standard",
        ),
    ]

    asyncio.run(SynthesizeAgent().run(state))

    assert state.writer_material_pack is not None
    assert state.writer_material_pack.sections[0].selected_evidence
    assert state.writer_material_pack.sections[0].selected_evidence[0].url == "kb://formal-standard"
    assert all(not section.selected_evidence for section in state.writer_material_pack.sections[1:])


def test_synthesize_agent_standard_operational_sections_reject_background_only_standard_and_policy_noise() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="输出一篇标准解读文章",
            keywords=["热泵", "标准", "安装", "维修"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
            summary="标准编制启动，涉及适用范围和人员资质讨论。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="热泵标准解读",
            url="kb://startup-standard",
            tags=["标准", "启动会"],
            score=4.0,
            excerpt="标准编制启动，涉及适用范围和人员资质讨论。",
            doc_type="policy",
            doc_subtype="policy.standard",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="鼓励应用高效热泵！五部委联合发布《关于开展零碳工厂建设工作的指导意见》的通知",
            summary="五部门联合印发指导意见，推动零碳工厂建设。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="热泵标准解读",
            url="kb://zero-carbon-guide",
            tags=["指导意见", "零碳工厂"],
            score=3.2,
            excerpt="五部门联合印发指导意见，推动零碳工厂建设。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert state.writer_material_pack.sections[0].selected_evidence
    assert not state.writer_material_pack.sections[1].selected_evidence
    assert not state.writer_material_pack.sections[2].selected_evidence


def test_synthesize_agent_technical_herbal_task_rejects_generic_example_external_fallback() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇公众号技术解读稿",
            keywords=["低温除湿", "干化", "中药材", "工艺"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="行业动态：低温除湿干化技术在中药材加工中的应用 工艺 参数 质量",
            summary="模拟外部检索结果，覆盖政策变化、行业趋势与技术动态。",
            source_type="external",
            source_name="Example External",
            source_category="industry_news",
            query="低温除湿干化 中药材 工艺",
            url="https://example.com/external/2",
            tags=["中药材", "干化"],
            score=4.2,
            excerpt="模拟外部检索结果，覆盖政策变化、行业趋势与技术动态。",
            doc_type="news",
            doc_subtype="industry.news",
        )
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    assert all(not section.selected_evidence for section in state.writer_material_pack.sections)


def test_synthesize_agent_technical_general_prefers_internal_technical_over_policy_standard() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="除湿热泵技术科普",
            audience="行业从业者",
            goal="生成一篇技术科普文章",
            keywords=["除湿热泵", "技术", "工艺", "参数"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="技术创新-广东吉康",
            summary="通过高温热源与除湿冷源共同作用产生40~60℃极干空气，形成闭式循环低温干化环境。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="除湿热泵 技术原理 工艺 参数",
            url="kb://technical-core",
            tags=["低温干化", "闭式循环", "除湿热泵"],
            score=3.2,
            excerpt="通过高温热源与除湿冷源共同作用产生40~60℃极干空气，形成闭式循环低温干化环境。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="政策聚焦 | 工信部等四部门联合印发工业热泵等节能装备高质量发展实施方案",
            summary="实施方案强调高质量发展。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="除湿热泵 技术原理 工艺 参数",
            url="kb://policy-standard-noise",
            tags=["实施方案", "高质量发展"],
            score=4.5,
            excerpt="实施方案强调高质量发展。",
            doc_type="policy",
            doc_subtype="policy.standard",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    selected_urls = [
        item.url
        for section in state.writer_material_pack.sections
        for item in section.selected_evidence
    ]
    assert "kb://technical-core" in selected_urls
    assert "kb://policy-standard-noise" not in selected_urls


def test_synthesize_agent_technical_general_quality_section_prefers_internal_implementation_evidence() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="除湿热泵技术科普",
            audience="行业从业者",
            goal="生成一篇技术科普文章",
            keywords=["除湿热泵", "技术", "工艺", "参数"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="技术创新-广东吉康",
            summary="通过高温热源与除湿冷源共同作用产生40~60℃极干空气，形成闭式循环低温干化环境。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="除湿热泵 技术原理 工艺 参数",
            url="kb://technical-core",
            tags=["低温干化", "闭式循环", "除湿热泵"],
            score=3.2,
            excerpt="通过高温热源与除湿冷源共同作用产生40~60℃极干空气，形成闭式循环低温干化环境。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货",
            summary="技术团队多次现场勘察，反复优化方案；生产车间严格按照工艺标准组织生产、落实质检，确保设备如期交付。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="除湿热泵 质量控制 质检 交付 改造方案",
            url="kb://implementation-case",
            tags=["技术改造", "质检", "交付"],
            score=3.5,
            excerpt="技术团队多次现场勘察，反复优化方案；生产车间严格按照工艺标准组织生产、落实质检，确保设备如期交付。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-3",
            title="政策聚焦 | 工信部等四部门联合印发工业热泵等节能装备高质量发展实施方案",
            summary="实施方案强调高质量发展。",
            source_type="internal",
            source_name="Local KB",
            source_category="policy",
            query="除湿热泵 技术原理 工艺 参数",
            url="kb://policy-guide",
            tags=["实施方案", "高质量发展"],
            score=4.5,
            excerpt="实施方案强调高质量发展。",
            doc_type="policy",
            doc_subtype="policy.guide",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    quality_section = state.writer_material_pack.sections[2]
    assert quality_section.heading == "质量控制与实施建议"
    assert quality_section.selected_evidence
    assert quality_section.selected_evidence[0].url == "kb://implementation-case"


def test_synthesize_agent_herbal_topic_rejects_food_case_and_generic_principle_doc_without_domain_anchor() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇技术解读文章",
            keywords=["中药材", "低温除湿", "干化"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货",
            summary="针对食品加工天然气消耗量大、热效率低的问题进行技术改造。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="中药材 低温除湿 干化",
            url="kb://food-case",
            tags=["食品加工", "夏威夷果", "改造方案"],
            score=3.6,
            excerpt="针对食品加工天然气消耗量大、热效率低的问题进行技术改造。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="技术创新-广东吉康",
            summary="通过高温热源与除湿冷源共同作用产生40~60℃极干空气，形成闭式循环低温干化环境。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="中药材 低温除湿 干化",
            url="kb://generic-principle",
            tags=["低温干化", "闭式循环", "除湿热泵"],
            score=3.3,
            excerpt="通过高温热源与除湿冷源共同作用产生40~60℃极干空气，形成闭式循环低温干化环境。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-3",
            title="中药材低温除湿干化工艺参数与质量控制要点",
            summary="围绕中药材干化、温湿度控制与质量检测给出建议。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="中药材 低温除湿 干化",
            url="kb://herbal-guide",
            tags=["中药材", "干化", "检测"],
            score=3.5,
            excerpt="围绕中药材干化、温湿度控制与质量检测给出建议。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    selected_urls = [
        item.url
        for section in state.writer_material_pack.sections
        for item in section.selected_evidence
    ]
    assert "kb://food-case" not in selected_urls
    assert "kb://generic-principle" not in selected_urls
    assert "kb://herbal-guide" in selected_urls


def test_synthesize_agent_company_intro_prefers_product_pages_over_honor_page() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康环境公司介绍",
            audience="潜在客户",
            goal="输出一篇企业介绍文章",
            keywords=["吉康环境", "公司", "介绍"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="荣达吉康品牌简介,污泥干化设备十大品牌,污泥处理设备,污泥烘干设备-广东吉康",
            summary="广东吉康环境系统科技有限公司成立于2018年，推出了四大系列机组。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="吉康环境 公司介绍",
            url="https://www.gdjikang.com/pages_7/",
            tags=["吉康环境", "公司简介"],
            score=2.5,
            excerpt="广东吉康环境系统科技有限公司成立于2018年，推出了四大系列机组。",
            doc_type="about",
            doc_subtype="about.organization",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="品牌荣誉,泥处理设备十大品牌,污泥干化设备,污泥烘干设备,污泥干燥机,低温污泥烘干设备-广东吉康",
            summary="企业ESG评价指南团体标准起草单位证书。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="吉康环境 公司介绍",
            url="https://www.gdjikang.com/photoes_10/",
            tags=["荣誉", "证书"],
            score=1.0,
            excerpt="企业ESG评价指南团体标准起草单位证书。",
            doc_type="member",
            doc_subtype="member.service",
        ),
        EvidenceItem(
            item_id="internal-3",
            title="污泥干化,污泥干化机,污泥干化机厂家-中小型涡旋式-广东吉康",
            summary="设备整体精简，一体化设计，智能可控，适用于不同行业污泥干化减量场合。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="吉康环境 公司介绍",
            url="https://www.gdjikang.com/pages_17/",
            tags=["中小型", "智能可控"],
            score=1.2,
            excerpt="设备整体精简，一体化设计，智能可控，适用于不同行业污泥干化减量场合。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-4",
            title="市政、化工、医药、造纸、电镀、纺织 污泥处理工程案例,污泥干化应用,污泥干燥设备,低温污泥干燥机,污泥处理设备哪个牌子好-广东吉康",
            summary="项目名称：山东京博中聚新材料有限公司。施工时间：2022年4月。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="吉康环境 公司介绍",
            url="https://www.gdjikang.com/cases_21/",
            tags=["案例", "项目"],
            score=0.8,
            excerpt="项目名称：山东京博中聚新材料有限公司。施工时间：2022年4月。",
            doc_type="internal",
            doc_subtype="internal.case_collection",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    selected = {
        section.heading: [item.url for item in section.selected_evidence]
        for section in state.writer_material_pack.sections
    }
    assert selected["企业背景与业务定位"] == ["https://www.gdjikang.com/pages_7/"]
    assert selected["产品体系与核心能力"] == ["https://www.gdjikang.com/pages_17/"]
    assert selected["客户价值与合作建议"] == ["https://www.gdjikang.com/cases_21/"]


def test_synthesize_agent_company_intro_third_section_filters_association_noise() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康环境公司介绍",
            audience="潜在客户",
            goal="输出一篇企业介绍文章",
            keywords=["吉康环境", "公司", "介绍"],
            require_internal_knowledge=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="荣达吉康品牌简介-广东吉康",
            summary="广东吉康环境系统科技有限公司成立于2018年，推出四大系列机组。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="吉康环境 公司介绍",
            url="https://www.gdjikang.com/pages_7/",
            tags=["吉康环境", "公司简介"],
            score=2.5,
            excerpt="广东吉康环境系统科技有限公司成立于2018年，推出四大系列机组。",
            doc_type="about",
            doc_subtype="about.organization",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="中小型涡旋式-广东吉康",
            summary="设备整体精简，一体化设计，智能可控。",
            source_type="internal",
            source_name="Local KB",
            source_category="internal",
            query="吉康环境 公司介绍",
            url="https://www.gdjikang.com/pages_17/",
            tags=["中小型", "智能可控"],
            score=1.6,
            excerpt="设备整体精简，一体化设计，智能可控。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-3",
            title="热泵专委会委员会简介",
            summary="介绍协会组织架构与秘书处情况。",
            source_type="internal",
            source_name="CHPA",
            source_category="industry_news",
            query="吉康环境 公司介绍",
            url="https://www.chpa.org.cn/about/detail/1.html",
            tags=["委员会简介"],
            score=2.2,
            excerpt="介绍协会组织架构与秘书处情况。",
            doc_type="news",
            doc_subtype="industry.news",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    selected = {
        section.heading: [item.url for item in section.selected_evidence]
        for section in state.writer_material_pack.sections
    }
    assert selected["客户价值与合作建议"] == ["https://www.gdjikang.com/pages_17/"]


def test_synthesize_agent_technical_general_prefers_external_scenario_evidence_for_first_section() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温干化技术方案",
            audience="行业从业者",
            goal="输出一篇技术科普文章",
            keywords=["低温干化", "技术方案"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    state.internal_context = [
        EvidenceItem(
            item_id="internal-1",
            title="从实验室到生产应用：吉康环境产学研融合破解低温干化设备能效评估难题",
            summary="文章强调低温干化技术推广背景，以及围绕标准污泥开展能效测试方法优化。",
            source_type="internal",
            source_name="Local KB",
            source_id="local_kb",
            source_category="internal",
            query="低温干化技术方案",
            url="kb://lab-to-production",
            tags=["低温干化", "能效评估"],
            score=3.2,
            excerpt="围绕标准污泥的实用性和低温干化机组能效测试流程提出技术改进建议。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-2",
            title="技术创新-广东吉康",
            summary="介绍闭式循环、热回收和动态传热等工艺原理。",
            source_type="internal",
            source_name="Local KB",
            source_id="local_kb",
            source_category="internal",
            query="低温干化技术方案",
            url="kb://technical-innovation",
            tags=["闭式循环", "热回收"],
            score=3.4,
            excerpt="低温热泵干化工艺通过闭式循环和热回收控制干化过程。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="internal-3",
            title="发货快讯|吉康低温干化设备奔赴光大水务江苏项目！",
            summary="订单落地后，吉康环境各部门凝心聚力、通力配合，以精细化管理把控生产全流程，既保障产品质量过硬，又精准满足客户交货期限要求，圆满完成阶段性交付。",
            source_type="internal",
            source_name="Local KB",
            source_id="local_kb",
            source_category="internal",
            query="低温干化技术方案 发货 交付 质检",
            url="kb://delivery-quality-case",
            tags=["交付", "质检", "发货"],
            score=3.3,
            excerpt="订单落地后，吉康环境各部门凝心聚力、通力配合，以精细化管理把控生产全流程，既保障产品质量过硬，又精准满足客户交货期限要求，圆满完成阶段性交付。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
    ]
    state.external_context = [
        EvidenceItem(
            item_id="external-1",
            title="污泥低温干化_污泥低温干化设备及工作现状-广东吉康",
            summary="现有污泥处置存在能耗高、热效率低等痛点，低温干化设备用于减量化改造方案。",
            source_type="external",
            source_name="广东吉康",
            source_id="gdjikang_technical",
            source_category="technical",
            query="低温干化技术方案 案例",
            url="https://www.gdjikang.com/news_28/808.html",
            tags=["低温干化", "改造方案", "能耗"],
            score=4.1,
            excerpt="文章围绕污泥减量化场景，说明传统路径存在天然气消耗量大、热效率低等痛点，并给出低温干化改造思路。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="external-2",
            title="技术创新-广东吉康",
            summary="介绍低温热泵干化的极干空气、闭式循环与热回收技术路径。",
            source_type="external",
            source_name="广东吉康",
            source_id="gdjikang_technical",
            source_category="technical",
            query="低温干化技术方案 技术创新",
            url="https://www.gdjikang.com/pages_14/",
            tags=["极干空气", "闭式循环"],
            score=4.0,
            excerpt="低温热泵干化通过极干空气和闭式循环，提高热量利用效率并控制干化品质。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
    ]

    result = asyncio.run(SynthesizeAgent().run(state))

    assert result.success is True
    assert state.writer_material_pack is not None
    sections = {section.heading: section.selected_evidence for section in state.writer_material_pack.sections}
    assert sections["工艺场景与现实问题"]
    assert sections["工艺场景与现实问题"][0].url == "https://www.gdjikang.com/news_28/808.html"
    assert sections["技术原理与参数边界"]
    assert sections["技术原理与参数边界"][0].url == "https://www.gdjikang.com/pages_14/"
    assert len(sections["技术原理与参数边界"]) >= 2
    assert any(item.url == "kb://lab-to-production" for item in sections["技术原理与参数边界"][1:])
    assert sections["质量控制与实施建议"]
    assert sections["质量控制与实施建议"][0].url == "https://www.gdjikang.com/news_28/808.html"
    assert len(sections["质量控制与实施建议"]) >= 2
    assert any(item.url == "kb://delivery-quality-case" for item in sections["质量控制与实施建议"][1:])
