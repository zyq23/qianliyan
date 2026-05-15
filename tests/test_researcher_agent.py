"""Minimal tests for the ResearcherAgent."""

import asyncio

from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.core.router import Router
from app.schemas.evidence import EvidenceItem
from app.tools.base import BaseTool, ToolResult
from app.tools.mock_retrieval import MockInternalKnowledgeTool
from app.schemas.task_card import RouteStrategy, RunState, TaskCard, TaskStatus


def test_researcher_agent_collects_hybrid_evidence() -> None:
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
    result = asyncio.run(ResearcherAgent().run(state))

    assert result.success is True
    assert result.agent_name == "researcher"
    assert result.next_node == "synthesize"
    assert state.status == TaskStatus.RESEARCHING
    assert state.current_node == "researcher"
    assert len(state.internal_context) > 0
    assert len(state.external_context) > 0
    assert state.internal_context[0].source_type.value == "internal"
    assert state.external_context[0].source_type.value == "external"


def test_researcher_agent_respects_internal_only_route() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康低温除湿干化设备核心优势",
            audience="潜在客户",
            goal="突出企业产品能力和客户价值",
            keywords=["吉康", "产品", "优势"],
        )
    )

    route = Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent().run(state))

    assert route.strategy == RouteStrategy.INTERNAL_ONLY
    assert len(state.internal_context) > 0
    assert len(state.external_context) == 0


def test_researcher_agent_requires_plan_before_run() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="行业从业者",
            goal="输出趋势解读",
            require_external_research=True,
        )
    )
    Router().route(state)

    try:
        asyncio.run(ResearcherAgent().run(state))
    except ValueError as exc:
        assert "content_plan" in str(exc)
    else:
        raise AssertionError("ResearcherAgent should require content_plan first.")


class CapturingInternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Capture researcher query inputs.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "吉康低温除湿干化设备核心优势",
                        "summary": "吉康方案适配食品与药材等多个行业场景。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": kwargs["queries"][0],
                        "url": "kb://doc-1",
                        "tags": ["吉康", "方案"],
                    }
                ],
                "count": 1,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


class DiversityInternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return primary and diversity recall batches.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "items": [
                        {
                            "item_id": "internal-1",
                            "title": "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
                            "summary": "标准编制启动会。",
                            "source_type": "internal",
                            "source_name": "Local KB",
                            "query": kwargs["queries"][0],
                            "url": "kb://policy-standard",
                            "tags": ["标准", "技术要求"],
                            "doc_type": "policy",
                            "doc_subtype": "policy.standard",
                        },
                        {
                            "item_id": "internal-2",
                            "title": "标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制",
                            "summary": "同一篇标准文档的另一条命中。",
                            "source_type": "internal",
                            "source_name": "Local KB",
                            "query": kwargs["queries"][1],
                            "url": "kb://policy-standard",
                            "tags": ["标准", "技术要求"],
                            "doc_type": "policy",
                            "doc_subtype": "policy.standard",
                        },
                    ],
                    "count": 2,
                    "query_strategy": "rewrite_rerank_clip",
                },
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "《工业绿色微电网建设与应用指南（2026—2030年）》鼓励应用热泵技术",
                        "summary": "偏政策指南。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": kwargs["queries"][0],
                        "url": "kb://policy-guide",
                        "tags": ["指南", "实施方案"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    },
                    {
                        "item_id": "internal-2",
                        "title": "关于开展零碳工厂建设工作的指导意见的通知",
                        "summary": "偏政策通知。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": kwargs["queries"][0],
                        "url": "kb://policy-notice",
                        "tags": ["通知", "公告"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.notice",
                    },
                ],
                "count": 2,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


class LowConfidenceTechnicalInternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return mixed technical evidence quality.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "[PDF] 国家发展和改革委员会2015 年12 月",
                        "summary": "泛目录型 PDF。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "https://example.com/search?q=pdf",
                        "tags": ["政策"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    },
                    {
                        "item_id": "internal-2",
                        "title": "中药工业高质量发展实施方案（2026—2030年）",
                        "summary": "泛政策方案，未给出明确发布时间。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "kb://future-plan",
                        "tags": ["中药", "政策"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    },
                    {
                        "item_id": "internal-3",
                        "title": "低温除湿干化技术在中药材加工中的应用要点",
                        "summary": "总结了不同药材在35-50℃工况下的干化控制要点。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "technical",
                        "query": kwargs["queries"][0],
                        "url": "kb://technical-best-practice",
                        "tags": ["中药材", "低温除湿", "干化"],
                        "doc_type": "news",
                        "doc_subtype": "news",
                    },
                ],
                "count": 3,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


def test_researcher_agent_passes_internal_query_hints_to_real_kb_tool() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康低温除湿干化设备核心优势",
            audience="潜在客户",
            goal="突出公司产品能力与客户价值",
            keywords=["吉康", "产品", "优势"],
        )
    )
    tool = CapturingInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert tool.calls
    assert tool.calls[0]["query_hints"]["topic"] == "吉康低温除湿干化设备核心优势"
    assert tool.calls[0]["query_hints"]["task_type"] == "company_intro"
    assert tool.calls[0]["query_hints"]["query_intent"] == "company_advantage"


class ChatDocOnlyInternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("chatdoc_kb_search", "Return ChatDoc-backed internal recall.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "chatdoc-1",
                        "title": "ChatDoc文件 1716be6fe4a647568806dc6f68dff647 分块#12",
                        "summary": "吉康环境低温污泥干化设备适用于污泥减量化与低碳处理场景。",
                        "source_type": "internal",
                        "source_name": "iFlytek ChatDoc",
                        "source_id": "chatdoc_repo",
                        "source_category": "internal",
                        "coverage_hit": True,
                        "query": kwargs["queries"][0],
                        "url": "chatdoc://file/1716be6fe4a647568806dc6f68dff647#chunk-12",
                        "tags": ["chatdoc", "wiki"],
                        "score": 88.0,
                        "excerpt": "吉康环境低温污泥干化设备适用于污泥减量化与低碳处理场景。",
                        "doc_type": "internal",
                        "doc_subtype": "internal.technical",
                    }
                ],
                "count": 1,
                "mode": "chatdoc",
                "query_strategy": "chatdoc_vector_search",
            },
        )


def test_researcher_agent_prefers_chatdoc_internal_tool_when_available() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康环境污泥低温干化设备优势",
            audience="潜在客户",
            goal="突出产品能力与应用价值",
            keywords=["吉康环境", "污泥", "设备优势"],
        )
    )
    tool = ChatDocOnlyInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(
        ResearcherAgent(tools=[MockInternalKnowledgeTool(), tool]).run(state)
    )

    assert result.success is True
    assert tool.calls
    assert state.internal_context
    assert state.internal_context[0].source_name == "iFlytek ChatDoc"


class GenericTechnicalExternalNoiseTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("tavily_external_search", "Return generic external industry news noise.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "external-1",
                        "title": "低阶煤干法分选技术工程应用取得突破性进展-新华网",
                        "summary": "露天煤矿极寒条件原位移动式智能干法分选关键技术研究和工程实践。",
                        "excerpt": "露天煤矿极寒条件原位移动式智能干法分选关键技术研究和工程实践。",
                        "source_type": "external",
                        "source_name": "新华社",
                        "source_category": "industry_news",
                        "query": kwargs["queries"][0],
                        "url": "http://www.news.cn/energy/example",
                        "tags": ["干法分选", "煤矿"],
                        "doc_subtype": "industry.news",
                        "source_id": "news_cn_industry",
                    },
                    {
                        "item_id": "external-2",
                        "title": "低温干化改造方案案例",
                        "summary": "公开案例提到天然气消耗量大、热效率低，项目因此启动低温干化改造。",
                        "excerpt": "公开案例提到天然气消耗量大、热效率低，项目因此启动低温干化改造。",
                        "source_type": "external",
                        "source_name": "行业站点",
                        "source_category": "industry",
                        "query": kwargs["queries"][0],
                        "url": "https://example.com/drying-case",
                        "tags": ["低温干化", "改造方案"],
                        "doc_subtype": "industry.news",
                        "source_id": "industry_case",
                    },
                ],
                "count": 2,
                "query_strategy": "source_registry_collect_dedupe_extract",
                "source_coverage": ["news_cn_industry", "industry_case"],
                "source_coverage_count": 2,
                "source_coverage_details": [],
            },
        )


def test_researcher_agent_filters_generic_technical_external_noise() -> None:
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

    researcher = ResearcherAgent(
        tools=[MockInternalKnowledgeTool(), GenericTechnicalExternalNoiseTool()]
    )
    result = asyncio.run(researcher.run(state))

    assert result.success is True
    assert len(state.external_context) == 1
    assert state.external_context[0].title == "低温干化改造方案案例"


def test_researcher_agent_filters_food_technical_external_news_noise() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            keywords=["低温除湿", "食品加工", "干化"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )
    Router().route(state)
    asyncio.run(PlannerAgent().run(state))

    researcher = ResearcherAgent(tools=[MockInternalKnowledgeTool(), GenericTechnicalExternalNoiseTool()])
    result = asyncio.run(researcher.run(state))

    assert result.success is True
    assert len(state.external_context) == 1
    assert state.external_context[0].title == "低温干化改造方案案例"


def test_researcher_agent_builds_food_specific_diversity_queries_for_implementation_support() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            keywords=["低温除湿", "食品加工", "干化"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )
    Router().route(state)
    asyncio.run(PlannerAgent().run(state))

    queries = ResearcherAgent()._build_diversity_queries(state, "technical_general")

    assert any("发货" in query and "交付" in query and "质检" in query for query in queries)
    assert any("全密闭" in query and "冷凝水" in query for query in queries)


def test_researcher_agent_keeps_gdjikang_technical_backbone_page_for_food_topic() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            keywords=["低温除湿", "食品加工", "干化"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    items = [
        EvidenceItem(
            item_id="ext-1",
            title="技术创新-广东吉康",
            summary="介绍低温热泵干化的极干空气、闭式循环与热回收技术路径。",
            source_type="external",
            source_name="广东吉康",
            source_id="gdjikang_technical",
            source_category="technical",
            query="食品加工 技术创新",
            url="https://www.gdjikang.com/pages_14/",
            tags=["极干空气", "闭式循环"],
            score=4.0,
            excerpt="低温热泵干化通过极干空气和闭式循环，提高热量利用效率并控制干化品质。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="ext-2",
            title="科技助力创新加速 方便食品行业呈现九大创新趋势-新华网",
            summary="行业创新趋势观察。",
            source_type="external",
            source_name="新华网",
            source_id="news_cn_industry",
            source_category="industry_news",
            query="食品加工 创新趋势",
            url="http://www.news.cn/food/demo.html",
            tags=["食品加工", "创新趋势"],
            score=3.2,
            excerpt="行业创新趋势观察。",
            doc_type="news",
            doc_subtype="industry.news",
        ),
    ]

    kept, note = ResearcherAgent()._filter_evidence_items(
        state=state,
        items=items,
        channel_name="external",
    )

    assert any(item.url == "https://www.gdjikang.com/pages_14/" for item in kept)
    assert all(item.source_id != "news_cn_industry" for item in kept)
    assert note


def test_researcher_agent_keeps_gdjikang_implementation_support_page_for_food_topic() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在食品加工中的应用",
            audience="食品加工企业负责人",
            goal="产出一篇兼顾行业趋势与企业方案的公众号文章",
            keywords=["低温除湿", "食品加工", "干化"],
            require_internal_knowledge=True,
            require_external_research=True,
        )
    )

    items = [
        EvidenceItem(
            item_id="ext-1",
            title="污泥干化设备问题汇总",
            summary="采用新一代低温闭式循环系统，运行过程全程全密闭无废气排出，并涉及冷凝水、尾气处理和运行监测。",
            source_type="external",
            source_name="广东吉康",
            source_id="gdjikang_technical",
            source_category="technical",
            query="食品加工 质量控制 运行边界",
            url="https://www.gdjikang.com/news_30/552.html",
            tags=["全密闭", "尾气处理", "冷凝水", "监测"],
            score=3.9,
            excerpt="采用新一代低温闭式循环系统，运行过程全程全密闭无废气排出，并涉及冷凝水、尾气处理和运行监测。",
            doc_type="internal",
            doc_subtype="internal.technical",
        ),
        EvidenceItem(
            item_id="ext-2",
            title="科技助力创新加速 方便食品行业呈现九大创新趋势-新华网",
            summary="行业创新趋势观察。",
            source_type="external",
            source_name="新华网",
            source_id="news_cn_industry",
            source_category="industry_news",
            query="食品加工 创新趋势",
            url="http://www.news.cn/food/demo.html",
            tags=["食品加工", "创新趋势"],
            score=3.2,
            excerpt="行业创新趋势观察。",
            doc_type="news",
            doc_subtype="industry.news",
        ),
    ]

    kept, note = ResearcherAgent()._filter_evidence_items(
        state=state,
        items=items,
        channel_name="external",
    )

    assert any(item.url == "https://www.gdjikang.com/news_30/552.html" for item in kept)
    assert all(item.source_id != "news_cn_industry" for item in kept)
    assert note


def test_researcher_agent_prefers_news_and_policy_for_trend_tasks() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="行业从业者",
            goal="输出趋势解读",
            keywords=["政策", "趋势", "行业"],
            require_internal_knowledge=True,
        )
    )
    tool = CapturingInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert tool.calls
    assert tool.calls[0]["query_hints"]["task_type"] == "trend"
    assert tool.calls[0]["query_hints"]["query_intent"] == "policy_general"
    assert tool.calls[0]["doc_types"] == [
        "news",
        "policy",
        "policy.standard",
        "policy.notice",
        "policy.bid",
        "policy.guide",
    ]
    assert any(
        "Internal KB preferred doc types: news, policy, policy.standard, policy.notice, policy.bid, policy.guide."
        in message
        for message in result.messages
    )


def test_researcher_agent_prefers_standard_subtype_for_standard_intent() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装技术要求标准解读",
            audience="行业从业者",
            goal="输出标准解读",
            keywords=["标准", "技术要求"],
            require_internal_knowledge=True,
        )
    )
    tool = CapturingInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert tool.calls
    assert tool.calls[0]["query_hints"]["query_intent"] == "policy_standard"
    assert tool.calls[0]["doc_types"] == ["policy.standard", "policy", "news"]
    assert any("标准" in query for query in tool.calls[0]["queries"])


def test_researcher_agent_expands_diversity_for_standard_intent() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装技术要求标准解读",
            audience="行业从业者",
            goal="输出标准解读",
            keywords=["热泵", "标准", "技术要求"],
            require_internal_knowledge=True,
        )
    )
    tool = DiversityInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert len(tool.calls) == 2
    assert tool.calls[1]["doc_types"] == [
        "policy.standard",
        "policy.guide",
        "policy.notice",
        "policy",
        "news",
    ]
    assert tool.calls[1]["query_hints"]["query_intent"] == "policy_general"
    assert tool.calls[1]["query_hints"]["intent_terms"] == [
        "标准",
        "规程",
        "技术要求",
        "安装",
        "维修",
        "存储",
        "运输",
    ]
    assert tool.calls[1]["max_unique_docs"] == 2
    assert tool.calls[1]["exclude_urls"] == ["kb://policy-standard"]
    assert tool.calls[1]["queries"] == [
        "热泵安装技术要求标准解读 安装 维修 存储 运输 规程",
        "热泵 作业要求 人员资质 安全操作",
        "热泵 仓储 装卸 检修 验收",
    ]
    assert [item.url for item in state.internal_context] == [
        "kb://policy-standard",
        "kb://policy-guide",
    ]
    assert [item.doc_subtype for item in state.internal_context] == [
        "policy.standard",
        "policy.guide",
    ]
    assert any("diversity expansion added 1 new unique documents" in message for message in result.messages)


class CompanyIntroDiversityTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return company intro primary then diversity recall batches.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "items": [
                        {
                            "item_id": "internal-1",
                            "title": "荣达吉康品牌简介",
                            "summary": "广东吉康环境系统科技有限公司成立于2018年。",
                            "source_type": "internal",
                            "source_name": "Local KB",
                            "query": kwargs["queries"][0],
                            "url": "kb://pages-7",
                            "tags": ["公司简介"],
                            "doc_type": "about",
                            "doc_subtype": "about.organization",
                        },
                    ],
                    "count": 1,
                    "query_strategy": "rewrite_rerank_clip",
                },
            )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-2",
                        "title": "中小型涡旋式机组",
                        "summary": "设备整体精简，一体化设计，智能可控。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": kwargs["queries"][0],
                        "url": "kb://pages-17",
                        "tags": ["中小型", "智能可控"],
                        "doc_type": "internal",
                        "doc_subtype": "internal.technical",
                    },
                    {
                        "item_id": "internal-3",
                        "title": "污泥处理工程案例",
                        "summary": "项目名称：山东京博中聚新材料有限公司。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": kwargs["queries"][1],
                        "url": "kb://cases-21",
                        "tags": ["案例", "项目"],
                        "doc_type": "internal",
                        "doc_subtype": "internal.case_collection",
                    },
                ],
                "count": 2,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


def test_researcher_agent_expands_diversity_for_company_intro() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康环境公司介绍",
            audience="潜在客户",
            goal="输出一篇企业介绍文章",
            keywords=["吉康环境", "公司", "介绍"],
            require_internal_knowledge=True,
        )
    )
    tool = CompanyIntroDiversityTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert len(tool.calls) == 2
    assert tool.calls[1]["query_hints"]["query_intent"] == "company_intro"
    assert tool.calls[1]["doc_types"] == [
        "about.organization",
        "internal",
        "member.service",
        "about",
    ]
    assert tool.calls[1]["exclude_urls"] == ["kb://pages-7"]
    assert [item.url for item in state.internal_context] == [
        "kb://pages-7",
        "kb://cases-21",
        "kb://pages-17",
    ]


class CompanyIntroNoiseFilterTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return mixed company intro evidence with association noise.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "荣达吉康品牌简介-广东吉康",
                        "summary": "广东吉康环境系统科技有限公司成立于2018年，推出四大系列机组。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "internal",
                        "query": kwargs["queries"][0],
                        "url": "kb://pages-7",
                        "tags": ["吉康环境", "公司简介"],
                        "doc_type": "about",
                        "doc_subtype": "about.organization",
                    },
                    {
                        "item_id": "internal-2",
                        "title": "热泵专委会委员会简介",
                        "summary": "介绍协会组织架构与秘书处情况。",
                        "source_type": "internal",
                        "source_name": "CHPA",
                        "source_category": "industry_news",
                        "query": kwargs["queries"][0],
                        "url": "https://www.chpa.org.cn/about/detail/1.html",
                        "tags": ["委员会简介"],
                        "doc_type": "news",
                        "doc_subtype": "industry.news",
                    },
                    {
                        "item_id": "internal-3",
                        "title": "品牌荣誉-广东吉康",
                        "summary": "企业标准起草单位证书。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "internal",
                        "query": kwargs["queries"][0],
                        "url": "kb://photoes-10",
                        "tags": ["荣誉", "证书"],
                        "doc_type": "member",
                        "doc_subtype": "member.service",
                    },
                ],
                "count": 3,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


def test_researcher_agent_filters_company_intro_noise_pages() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="吉康环境公司介绍",
            audience="潜在客户",
            goal="输出一篇企业介绍文章",
            keywords=["吉康环境", "公司", "介绍"],
            require_internal_knowledge=True,
        )
    )
    tool = CompanyIntroNoiseFilterTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert [item.url for item in state.internal_context] == ["kb://pages-7"]
    assert any("Internal evidence filtered out 2 low-confidence items." in message for message in result.messages)


def test_researcher_agent_filters_low_confidence_policy_like_items_for_technical_task() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇公众号技术解读稿",
            keywords=["低温除湿", "干化", "中药材", "工艺"],
            require_internal_knowledge=True,
        )
    )
    tool = LowConfidenceTechnicalInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert [item.url for item in state.internal_context] == ["kb://technical-best-practice"]
    assert any("Internal evidence filtered out 2 low-confidence items." in message for message in result.messages)


class WeakTechnicalMixedInternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return planning-range and project-doc items for technical task.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "中药工业高质量发展实施方案（2026—2030年）",
                        "summary": "围绕中药工业未来发展方向部署任务。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "kb://future-plan",
                        "tags": ["实施方案", "中药工业"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    },
                    {
                        "item_id": "internal-2",
                        "title": "[PDF] 建设项目环境影响报告表",
                        "summary": "项目环境影响报告表。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "technical",
                        "query": kwargs["queries"][0],
                        "url": "kb://env-report",
                        "tags": ["项目"],
                        "doc_type": "news",
                        "doc_subtype": "news",
                    },
                    {
                        "item_id": "internal-3",
                        "title": "低温除湿干化工艺参数与质量控制要点",
                        "summary": "围绕温度、湿度、含水率与工艺曲线给出控制建议。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "technical",
                        "query": kwargs["queries"][0],
                        "url": "kb://technical-params",
                        "tags": ["工艺", "参数", "含水率"],
                        "doc_type": "news",
                        "doc_subtype": "news",
                    },
                ],
                "count": 3,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


def test_researcher_agent_filters_future_plan_and_project_docs_for_technical_task() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇公众号技术解读稿",
            keywords=["低温除湿", "干化", "中药材", "工艺"],
            require_internal_knowledge=True,
        )
    )
    tool = WeakTechnicalMixedInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert [item.url for item in state.internal_context] == ["kb://technical-params"]
    assert any("filtered out 2 low-confidence items" in message for message in result.messages)


class CrossDomainTechnicalNoiseTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return cross-domain thermal drying noise plus one relevant item.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "国家粮食和物资储备局：推广热泵烘干技术，加强热泵烘干机械研发",
                        "summary": "围绕粮机装备、喷涂生产和车间烟尘处理展开。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "industry_news",
                        "query": kwargs["queries"][0],
                        "url": "kb://grain-drying",
                        "tags": ["粮机装备", "烘干"],
                        "doc_type": "news",
                        "doc_subtype": "industry.news",
                    },
                    {
                        "item_id": "internal-2",
                        "title": "中药材低温除湿干化工艺参数与质量控制要点",
                        "summary": "围绕中药材干化、温湿度控制与质量检测给出建议。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "technical",
                        "query": kwargs["queries"][0],
                        "url": "kb://herbal-drying",
                        "tags": ["中药材", "干化", "检测"],
                        "doc_type": "news",
                        "doc_subtype": "news",
                    },
                ],
                "count": 2,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


def test_researcher_agent_filters_cross_domain_technical_noise_for_herbal_task() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇公众号技术解读稿",
            keywords=["低温除湿", "干化", "中药材", "工艺"],
            require_internal_knowledge=True,
        )
    )
    tool = CrossDomainTechnicalNoiseTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert [item.url for item in state.internal_context] == ["kb://herbal-drying"]
    assert any("filtered out 1 low-confidence items" in message for message in result.messages)


class HerbalTechnicalProfileCaptureTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Capture technical profile query hints.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={"items": [], "count": 0, "query_strategy": "rewrite_rerank_clip"},
        )


def test_researcher_agent_passes_technical_profile_for_herbal_task() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="低温除湿干化技术在中药材加工中的应用",
            audience="中药材加工企业负责人",
            goal="生成一篇公众号技术解读稿",
            keywords=["低温除湿", "干化", "中药材", "工艺"],
            require_internal_knowledge=True,
        )
    )
    tool = HerbalTechnicalProfileCaptureTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert tool.calls
    assert tool.calls[0]["query_hints"]["technical_profile"] == "herb"
    assert "中药材" in tool.calls[0]["query_hints"]["domain_anchor_terms"]


class PolicyNoiseEventInternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return policy-like activity items plus one official item.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "热泵大讲堂第十一期｜二氧化碳热泵的样机开发与工程实践",
                        "summary": "围绕政策导向与市场技术发展趋势开展线上宣讲活动。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "industry_news",
                        "query": kwargs["queries"][0],
                        "url": "kb://policy-event",
                        "tags": ["大讲堂", "热泵"],
                        "doc_type": "news",
                        "doc_subtype": "industry.news",
                    },
                    {
                        "item_id": "internal-2",
                        "title": "推动热泵行业高质量发展行动方案解读",
                        "summary": "解读明确推广应用、更新改造与政策支持方向。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "kb://policy-guide",
                        "tags": ["行动方案", "解读"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    },
                ],
                "count": 2,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


def test_researcher_agent_filters_policy_noise_event_items() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_internal_knowledge=True,
        )
    )
    tool = PolicyNoiseEventInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert [item.url for item in state.internal_context] == ["kb://policy-guide"]
    assert any("filtered out 1 low-confidence items" in message for message in result.messages)


class PolicyGeneralExternalDiversityTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("tavily_external_search", "Return primary then diversity policy-general evidence.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "items": [
                        {
                            "item_id": "external-1",
                            "title": "关于印发《推动热泵行业高质量发展行动方案》的通知",
                            "summary": "通知明确重点任务和推进节奏。",
                            "source_type": "external",
                            "source_name": "国家发改委",
                            "source_id": "ndrc_policy",
                            "source_category": "policy",
                            "query": kwargs["queries"][0],
                            "url": "https://www.ndrc.gov.cn/xxgk/zcfb/tz/202504/t20250402_1396954.html",
                            "tags": ["通知", "行动方案"],
                            "score": 0.9,
                            "excerpt": "通知明确重点任务和推进节奏。",
                            "published_at": "2025-04-02",
                            "doc_type": "external",
                            "doc_subtype": "policy.notice",
                        },
                        {
                            "item_id": "external-2",
                            "title": "国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
                            "summary": "答记者问解释政策背景和重点任务。",
                            "source_type": "external",
                            "source_name": "国家发改委",
                            "source_id": "ndrc_policy",
                            "source_category": "policy",
                            "query": kwargs["queries"][0],
                            "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396972.html",
                            "tags": ["答记者问", "解读"],
                            "score": 0.88,
                            "excerpt": "答记者问解释政策背景和重点任务。",
                            "published_at": "2025-04-02",
                            "doc_type": "external",
                            "doc_subtype": "policy.guide",
                        },
                    ],
                    "count": 2,
                    "query_strategy": "source_registry_collect_dedupe_extract",
                    "selected_sources": ["ndrc_policy"],
                    "source_coverage": ["ndrc_policy"],
                    "source_coverage_count": 1,
                    "source_coverage_details": [],
                },
            )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "external-2b",
                        "title": "国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
                        "summary": "答记者问解释政策背景、重点任务和执行抓手。",
                        "source_type": "external",
                        "source_name": "国家发改委",
                        "source_id": "ndrc_policy",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396972.html",
                        "tags": ["答记者问", "解读"],
                        "score": 0.91,
                        "excerpt": "答记者问解释政策背景、重点任务和执行抓手。",
                        "published_at": "2025-04-02",
                        "doc_type": "external",
                        "doc_subtype": "policy.guide",
                    },
                    {
                        "item_id": "external-3",
                        "title": "推动热泵行业高质量发展助力经济社会发展全面绿色转型——《推动热泵行业高质量发展行动方案》解读之二",
                        "summary": "解读之二重点讨论绿色转型、应用价值和下一步关注点。",
                        "source_type": "external",
                        "source_name": "国家发改委",
                        "source_id": "ndrc_policy",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397093.html",
                        "tags": ["解读之二", "绿色转型"],
                        "score": 0.93,
                        "excerpt": "解读之二重点讨论绿色转型、应用价值和下一步关注点。",
                        "published_at": "2025-04-08",
                        "doc_type": "external",
                        "doc_subtype": "policy.guide",
                    }
                ],
                "count": 1,
                "query_strategy": "source_registry_collect_dedupe_extract",
                "selected_sources": ["ndrc_policy"],
                "source_coverage": ["ndrc_policy"],
                "source_coverage_count": 1,
                "source_coverage_details": [],
            },
        )


def test_researcher_agent_expands_external_diversity_for_policy_general() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_external_research=True,
        )
    )
    tool = PolicyGeneralExternalDiversityTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[MockInternalKnowledgeTool(), tool]).run(state))

    assert result.success is True
    assert len(tool.calls) == 2
    assert any("答记者问" in query for query in tool.calls[1]["queries"])
    assert any("解读之二" in query for query in tool.calls[1]["queries"])
    assert any(item.url.endswith("1396972.html") for item in state.external_context)
    assert any(item.url.endswith("1397093.html") for item in state.external_context)
    assert any("External diversity expansion added" in message for message in result.messages)


class PolicyGeneralMissingQaExternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("tavily_external_search", "Return notice plus generic interpretation first, then QA/value evidence.")
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "items": [
                        {
                            "item_id": "external-1",
                            "title": "关于印发《推动热泵行业高质量发展行动方案》的通知",
                            "summary": "通知明确重点任务和推进节奏。",
                            "source_type": "external",
                            "source_name": "国家发改委",
                            "source_id": "ndrc_policy",
                            "source_category": "policy",
                            "query": kwargs["queries"][0],
                            "url": "https://www.ndrc.gov.cn/xxgk/zcfb/tz/202504/t20250402_1396954.html",
                            "tags": ["通知", "行动方案"],
                            "score": 0.92,
                            "excerpt": "通知明确重点任务和推进节奏。",
                            "published_at": "2025-04-02",
                            "doc_type": "external",
                            "doc_subtype": "policy.notice",
                        },
                        {
                            "item_id": "external-2",
                            "title": "加快热泵技术推广应用培育热泵绿色低碳产业——发展改革委",
                            "summary": "解读材料围绕推进、实施和产业发展方向展开。",
                            "source_type": "external",
                            "source_name": "国家发改委",
                            "source_id": "ndrc_policy",
                            "source_category": "policy",
                            "query": kwargs["queries"][0],
                            "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397092.html",
                            "tags": ["解读", "绿色低碳"],
                            "score": 0.91,
                            "excerpt": "解读材料围绕推进、实施和产业发展方向展开。",
                            "published_at": "2025-04-08",
                            "doc_type": "external",
                            "doc_subtype": "policy.guide",
                        },
                    ],
                    "count": 2,
                    "query_strategy": "source_registry_collect_dedupe_extract",
                    "selected_sources": ["ndrc_policy"],
                    "source_coverage": ["ndrc_policy"],
                    "source_coverage_count": 1,
                    "source_coverage_details": [],
                },
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "external-3",
                        "title": "国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
                        "summary": "答记者问解释政策背景、重点任务和执行抓手。",
                        "source_type": "external",
                        "source_name": "国家发改委",
                        "source_id": "ndrc_policy",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396972.html",
                        "tags": ["答记者问", "解读"],
                        "score": 0.93,
                        "excerpt": "答记者问解释政策背景、重点任务和执行抓手。",
                        "published_at": "2025-04-02",
                        "doc_type": "external",
                        "doc_subtype": "policy.guide",
                    },
                    {
                        "item_id": "external-4",
                        "title": "推动热泵行业高质量发展助力经济社会发展全面绿色转型——《推动热泵行业高质量发展行动方案》解读之二",
                        "summary": "解读之二重点讨论绿色转型、应用价值和下一步关注点。",
                        "source_type": "external",
                        "source_name": "国家发改委",
                        "source_id": "ndrc_policy",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397093.html",
                        "tags": ["解读之二", "绿色转型"],
                        "score": 0.94,
                        "excerpt": "解读之二重点讨论绿色转型、应用价值和下一步关注点。",
                        "published_at": "2025-04-08",
                        "doc_type": "external",
                        "doc_subtype": "policy.guide",
                    },
                ],
                "count": 2,
                "query_strategy": "source_registry_collect_dedupe_extract",
                "selected_sources": ["ndrc_policy"],
                "source_coverage": ["ndrc_policy"],
                "source_coverage_count": 1,
                "source_coverage_details": [],
            },
        )


def test_researcher_agent_policy_general_does_not_treat_generic_interpretation_as_qa_support() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵行业政策动态",
            audience="市场推广负责人",
            goal="生成一篇公众号趋势解读稿",
            keywords=["热泵", "政策", "趋势"],
            require_external_research=True,
        )
    )
    tool = PolicyGeneralMissingQaExternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[MockInternalKnowledgeTool(), tool]).run(state))

    assert result.success is True
    assert len(tool.calls) == 2
    assert any(item.url.endswith("1396972.html") for item in state.external_context)
    assert any(item.url.endswith("1397093.html") for item in state.external_context)
    assert any("External diversity expansion added" in message for message in result.messages)


class StandardScopeMismatchInternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("local_kb_search", "Return one standard item and policy guides with weak scope overlap.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": [
                    {
                        "item_id": "internal-1",
                        "title": "鼓励应用高效热泵！五部委联合发布《关于开展零碳工厂建设工作的指导意见》的通知",
                        "summary": "围绕零碳工厂建设、绿色低碳转型与节能降碳提出总体要求。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "kb://zero-carbon-guide",
                        "tags": ["热泵", "零碳工厂", "指导意见"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.notice",
                    },
                    {
                        "item_id": "internal-2",
                        "title": "国家能源局：鼓励用热（冷）需求旺盛的产业园区，通过热泵供热（制冷）等方式打造综合供能站",
                        "summary": "围绕热泵推广应用和综合供能站建设提出方向。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "kb://heat-pump-development-guide",
                        "tags": ["热泵", "高质量发展", "供能站"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    },
                    {
                        "item_id": "internal-3",
                        "title": "GB/T 0001-2026 热泵安装、维修、存储和运输技术要求",
                        "summary": "标准明确安装前检查、维修作业要求以及存储运输注意事项。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "source_category": "policy",
                        "query": kwargs["queries"][0],
                        "url": "kb://formal-standard",
                        "tags": ["热泵", "标准", "安装", "维修"],
                        "doc_type": "policy",
                        "doc_subtype": "policy.standard",
                    },
                ],
                "count": 3,
                "query_strategy": "rewrite_rerank_clip",
            },
        )


def test_researcher_agent_filters_standard_scope_mismatch_policy_items() -> None:
    state = RunState(
        task_card=TaskCard(
            topic="热泵安装、维修、存储和运输技术要求标准解读",
            audience="热泵行业从业者",
            goal="生成一篇公众号标准解读稿",
            keywords=["热泵", "标准", "安装", "维修"],
            require_internal_knowledge=True,
        )
    )
    tool = StandardScopeMismatchInternalTool()

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    result = asyncio.run(ResearcherAgent(tools=[tool]).run(state))

    assert result.success is True
    assert [item.url for item in state.internal_context] == ["kb://formal-standard"]
    assert any("filtered out 2 low-confidence items" in message for message in result.messages)
