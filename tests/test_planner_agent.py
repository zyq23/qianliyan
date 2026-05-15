"""Minimal tests for the PlannerAgent."""

import asyncio

from app.agents.planner import PlannerAgent
from app.core.router import Router
from app.llm.base import BaseLLMClient, LLMResponse
from app.schemas.task_card import RouteStrategy, RunState, TaskCard, TaskStatus


class FakePlannerLLMClient(BaseLLMClient):
    def __init__(self, content: str) -> None:
        self.content = content

    async def generate(self, messages):
        return LLMResponse(content=self.content, raw={})


def test_planner_agent_builds_hybrid_content_plan() -> None:
    task = TaskCard(
        topic="低温除湿干化技术在农产品加工中的应用",
        audience="农产品加工企业负责人",
        goal="产出一篇兼顾行业趋势与企业解决方案的公众号文章",
        require_internal_knowledge=True,
        require_external_research=True,
    )
    state = RunState(task_card=task)
    Router().route(state)

    result = asyncio.run(PlannerAgent().run(state))

    assert result.success is True
    assert result.agent_name == "planner"
    assert result.next_node == "query_internal_kb"
    assert state.status == TaskStatus.RESEARCHING
    assert state.current_node == "planner"
    assert state.content_plan is not None
    assert state.content_plan.proposed_title
    assert len(state.content_plan.outline) == 3
    assert any("工艺 参数 质量" in query for query in state.content_plan.retrieval_queries)
    assert any("温湿度 能耗 案例" in query for query in state.content_plan.retrieval_queries)
    assert all("最新" not in query for query in state.content_plan.retrieval_queries)


def test_planner_agent_requires_route_before_run() -> None:
    task = TaskCard(
        topic="吉康低温除湿方案优势",
        audience="制造企业客户",
        goal="输出方案介绍文章",
    )
    state = RunState(task_card=task)

    try:
        asyncio.run(PlannerAgent().run(state))
    except ValueError as exc:
        assert "route_decision" in str(exc)
    else:
        raise AssertionError("PlannerAgent should require route_decision first.")


def test_planner_agent_respects_internal_strategy() -> None:
    task = TaskCard(
        topic="吉康低温除湿干化设备核心优势",
        audience="潜在客户",
        goal="突出企业产品能力和客户价值",
        keywords=["吉康", "产品", "优势"],
    )
    state = RunState(task_card=task)
    route = Router().route(state)

    result = asyncio.run(PlannerAgent().run(state))

    assert route.strategy == RouteStrategy.INTERNAL_ONLY
    assert result.next_node == "query_internal_kb"
    assert state.content_plan is not None
    assert state.content_plan.outline[0].heading == "设备定位与适用场景"
    assert state.content_plan.outline[1].heading == "核心优势与关键能力"


def test_planner_agent_builds_policy_standard_outline_for_standard_interpretation() -> None:
    task = TaskCard(
        topic="热泵安装、维修、存储和运输技术要求标准解读",
        audience="热泵行业从业者",
        goal="输出一篇标准解读文章",
        keywords=["标准", "技术要求", "安装"],
        require_internal_knowledge=True,
    )
    state = RunState(task_card=task)
    route = Router().route(state)

    result = asyncio.run(PlannerAgent().run(state))

    assert route.strategy == RouteStrategy.INTERNAL_ONLY
    assert result.success is True
    assert state.content_plan is not None
    assert "关键要求" in state.content_plan.proposed_title
    assert state.content_plan.outline[0].heading == "标准背景与适用范围"
    assert state.content_plan.outline[1].heading == "关键要求与实施影响"
    assert any("现行标准 规程 适用范围" in query for query in state.content_plan.retrieval_queries)
    assert any("安装 维修 存储 运输 规程" in query for query in state.content_plan.retrieval_queries)
    assert all("企业 方案 优势 案例" not in query for query in state.content_plan.retrieval_queries)


def test_planner_agent_builds_company_advantage_outline() -> None:
    task = TaskCard(
        topic="污泥低温干化设备优势解读",
        audience="潜在客户",
        goal="输出一篇企业方案介绍文章",
        keywords=["污泥低温干化", "设备优势"],
    )
    state = RunState(task_card=task)
    Router().route(state)

    asyncio.run(PlannerAgent().run(state))

    assert state.content_plan is not None
    assert [section.heading for section in state.content_plan.outline] == [
        "设备定位与适用场景",
        "核心优势与关键能力",
        "实施价值与选型建议",
    ]
    assert state.content_plan.outline[0].source_preference.value == "hybrid"
    assert state.content_plan.outline[2].source_preference.value == "hybrid"
    assert any("设备优势 核心能力" in query for query in state.content_plan.retrieval_queries)


def test_planner_agent_company_advantage_still_uses_company_outline_under_hybrid_route() -> None:
    task = TaskCard(
        topic="污泥低温干化设备优势",
        audience="潜在客户",
        goal="输出一篇设备优势解读文章",
        keywords=["污泥低温干化", "设备优势"],
        require_internal_knowledge=True,
        require_external_research=True,
    )
    state = RunState(task_card=task)
    Router().route(state)

    asyncio.run(PlannerAgent().run(state))

    assert state.route_decision is not None
    assert state.route_decision.strategy.value == "hybrid"
    assert state.content_plan is not None
    assert [section.heading for section in state.content_plan.outline] == [
        "设备定位与适用场景",
        "核心优势与关键能力",
        "实施价值与选型建议",
    ]


def test_planner_agent_builds_company_technology_outline() -> None:
    task = TaskCard(
        topic="吉康环境技术创新介绍",
        audience="潜在客户",
        goal="输出一篇企业介绍文章",
        keywords=["吉康环境", "技术创新"],
    )
    state = RunState(task_card=task)
    Router().route(state)

    asyncio.run(PlannerAgent().run(state))

    assert state.content_plan is not None
    assert [section.heading for section in state.content_plan.outline] == [
        "技术路线与核心原理",
        "关键模块与方案能力",
        "应用边界与落地建议",
    ]
    assert any("技术创新 核心技术" in query for query in state.content_plan.retrieval_queries)


def test_planner_agent_builds_company_case_outline() -> None:
    task = TaskCard(
        topic="吉康环境客户案例介绍",
        audience="潜在客户",
        goal="输出一篇企业案例介绍文章",
        keywords=["吉康环境", "客户案例"],
    )
    state = RunState(task_card=task)
    Router().route(state)

    asyncio.run(PlannerAgent().run(state))

    assert state.content_plan is not None
    assert [section.heading for section in state.content_plan.outline] == [
        "案例背景与项目场景",
        "方案配置与实施过程",
        "案例启示与复制价值",
    ]
    assert any("客户案例 项目案例" in query for query in state.content_plan.retrieval_queries)


def test_planner_agent_salvages_truncated_llm_json_plan() -> None:
    task = TaskCard(
        topic="热泵安装、维修、存储和运输技术要求标准解读",
        audience="热泵行业从业者",
        goal="输出一篇标准解读文章",
        keywords=["标准", "技术要求", "安装"],
        require_internal_knowledge=True,
    )
    state = RunState(task_card=task)
    Router().route(state)
    truncated_json = """{
  "angle": "以现行标准框架和落地执行要点为主线。",
  "target_takeaway": "帮助从业者快速掌握安装、维修、存储和运输的关键要求。",
  "proposed_title": "热泵安装、维修、存储和运输技术要求标准解读：合规要点与实操提示",
  "outline": [
    {
      "heading": "标准背景与适用范围",
      "objective": "说明标准背景与适用对象。",
      "source_preference": "internal",
      "key_points": ["标准背景", "适用范围"]
    },
    {
      "heading": "关键要求与实施影响",
      "objective": "提炼关键要求与实施影响。",
      "source_preference": "internal",
      "key_points": ["安装要求", "实施影响"]
    },
    {
      "heading": "落地建议与后续关注点",
      "objective": "给出落地建议。",
      "source_preference": "internal",
      "key_points": ["落地建议", "后续关注"]
    }
  ],
  "retrieval_queries": [
    "热泵安装技术要求 标准",
    "热泵维修规范",
    "热泵运输防护要求"
  ],
  "call"""

    result = asyncio.run(PlannerAgent(llm_client=FakePlannerLLMClient(truncated_json)).run(state))

    assert result.success is True
    assert state.planner_mode == "spark"
    assert state.content_plan is not None
    assert state.content_plan.proposed_title.startswith("热泵安装、维修、存储和运输技术要求标准解读")
    assert len(state.content_plan.outline) == 3


def test_planner_agent_normalizes_llm_policy_title_and_outline() -> None:
    task = TaskCard(
        topic="热泵行业政策动态",
        audience="市场推广负责人",
        goal="生成一篇公众号趋势解读稿",
        keywords=["热泵", "政策", "趋势"],
        require_internal_knowledge=True,
        require_external_research=True,
    )
    state = RunState(task_card=task)
    Router().route(state)
    llm_json = """{
      "angle": "围绕2024年补贴退坡与地方红利展开。",
      "target_takeaway": "帮助读者理解政策变化。",
      "proposed_title": "2024热泵行业政策大揭秘：这些趋势将决定你的市场布局！",
      "outline": [
        {"heading": "一、2024年国家层面核心政策梳理", "objective": "讲补贴。", "source_preference": "internal", "key_points": ["补贴退坡"]},
        {"heading": "二、地方政策的差异化打法", "objective": "讲地方。", "source_preference": "internal", "key_points": ["河北", "山东"]},
        {"heading": "三、企业应对建议", "objective": "讲建议。", "source_preference": "internal", "key_points": ["申报"]}
      ],
      "retrieval_queries": ["热泵行业政策动态 2024 补贴 地方"],
      "call_to_action": "欢迎进一步交流。"
    }"""

    asyncio.run(PlannerAgent(llm_client=FakePlannerLLMClient(llm_json)).run(state))

    assert state.content_plan is not None
    assert state.content_plan.proposed_title == "热泵行业政策动态：关键信号、现实影响与应对建议"
    assert [section.heading for section in state.content_plan.outline] == [
        "行业背景与现实问题",
        "企业方案如何响应这些变化",
        "落地价值与下一步建议",
    ]
