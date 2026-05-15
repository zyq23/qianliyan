"""Tests for real retrieval tool paths."""

import asyncio
import json
from pathlib import Path

from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.config import Settings
from app.core.router import Router
from app.schemas.task_card import RunState, TaskCard
from app.tools.base import BaseTool, ToolResult
from app.tools.external_collection import ExternalCollector, SourceRegistry, build_external_queries
from app.tools.mock_retrieval import MockExternalSearchTool, MockInternalKnowledgeTool
from app.tools.real_retrieval import LocalKnowledgeBaseSearchTool, TavilyExternalSearchTool
from scripts.rebuild_curated_kb import CURATED_KB_URLS


def test_local_knowledge_base_search_tool_reads_processed_docs(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "低温除湿干化在食品加工中的应用",
                "summary": "介绍低温除湿干化设备在食品加工场景中的应用价值。",
                "content": "低温除湿干化设备适用于食品加工、药材处理和精细化控湿。",
                "doc_type": "internal",
                "doc_subtype": "internal",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["低温除湿", "食品加工"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(tool.run(queries=["低温除湿 食品加工"], top_k=1))

    assert result.success is True
    assert result.data["count"] == 1
    assert result.data["items"][0]["title"] == "低温除湿干化在食品加工中的应用"
    assert result.data["items"][0]["excerpt"]


def test_researcher_agent_uses_real_internal_tool_when_kb_exists(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "吉康低温除湿干化设备核心优势",
                "summary": "强调企业方案能力、场景适配和客户价值。",
                "content": "吉康方案适配食品与药材等多个行业场景。",
                "doc_type": "internal",
                "doc_subtype": "internal",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["吉康", "方案", "优势"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir), AGENT_USE_REAL_TOOLS=True)
    state = RunState(
        task_card=TaskCard(
            topic="吉康低温除湿干化设备核心优势",
            audience="潜在客户",
            goal="突出企业产品能力和客户价值",
            keywords=["吉康", "产品", "优势"],
        )
    )

    Router().route(state)
    asyncio.run(PlannerAgent().run(state))
    asyncio.run(ResearcherAgent(settings=settings, enable_real_tools=True).run(state))

    assert len(state.internal_context) > 0
    assert state.internal_context[0].source_name == "Local KB"


def test_local_kb_search_tool_downgrades_to_lexical_when_embedder_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "低温除湿干化在食品加工中的应用",
                "summary": "介绍低温除湿干化设备在食品加工场景中的应用价值。",
                "content": "低温除湿干化设备适用于食品加工、药材处理和精细化控湿。",
                "doc_type": "internal",
                "doc_subtype": "internal",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["低温除湿", "食品加工"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir), VECTOR_STORE_DIR=str(tmp_path / "vector"))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    class FailingEmbedder:
        def transform(self, texts):
            raise RuntimeError("embedding unavailable")

    monkeypatch.setattr(tool, "_load_vector_store", lambda: object())
    monkeypatch.setattr(tool, "_load_embedder", lambda: FailingEmbedder())

    result = asyncio.run(tool.run(queries=["低温除湿干化"], top_k=1))

    assert result.success is True
    assert result.data["mode"] == "lexical_fallback"
    assert result.data["items"][0]["title"] == "低温除湿干化在食品加工中的应用"


def test_local_kb_search_tool_reranks_away_from_portal_pages(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    vector_dir = tmp_path / "vector_store"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.chpa.org.cn/",
                "title": "中国节能协会热泵专业委员会",
                "summary": "活动展示 会员服务 查看更多",
                "content": "活动展示 Membership Service 会员服务 查看更多 热泵论坛",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "www.chpa.org.cn",
                "source_url": "https://www.chpa.org.cn/",
                "tags": ["kb_ingest", "www.chpa.org.cn"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.chpa.org.cn/news/detail/8904.html",
                "title": "高温及工业热泵技术发展论坛成功召开",
                "summary": "论坛围绕技术革新、市场走向等核心议题深入研讨。",
                "content": "高温及工业热泵技术发展论坛成功召开。论坛围绕技术革新、市场走向等核心议题深入研讨，为工业热泵行业绿色发展凝聚智慧。",
                "source_name": "www.chpa.org.cn",
                "source_url": "https://www.chpa.org.cn/news/detail/8904.html",
                "published_at": "2026-01-23",
                "doc_type": "event",
                "doc_subtype": "event.forum",
                "tags": ["kb_ingest", "www.chpa.org.cn"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    from app.rag.indexer import build_kb_index

    build_kb_index(kb_processed_dir=kb_dir, vector_store_dir=vector_dir, embedding_backend="tfidf")
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir), VECTOR_STORE_DIR=str(vector_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["高温及工业热泵 技术发展 论坛"],
            top_k=1,
            query_hints={"topic": "高温及工业热泵技术发展"},
        )
    )

    assert result.success is True
    assert result.data["mode"] == "faiss"
    assert result.data["query_strategy"] == "rewrite_rerank_clip"
    assert result.data["items"][0]["title"] == "高温及工业热泵技术发展论坛成功召开"
    assert "技术革新" in result.data["items"][0]["excerpt"]
    assert result.data["items"][0]["doc_type"] == "event"
    assert result.data["items"][0]["doc_subtype"] == "event.forum"


def test_local_kb_search_tool_prefers_requested_doc_types(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "委员会简介",
                "summary": "介绍协会定位、宗旨与组织结构。",
                "content": "中国节能协会热泵专业委员会简介，介绍协会宗旨、组织结构与服务定位。",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["协会", "简介"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-2",
                "title": "热泵行业政策动态观察",
                "summary": "整理近期政策通知与标准动向。",
                "content": "热泵行业近期政策、标准与通知持续出台，为产业升级提供方向。",
                "doc_type": "policy",
                "doc_subtype": "policy.notice",
                "source_name": "Local KB",
                "source_url": "kb://doc-2",
                "tags": ["政策", "标准"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["热泵 协会 介绍"],
            top_k=1,
            doc_types=["about.organization", "member.service", "internal"],
        )
    )

    assert result.success is True
    assert result.data["items"][0]["title"] == "委员会简介"
    assert result.data["items"][0]["doc_type"] == "about"
    assert result.data["items"][0]["doc_subtype"] == "about.organization"


def test_local_kb_search_tool_downranks_out_of_domain_company_queries(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "委员会简介",
                "summary": "介绍协会定位、宗旨与组织结构。",
                "content": "中国节能协会热泵专业委员会简介，介绍协会宗旨、组织结构与服务定位。",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["协会", "简介"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["药企 制药 公司 介绍"],
            top_k=3,
            doc_types=["about.organization", "about", "internal"],
            query_hints={"topic": "药企 制药 公司 介绍"},
        )
    )

    assert result.success is True
    assert result.data["count"] == 0


def test_local_kb_search_tool_uses_query_intent_to_rerank_subtypes(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    vector_dir = tmp_path / "vector_store"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "热泵安装技术要求标准解读",
                "summary": "围绕安装标准与技术要求展开。",
                "content": "文章重点介绍热泵安装技术要求、标准规范与实施要点。",
                "doc_type": "policy",
                "doc_subtype": "policy.standard",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["标准", "技术要求"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-2",
                "title": "热泵项目申报通知汇总",
                "summary": "整理近期通知公告。",
                "content": "文章整理多项申报通知、公告与申报时间安排。",
                "doc_type": "policy",
                "doc_subtype": "policy.notice",
                "source_name": "Local KB",
                "source_url": "kb://doc-2",
                "tags": ["通知", "申报"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    from app.rag.indexer import build_kb_index

    build_kb_index(kb_processed_dir=kb_dir, vector_store_dir=vector_dir, embedding_backend="tfidf")
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir), VECTOR_STORE_DIR=str(vector_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["热泵安装"],
            top_k=1,
            doc_types=["policy.standard", "policy", "news"],
            query_hints={
                "topic": "热泵安装技术要求标准解读",
                "query_intent": "policy_standard",
                "intent_terms": ["标准", "规范", "技术要求"],
            },
        )
    )

    assert result.success is True
    assert result.data["items"][0]["title"] == "热泵安装技术要求标准解读"
    assert result.data["items"][0]["doc_subtype"] == "policy.standard"


def test_local_kb_search_tool_supports_global_unique_limit_and_exclude_urls(
    tmp_path: Path,
) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-1",
                "title": "热泵安装技术要求标准解读",
                "summary": "围绕安装标准与技术要求展开。",
                "content": "文章重点介绍热泵安装技术要求、标准规范与实施要点。",
                "doc_type": "policy",
                "doc_subtype": "policy.standard",
                "source_name": "Local KB",
                "source_url": "kb://doc-1",
                "tags": ["标准", "技术要求"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-2",
                "title": "工业绿色微电网建设与应用指南解读",
                "summary": "整理指南导向与实施重点。",
                "content": "文章围绕工业绿色微电网建设与应用指南、实施方案与路线图展开。",
                "doc_type": "policy",
                "doc_subtype": "policy.guide",
                "source_name": "Local KB",
                "source_url": "kb://doc-2",
                "tags": ["指南", "实施方案"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0003.json").write_text(
        json.dumps(
            {
                "doc_id": "doc-3",
                "title": "热泵行业通知公告汇总",
                "summary": "整理通知公告。",
                "content": "文章整理近期热泵行业通知公告、申报要求与执行节奏。",
                "doc_type": "policy",
                "doc_subtype": "policy.notice",
                "source_name": "Local KB",
                "source_url": "kb://doc-3",
                "tags": ["通知", "公告"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=[
                "热泵 标准 技术要求",
                "热泵 指南 实施方案",
                "热泵 通知 公告",
            ],
            top_k=3,
            max_unique_docs=2,
            exclude_urls=["kb://doc-1"],
            doc_types=["policy.standard", "policy.guide", "policy.notice", "policy"],
            query_hints={
                "topic": "热泵安装技术要求标准解读",
                "query_intent": "policy_standard",
                "intent_terms": ["标准", "规范", "技术要求"],
            },
        )
    )

    assert result.success is True
    assert result.data["count"] == 2


def test_curated_kb_url_whitelist_covers_enterprise_and_industry() -> None:
    assert "https://www.gdjikang.com/pages_7/" in CURATED_KB_URLS["enterprise"]
    assert "https://www.gdjikang.com/cases_21/" in CURATED_KB_URLS["enterprise"]
    assert "https://www.chpa.org.cn/news/detail/8789.html" in CURATED_KB_URLS["industry"]


def test_source_registry_prefers_gdjikang_first_for_technical_general() -> None:
    sources = SourceRegistry().select_sources(
        {
            "topic": "低温干化技术方案",
            "task_type": "technical",
            "query_intent": "technical_general",
            "keywords": ["低温干化", "技术方案"],
        },
        limit=4,
    )

    source_ids = [source.source_id for source in sources]
    assert source_ids[:4] == [
        "gdjikang_technical",
        "chpa_industry",
        "gdepi_industry",
        "news_cn_industry",
    ]


def test_build_external_queries_adds_technical_site_friendly_variants() -> None:
    queries = build_external_queries(
        ["低温干化技术方案"],
        {
            "topic": "低温干化技术方案",
            "query_intent": "technical_general",
            "keywords": ["低温干化", "技术方案"],
            "intent_terms": ["技术", "工艺", "参数", "应用"],
        },
    )

    assert any("技术创新" in query for query in queries)
    assert any("改造方案" in query for query in queries)
    assert any("质量控制" in query or "质检" in query for query in queries)


def test_external_collector_adds_food_specific_gdjikang_queries() -> None:
    collector = ExternalCollector(client=object())
    source = next(
        source for source in SourceRegistry()._default_sources() if source.source_id == "gdjikang_technical"
    )

    queries = collector._template_queries_for_source(
        source=source,
        rewritten_queries=["低温除湿干化技术在食品加工中的应用"],
        query_hints={
            "topic": "低温除湿干化技术在食品加工中的应用",
            "query_intent": "technical_general",
            "technical_profile": "food",
            "keywords": ["低温除湿", "食品加工", "干化"],
        },
    )

    assert any("食品烘干" in query for query in queries)
    assert any("夏威夷果" in query for query in queries)
    assert any("品质" in query or "交付" in query for query in queries)


def test_local_kb_search_tool_prefers_case_page_for_company_case_queries(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/pages_7/",
                "title": "荣达吉康品牌简介",
                "summary": "广东吉康环境系统科技有限公司成立于2018年。",
                "content": "广东吉康环境系统科技有限公司成立于2018年，聚焦污泥低温干化装备。",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/pages_7/",
                "tags": ["吉康", "简介"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/cases_21/",
                "title": "污泥处理工程案例",
                "summary": "广州九龙水质净化厂、深圳五指耙自来水厂等客户案例。",
                "content": "工程案例包括广州九龙水质净化厂、深圳五指耙自来水厂、赣州市中心城区白塔污水处理厂等。",
                "doc_type": "internal",
                "doc_subtype": "internal",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/cases_21/",
                "tags": ["吉康", "案例"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["吉康环境有哪些客户案例"],
            top_k=1,
            doc_types=["internal", "about.organization", "about"],
            query_hints={
                "topic": "吉康环境 客户案例",
                "query_intent": "company_case",
                "intent_terms": ["案例", "客户案例", "工程案例"],
            },
        )
    )

    assert result.success is True
    assert result.data["count"] == 1
    assert result.data["items"][0]["url"] == "https://www.gdjikang.com/cases_21/"


def test_local_kb_search_tool_company_case_snippet_prefers_industrial_block(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/cases_21/",
                "title": "污泥处理工程案例",
                "summary": "客户案例合集。",
                "content": "\n".join(
                    [
                        "工程案例",
                        "广州九龙水质净化厂",
                        "施工时间:2024年1月",
                        "污泥类型：市政污泥",
                        "前端脱水方式：调质分离+板框压滤脱水",
                        "污泥干化目标含水率：30%",
                        "产泥量：85t/d",
                        "广东法思特精密五金有限公司",
                        "项目名：广东法思特精密五金有限公司",
                        "竣工通水时间：2021年10月",
                        "污泥类型：工业污泥",
                        "前端脱水方式：板框压滤机",
                        "污泥干化目标含水率：30%",
                        "产泥量：10t/d",
                    ]
                ),
                "doc_type": "internal",
                "doc_subtype": "internal.case_collection",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/cases_21/",
                "tags": ["吉康", "案例"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["吉康环境 客户案例 项目案例"],
            top_k=1,
            doc_types=["internal"],
            query_hints={
                "topic": "吉康环境 客户案例",
                "query_intent": "company_case",
                "intent_terms": ["案例", "客户案例", "工程案例"],
            },
        )
    )

    assert result.success is True
    assert "广东法思特精密五金有限公司" in result.data["items"][0]["summary"]
    assert "工业污泥" in result.data["items"][0]["summary"]


def test_local_kb_search_tool_prefers_advantage_page_for_company_advantage_queries(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/pages_7/",
                "title": "荣达吉康品牌简介",
                "summary": "广东吉康环境系统科技有限公司成立于2018年。",
                "content": "广东吉康环境系统科技有限公司成立于2018年，聚焦污泥低温干化装备。",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/pages_7/",
                "tags": ["吉康", "简介"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/pages_2/",
                "title": "荣达吉康品牌优势",
                "summary": "回热循环高效节能、低温密闭零臭味、模块化设计快速便捷。",
                "content": "回热循环高效节能，低温密闭零臭味，模块化设计快速便捷，生产自动化提升质量并降低成本。",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/pages_2/",
                "tags": ["吉康", "优势"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["吉康环境有哪些核心优势"],
            top_k=1,
            doc_types=["about.organization", "about", "internal"],
            query_hints={
                "topic": "吉康环境 核心优势",
                "query_intent": "company_advantage",
                "intent_terms": ["优势", "核心优势", "竞争力"],
            },
        )
    )

    assert result.success is True
    assert result.data["count"] == 1
    assert result.data["items"][0]["url"] == "https://www.gdjikang.com/pages_2/"
    assert "高效节能" in result.data["items"][0]["excerpt"]


def test_local_kb_search_tool_prefers_technology_page_for_company_technology_queries(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/pages_7/",
                "title": "荣达吉康品牌简介",
                "summary": "广东吉康环境系统科技有限公司成立于2018年。",
                "content": "广东吉康环境系统科技有限公司成立于2018年，聚焦污泥低温干化装备。",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/pages_7/",
                "tags": ["吉康", "简介"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/pages_14/",
                "title": "技术创新-广东吉康",
                "summary": "通过高温热源与除湿冷源共同作用产生40~60℃极干空气。",
                "content": "通过高温热源与除湿冷源共同作用产生40~60℃极干空气，营造低温节能的烘干环境；吸水后的空气通过经济闭式循环回到除湿冷源。",
                "doc_type": "about",
                "doc_subtype": "about.organization",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/pages_14/",
                "tags": ["吉康", "技术创新"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["吉康环境的技术创新是什么"],
            top_k=1,
            doc_types=["about.organization", "about", "internal"],
            query_hints={
                "topic": "吉康环境 技术创新",
                "query_intent": "company_technology",
                "intent_terms": ["技术创新", "核心技术", "技术原理"],
            },
        )
    )

    assert result.success is True
    assert result.data["count"] == 1
    assert result.data["items"][0]["url"] == "https://www.gdjikang.com/pages_14/"
    assert "40~60" in result.data["items"][0]["excerpt"]


def test_local_kb_search_tool_prefers_implementation_support_page_for_food_technical_quality_query(
    tmp_path: Path,
) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/news_28/795.html",
                "title": "喜报 | 获国家认可！吉康环境高效低碳低温干化装备入选重磅权威目录",
                "summary": "创新“标准泥”低温干化机组能效测试方法，攻克多项关键技术。",
                "content": "创新“标准泥”低温干化机组能效测试方法，攻克双风道大风量定型、梯级在线除尘清尘等关键技术。",
                "doc_type": "internal",
                "doc_subtype": "internal.technical",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/news_28/795.html",
                "tags": ["低温干化", "能效测试"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (kb_dir / "doc-0002.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/news_28/807.html",
                "title": "发货快讯|吉康低温干化设备奔赴光大水务江苏项目！",
                "summary": "订单落地后，以精细化管理把控生产全流程，既保障产品质量过硬，又精准满足客户交货期限要求，圆满完成阶段性交付。",
                "content": "订单落地后，吉康环境各部门凝心聚力、通力配合，以精细化管理把控生产全流程，既保障产品质量过硬，又精准满足客户交货期限要求，圆满完成阶段性交付。",
                "doc_type": "internal",
                "doc_subtype": "internal.technical",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/news_28/807.html",
                "tags": ["交付", "质检", "发货"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["低温除湿干化技术在食品加工中的应用 质量控制 质检 交付 改造方案"],
            top_k=1,
            doc_types=["internal.technical", "internal"],
            query_hints={
                "topic": "低温除湿干化技术在食品加工中的应用",
                "query_intent": "technical_general",
                "technical_profile": "food",
                "intent_terms": ["质检", "交付", "改造方案", "现场勘察", "方案优化", "技术创新"],
            },
        )
    )

    assert result.success is True
    assert result.data["items"][0]["url"] == "https://www.gdjikang.com/news_28/807.html"
    assert "阶段性交付" in result.data["items"][0]["excerpt"]


def test_local_kb_search_tool_supports_device_advantage_queries_without_company_name(
    tmp_path: Path,
) -> None:
    kb_dir = tmp_path / "kb_processed"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "doc-0001.json").write_text(
        json.dumps(
            {
                "doc_id": "https://www.gdjikang.com/pages_17/",
                "title": "污泥干化,污泥干化机,污泥干化机厂家-中小型涡旋式-广东吉康",
                "summary": "设备整体精简，一体化设计，智能可控，适用于不同行业污泥干化减量场合。",
                "content": "中小型涡旋式污泥低温干化设备整体精简，一体化设计，智能可控，较传统热干化方式高效节能，无需额外废气粉尘处理。",
                "doc_type": "internal",
                "doc_subtype": "internal",
                "source_name": "www.gdjikang.com",
                "source_url": "https://www.gdjikang.com/pages_17/",
                "tags": ["污泥低温干化", "设备优势"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(KB_PROCESSED_DIR=str(kb_dir))
    tool = LocalKnowledgeBaseSearchTool(settings=settings)

    result = asyncio.run(
        tool.run(
            queries=["污泥低温干化设备优势是什么"],
            top_k=1,
            doc_types=["about.organization", "about", "internal"],
            query_hints={
                "topic": "污泥低温干化设备优势",
                "query_intent": "company_advantage",
                "intent_terms": ["优势", "核心优势", "竞争力"],
            },
        )
    )

    assert result.success is True
    assert result.data["count"] == 1
    assert result.data["items"][0]["url"] == "https://www.gdjikang.com/pages_17/"
    assert "高效节能" in result.data["items"][0]["excerpt"]


def test_tavily_external_search_tool_rewrites_queries_with_intent(monkeypatch) -> None:
    settings = Settings(TAVILY_API_KEY="dummy")
    tool = TavilyExternalSearchTool(settings=settings)
    seen_queries = []
    seen_domains = []

    class FakeClient:
        def search(self, **kwargs):
            seen_queries.append(kwargs["query"])
            seen_domains.append(tuple(kwargs.get("include_domains", [])))
            return {
                "results": [
                    {
                        "title": "热泵安装标准解读",
                        "content": "聚焦安装标准与技术要求。",
                        "url": "https://std.samr.gov.cn/gb/search/gbDetailed?id=policy-standard",
                    }
                ]
            }

    tool.client = FakeClient()

    result = asyncio.run(
        tool.run(
            queries=["热泵安装"],
            query_hints={
                "topic": "热泵安装技术要求标准解读",
                "query_intent": "policy_standard",
                "intent_terms": ["标准", "规范", "技术要求"],
            },
        )
    )

    assert result.success is True
    assert result.data["query_strategy"] == "source_registry_collect_dedupe_extract"
    assert result.data["source_coverage_count"] >= 1
    assert result.data["source_coverage_details"]
    assert any(item["coverage_hit"] for item in result.data["source_coverage_details"])
    assert seen_queries
    assert seen_domains
    assert any("标准" in query for query in seen_queries)


def test_tavily_external_search_tool_falls_back_to_html_search_when_primary_fails() -> None:
    settings = Settings(TAVILY_API_KEY="dummy")
    tool = TavilyExternalSearchTool(settings=settings)

    class FailingClient:
        def search(self, **kwargs):
            raise RuntimeError("quota exceeded")

    class FallbackClient:
        def search(self, **kwargs):
            return {
                "results": [
                    {
                        "title": "国家发展改革委等部门关于印发《推动热泵行业高质量发展行动方案》的通知",
                        "content": "明确推动热泵行业高质量发展。",
                        "url": "https://www.miit.gov.cn/jgsj/jns/nyjy/art/2025/art_450596fc74e74b58837b8f67631e6150.html",
                    }
                ]
            }

    tool.client = FailingClient()
    tool.fallback_client = FallbackClient()

    result = asyncio.run(
        tool.run(
            queries=["热泵行业政策动态"],
            query_hints={
                "topic": "热泵行业政策动态",
                "query_intent": "policy_general",
                "task_type": "trend",
                "intent_terms": ["通知", "行动方案", "解读"],
            },
            max_results=3,
        )
    )

    assert result.success is True
    assert result.data["query_strategy"] == "html_search_fallback_collect_dedupe_extract"
    assert "quota exceeded" in result.data["fallback_reason"]
    assert result.data["count"] >= 1
    assert result.data["items"][0]["source_type"] == "external"


def test_source_registry_prefers_standard_and_policy_sources_for_policy_standard() -> None:
    sources = SourceRegistry().select_sources(
        {
            "query_intent": "policy_standard",
            "task_type": "trend",
        },
        limit=5,
    )

    assert sources
    assert sources[0].source_id == "samr_standard"
    assert len(sources) == 5
    assert any(source.source_id == "gov_cn_policy" for source in sources)


def test_external_collector_dedupes_and_structures_multi_source_results() -> None:
    class FakeClient:
        def search(self, **kwargs):
            domains = kwargs.get("include_domains", [])
            domain = domains[0] if domains else ""
            if "std.samr.gov.cn" in domain:
                return {
                    "results": [
                        {
                            "title": "热泵政策通知",
                            "content": "发布热泵相关政策通知，明确节能改造要求。",
                            "url": "https://std.samr.gov.cn/gb/search/gbDetailed?id=policy-notice",
                            "published_date": "2026-04-01",
                        },
                        {
                            "title": "热泵安装技术要求标准",
                            "content": "标准聚焦安装规范、技术要求与实施边界。",
                            "url": "https://std.samr.gov.cn/gb/search/gbDetailed?id=policy-standard",
                            "published_date": "2026-03-21",
                        },
                    ]
                }
            if "gov.cn" in domain:
                return {
                    "results": [
                        {
                            "title": "热泵政策通知",
                            "content": "发布热泵相关政策通知，明确节能改造要求。",
                            "url": "https://www.gov.cn/zhengce/2026-04/01/content_policy-notice.htm",
                            "published_date": "2026-04-01",
                        }
                    ]
                }
            return {"results": []}

    payload = ExternalCollector(client=FakeClient()).collect(
        queries=["热泵安装"],
        query_hints={
            "topic": "热泵安装技术要求标准解读",
            "query_intent": "policy_standard",
            "task_type": "trend",
            "intent_terms": ["标准", "规范", "技术要求"],
        },
        max_results=3,
        timeout_seconds=20.0,
    )

    assert payload["query_strategy"] == "source_registry_collect_dedupe_extract"
    assert payload["count"] == 3
    assert payload["source_coverage_count"] >= 2
    assert payload["source_coverage_details"]
    assert payload["source_coverage_details"][0]["source_id"] == "samr_standard"
    assert payload["source_coverage_details"][0]["selected_domains"] == ["std.samr.gov.cn"]
    assert payload["source_coverage_details"][0]["coverage_hit"] is True
    assert payload["items"][0]["source_type"] == "external"
    assert payload["items"][0]["doc_type"] == "external"
    assert payload["items"][0]["doc_subtype"] in {"policy.notice", "policy.standard"}
    assert payload["items"][0]["source_id"]
    assert payload["items"][0]["source_category"]
    assert any(
        item["url"] == "https://std.samr.gov.cn/gb/search/gbDetailed?id=policy-standard"
        for item in payload["items"]
    )


def test_external_collector_uses_source_adapters_for_subtype_date_and_coverage() -> None:
    class FakeClient:
        def search(self, **kwargs):
            domains = kwargs.get("include_domains", [])
            domain = domains[0] if domains else ""
            if "gov.cn" in domain:
                return {
                    "results": [
                        {
                            "title": "关于推进热泵示范应用的通知",
                            "content": "2026年4月2日 发布关于推进热泵示范应用的通知，明确申报与实施要求。",
                            "url": "https://www.gov.cn/zhengce/2026-04/02/content_123456.htm",
                            "published_date": "2026/4/2",
                        }
                    ]
                }
            if "news.cn" in domain:
                return {
                    "results": [
                        {
                            "title": "热泵行业发展论坛在沪召开",
                            "content": "2026年4月8日，热泵行业发展论坛在沪召开，聚焦产业升级。",
                            "url": "https://www.news.cn/energy/20260408/forum.htm",
                        },
                        {
                            "title": "无效跨域结果",
                            "content": "应当被 adapter 过滤。",
                            "url": "https://example.com/not-news-cn",
                        },
                    ]
                }
            return {"results": []}

    payload = ExternalCollector(client=FakeClient()).collect(
        queries=["热泵 行业 动态"],
        query_hints={
            "topic": "热泵行业政策动态",
            "query_intent": "policy_notice",
            "task_type": "trend",
            "intent_terms": ["通知", "政策", "动态"],
        },
        max_results=3,
        timeout_seconds=20.0,
    )

    by_url = {item["url"]: item for item in payload["items"]}
    gov_item = by_url["https://www.gov.cn/zhengce/2026-04/02/content_123456.htm"]
    news_item = by_url["https://www.news.cn/energy/20260408/forum.htm"]

    assert gov_item["doc_subtype"] == "policy.notice"
    assert gov_item["published_at"] == "2026-04-02"
    assert gov_item["source_category"] == "policy"
    assert gov_item["coverage_hit"] is True
    assert gov_item["subtype_reason"]
    assert news_item["doc_subtype"] == "event.general"
    assert news_item["published_at"] == "2026-04-08"
    assert payload["source_coverage_count"] >= 2
    assert all(
        detail["matched_items"] >= 0 and isinstance(detail["coverage_hit"], bool)
        for detail in payload["source_coverage_details"]
    )
    assert not any(item["url"] == "https://example.com/not-news-cn" for item in payload["items"])


def test_source_registry_includes_gdepi_source() -> None:
    source_ids = [source.source_id for source in SourceRegistry().sources]
    assert "gdepi_industry" in source_ids


def test_external_collector_policy_general_prefers_ndrc_qa_over_generic_interpretation() -> None:
    class FakeClient:
        def search(self, **kwargs):
            domains = kwargs.get("include_domains", [])
            domain = domains[0] if domains else ""
            query = kwargs.get("query", "")
            if "ndrc.gov.cn" not in domain:
                return {"results": []}
            if "答记者问" in query:
                return {
                    "results": [
                        {
                            "title": "国家发展改革委有关负责同志就《推动热泵行业高质量发展行动方案》答记者问",
                            "content": "答记者问重点解释政策背景、重点任务和执行抓手。",
                            "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396972.html",
                            "published_date": "2025-04-02",
                        }
                    ]
                }
            if "解读之二" in query:
                return {
                    "results": [
                        {
                            "title": "推动热泵行业高质量发展助力经济社会发展全面绿色转型——《推动热泵行业高质量发展行动方案》解读之二",
                            "content": "解读之二重点延展到绿色转型、应用价值和下一步。",
                            "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397093.html",
                            "published_date": "2025-04-08",
                        }
                    ]
                }
            return {
                "results": [
                    {
                        "title": "关于印发《推动热泵行业高质量发展行动方案》的通知",
                        "content": "通知明确重点任务和推进节奏。",
                        "url": "https://www.ndrc.gov.cn/xxgk/zcfb/tz/202504/t20250402_1396954.html",
                        "published_date": "2025-04-02",
                    },
                    {
                        "title": "加快热泵技术推广应用培育热泵绿色低碳产业——发展改革委",
                        "content": "解读之三围绕推进实施和产业发展方向展开。",
                        "url": "https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397092.html",
                        "published_date": "2025-04-08",
                    },
                ]
            }

    payload = ExternalCollector(client=FakeClient()).collect(
        queries=["热泵行业政策动态"],
        query_hints={
            "topic": "热泵行业政策动态",
            "query_intent": "policy_general",
            "task_type": "trend",
            "intent_terms": ["通知", "行动方案", "解读"],
            "keywords": ["热泵", "政策", "趋势"],
        },
        max_results=4,
        timeout_seconds=20.0,
    )

    urls = [item["url"] for item in payload["items"] if item["source_id"] == "ndrc_policy"]
    assert any(url.endswith("1396954.html") for url in urls)
    assert any(url.endswith("1396972.html") for url in urls)
    assert any(url.endswith("1397093.html") for url in urls)
    qa_index = next(i for i, url in enumerate(urls) if url.endswith("1396972.html"))
    generic_index = next(i for i, url in enumerate(urls) if url.endswith("1397092.html"))
    assert qa_index < generic_index


def test_external_collector_applies_station_rule_tables_for_all_fixed_sources() -> None:
    class StaticRegistry:
        def __init__(self):
            self.sources = SourceRegistry().sources

        def select_sources(self, query_hints, *, limit=5):
            return list(self.sources)

    class FakeClient:
        def search(self, **kwargs):
            domain = (kwargs.get("include_domains") or [""])[0]
            if "gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "关于推进热泵示范应用的通知",
                            "content": "2026年4月2日发布通知，明确推进要求。",
                            "url": "https://www.gov.cn/zhengce/2026-04/02/content_123456.htm",
                        }
                    ]
                }
            if "ndrc.gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "关于印发热泵产业发展指南的通知",
                            "content": "印发产业发展指南，明确路线图与实施方案。",
                            "url": "https://www.ndrc.gov.cn/xxgk/zcfb/tz/202604/t20260405_123456.html",
                        }
                    ]
                }
            if "miit.gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "工业和信息化部等部门印发热泵试点工作方案",
                            "content": "工作方案明确试点范围和实施路径。",
                            "url": "https://www.miit.gov.cn/zwgk/zcwj/wjfb/art/2026/art_123456.html",
                        }
                    ]
                }
            if "std.samr.gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵安装、维修、存储和运输技术要求国家标准",
                            "content": "国家标准明确技术要求。",
                            "url": "https://std.samr.gov.cn/gb/search/gbDetailed?id=std-123456",
                        }
                    ]
                }
            if "gdjikang.com" == domain:
                return {
                    "results": [
                        {
                            "title": "技术创新-广东吉康",
                            "content": "通过高温热源与除湿冷源共同作用产生极干空气，形成低温节能的烘干环境。",
                            "url": "https://www.gdjikang.com/pages_14/",
                        }
                    ]
                }
            if "gdepi.com" == domain:
                return {
                    "results": [
                        {
                            "title": "广东省环境保护产业协会发布低温干化改造案例观察",
                            "content": "文章围绕干化改造案例、应用边界和行业进展展开。",
                            "url": "http://www.gdepi.com/article/2026-04-08/example.html",
                        }
                    ]
                }
            if "chpa.org.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵行业发展论坛成功召开",
                            "content": "论坛围绕行业发展和技术创新展开交流。",
                            "url": "https://www.chpa.org.cn/news/detail/9001.html",
                        }
                    ]
                }
            if "news.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵产业观察：行业升级窗口正在形成",
                            "content": "新华社关注热泵产业升级和市场变化。",
                            "url": "https://www.news.cn/energy/20260408/abcdef.htm",
                        }
                    ]
                }
            return {"results": []}

    payload = ExternalCollector(
        client=FakeClient(),
        source_registry=StaticRegistry(),
    ).collect(
        queries=["热泵 行业 动态"],
        query_hints={
            "topic": "热泵行业政策动态",
            "query_intent": "policy_guide",
            "task_type": "trend",
            "intent_terms": ["指南", "政策", "动态"],
        },
        max_results=3,
        timeout_seconds=20.0,
    )

    by_source = {}
    for item in payload["items"]:
        by_source.setdefault(item["source_id"], item)

    assert by_source["gov_cn_policy"]["doc_subtype"] == "policy.notice"
    assert by_source["ndrc_policy"]["doc_subtype"] == "policy.guide"
    assert by_source["miit_policy"]["doc_subtype"] == "policy.guide"
    assert by_source["samr_standard"]["doc_subtype"] == "policy.standard"
    assert by_source["gdjikang_technical"]["doc_subtype"] == "internal.technical"
    assert by_source["chpa_industry"]["doc_subtype"] == "event.forum"
    assert by_source["news_cn_industry"]["doc_subtype"] == "industry.news"
    assert all(item["subtype_reason"] for item in payload["items"])
    assert payload["source_coverage_count"] == 8
    assert all(detail["coverage_hit"] is True for detail in payload["source_coverage_details"])
    assert all(detail["matched_doc_subtypes"] for detail in payload["source_coverage_details"])
    assert any(detail["matched_reason_lines"] for detail in payload["source_coverage_details"])


def test_external_collector_prefers_policy_action_subtypes_over_content_standard_noise() -> None:
    class StaticRegistry:
        def __init__(self):
            self.sources = SourceRegistry().sources

        def select_sources(self, query_hints, *, limit=5):
            return list(self.sources)

    class FakeClient:
        def search(self, **kwargs):
            domain = (kwargs.get("include_domains") or [""])[0]
            if "gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "关于推动热泵行业高质量发展的通知",
                            "content": "行动方案提出重点任务，并同步推动相关能效标准完善。",
                            "url": "https://www.gov.cn/zhengce/2026-04/10/content_123457.htm",
                        }
                    ]
                }
            if "ndrc.gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》",
                            "content": "方案明确重点场景，也提到标准体系建设与标准化工作。",
                            "url": "https://www.ndrc.gov.cn/xwdt/tzgg/202604/t20260410_123457.html",
                        }
                    ]
                }
            if "miit.gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "工业和信息化部发布热泵产业发展指导意见",
                            "content": "指导意见提出实施路径，并配套完善行业标准体系。",
                            "url": "https://www.miit.gov.cn/zwgk/zcwj/wjfb/art/2026/art_123457.html",
                        }
                    ]
                }
            if "news.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵行业高质量发展行动方案明确重点方向",
                            "content": "报道同时提到多项能效标准提升目标。",
                            "url": "https://www.news.cn/energy/20260410/action-plan.htm",
                        }
                    ]
                }
            if "std.samr.gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵安装、维修、存储和运输技术要求国家标准",
                            "content": "国家标准明确技术要求。",
                            "url": "https://std.samr.gov.cn/gb/search/gbDetailed?id=std-123457",
                        }
                    ]
                }
            if "chpa.org.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵行业发展论坛成功召开",
                            "content": "论坛围绕行业发展和技术创新展开交流。",
                            "url": "https://www.chpa.org.cn/news/detail/9002.html",
                        }
                    ]
                }
            return {"results": []}

    payload = ExternalCollector(
        client=FakeClient(),
        source_registry=StaticRegistry(),
    ).collect(
        queries=["热泵 行业 动态"],
        query_hints={
            "topic": "热泵行业政策动态",
            "query_intent": "policy_guide",
            "task_type": "trend",
            "intent_terms": ["行动方案", "指导意见", "通知"],
        },
        max_results=3,
        timeout_seconds=20.0,
    )

    by_source = {}
    for item in payload["items"]:
        by_source.setdefault(item["source_id"], item)

    assert by_source["gov_cn_policy"]["doc_subtype"] == "policy.notice"
    assert by_source["ndrc_policy"]["doc_subtype"] == "policy.guide"
    assert by_source["miit_policy"]["doc_subtype"] == "policy.guide"
    assert by_source["news_cn_industry"]["doc_subtype"] == "industry.news"
    assert by_source["samr_standard"]["doc_subtype"] == "policy.standard"


def test_external_collector_distinguishes_notice_vs_guide_titles_for_gov_and_news() -> None:
    class StaticRegistry:
        def __init__(self):
            self.sources = SourceRegistry().sources

        def select_sources(self, query_hints, *, limit=5):
            return [source for source in self.sources if source.source_id in {"gov_cn_policy", "news_cn_industry"}]

    class FakeClient:
        def search(self, **kwargs):
            domain = (kwargs.get("include_domains") or [""])[0]
            if "gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "关于印发热泵示范应用组织申报工作的通知",
                            "content": "实施方案明确推进路径，同时提出标准体系完善要求。",
                            "url": "https://www.gov.cn/zhengce/2026-04/12/content_notice.htm",
                        },
                        {
                            "title": "热泵行业高质量发展行动方案明确重点方向",
                            "content": "后续通知和公告将陆续发布，并同步完善标准体系。",
                            "url": "https://www.gov.cn/zhengce/2026-04/12/content_guide.htm",
                        },
                    ]
                }
            if "news.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵推广通知释放新信号",
                            "content": "报道同时提到行动方案和标准化工作。",
                            "url": "https://www.news.cn/energy/20260412/news-notice.htm",
                        },
                        {
                            "title": "热泵产业指导意见释放新信号",
                            "content": "报道提到有关通知、公告以及标准体系建设。",
                            "url": "https://www.news.cn/energy/20260412/news-guide.htm",
                        },
                    ]
                }
            return {"results": []}

    payload = ExternalCollector(
        client=FakeClient(),
        source_registry=StaticRegistry(),
    ).collect(
        queries=["热泵 行业 动态"],
        query_hints={
            "topic": "热泵行业政策动态",
            "query_intent": "policy_general",
            "task_type": "trend",
            "intent_terms": ["通知", "行动方案", "指导意见"],
        },
        max_results=4,
        timeout_seconds=20.0,
    )

    by_url = {item["url"]: item for item in payload["items"]}

    assert by_url["https://www.gov.cn/zhengce/2026-04/12/content_notice.htm"]["doc_subtype"] == "policy.notice"
    assert by_url["https://www.gov.cn/zhengce/2026-04/12/content_guide.htm"]["doc_subtype"] == "policy.guide"
    assert by_url["https://www.news.cn/energy/20260412/news-notice.htm"]["doc_subtype"] == "industry.news"
    assert by_url["https://www.news.cn/energy/20260412/news-guide.htm"]["doc_subtype"] == "industry.news"


def test_external_collector_distinguishes_interpretation_news_from_policy_pages() -> None:
    class StaticRegistry:
        def __init__(self):
            self.sources = SourceRegistry().sources

        def select_sources(self, query_hints, *, limit=5):
            return [source for source in self.sources if source.source_id in {"gov_cn_policy", "news_cn_industry"}]

    class FakeClient:
        def search(self, **kwargs):
            domain = (kwargs.get("include_domains") or [""])[0]
            if "gov.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "政策解读：热泵行业高质量发展释放新动能",
                            "content": "文章解读行动方案与通知背景，并提到标准体系建设。",
                            "url": "https://www.gov.cn/zhengce/2026-04/15/interp.htm",
                        },
                        {
                            "title": "关于印发热泵产业发展实施方案的通知",
                            "content": "通知明确实施方案与阶段目标。",
                            "url": "https://www.gov.cn/zhengce/2026-04/15/policy.htm",
                        },
                    ]
                }
            if "news.cn" == domain:
                return {
                    "results": [
                        {
                            "title": "热泵产业观察：行业升级窗口正在形成",
                            "content": "报道结合政策与市场数据进行观察分析。",
                            "url": "https://www.news.cn/energy/20260415/observe.htm",
                        },
                        {
                            "title": "热泵推广通知释放新信号",
                            "content": "报道聚焦通知内容与实施影响。",
                            "url": "https://www.news.cn/energy/20260415/notice.htm",
                        },
                    ]
                }
            return {"results": []}

    payload = ExternalCollector(
        client=FakeClient(),
        source_registry=StaticRegistry(),
    ).collect(
        queries=["热泵 行业 动态"],
        query_hints={
            "topic": "热泵行业政策动态",
            "query_intent": "policy_general",
            "task_type": "trend",
            "intent_terms": ["解读", "观察", "通知"],
        },
        max_results=4,
        timeout_seconds=20.0,
    )

    by_url = {item["url"]: item for item in payload["items"]}

    assert by_url["https://www.gov.cn/zhengce/2026-04/15/interp.htm"]["doc_subtype"] == "industry.news"
    assert by_url["https://www.gov.cn/zhengce/2026-04/15/policy.htm"]["doc_subtype"] == "policy.guide"
    assert by_url["https://www.news.cn/energy/20260415/observe.htm"]["doc_subtype"] == "industry.news"
    assert by_url["https://www.news.cn/energy/20260415/notice.htm"]["doc_subtype"] == "industry.news"


def test_external_collector_uses_source_specific_query_templates_for_gov_and_miit() -> None:
    class StaticRegistry:
        def __init__(self):
            self.sources = SourceRegistry().sources

        def select_sources(self, query_hints, *, limit=5):
            return [
                source
                for source in self.sources
                if source.source_id in {"gov_cn_policy", "miit_policy", "news_cn_industry"}
            ]

    seen_queries = {}

    class FakeClient:
        def search(self, **kwargs):
            domain = (kwargs.get("include_domains") or [""])[0]
            seen_queries.setdefault(domain, []).append(kwargs["query"])
            return {"results": []}

    ExternalCollector(
        client=FakeClient(),
        source_registry=StaticRegistry(),
    ).collect(
        queries=["热泵政策"],
        query_hints={
            "topic": "热泵行业政策动态",
            "keywords": ["热泵", "政策", "趋势"],
            "query_intent": "policy_general",
            "task_type": "trend",
            "intent_terms": ["通知", "行动方案", "指导意见"],
        },
        max_results=3,
        timeout_seconds=20.0,
    )

    assert seen_queries["gov.cn"] == [
        "国务院办公厅 热泵行业高质量发展 通知",
        "中国政府网 热泵技术推广应用 解读",
        "中国政府网 热泵绿色低碳产业 行动方案",
    ]
    assert seen_queries["miit.gov.cn"] == [
        "工业和信息化部 热泵 政策 通知",
        "工业和信息化部 热泵 政策 行动方案",
        "工业和信息化部 热泵行业政策动态 指导意见",
    ]
    assert seen_queries["news.cn"] == ["新华网 热泵行业政策动态 通知 行动方案"]


class FailingExternalTool(BaseTool):
    def __init__(self) -> None:
        super().__init__("tavily_external_search", "Always fail for fallback test.")

    async def run(self, **kwargs):
        return ToolResult(
            tool_name=self.name,
            success=False,
            error="Unauthorized: missing or invalid API key.",
            data={"items": [], "count": 0},
        )


def test_researcher_agent_downgrades_when_external_tool_fails() -> None:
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

    researcher = ResearcherAgent(tools=[FailingExternalTool(), MockExternalSearchTool()])
    result = asyncio.run(researcher.run(state))

    assert len(state.external_context) > 0
    assert state.external_retrieval_mode == "mock_external"
    assert state.external_context[0].source_id
    assert state.external_context[0].source_category
    assert state.external_context[0].doc_subtype
    assert any("downgraded to mock external tool" in message for message in result.messages)


def test_researcher_agent_reports_external_subtype_rationale() -> None:
    class FixedExternalTool(BaseTool):
        def __init__(self) -> None:
            super().__init__("tavily_external_search", "Return fixed external coverage details.")

        async def run(self, **kwargs):
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "items": [
                        {
                            "item_id": "external-1",
                            "title": "热泵产业观察：行业升级窗口正在形成",
                            "summary": "新华社关注热泵产业升级和市场变化。",
                            "source_type": "external",
                            "source_name": "新华社",
                            "source_id": "news_cn_industry",
                            "source_category": "industry_news",
                            "query": "热泵 行业 动态",
                            "url": "https://www.news.cn/energy/20260408/abcdef.htm",
                            "tags": ["external"],
                            "score": 0.9,
                            "excerpt": "新华社关注热泵产业升级和市场变化。",
                            "published_at": "2026-04-08",
                            "doc_type": "external",
                            "doc_subtype": "industry.news",
                            "coverage_hit": True,
                            "subtype_reason": "title_news_term=观察",
                        }
                    ],
                    "count": 1,
                    "query_strategy": "source_registry_collect_dedupe_extract",
                    "selected_sources": ["news_cn_industry"],
                    "source_coverage": ["news_cn_industry"],
                    "source_coverage_count": 1,
                    "source_coverage_details": [
                        {
                            "source_id": "news_cn_industry",
                            "source_name": "新华社",
                            "source_category": "industry_news",
                            "selected_domains": ["news.cn"],
                            "coverage_hit": True,
                            "matched_items": 1,
                            "matched_doc_subtypes": ["industry.news"],
                            "matched_titles": ["热泵产业观察：行业升级窗口正在形成"],
                            "matched_reason_lines": [
                                "热泵产业观察：行业升级窗口正在形成 => industry.news (title_news_term=观察)"
                            ],
                        }
                    ],
                },
            )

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

    researcher = ResearcherAgent(tools=[MockInternalKnowledgeTool(), FixedExternalTool()])
    result = asyncio.run(researcher.run(state))

    assert any("External subtype rationale:" in message for message in result.messages)
    assert any("title_news_term=观察" in message for message in result.messages)
    assert state.external_context[0].subtype_reason == "title_news_term=观察"
    assert state.external_context[0].coverage_hit is True
