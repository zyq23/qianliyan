"""Mock retrieval tools used in Phase 2 tests and local demos."""

from typing import Any, Dict, List

from app.tools.base import BaseTool, ToolResult


class MockInternalKnowledgeTool(BaseTool):
    """Return fake internal knowledge snippets for given queries."""

    def __init__(self) -> None:
        super().__init__(
            name="mock_internal_kb",
            description="Return deterministic mock internal knowledge results.",
        )

    async def run(self, **kwargs: Any) -> ToolResult:
        queries = kwargs.get("queries", [])
        items: List[Dict[str, Any]] = []
        merged = " ".join(str(query) for query in queries)

        if any(term in merged for term in ["食品加工", "低温除湿", "低温干化"]):
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "items": [
                        {
                            "item_id": "internal-food-1",
                            "title": "吉康技术创新：低温热泵干化闭式循环与热回收路径",
                            "summary": "说明低温热泵干化通过极干空气、闭式循环和热回收提高热量利用效率。",
                            "source_type": "internal",
                            "source_name": "Jikang Knowledge Base",
                            "source_id": "mock_internal_kb",
                            "source_category": "internal",
                            "query": "低温除湿干化 技术创新 核心技术",
                            "url": "kb://mock/technical-innovation",
                            "tags": ["低温干化", "闭式循环", "热回收", "技术创新"],
                            "excerpt": "低温热泵干化通过极干空气、闭式循环和热回收控制干化过程，并形成可复用的工艺参数框架。",
                            "doc_type": "internal",
                            "doc_subtype": "internal.technical",
                        },
                        {
                            "item_id": "internal-food-2",
                            "title": "吉康交付实践：食品烘干项目的现场勘察、质检与交付要点",
                            "summary": "围绕食品烘干项目，沉淀现场勘察、方案优化、质检和交付流程。",
                            "source_type": "internal",
                            "source_name": "Jikang Knowledge Base",
                            "source_id": "mock_internal_kb",
                            "source_category": "internal",
                            "query": "低温除湿干化 质量控制 质检 交付",
                            "url": "kb://mock/food-delivery",
                            "tags": ["食品加工", "质检", "交付", "现场勘察"],
                            "excerpt": "项目实施阶段重点包括现场勘察、方案优化、按工艺标准组织生产、落实质检并完成交付。",
                            "doc_type": "internal",
                            "doc_subtype": "internal.technical",
                        },
                    ],
                    "count": 2,
                },
            )

        if any(term in merged for term in ["吉康环境公司介绍", "公司介绍", "公司简介", "企业介绍", "吉康环境"]) and not any(
            term in merged for term in ["技术方案", "技术原理", "低温除湿", "低温干化技术"]
        ):
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "items": [
                        {
                            "item_id": "internal-company-1",
                            "title": "荣达吉康品牌简介,污泥干化设备十大品牌,污泥处理设备,污泥烘干设备-广东吉康",
                            "summary": "介绍公司成立背景、主营方向与围绕低温干化形成的技术服务定位。",
                            "source_type": "internal",
                            "source_name": "Jikang Knowledge Base",
                            "source_id": "mock_internal_kb",
                            "source_category": "internal",
                            "query": "吉康环境 品牌简介 公司简介",
                            "url": "kb://pages-7",
                            "tags": ["吉康环境", "公司简介", "成立背景"],
                            "excerpt": "吉康环境围绕低温除湿干化设备的研发、生产、销售与售后服务开展业务，形成面向环保与干化场景的技术服务能力。",
                            "doc_type": "about",
                            "doc_subtype": "about.organization",
                        },
                        {
                            "item_id": "internal-company-2",
                            "title": "中小型涡旋式机组-广东吉康",
                            "summary": "展示产品体系、机组路线与适用场景。",
                            "source_type": "internal",
                            "source_name": "Jikang Knowledge Base",
                            "source_id": "mock_internal_kb",
                            "source_category": "internal",
                            "query": "吉康环境 产品体系 机组系列 应用场景",
                            "url": "kb://pages-17",
                            "tags": ["产品体系", "机组系列", "应用场景"],
                            "excerpt": "资料围绕中小型机组、一体化设计和智能可控能力展开，体现产品体系并非单一机型，而是按不同场景组织方案能力。",
                            "doc_type": "internal",
                            "doc_subtype": "internal.technical",
                        },
                        {
                            "item_id": "internal-company-3",
                            "title": "工程案例-广东吉康",
                            "summary": "汇总客户案例、项目场景与合作价值。",
                            "source_type": "internal",
                            "source_name": "Jikang Knowledge Base",
                            "source_id": "mock_internal_kb",
                            "source_category": "internal",
                            "query": "吉康环境 工程案例 客户案例",
                            "url": "kb://cases-21",
                            "tags": ["客户案例", "工程案例", "合作价值"],
                            "excerpt": "案例页覆盖市政、工业等多类项目，适合用来支撑客户价值、合作方向和项目经验。",
                            "doc_type": "internal",
                            "doc_subtype": "internal.case_collection",
                        },
                    ],
                    "count": 3,
                },
            )

        for index, query in enumerate(queries[:3]):
            items.append(
                {
                    "item_id": "internal-{0}".format(index + 1),
                    "title": "吉康内部知识：{0}".format(query),
                    "summary": "模拟企业知识库结果，强调设备能力、应用场景与客户价值。",
                    "source_type": "internal",
                    "source_name": "Jikang Knowledge Base",
                    "query": query,
                    "url": "kb://jikang/{0}".format(index + 1),
                    "tags": ["企业方案", "产品优势", "案例线索"],
                }
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={"items": items, "count": len(items)},
        )


class MockExternalSearchTool(BaseTool):
    """Return fake external search snippets for given queries."""

    def __init__(self) -> None:
        super().__init__(
            name="mock_external_search",
            description="Return deterministic mock external search results.",
        )

    async def run(self, **kwargs: Any) -> ToolResult:
        queries = kwargs.get("queries", [])
        items: List[Dict[str, Any]] = []
        merged = " ".join(str(query) for query in queries)

        if any(term in merged for term in ["热泵", "政策", "解读"]) and not any(
            term in merged for term in ["公司介绍", "企业介绍", "食品加工", "低温除湿", "低温干化技术"]
        ):
            policy_items = [
                {
                    "item_id": "external-policy-1",
                    "title": "国家发展改革委等部门关于推动热泵行业高质量发展的有关通知",
                    "summary": "公开政策线索强调热泵在绿色转型、节能改造和产业升级中的作用。",
                    "source_type": "external",
                    "source_name": "www.ndrc.gov.cn",
                    "source_id": "ndrc_policy",
                    "source_category": "policy",
                    "query": "热泵 政策 通知",
                    "url": "https://www.ndrc.gov.cn/",
                    "tags": ["热泵", "政策", "通知", "绿色转型"],
                    "excerpt": "政策把热泵放进节能降碳和绿色转型的工作框架之中，可作为行业背景与现实问题的公开政策线索。",
                    "doc_type": "policy",
                    "doc_subtype": "policy.notice",
                },
                {
                    "item_id": "external-policy-2",
                    "title": "政策聚焦 | 工信部等四部门联合印发工业热泵等节能装备高质量发展实施方案",
                    "summary": "围绕工业热泵应用方向、重点任务和企业端关注点进行解读。",
                    "source_type": "external",
                    "source_name": "www.gdjikang.com",
                    "source_id": "gdjikang_policy",
                    "source_category": "policy",
                    "query": "热泵 政策解读 实施方案",
                    "url": "https://www.gdjikang.com/news_29/809.html",
                    "tags": ["热泵", "政策解读", "实施方案", "高质量发展"],
                    "excerpt": "解读材料把政策要求延展到应用方向、企业响应重点和后续推进抓手，适合支撑企业方案如何响应这些变化。",
                    "doc_type": "policy",
                    "doc_subtype": "policy.guide",
                },
                {
                    "item_id": "external-policy-3",
                    "title": "关于公开征求《空调和热泵智能化长效节能评价标准（征求意见稿）》意见的通知",
                    "summary": "行业平台发布热泵节能评价相关通知，可作为后续价值与建议的公开线索。",
                    "source_type": "external",
                    "source_name": "www.chpa.org.cn",
                    "source_id": "chpa_policy",
                    "source_category": "policy",
                    "query": "热泵 标准 征求意见 通知",
                    "url": "https://www.chpa.org.cn/news/detail/8793.html",
                    "tags": ["热泵", "征求意见", "节能评价", "通知"],
                    "excerpt": "通知说明行业端仍在持续完善热泵相关评价与标准体系，企业端需要同步跟踪后续标准与实施口径。",
                    "doc_type": "policy",
                    "doc_subtype": "policy.notice",
                },
            ]
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={"items": policy_items, "count": len(policy_items)},
            )

        if any(term in merged for term in ["食品加工", "低温除湿", "低温干化"]):
            technical_items = [
                {
                    "item_id": "external-food-1",
                    "title": "跨界突破｜吉康环境拓展食品烘干领域，夏威夷果项目设备发货",
                    "summary": "公开线索显示，项目围绕食品加工场景完成现场勘察、方案优化、工艺标准确认、质检与交付。",
                    "source_type": "external",
                    "source_name": "www.gdjikang.com",
                    "source_id": "gdjikang_technical",
                    "source_category": "technical",
                    "query": "广东吉康 夏威夷果 烘干 项目",
                    "url": "https://www.gdjikang.com/news_28/808.html",
                    "tags": ["食品加工", "夏威夷果", "质检", "交付", "项目"],
                    "excerpt": "首次将低温干化技术应用于食品加工场景，前期完成现场勘察与方案优化，后续落实质检与交付。",
                    "doc_type": "internal",
                    "doc_subtype": "internal.technical",
                },
                {
                    "item_id": "external-food-2",
                    "title": "技术创新-广东吉康",
                    "summary": "介绍低温热泵干化的极干空气、闭式循环与热回收技术路径。",
                    "source_type": "external",
                    "source_name": "www.gdjikang.com",
                    "source_id": "gdjikang_technical",
                    "source_category": "technical",
                    "query": "广东吉康 低温干化 技术创新",
                    "url": "https://www.gdjikang.com/pages_14/",
                    "tags": ["技术创新", "极干空气", "闭式循环", "热回收"],
                    "excerpt": "低温热泵干化通过极干空气、闭式循环和热回收，提高热量利用效率并控制干化品质。",
                    "doc_type": "internal",
                    "doc_subtype": "internal.technical",
                },
            ]
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={"items": technical_items, "count": len(technical_items)},
            )

        if any(term in merged for term in ["吉康环境公司介绍", "公司介绍", "公司简介", "企业介绍", "吉康环境"]) and not any(
            term in merged for term in ["技术方案", "技术原理", "低温除湿", "低温干化技术"]
        ):
            company_items = [
                {
                    "item_id": "external-company-1",
                    "title": "荣达吉康品牌简介,污泥干化设备十大品牌,污泥处理设备,污泥烘干设备-广东吉康",
                    "summary": "公开页面介绍公司成立背景、主营方向和品牌定位。",
                    "source_type": "external",
                    "source_name": "www.gdjikang.com",
                    "source_id": "gdjikang_company",
                    "source_category": "company",
                    "query": "吉康环境 品牌简介 公司简介",
                    "url": "https://www.gdjikang.com/pages_7/",
                    "tags": ["公司简介", "品牌定位", "主营方向"],
                    "excerpt": "公司围绕低温干化相关设备与系统能力展开业务，适合作为企业背景与业务定位的公开线索。",
                    "doc_type": "about",
                    "doc_subtype": "about.organization",
                },
                {
                    "item_id": "external-company-2",
                    "title": "中小型涡旋式机组-广东吉康",
                    "summary": "展示产品体系、机组路线与应用场景。",
                    "source_type": "external",
                    "source_name": "www.gdjikang.com",
                    "source_id": "gdjikang_company",
                    "source_category": "company",
                    "query": "吉康环境 产品体系 机组系列 应用场景",
                    "url": "https://www.gdjikang.com/pages_17/",
                    "tags": ["产品体系", "机组系列", "应用场景"],
                    "excerpt": "页面围绕机组系列、一体化设计和智能可控能力组织信息，适合支撑产品体系与核心能力章节。",
                    "doc_type": "internal",
                    "doc_subtype": "internal.technical",
                },
                {
                    "item_id": "external-company-3",
                    "title": "工程案例-广东吉康",
                    "summary": "汇总多行业项目案例与客户场景。",
                    "source_type": "external",
                    "source_name": "www.gdjikang.com",
                    "source_id": "gdjikang_company",
                    "source_category": "company",
                    "query": "吉康环境 工程案例 客户案例",
                    "url": "https://www.gdjikang.com/cases_21/",
                    "tags": ["客户案例", "工程案例", "合作价值"],
                    "excerpt": "案例页覆盖多个项目场景，可作为客户价值和合作建议章节的外部补充线索。",
                    "doc_type": "internal",
                    "doc_subtype": "internal.case_collection",
                },
            ]
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={"items": company_items, "count": len(company_items)},
            )

        for index, query in enumerate(queries[:3]):
            items.append(
                {
                    "item_id": "external-{0}".format(index + 1),
                    "title": "行业动态：{0}".format(query),
                    "summary": "模拟外部检索结果，覆盖政策变化、行业趋势与技术动态。",
                    "source_type": "external",
                    "source_name": "Mock Tavily Search",
                    "source_id": "mock_external_search",
                    "source_category": "mock",
                    "query": query,
                    "url": "https://example.com/external/{0}".format(index + 1),
                    "tags": ["行业趋势", "政策动态", "技术观察"],
                }
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={"items": items, "count": len(items)},
        )
