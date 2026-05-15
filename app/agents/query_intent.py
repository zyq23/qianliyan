"""Small shared helpers for intent-aware planning and retrieval."""

from __future__ import annotations

from typing import List

from app.schemas.task_card import TaskCard


def infer_task_type(task: TaskCard) -> str:
    merged = " ".join(
        [
            task.topic,
            task.goal,
            task.audience,
            " ".join(task.keywords),
            " ".join(task.extra_requirements),
        ]
    )
    compact_merged = merged.replace(" ", "")
    technical_keywords = (
        "技术科普",
        "技术原理",
        "工艺",
        "参数",
        "检测",
        "温湿度",
        "能耗",
        "应用边界",
        "实施建议",
        "除湿热泵",
        "低温除湿",
        "低温干化",
        "污泥干化",
    )
    company_keywords = (
        "企业",
        "公司",
        "产品",
        "方案",
        "优势",
        "能力",
        "介绍",
        "客户价值",
        "品牌",
        "服务",
        "吉康",
    )
    company_product_keywords = (
        "设备",
        "系统",
        "机组",
        "技术",
        "技术创新",
        "技术路线",
        "技术原理",
        "核心技术",
        "低温除湿",
        "低温干化",
        "污泥干化",
        "污泥低温干化",
    )
    company_intent_keywords = (
        "案例",
        "客户案例",
        "项目案例",
        "工程案例",
        "技术创新",
        "核心技术",
        "技术原理",
        "优势",
        "核心优势",
        "竞争力",
        "公司简介",
        "企业介绍",
        "品牌简介",
    )

    trend_keywords = (
        "趋势",
        "政策",
        "市场",
        "行业",
        "动态",
        "标准",
        "报告",
        "观察",
    )
    event_keywords = ("论坛", "大会", "年会", "培训", "活动", "会议")

    company_advantage_keywords = (
        "设备优势",
        "设备亮点",
        "设备能力",
        "方案优势",
        "产品优势",
        "设备特点",
        "核心优势",
        "竞争力",
    )
    if any(keyword in merged for keyword in technical_keywords) and not any(
        keyword in compact_merged
        for keyword in (
            "吉康",
            "广东吉康",
            "企业介绍",
            "公司简介",
            "客户案例",
            "品牌简介",
            "设备优势",
            "方案优势",
            "产品优势",
            "核心优势",
            "竞争力",
        )
    ):
        return "technical"
    if any(keyword in compact_merged for keyword in company_intent_keywords):
        return "company_intro"
    if any(keyword in compact_merged for keyword in company_advantage_keywords):
        return "company_intro"
    if any(keyword in compact_merged for keyword in company_product_keywords) and any(
        keyword in compact_merged for keyword in company_keywords + ("解读",)
    ):
        return "company_intro"
    if any(keyword in merged for keyword in trend_keywords):
        return "trend"
    if any(keyword in merged for keyword in company_keywords):
        return "company_intro"
    if any(keyword in merged for keyword in company_product_keywords):
        return "company_intro"
    if any(keyword in merged for keyword in event_keywords):
        return "event"
    return "general"


def infer_query_intent(task: TaskCard) -> str:
    task_type = infer_task_type(task)
    merged = " ".join(
        [
            task.topic,
            task.goal,
            task.audience,
            " ".join(task.keywords),
            " ".join(task.extra_requirements),
        ]
    )

    if any(keyword in merged for keyword in ("招标", "采购", "中标", "投标")):
        return "policy_bid"
    if any(keyword in merged for keyword in ("标准", "规范", "规程", "技术要求")):
        return "policy_standard"
    if any(keyword in merged for keyword in ("通知", "公告", "公示", "征集", "申报")):
        return "policy_notice"
    if task_type == "trend" and any(
        keyword in merged for keyword in ("指南", "指导", "意见", "实施方案", "路线图")
    ):
        return "policy_guide"
    if "年会" in merged:
        return "event_annual_meeting"
    if any(keyword in merged for keyword in ("论坛", "峰会", "研讨会", "交流会", "大讲堂")):
        return "event_forum"
    if task_type == "technical":
        return "technical_general"
    if task_type == "company_intro" and any(
        keyword in merged for keyword in ("案例", "客户案例", "项目案例", "工程案例", "落地", "案例介绍")
    ):
        return "company_case"
    if task_type == "company_intro" and any(
        keyword in merged for keyword in ("技术创新", "技术路线", "技术原理", "核心技术", "创新点")
    ):
        return "company_technology"
    if task_type == "company_intro" and any(
        keyword in merged
        for keyword in ("设备优势", "设备亮点", "设备能力", "方案优势", "产品优势", "设备特点")
    ):
        return "company_advantage"
    if task_type == "company_intro" and any(
        keyword in merged for keyword in ("优势", "核心优势", "亮点", "卖点", "竞争力")
    ):
        return "company_advantage"
    if task_type == "company_intro" and any(
        keyword in merged for keyword in ("服务", "会员", "合作", "咨询", "支持")
    ):
        return "company_service"
    if task_type == "company_intro" and any(
        keyword in merged for keyword in ("介绍", "简介", "这家公司", "企业介绍", "公司情况", "公司简介")
    ):
        return "company_intro"
    if task_type == "company_intro":
        return "company_capability"
    if task_type == "event":
        return "event_general"
    if task_type == "trend":
        return "policy_general"
    return "general"


def infer_technical_profile(task: TaskCard) -> str:
    """Infer a narrow technical domain profile for technical_general tasks."""

    if infer_query_intent(task) != "technical_general":
        return "generic"

    merged = " ".join(
        [
            task.topic,
            task.goal,
            task.audience,
            " ".join(task.keywords),
            " ".join(task.extra_requirements),
        ]
    )
    compact = merged.replace(" ", "")

    if any(
        term in compact
        for term in ("中药材", "药材", "饮片", "中草药", "药材加工", "制药", "药业", "医药")
    ):
        return "herb"
    if any(
        term in compact
        for term in ("污泥", "污水处理", "污水厂", "污泥干化", "污泥处理", "污泥低温干化")
    ):
        return "sludge"
    if any(
        term in compact
        for term in (
            "食品",
            "果蔬",
            "农产品",
            "海产品",
            "坚果",
            "夏威夷果",
            "烘干",
            "食品加工",
        )
    ):
        return "food"
    return "generic"


def technical_profile_anchor_terms(profile: str) -> List[str]:
    mapping = {
        "herb": ["中药材", "药材", "饮片", "制药", "医药", "含水率", "品质"],
        "sludge": ["污泥", "污泥干化", "污水处理厂", "含水率", "减量化"],
        "food": ["食品加工", "果蔬", "坚果", "烘干", "品质"],
        "generic": ["低温干化", "除湿热泵", "工艺", "参数", "质量控制"],
    }
    return mapping.get(profile, mapping["generic"])


def intent_terms_for(query_intent: str) -> List[str]:
    mapping = {
        "policy_standard": ["标准", "规范", "技术要求"],
        "policy_notice": ["通知", "公告", "申报"],
        "policy_bid": ["招标", "采购", "中标"],
        "policy_guide": ["指南", "指导意见", "实施方案"],
        "policy_general": ["政策", "行业", "动态"],
        "event_forum": ["论坛", "研讨会", "交流会"],
        "event_annual_meeting": ["年会", "大会"],
        "event_general": ["活动", "会议", "大会"],
        "technical_general": ["技术", "工艺", "参数", "应用"],
        "company_intro": ["简介", "成立", "公司", "企业"],
        "company_advantage": ["优势", "核心优势", "竞争力"],
        "company_technology": ["技术创新", "核心技术", "技术原理"],
        "company_service": ["服务", "会员", "合作"],
        "company_case": ["案例", "客户案例", "工程案例"],
        "company_capability": ["方案", "能力", "优势"],
    }
    return mapping.get(query_intent, [])


def infer_internal_doc_types(task: TaskCard) -> List[str]:
    """Infer preferred internal KB doc types for a task."""

    query_intent = infer_query_intent(task)
    if query_intent == "policy_standard":
        return ["policy.standard", "policy", "news"]
    if query_intent == "policy_notice":
        return ["policy.notice", "policy", "news"]
    if query_intent == "policy_bid":
        return ["policy.bid", "policy.notice", "policy", "news"]
    if query_intent == "policy_guide":
        return ["policy.guide", "policy.standard", "policy", "news"]
    if query_intent == "event_annual_meeting":
        return ["event.annual_meeting", "event", "news"]
    if query_intent == "event_forum":
        return ["event.forum", "event", "news"]
    if query_intent == "company_intro":
        return [
            "about.organization",
            "about",
            "internal",
            "member.service",
            "member",
        ]
    if query_intent == "company_advantage":
        return [
            "about.organization",
            "about",
            "internal",
            "member.service",
            "member",
        ]
    if query_intent == "company_technology":
        return [
            "about.organization",
            "about",
            "internal",
            "member.service",
            "member",
        ]
    if query_intent == "company_service":
        return [
            "member.service",
            "member",
            "about.organization",
            "about",
            "internal",
        ]
    if query_intent == "company_case":
        return [
            "internal",
            "about.organization",
            "about",
            "member.service",
            "member",
        ]
    if query_intent == "company_capability":
        return [
            "about.organization",
            "about",
            "member.service",
            "member",
            "internal",
        ]
    if query_intent == "technical_general":
        return ["internal.technical", "internal", "about.organization", "about"]

    task_type = infer_task_type(task)
    if task_type == "trend":
        return [
            "news",
            "policy",
            "policy.standard",
            "policy.notice",
            "policy.bid",
            "policy.guide",
        ]
    if task_type == "company_intro":
        return ["about", "about.organization", "member", "member.service", "internal"]
    if task_type == "event":
        return ["event", "event.forum", "event.annual_meeting", "news"]
    return [
        "news",
        "event",
        "event.forum",
        "event.annual_meeting",
        "policy",
        "policy.standard",
        "policy.notice",
        "policy.bid",
        "policy.guide",
        "about",
        "about.organization",
        "member",
        "member.service",
        "internal",
    ]


def build_query_hints(task: TaskCard) -> dict[str, object]:
    """Build shared query-hint metadata consumed by retrieval layers."""

    query_intent = infer_query_intent(task)
    preferred_doc_types = infer_internal_doc_types(task)
    technical_profile = infer_technical_profile(task)
    return {
        "topic": task.topic,
        "keywords": task.keywords,
        "audience": task.audience,
        "goal": task.goal,
        "task_type": infer_task_type(task),
        "query_intent": query_intent,
        "intent_terms": intent_terms_for(query_intent),
        "preferred_doc_types": preferred_doc_types,
        "technical_profile": technical_profile,
        "domain_anchor_terms": technical_profile_anchor_terms(technical_profile)
        if query_intent == "technical_general"
        else [],
    }
