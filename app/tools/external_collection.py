"""Small external collection pipeline built on top of search providers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence
from urllib.parse import urlparse


def normalize_query_candidates(candidates: Iterable[str], limit: int = 4) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for item in candidates:
        normalized = re.sub(r"\s+", " ", str(item)).strip()
        if not normalized or normalized in seen:
            continue
        deduped.append(normalized)
        seen.add(normalized)
    return deduped[:limit]


def build_external_queries(queries: Iterable[str], query_hints: Dict[str, Any]) -> List[str]:
    topic = str(query_hints.get("topic", "")).strip()
    intent_terms = [
        str(item).strip()
        for item in query_hints.get("intent_terms", [])
        if str(item).strip()
    ]
    keywords = [
        str(item).strip()
        for item in query_hints.get("keywords", [])
        if str(item).strip()
    ]
    query_intent = str(query_hints.get("query_intent", "")).strip().lower()
    seed_queries = list(queries)[:2]
    candidates: List[str] = []
    joined_keywords = " ".join(keywords[:3]).strip()

    if topic and intent_terms:
        candidates.append(" ".join([topic] + intent_terms[:2]).strip())
    if topic and joined_keywords:
        candidates.append("{0} {1}".format(topic, joined_keywords).strip())
    if topic and query_intent == "policy_standard":
        candidates.append("{0} 国家标准 技术要求".format(topic).strip())
    if topic and query_intent == "policy_general":
        candidates.append("{0} 通知 行动方案 解读".format(topic).strip())
    if topic and query_intent == "technical_general":
        candidates.extend(
            [
                "{0} 技术创新".format(topic).strip(),
                "{0} 改造方案 应用场景".format(topic).strip(),
                "{0} 质量控制 质检 交付".format(topic).strip(),
                "{0} 案例".format(topic).strip(),
            ]
        )

    for query in seed_queries:
        if intent_terms:
            candidates.append(" ".join([query] + intent_terms[:2]).strip())
        candidates.append(query)
        if joined_keywords:
            candidates.append(" ".join([query, joined_keywords]).strip())
        if intent_terms:
            candidates.append(" ".join([query] + intent_terms[:1] + [topic]).strip() if topic else "")
        if topic and topic not in query:
            candidates.append("{0} {1}".format(topic, query).strip())
        if query_intent == "technical_general":
            candidates.extend(
                [
                    "{0} 低温干化 热泵".format(query).strip(),
                    "{0} 改造方案 案例".format(query).strip(),
                    "{0} 现场勘察 方案优化".format(query).strip(),
                ]
            )

    limit = 6 if query_intent == "technical_general" else 4
    return normalize_query_candidates(candidates, limit=limit)


@dataclass(frozen=True)
class ExternalSource:
    """One registered upstream source category for external collection."""

    source_id: str
    label: str
    category: str
    domains: Sequence[str]
    exact_domains: Sequence[str] = ()
    preferred_task_types: Sequence[str] = ()
    preferred_query_intents: Sequence[str] = ()


@dataclass(frozen=True)
class SourceAdapterResult:
    """Normalized record returned by one source adapter."""

    title: str
    content: str
    url: str
    query: str
    source_id: str
    source_label: str
    source_category: str
    published_at: str
    doc_subtype: str
    subtype_reason: str
    score: float


class ExternalSourceAdapter:
    """Per-source normalization and subtype inference contract."""

    STANDARD_TERMS = ("标准", "规范", "规程", "技术要求", "编制")
    STRONG_STANDARD_TERMS = ("国家标准", "行业标准", "标准公告", "技术要求标准", "标准化")
    NOTICE_TERMS = ("通知", "公告", "公示", "印发", "通告", "申报", "征集")
    GUIDE_TERMS = ("指南", "指导", "意见", "实施方案", "路线图", "办法", "细则")
    TITLE_GUIDE_TERMS = (
        "行动方案",
        "实施方案",
        "工作方案",
        "指导意见",
        "指南",
        "路线图",
        "专项规划",
        "试点方案",
        "暂行办法",
        "细则",
        "办法",
        "若干意见",
    )
    TITLE_NOTICE_TERMS = (
        "通知",
        "公告",
        "公示",
        "印发",
        "通告",
        "申报",
        "征集",
        "决定",
        "批复",
        "复函",
    )
    TITLE_NEWS_TERMS = (
        "观察",
        "解读",
        "聚焦",
        "述评",
        "评论",
        "透视",
        "访谈",
        "专访",
    )
    BID_TERMS = ("招标", "采购", "投标", "中标")
    ANNUAL_EVENT_TERMS = ("年会", "大会")
    FORUM_EVENT_TERMS = ("论坛", "峰会", "研讨会", "交流会", "培训", "发布会", "活动")
    TITLE_FIRST_POLICY_SOURCES = {
        "gov_cn_policy",
        "ndrc_policy",
        "miit_policy",
        "news_cn_industry",
        "chpa_industry",
    }
    SOURCE_RULE_TABLES: Dict[str, Dict[str, object]] = {
        "gov_cn_policy": {
            "default_subtype": "policy.notice",
            "rules": [
                ("policy.bid", BID_TERMS),
                ("policy.standard", STANDARD_TERMS + ("国家标准", "标准化")),
                ("policy.guide", GUIDE_TERMS + ("工作方案", "行动计划", "行动方案")),
                ("policy.notice", NOTICE_TERMS + ("决定", "批复", "复函")),
            ],
        },
        "ndrc_policy": {
            "default_subtype": "policy.guide",
            "rules": [
                ("policy.bid", BID_TERMS),
                ("policy.standard", STANDARD_TERMS + ("标准化",)),
                ("policy.guide", GUIDE_TERMS + ("工作方案", "行动计划", "行动方案", "专项规划")),
                ("policy.notice", NOTICE_TERMS + ("批复", "复函", "函")),
            ],
        },
        "miit_policy": {
            "default_subtype": "policy.guide",
            "rules": [
                ("policy.bid", BID_TERMS),
                ("policy.standard", STANDARD_TERMS + ("行业标准",)),
                ("policy.guide", GUIDE_TERMS + ("工作方案", "行动方案", "试点方案", "暂行办法")),
                ("policy.notice", NOTICE_TERMS + ("函", "决定")),
            ],
        },
        "samr_standard": {
            "default_subtype": "policy.standard",
            "rules": [
                ("policy.standard", STANDARD_TERMS + ("国家标准", "标准公告", "标准化")),
            ],
        },
        "chpa_industry": {
            "default_subtype": "technical.article",
            "rules": [
                ("event.annual_meeting", ANNUAL_EVENT_TERMS + ("开幕", "闭幕")),
                ("event.forum", FORUM_EVENT_TERMS),
                ("policy.standard", STANDARD_TERMS),
                ("policy.guide", GUIDE_TERMS),
                ("policy.notice", NOTICE_TERMS),
            ],
        },
        "gdepi_industry": {
            "default_subtype": "industry.news",
            "rules": [
                ("event.annual_meeting", ANNUAL_EVENT_TERMS + ("开幕", "闭幕")),
                ("event.forum", FORUM_EVENT_TERMS),
                ("policy.standard", STANDARD_TERMS),
                ("policy.guide", GUIDE_TERMS + ("行动方案", "工作方案", "实施方案")),
                ("policy.notice", NOTICE_TERMS + ("转发通知",)),
            ],
        },
        "news_cn_industry": {
            "default_subtype": "industry.news",
            "rules": [
                ("policy.standard", STANDARD_TERMS),
                ("policy.guide", GUIDE_TERMS + ("工作方案", "行动方案", "行动计划")),
                ("policy.notice", NOTICE_TERMS),
                ("event.annual_meeting", ANNUAL_EVENT_TERMS),
                ("event.general", FORUM_EVENT_TERMS + ("开幕", "落地", "启动")),
            ],
        },
        "gdjikang_technical": {
            "default_subtype": "technical.article",
            "rules": [
                ("internal.technical", ("技术创新", "低温干化", "低温除湿", "闭式循环", "极干空气", "热源", "冷凝水", "全密闭", "质检", "交付", "改造方案")),
                ("internal.case_collection", ("案例", "项目", "工程案例", "客户案例")),
                ("about.organization", ("品牌简介", "公司简介", "产品介绍", "设备优势")),
            ],
        },
    }

    def adapt(
        self,
        *,
        source: ExternalSource,
        query: str,
        query_hints: Dict[str, Any],
        result: Dict[str, Any],
    ) -> SourceAdapterResult | None:
        title = str(result.get("title", "")).strip() or query
        content = str(result.get("content", "") or result.get("raw_content", "")).strip()
        url = str(result.get("url", "")).strip()
        if not title or not url or not self._url_matches_source(url, source):
            return None
        if not self._passes_source_quality_gate(source=source, title=title, url=url):
            return None

        published_at = self._normalize_published_at(
            result.get("published_date", "") or result.get("published_at", "") or content
        )
        doc_subtype, subtype_reason = self._infer_doc_subtype(
            source=source,
            title=title,
            content=content,
            query_hints=query_hints,
        )

        return SourceAdapterResult(
            title=title,
            content=content,
            url=url,
            query=query,
            source_id=source.source_id,
            source_label=source.label,
            source_category=source.category,
            published_at=published_at,
            doc_subtype=doc_subtype,
            subtype_reason=subtype_reason,
            score=float(result.get("score", 0.0) or 0.0),
        )

    def _passes_source_quality_gate(self, *, source: ExternalSource, title: str, url: str) -> bool:
        path = (urlparse(url).path or "").lower()

        if source.source_id == "gov_cn_policy":
            if not ("/zhengce/" in path or "/zhengwu/" in path):
                return False
            blocked_title_terms = ("首页", "搜索", "检索", "专题", "合集")
            return not any(term in title for term in blocked_title_terms)

        if source.source_id == "miit_policy":
            blocked_title_terms = (
                "政策文件库",
                "文件库",
                "搜索",
                "检索",
                "首页",
            )
            blocked_path_terms = (
                "/search/",
                "/search.",
                "wjfb.html",
                "/index.html",
            )
            if any(term in title for term in blocked_title_terms):
                return False
            if any(term in path for term in blocked_path_terms):
                return False
            return True

        if source.source_id == "samr_standard":
            if not any(term in path for term in ("/gb/search/gbdetailed", "/noc/search/nocplandetailed")):
                return False
            return True

        if source.source_id == "chpa_industry":
            blocked_title_terms = ("委员会简介", "协会简介", "关于我们", "联系我们")
            blocked_path_terms = ("/about", "/about/", "/news$", "/news/", "/search")
            if any(term in title for term in blocked_title_terms):
                return False
            if path == "/about" or path.startswith("/about/"):
                return False
            if path.rstrip("/") == "/news":
                return False
            if "/search" in path:
                return False
            if "detail" not in path and "page-" not in url.lower():
                return False
            return True

        if source.source_id == "gdepi_industry":
            blocked_title_terms = (
                "广东环保产业网",
                "协会简介",
                "关于我们",
                "联系我们",
                "首页",
                "申请入会",
            )
            if any(term in title for term in blocked_title_terms):
                return False
            if "/article/" not in path:
                return False
            article_tail = path.rsplit("/", 1)[-1]
            if re.fullmatch(r"\d+_-?\d+_-?\d+_-?\d+\.html", article_tail) and len(title.strip()) <= 24:
                return False
            return True

        if source.source_id == "gdjikang_technical":
            blocked_title_terms = ("联系我们", "在线留言", "招聘", "首页")
            if any(term in title for term in blocked_title_terms):
                return False
            if not any(
                marker in path
                for marker in ("/pages_", "/news_", "/cases_")
            ):
                return False
            return True

        return True

    def _url_matches_source(self, url: str, source: ExternalSource) -> bool:
        host = urlparse(url).netloc.lower()
        if not host:
            return False
        if source.exact_domains:
            return host in {domain.lower() for domain in source.exact_domains}
        return any(host == domain or host.endswith("." + domain) for domain in source.domains)

    def _normalize_published_at(self, value: Any) -> str:
        text = str(value).strip()
        if not text:
            return ""
        iso_match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
        if iso_match:
            return "-".join(iso_match.groups())
        slash_match = re.search(r"(\d{4})/(\d{1,2})/(\d{1,2})", text)
        if slash_match:
            year, month, day = slash_match.groups()
            return "{0}-{1:0>2}-{2:0>2}".format(year, month, day)
        cn_match = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", text)
        if cn_match:
            year, month, day = cn_match.groups()
            return "{0}-{1:0>2}-{2:0>2}".format(year, month, day)
        return ""

    def _infer_doc_subtype(
        self,
        *,
        source: ExternalSource,
        title: str,
        content: str,
        query_hints: Dict[str, Any],
    ) -> tuple[str, str]:
        merged = "{0} {1}".format(title, content)
        title_merged = title
        query_intent = str(query_hints.get("query_intent", "")).strip().lower()
        rule_table = self.SOURCE_RULE_TABLES.get(source.source_id)
        if rule_table is None:
            fallback = self._fallback_subtype_for_intent(query_intent, default="industry.news")
            return fallback, "fallback_query_intent={0}".format(query_intent or "none")

        title_override = self._match_title_priority_subtype(
            source_id=source.source_id,
            title=title,
            rules=rule_table.get("rules", []),
        )
        if title_override:
            return title_override

        merged_override = self._match_merged_priority_subtype(
            source_id=source.source_id,
            merged=merged,
        )
        if merged_override:
            return merged_override

        ordered_rules = self._ordered_rules_for_source(
            source_id=source.source_id,
            rules=rule_table.get("rules", []),
        )
        for subtype, terms in ordered_rules:
            matched_term = self._first_matching_term(merged, terms)
            if matched_term:
                if self._should_downgrade_to_industry_news(
                    source_id=source.source_id,
                    subtype=str(subtype),
                    title=title_merged,
                    content=content,
                    matched_term=matched_term,
                ):
                    return "industry.news", "downgrade_industry_news_term={0}".format(matched_term)
                return str(subtype), "merged_{0}_term={1}".format(str(subtype), matched_term)
        fallback = self._fallback_subtype_for_intent_for_source(
            source_id=source.source_id,
            query_intent=query_intent,
            default=str(rule_table.get("default_subtype", "industry.news")),
        )
        return fallback, "fallback_query_intent={0}".format(query_intent or "none")

    def _match_merged_priority_subtype(
        self,
        *,
        source_id: str,
        merged: str,
    ) -> tuple[str, str] | None:
        if source_id not in self.TITLE_FIRST_POLICY_SOURCES:
            return None
        if "答记者问" in merged:
            return "policy.guide", "merged_policy_qa_term=答记者问"
        if source_id == "news_cn_industry":
            return None
        if "解读之二" in merged:
            return "policy.guide", "merged_policy_interpretation_term=解读之二"
        if "解读" in merged and "行动方案" in merged:
            return "policy.guide", "merged_policy_interpretation_term=解读"
        if ("通知" in merged or "印发" in merged) and "行动方案" in merged:
            return "policy.notice", "merged_notice_term=通知+行动方案"
        return None

    def _match_title_priority_subtype(
        self,
        *,
        source_id: str,
        title: str,
        rules: Sequence[tuple[str, Sequence[str]]],
    ) -> tuple[str, str] | None:
        if source_id not in self.TITLE_FIRST_POLICY_SOURCES:
            return None
        if source_id == "chpa_industry":
            matched_term = self._first_matching_term(title, self.ANNUAL_EVENT_TERMS)
            if matched_term:
                return "event.annual_meeting", "title_event.annual_meeting_term={0}".format(
                    matched_term
                )
            matched_term = self._first_matching_term(title, self.FORUM_EVENT_TERMS)
            if matched_term:
                return "event.forum", "title_event.forum_term={0}".format(matched_term)
            matched_term = self._first_matching_term(title, self.TITLE_NEWS_TERMS)
            if matched_term:
                return "industry.news", "title_news_term={0}".format(matched_term)
            if self._title_looks_like_chpa_progress_or_news(title):
                return "industry.news", "title_chpa_progress_or_news"
            matched_term = self._first_matching_term(title, self.STRONG_STANDARD_TERMS)
            if matched_term:
                return "policy.standard", "title_strong_standard_term={0}".format(matched_term)
        matched_term = self._first_matching_term(title, self.BID_TERMS)
        if matched_term:
            return "policy.bid", "title_bid_term={0}".format(matched_term)
        matched_term = self._first_matching_term(title, self.STRONG_STANDARD_TERMS)
        if matched_term:
            return "policy.standard", "title_strong_standard_term={0}".format(matched_term)
        if source_id in {"gov_cn_policy", "news_cn_industry"}:
            matched_term = self._first_matching_term(title, self.TITLE_NEWS_TERMS)
            if matched_term:
                return "industry.news", "title_news_term={0}".format(matched_term)
        matched_term = self._first_matching_term(title, self.TITLE_NOTICE_TERMS)
        if matched_term:
            if source_id == "news_cn_industry":
                return "industry.news", "title_news_policy_term={0}".format(matched_term)
            if (
                source_id == "ndrc_policy"
                and "行动方案" in title
                and "指南" not in title
                and any(term in title for term in ["通知", "印发"])
            ):
                return "policy.notice", "title_notice_term={0}".format(matched_term)
            if any(
                term in title
                for term in ["工作方案", "实施方案", "指南", "指导意见", "办法", "细则", "若干意见", "路线图", "专项规划", "试点方案", "暂行办法"]
            ):
                return "policy.guide", "title_guide_term={0}".format(matched_term)
            if "通知" in title or "印发" in title:
                return "policy.notice", "title_notice_term={0}".format(matched_term)
            if self._title_looks_like_interpretation_or_news(title):
                return "industry.news", "title_news_context={0}".format(matched_term)
            return "policy.notice", "title_notice_term={0}".format(matched_term)
        matched_term = self._first_matching_term(title, self.TITLE_GUIDE_TERMS)
        if matched_term:
            if source_id == "news_cn_industry":
                return "industry.news", "title_news_policy_term={0}".format(matched_term)
            if "答记者问" in title:
                return "policy.guide", "title_policy_qa_term=答记者问"
            if "解读之" in title or "政策解读" in title or "解读" in title:
                return "policy.guide", "title_policy_interpretation_term={0}".format(
                    "解读之" if "解读之" in title else "解读"
                )
            if self._title_looks_like_interpretation_or_news(title):
                return "industry.news", "title_news_context={0}".format(matched_term)
            return "policy.guide", "title_guide_term={0}".format(matched_term)

        prioritized = self._ordered_rules_for_source(source_id=source_id, rules=rules)
        for subtype, terms in prioritized:
            if subtype == "policy.standard":
                continue
            matched_term = self._first_matching_term(title, terms)
            if matched_term:
                if source_id == "news_cn_industry" and str(subtype).startswith("policy."):
                    return "industry.news", "title_news_policy_term={0}".format(matched_term)
                if self._title_looks_like_interpretation_or_news(title):
                    return "industry.news", "title_news_context={0}".format(matched_term)
                return str(subtype), "title_{0}_term={1}".format(str(subtype), matched_term)
        return None

    def _ordered_rules_for_source(
        self,
        *,
        source_id: str,
        rules: Sequence[tuple[str, Sequence[str]]],
    ) -> List[tuple[str, Sequence[str]]]:
        ordered = list(rules)
        if source_id not in self.TITLE_FIRST_POLICY_SOURCES:
            return ordered

        priority = {
            "policy.bid": 0,
            "policy.guide": 1,
            "policy.notice": 2,
            "policy.standard": 3,
        }
        if source_id in {"gov_cn_policy", "news_cn_industry"}:
            priority = {
                "policy.bid": 0,
                "policy.notice": 1,
                "policy.guide": 2,
                "policy.standard": 3,
            }
        return sorted(ordered, key=lambda item: priority.get(str(item[0]), 10))

    def _fallback_subtype_for_intent(self, query_intent: str, *, default: str) -> str:
        mapping = {
            "policy_standard": "policy.standard",
            "policy_notice": "policy.notice",
            "policy_bid": "policy.bid",
            "policy_guide": "policy.guide",
            "event_forum": "event.forum",
            "event_annual_meeting": "event.annual_meeting",
            "event_general": "event.general",
            "policy_general": "policy.notice",
        }
        return mapping.get(query_intent, default)

    def _fallback_subtype_for_intent_for_source(
        self,
        *,
        source_id: str,
        query_intent: str,
        default: str,
    ) -> str:
        if source_id == "news_cn_industry" and query_intent.startswith("policy_"):
            return "industry.news"
        if source_id == "chpa_industry" and query_intent.startswith("policy_"):
            return "industry.news"
        if source_id == "gdepi_industry" and query_intent.startswith("policy_"):
            return "industry.news"
        if source_id == "gdjikang_technical" and query_intent == "technical_general":
            return "internal.technical"
        if source_id in {"gov_cn_policy", "ndrc_policy", "miit_policy"} and query_intent == "policy_standard":
            return "policy.guide"
        if source_id in {"gov_cn_policy", "ndrc_policy", "miit_policy"} and not query_intent.startswith("policy_"):
            return default
        return self._fallback_subtype_for_intent(query_intent, default=default)

    def _should_downgrade_to_industry_news(
        self,
        *,
        source_id: str,
        subtype: str,
        title: str,
        content: str,
        matched_term: str,
    ) -> bool:
        if source_id == "news_cn_industry" and subtype in {"policy.notice", "policy.guide"}:
            return True
        if source_id == "chpa_industry" and subtype in {"policy.notice", "policy.guide"}:
            return True
        if source_id == "gdepi_industry" and subtype in {"policy.notice", "policy.guide"}:
            return True
        if subtype != "policy.standard":
            return False
        if source_id == "samr_standard":
            return False
        if self._title_looks_like_interpretation_or_news(title):
            return True
        if source_id == "chpa_industry" and self._title_looks_like_chpa_progress_or_news(title):
            return True
        if source_id == "gdepi_industry" and self._title_looks_like_gdepi_progress_or_news(title):
            return True
        if source_id == "news_cn_industry" and matched_term in {"标准", "技术要求", "编制"}:
            if not self._title_has_strong_standard_signal(title):
                return True
        if source_id == "chpa_industry" and not self._title_has_strong_standard_signal(title):
            return True
        if source_id == "gdepi_industry" and not self._title_has_strong_standard_signal(title):
            return True
        return False

    def _title_has_strong_standard_signal(self, title: str) -> bool:
        return bool(self._first_matching_term(title, self.STRONG_STANDARD_TERMS + self.STANDARD_TERMS))

    def _title_looks_like_interpretation_or_news(self, title: str) -> bool:
        news_context_terms = (
            "解读",
            "观察",
            "聚焦",
            "述评",
            "评论",
            "专访",
            "访谈",
            "吹风会",
            "发布会",
            "转载",
            "报道",
            "消息",
        )
        return self._contains_any(title, news_context_terms)

    def _title_looks_like_chpa_progress_or_news(self, title: str) -> bool:
        progress_terms = (
            "启动编制",
            "启动会",
            "正式启动",
            "解读",
            "资讯",
            "报道",
            "转载",
            "汇编",
            "政策",
            "推荐目录",
            "入选",
        )
        return self._contains_any(title, progress_terms)

    def _title_looks_like_gdepi_progress_or_news(self, title: str) -> bool:
        progress_terms = (
            "协会通知",
            "行业资讯",
            "会员动态",
            "转发通知",
            "信息公开",
            "报道",
            "动态",
            "解读",
            "启动",
            "发布",
            "召开",
        )
        return self._contains_any(title, progress_terms)

    def _contains_any(self, text: str, terms: Sequence[str]) -> bool:
        return any(term in text for term in terms)

    def _first_matching_term(self, text: str, terms: Sequence[str]) -> str:
        for term in terms:
            if term and term in text:
                return term
        return ""


class SourceRegistry:
    """Select a small ranked source set based on intent and task type."""

    def __init__(self, sources: Sequence[ExternalSource] | None = None) -> None:
        self.sources = list(sources or self._default_sources())

    def select_sources(
        self, query_hints: Dict[str, Any], *, limit: int | None = 5
    ) -> List[ExternalSource]:
        query_intent = str(query_hints.get("query_intent", "")).strip().lower()
        task_type = str(query_hints.get("task_type", "")).strip().lower()

        scored: List[tuple[float, int, ExternalSource]] = []
        for index, source in enumerate(self.sources):
            score = 0.0
            if query_intent and query_intent in source.preferred_query_intents:
                score += 3.0
            if task_type and task_type in source.preferred_task_types:
                score += 2.0
            if query_intent == "technical_general" and source.category == "technical":
                score += 2.0
            if query_intent == "technical_general" and source.source_id == "gdjikang_technical":
                score += 4.0
            if query_intent == "technical_general" and source.source_id == "chpa_industry":
                score += 1.5
            if query_intent == "technical_general" and source.source_id == "gdepi_industry":
                score += 1.0
            if query_intent == "technical_general" and source.source_id == "news_cn_industry":
                score -= 1.5
            if query_intent.startswith("policy_") and source.category == "policy":
                score += 1.5
            if query_intent == "policy_standard" and "std.samr.gov.cn" in source.domains:
                score += 2.0
            if task_type == "trend" and source.category in {"policy", "industry_news"}:
                score += 1.0
            if task_type == "event" and source.category in {"technical", "industry_news"}:
                score += 1.0
            scored.append((score, -index, source))

        ranked = sorted(scored, key=lambda item: (-item[0], item[1]))
        if query_intent == "policy_standard":
            preferred_order = (
                "samr_standard",
                "gov_cn_policy",
                "ndrc_policy",
                "miit_policy",
                "chpa_industry",
                "news_cn_industry",
                "gdepi_industry",
            )
            rank_map = {source.source_id: source for _, _, source in ranked}
            narrowed = [rank_map[source_id] for source_id in preferred_order if source_id in rank_map]
            if limit is None or limit <= 0:
                return narrowed
            return narrowed[:limit]
        if query_intent.startswith("policy_"):
            preferred_order = (
                "gov_cn_policy",
                "ndrc_policy",
                "miit_policy",
                "news_cn_industry",
                "chpa_industry",
                "samr_standard",
                "gdepi_industry",
            )
            rank_map = {source.source_id: source for _, _, source in ranked}
            narrowed = [rank_map[source_id] for source_id in preferred_order if source_id in rank_map]
            if limit is None or limit <= 0:
                return narrowed
            return narrowed[:limit]
        if query_intent == "technical_general":
            preferred_order = (
                "gdjikang_technical",
                "chpa_industry",
                "gdepi_industry",
                "news_cn_industry",
            )
            rank_map = {source.source_id: source for _, _, source in ranked}
            narrowed = [rank_map[source_id] for source_id in preferred_order if source_id in rank_map]
            if limit is None or limit <= 0:
                return narrowed
            return narrowed[:limit]
        if limit is None or limit <= 0:
            return [item[2] for item in ranked]
        return [item[2] for item in ranked[:limit]]

    def _default_sources(self) -> List[ExternalSource]:
        return [
            ExternalSource(
                source_id="gov_cn_policy",
                label="中国政府网政策",
                category="policy",
                domains=("gov.cn",),
                exact_domains=("gov.cn", "www.gov.cn"),
                preferred_task_types=("trend",),
                preferred_query_intents=(
                    "policy_general",
                    "policy_notice",
                    "policy_guide",
                ),
            ),
            ExternalSource(
                source_id="ndrc_policy",
                label="国家发改委",
                category="policy",
                domains=("ndrc.gov.cn",),
                exact_domains=("ndrc.gov.cn", "www.ndrc.gov.cn"),
                preferred_task_types=("trend",),
                preferred_query_intents=("policy_notice", "policy_guide", "policy_general"),
            ),
            ExternalSource(
                source_id="miit_policy",
                label="工信部",
                category="policy",
                domains=("miit.gov.cn",),
                exact_domains=("miit.gov.cn", "www.miit.gov.cn", "wap.miit.gov.cn"),
                preferred_task_types=("trend", "event"),
                preferred_query_intents=("policy_notice", "policy_guide", "policy_general"),
            ),
            ExternalSource(
                source_id="samr_standard",
                label="国家标准信息公共服务平台",
                category="policy",
                domains=("std.samr.gov.cn",),
                exact_domains=("std.samr.gov.cn",),
                preferred_task_types=("trend",),
                preferred_query_intents=("policy_standard",),
            ),
            ExternalSource(
                source_id="gdjikang_technical",
                label="广东吉康官网",
                category="technical",
                domains=("gdjikang.com", "www.gdjikang.com"),
                exact_domains=("gdjikang.com", "www.gdjikang.com"),
                preferred_task_types=("technical", "company_intro"),
                preferred_query_intents=("technical_general", "company_advantage", "company_technology", "company_case"),
            ),
            ExternalSource(
                source_id="chpa_industry",
                label="中国节能协会热泵专业委员会",
                category="technical",
                domains=("chpa.org.cn", "www.chpa.org.cn"),
                exact_domains=("chpa.org.cn", "www.chpa.org.cn"),
                preferred_task_types=("trend", "event"),
                preferred_query_intents=("event_forum", "event_annual_meeting", "policy_standard"),
            ),
            ExternalSource(
                source_id="gdepi_industry",
                label="广东省环境保护产业协会",
                category="industry_news",
                domains=("gdepi.com", "www.gdepi.com"),
                exact_domains=("gdepi.com", "www.gdepi.com"),
                preferred_task_types=("trend", "event"),
                preferred_query_intents=("policy_general", "policy_notice", "event_general"),
            ),
            ExternalSource(
                source_id="news_cn_industry",
                label="新华社",
                category="industry_news",
                domains=("news.cn",),
                exact_domains=("news.cn", "www.news.cn"),
                preferred_task_types=("trend", "event"),
                preferred_query_intents=("policy_general", "policy_notice", "event_general"),
            ),
        ]


class ExternalDeduper:
    """Weak dedupe for cross-source search results."""

    def dedupe(self, records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        deduped: Dict[str, Dict[str, Any]] = {}
        for record in records:
            key = self._record_key(record)
            existing = deduped.get(key)
            if existing is None or self._record_score(record) > self._record_score(existing):
                deduped[key] = dict(record)
        return list(deduped.values())

    def _record_key(self, record: Dict[str, Any]) -> str:
        url = str(record.get("url", "")).strip().lower()
        if url:
            return "url::{0}".format(url)
        title = re.sub(r"\s+", "", str(record.get("title", "")).strip().lower())
        source_id = str(record.get("source_id", "")).strip().lower()
        return "title::{0}::{1}".format(source_id, title)

    def _record_score(self, record: Dict[str, Any]) -> int:
        content = str(record.get("content", "")).strip()
        published_at = str(record.get("published_at", "")).strip()
        return len(content) + (20 if published_at else 0)


class StructuredExtractor:
    """Normalize raw collector hits into evidence-like payloads."""

    def to_item(self, record: Dict[str, Any], *, item_id: str) -> Dict[str, Any]:
        content = str(record.get("content", "")).strip()
        summary = self._summarize(content)
        source_label = str(record.get("source_label", "")).strip() or str(
            record.get("source_id", "")
        ).strip()
        category = str(record.get("source_category", "")).strip() or "general"
        doc_subtype = str(record.get("doc_subtype", "")).strip() or "external.{0}".format(category)

        return {
            "item_id": item_id,
            "title": str(record.get("title", "")).strip() or str(record.get("query", "")).strip(),
            "summary": summary,
            "source_type": "external",
            "source_name": source_label,
            "source_id": str(record.get("source_id", "")).strip(),
            "source_category": category,
            "coverage_hit": True,
            "query": str(record.get("query", "")).strip(),
            "url": str(record.get("url", "")).strip(),
            "tags": ["external", category, str(record.get("source_id", "")).strip()],
            "score": float(record.get("score", 0.0)),
            "excerpt": summary,
            "published_at": str(record.get("published_at", "")).strip(),
            "doc_type": "external",
            "doc_subtype": doc_subtype,
            "subtype_reason": str(record.get("subtype_reason", "")).strip(),
        }

    def _summarize(self, content: str, max_chars: int = 180) -> str:
        if not content:
            return ""
        blocks = [block.strip() for block in re.split(r"[\n。！？；]+", content) if block.strip()]
        if not blocks:
            return content[:max_chars]
        best = blocks[0]
        if len(best) < 24 and len(blocks) > 1:
            best = "{0}。{1}".format(best, blocks[1])
        return best[:max_chars]


class ExternalCollector:
    """Collect, dedupe, and structure multi-source external evidence."""

    def __init__(
        self,
        *,
        client: Any,
        source_registry: SourceRegistry | None = None,
        deduper: ExternalDeduper | None = None,
        extractor: StructuredExtractor | None = None,
    ) -> None:
        self.client = client
        self.source_registry = source_registry or SourceRegistry()
        self.deduper = deduper or ExternalDeduper()
        self.extractor = extractor or StructuredExtractor()
        self.adapter = ExternalSourceAdapter()
        self.default_per_source_query_limit = 1
        self.source_query_limits = {
            "gov_cn_policy": 3,
            "miit_policy": 3,
            "ndrc_policy": 3,
            "samr_standard": 1,
            "news_cn_industry": 1,
            "gdjikang_technical": 5,
            "chpa_industry": 1,
            "gdepi_industry": 2,
        }

    def collect(
        self,
        *,
        queries: Iterable[str],
        query_hints: Dict[str, Any],
        max_results: int,
        timeout_seconds: float,
        source_limit: int | None = 5,
    ) -> Dict[str, Any]:
        rewritten_queries = build_external_queries(queries, query_hints)
        selected_sources = self.source_registry.select_sources(query_hints, limit=source_limit)
        raw_records: List[Dict[str, Any]] = []

        for source in selected_sources:
            if not rewritten_queries:
                continue
            source_queries = self._source_queries(
                source=source,
                rewritten_queries=rewritten_queries,
                query_hints=query_hints,
            )
            for query in source_queries:
                response = self.client.search(
                    query=query,
                    search_depth="advanced",
                    topic="general",
                    max_results=max_results,
                    include_domains=list(source.domains),
                    include_raw_content="text",
                    timeout=timeout_seconds,
                )
                results = response.get("results", [])
                for result in results:
                    adapted = self.adapter.adapt(
                        source=source,
                        query=query,
                        query_hints=query_hints,
                        result=result,
                    )
                    if adapted is None:
                        continue
                    raw_records.append(
                        {
                            "title": adapted.title,
                            "content": adapted.content,
                            "url": adapted.url,
                            "query": adapted.query,
                            "source_id": adapted.source_id,
                            "source_label": adapted.source_label,
                            "source_category": adapted.source_category,
                            "published_at": adapted.published_at,
                            "doc_subtype": adapted.doc_subtype,
                            "subtype_reason": adapted.subtype_reason,
                            "score": adapted.score,
                        }
                    )

        deduped = self._rank_records(
            records=self.deduper.dedupe(raw_records),
            query_hints=query_hints,
        )
        items = [
            self.extractor.to_item(record, item_id="external-collector-{0}".format(index))
            for index, record in enumerate(deduped, start=1)
        ]
        source_coverage_details = self._build_source_coverage_details(
            selected_sources=selected_sources,
            records=raw_records,
        )
        return {
            "items": items,
            "count": len(items),
            "query_strategy": "source_registry_collect_dedupe_extract",
            "rewritten_queries": rewritten_queries,
            "selected_sources": [source.source_id for source in selected_sources],
            "source_coverage": sorted(
                {
                    item["source_id"]
                    for item in source_coverage_details
                    if item.get("coverage_hit")
                }
            ),
            "source_coverage_count": sum(
                1 for item in source_coverage_details if item.get("coverage_hit")
            ),
            "source_coverage_details": source_coverage_details,
        }

    def _source_queries(
        self,
        *,
        source: ExternalSource,
        rewritten_queries: Sequence[str],
        query_hints: Dict[str, Any],
    ) -> List[str]:
        anchor_queries = self._template_queries_for_source(
            source=source,
            rewritten_queries=rewritten_queries,
            query_hints=query_hints,
        )
        for query in rewritten_queries:
            anchored = self._anchor_query_for_source(query=query, source=source)
            if anchored:
                anchor_queries.append(anchored)
            anchor_queries.append(query)
        limit = self.source_query_limits.get(source.source_id, self.default_per_source_query_limit)
        return normalize_query_candidates(anchor_queries, limit=limit)

    def _template_queries_for_source(
        self,
        *,
        source: ExternalSource,
        rewritten_queries: Sequence[str],
        query_hints: Dict[str, Any],
    ) -> List[str]:
        topic = str(query_hints.get("topic", "")).strip()
        technical_profile = str(query_hints.get("technical_profile", "")).strip().lower()
        if source.source_id == "gdjikang_technical":
            focus = topic or (rewritten_queries[0] if rewritten_queries else "")
            if not focus:
                return []
            queries: List[str] = []
            if technical_profile == "food":
                queries.extend(
                    [
                        "广东吉康 食品烘干 低温干化 案例".strip(),
                        "广东吉康 夏威夷果 烘干 项目".strip(),
                        "广东吉康 食品加工 品质 控湿 交付".strip(),
                    ]
                )
            elif technical_profile == "sludge":
                queries.extend(
                    [
                        "广东吉康 污泥低温干化 技术创新".strip(),
                        "广东吉康 污泥干化 质检 交付".strip(),
                    ]
                )
            elif technical_profile == "herb":
                queries.extend(
                    [
                        "广东吉康 中药材 烘干 低温除湿".strip(),
                        "广东吉康 药材加工 品质 控湿".strip(),
                    ]
                )
            queries.extend(
                [
                    "广东吉康 {0} 技术创新".format(focus).strip(),
                    "广东吉康 {0} 改造方案 案例".format(focus).strip(),
                    "广东吉康 {0} 质量控制 质检 交付".format(focus).strip(),
                ]
            )
            return queries

        if source.source_id == "chpa_industry" and str(query_hints.get("query_intent", "")).strip().lower() == "technical_general":
            focus = topic or (rewritten_queries[0] if rewritten_queries else "")
            return [
                "热泵专业委员会 {0} 技术".format(focus).strip(),
            ] if focus else []

        if source.source_id == "gdepi_industry" and str(query_hints.get("query_intent", "")).strip().lower() == "technical_general":
            focus = topic or (rewritten_queries[0] if rewritten_queries else "")
            return [
                "广东省环境保护产业协会 {0} 干化 技术".format(focus).strip(),
                "广东省环境保护产业协会 {0} 改造 案例".format(focus).strip(),
            ] if focus else []

        if source.source_id not in {"gov_cn_policy", "miit_policy", "ndrc_policy"}:
            return []

        keywords = [
            str(item).strip()
            for item in query_hints.get("keywords", [])
            if str(item).strip()
        ]
        seed_query = str(rewritten_queries[0]).strip() if rewritten_queries else ""
        keyword_focus = " ".join(keywords[:2]).strip()
        gov_focus = keywords[0] if keywords else ""
        focus = keyword_focus or topic or seed_query
        if not focus and source.source_id != "gov_cn_policy":
            return []

        if source.source_id == "gov_cn_policy":
            gov_themes = [
                "热泵行业高质量发展",
                "热泵技术推广应用",
                "热泵绿色低碳产业",
            ]
            if gov_focus and gov_focus not in {"热泵", "政策", "趋势"}:
                gov_themes.insert(0, gov_focus)
            gov_themes = [item for item in gov_themes if item]
            if not gov_themes:
                return []
            return [
                "国务院办公厅 {0} 通知".format(gov_themes[0]).strip(),
                "中国政府网 {0} 解读".format(gov_themes[1]).strip(),
                "中国政府网 {0} 行动方案".format(gov_themes[2]).strip(),
            ]

        if source.source_id == "ndrc_policy":
            ndrc_focus = "推动热泵行业高质量发展行动方案" if "热泵" in topic else (topic or seed_query or "产业高质量发展行动方案")
            return [
                "国家发展改革委 {0} 通知".format(ndrc_focus).strip(),
                "国家发展改革委 {0} 答记者问".format(ndrc_focus).strip(),
                "国家发展改革委 {0} 解读之二".format(ndrc_focus).strip(),
            ]

        return [
            "工业和信息化部 {0} 通知".format(focus).strip(),
            "工业和信息化部 {0} 行动方案".format(focus).strip(),
            "工业和信息化部 {0} 指导意见".format(topic or focus).strip(),
        ]

    def _anchor_query_for_source(self, *, query: str, source: ExternalSource) -> str:
        anchor_map = {
            "gov_cn_policy": "中国政府网 通知 行动方案",
            "ndrc_policy": "国家发展改革委",
            "miit_policy": "工业和信息化部",
            "samr_standard": "国家标准",
            "gdjikang_technical": "广东吉康 低温干化",
            "chpa_industry": "热泵专业委员会",
            "gdepi_industry": "广东省环境保护产业协会",
            "news_cn_industry": "新华网",
        }
        anchor = anchor_map.get(source.source_id, "").strip()
        if not anchor:
            return query
        return "{0} {1}".format(anchor, query).strip()

    def _build_source_coverage_details(
        self,
        *,
        selected_sources: Sequence[ExternalSource],
        records: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        counts: Dict[str, int] = {}
        subtypes: Dict[str, set[str]] = {}
        titles: Dict[str, List[str]] = {}
        reason_lines: Dict[str, List[str]] = {}
        for record in records:
            source_id = str(record.get("source_id", "")).strip()
            if not source_id:
                continue
            counts[source_id] = counts.get(source_id, 0) + 1
            doc_subtype = str(record.get("doc_subtype", "")).strip()
            if doc_subtype:
                subtypes.setdefault(source_id, set()).add(doc_subtype)
            title = str(record.get("title", "")).strip()
            if title:
                existing_titles = titles.setdefault(source_id, [])
                if title not in existing_titles:
                    existing_titles.append(title)
            subtype_reason = str(record.get("subtype_reason", "")).strip()
            if title and subtype_reason:
                line = "{0} => {1} ({2})".format(
                    title,
                    str(record.get("doc_subtype", "")).strip() or "-",
                    subtype_reason,
                )
                existing_lines = reason_lines.setdefault(source_id, [])
                if line not in existing_lines:
                    existing_lines.append(line)

        details: List[Dict[str, Any]] = []
        for source in selected_sources:
            matched_items = counts.get(source.source_id, 0)
            details.append(
                {
                    "source_id": source.source_id,
                    "source_name": source.label,
                    "source_category": source.category,
                    "selected_domains": list(source.domains),
                    "coverage_hit": matched_items > 0,
                    "matched_items": matched_items,
                    "matched_doc_subtypes": sorted(subtypes.get(source.source_id, set())),
                    "matched_titles": titles.get(source.source_id, [])[:3],
                    "matched_reason_lines": reason_lines.get(source.source_id, [])[:3],
                }
            )
        return details

    def _rank_records(
        self,
        *,
        records: Sequence[Dict[str, Any]],
        query_hints: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        ranked = sorted(
            (dict(record) for record in records),
            key=lambda record: self._record_rank_key(record=record, query_hints=query_hints),
            reverse=True,
        )
        return ranked

    def _record_rank_key(
        self,
        *,
        record: Dict[str, Any],
        query_hints: Dict[str, Any],
    ) -> tuple[float, float, int, int]:
        title = str(record.get("title", "")).strip()
        content = str(record.get("content", "")).strip()
        source_id = str(record.get("source_id", "")).strip()
        query_intent = str(query_hints.get("query_intent", "")).strip().lower()
        technical_profile = str(query_hints.get("technical_profile", "")).strip().lower()
        title_score = self._title_relevance_score(
            title=title,
            content=content,
            source_id=source_id,
            query_intent=query_intent,
            technical_profile=technical_profile,
        )
        raw_score = float(record.get("score", 0.0) or 0.0)
        published_bonus = 1 if str(record.get("published_at", "")).strip() else 0
        content_len = len(content)
        return (title_score, raw_score, published_bonus, content_len)

    def _title_relevance_score(
        self,
        *,
        title: str,
        content: str,
        source_id: str,
        query_intent: str,
        technical_profile: str = "",
    ) -> float:
        score = 0.0
        haystack = "{0} {1}".format(title, content)
        terms_by_source = {
            "gov_cn_policy": ("热泵", "通知", "行动方案", "政策"),
            "ndrc_policy": ("热泵", "行动方案", "通知", "答记者问", "解读"),
            "miit_policy": ("热泵", "行动方案", "实施方案", "指导意见", "通知"),
            "samr_standard": ("热泵", "国家标准", "技术要求", "标准项目", "国标计划"),
            "gdjikang_technical": ("低温干化", "低温除湿", "技术创新", "改造方案", "案例", "质检", "交付", "热泵"),
            "chpa_industry": ("热泵", "解读", "白皮书", "论坛", "年会", "标准"),
            "news_cn_industry": ("热泵", "新华", "国家标准", "通知", "行动方案"),
        }
        for term in terms_by_source.get(source_id, ()):
            if term in title:
                score += 1.0
        if source_id == "ndrc_policy" and "答记者问" in haystack:
            score += 2.2
        if source_id == "ndrc_policy" and "解读之二" in haystack:
            score += 1.6
        if source_id == "ndrc_policy" and "解读之三" in haystack:
            score -= 0.45
        elif source_id == "ndrc_policy" and "解读之一" in haystack:
            score += 0.5
        if "热泵" not in title and query_intent == "policy_general":
            score -= 1.25
        if source_id == "miit_policy" and "热泵" not in haystack:
            score -= 2.0
        if source_id == "miit_policy" and any(term in haystack for term in ["政府信息公开工作", "年度报告"]):
            score -= 2.4
        if source_id == "news_cn_industry":
            score -= 0.25
        if source_id == "gdjikang_technical":
            score += 1.4
            if any(term in title for term in ("技术创新", "改造", "案例", "入选", "能效")):
                score += 0.9
            if any(term in haystack for term in ("食品加工", "食品烘干", "夏威夷果", "果蔬", "坚果", "品质", "交付", "质检")):
                score += 1.2
            if technical_profile == "food" and any(
                term in haystack for term in ("技术创新", "极干空气", "闭式循环", "热回收")
            ):
                score += 1.6
            if technical_profile == "food" and any(
                term in haystack for term in ("发货", "交付", "质检", "现场勘察", "优化方案")
            ):
                score += 1.2
        if query_intent == "policy_general" and "答记者问" in title:
            score += 1.25
        if query_intent == "policy_general" and "解读之二" in title:
            score += 1.1
        if query_intent == "policy_general" and "解读之三" in title:
            score -= 0.35
        if query_intent == "policy_standard" and any(term in title for term in ("国家标准", "技术要求", "标准")):
            score += 2.0
        if query_intent.startswith("policy_") and any(term in title for term in ("通知", "行动方案", "指导意见", "实施方案")):
            score += 1.5
        if source_id == "news_cn_industry" and technical_profile == "food":
            if any(term in haystack for term in ("论坛", "研讨会", "趋势", "营养健康")):
                score -= 1.75
        return score
