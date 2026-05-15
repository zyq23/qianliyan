"""Ingest domain-specific knowledge pages into local processed KB docs.

Example:
    python scripts/ingest_kb.py --max-pages 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import deque
from datetime import date
from pathlib import Path
from typing import Deque, Iterable, List, Set
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from app.config import get_settings

try:
    from readability import Document
except Exception:  # pragma: no cover - optional dependency branch
    Document = None


SEED_URLS = [
    "https://www.gdjikang.com/",
    "https://www.chpa.org.cn/",
]

NOISE_TAGS = {
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "iframe",
    "form",
    "button",
    "input",
    "select",
    "textarea",
}

NOISE_PATTERN = re.compile(
    r"(nav|menu|header|footer|aside|breadcrumb|crumb|sidebar|pager|pagination|share|"
    r"social|toolbar|comment|search|login|banner|ads|advert|copyright|friendlink|"
    r"topbar|subnav|sitemap|related|recommend|hotline|contact)",
    re.IGNORECASE,
)

CONTENT_SELECTORS = [
    "article",
    "main",
    '[role="main"]',
    ".article",
    ".article-content",
    ".article_detail",
    ".article-detail",
    ".content",
    ".content-detail",
    ".detail",
    ".details",
    ".news-content",
    ".post-content",
    ".entry-content",
    "#content",
    "#main",
]

SKIP_LINK_PREFIXES = ("javascript:", "mailto:", "tel:", "#")
SKIP_LINK_SUFFIXES = (
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".zip",
    ".rar",
)

BREADCRUMB_LINES = {
    "首页",
    ">",
    "行业资讯",
    "协会动态",
    "新闻动态",
    "国内资讯",
    "国外资讯",
    "通知公告",
    "会员风采",
    "政策法规",
    "国家政策",
    "地方政策",
    "标准法规",
}

STOP_SECTION_PREFIXES = (
    "上一篇",
    "下一篇",
    "最新新闻",
    "相关新闻",
    "相关文章",
    "相关阅读",
    "更多精彩内容",
    "展示区盛况一览",
    "延伸阅读",
)

LEADING_NOISE_PREFIXES = (
    "主持人：",
    "主办单位：",
    "协办单位：",
    "承办单位：",
    "支持单位：",
    "冠名支持",
    "独家冠名支持",
)

PHONE_LINE_PATTERN = re.compile(r"^(400[-\d]+|0\d{2,4}[-\d]{6,})$")
PUBLISHER_LINE_PATTERN = re.compile(r"^(来源|作者|编辑|发布|发布时间)[:：]")
GENERIC_TITLE_PATTERN = re.compile(
    r"^(中国节能协会热泵专业委员会|广东省节能协会|中国热泵网|首页)$"
)

TITLE_META_KEYS = (
    ("property", "og:title"),
    ("name", "og:title"),
    ("name", "twitter:title"),
    ("name", "title"),
)

DATE_META_KEYS = (
    ("property", "article:published_time"),
    ("name", "pubdate"),
    ("name", "publishdate"),
    ("name", "publish_date"),
    ("name", "article:published_time"),
    ("name", "dc.date"),
    ("itemprop", "datePublished"),
)

DATE_PATTERNS = [
    re.compile(r"(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?"),
    re.compile(r"(20\d{2})(\d{2})(\d{2})"),
]

TITLE_SUFFIX_PATTERN = re.compile(
    r"\s*[-|_｜]\s*(中国节能协会热泵专业委员会|中国热泵网|广东省节能协会|网站首页|首页)$"
)

DOC_TYPE_KEYWORDS = {
    "policy": (
        "政策",
        "通知",
        "标准",
        "指南",
        "办法",
        "条例",
        "意见",
        "规范",
        "规划",
        "指导",
        "实施方案",
        "招标公告",
        "采购公告",
        "中标公告",
    ),
    "event": (
        "论坛",
        "峰会",
        "年会",
        "大会",
        "培训",
        "研讨会",
        "交流会",
        "开幕",
        "召开",
        "闭幕",
        "表彰",
        "采购节",
    ),
    "about": (
        "简介",
        "关于我们",
        "委员会",
        "专委会",
        "协会介绍",
        "宗旨",
        "章程",
        "机构",
        "英文版",
    ),
    "member": (
        "会员",
        "会员服务",
        "会员申请",
        "入会",
        "理事",
        "副理事长",
        "常务理事",
        "会员单位",
        "证书查询",
    ),
}

DOC_SUBTYPE_KEYWORDS = {
    "policy.standard": ("标准", "规范", "技术要求", "规程"),
    "policy.notice": ("通知", "公告", "通告", "公示", "征集", "申报"),
    "policy.bid": ("招标公告", "采购公告", "中标公告", "成交公告", "招标", "采购", "中标"),
    "policy.guide": (
        "指南",
        "指导意见",
        "实施方案",
        "实施意见",
        "行动方案",
        "行动计划",
        "路线图",
        "白皮书",
        "工作方案",
        "指引",
    ),
    "event.forum": ("论坛", "峰会", "研讨会", "交流会", "大讲堂"),
    "event.annual_meeting": ("年会",),
    "member.service": ("会员服务", "会员申请", "入会", "证书查询", "会员单位"),
    "about.organization": ("简介", "委员会", "专委会", "协会介绍", "宗旨", "章程", "机构"),
    "internal.technical": (
        "低温除湿",
        "低温干化",
        "除湿热泵",
        "技术创新",
        "技术原理",
        "闭式循环",
        "高温热源",
        "除湿冷源",
        "物料特性数据库",
        "湿度梯度控制",
        "热回收系统",
        "食品加工场景",
        "工艺参数",
    ),
    "internal.case_collection": (
        "工程案例",
        "客户案例",
        "项目名称",
        "施工时间",
        "污泥类型",
        "前端脱水方式",
        "污泥干化目标含水率",
        "产泥量",
    ),
}

POLICY_LINK_KEYWORDS = (
    "通知",
    "公告",
    "政策",
    "标准",
    "法规",
    "指南",
    "意见",
    "方案",
    "招标",
    "采购",
)

EVENT_LINK_KEYWORDS = (
    "论坛",
    "年会",
    "大讲堂",
    "峰会",
    "活动",
    "采购节",
    "交流会",
    "研讨会",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest KB pages from seed domains.")
    parser.add_argument("--max-pages", type=int, default=20, help="Maximum pages to ingest.")
    return parser


def fetch_html(client: httpx.Client, url: str) -> str:
    response = client.get(url, follow_redirects=True)
    response.raise_for_status()
    return response.text


def extract_links(html: str, base_url: str, allowed_domains: Iterable[str]) -> List[str]:
    soup = BeautifulSoup(html, "lxml")
    links = []
    seen: Set[str] = set()
    for index, tag in enumerate(soup.find_all("a", href=True)):
        raw_href = tag["href"].strip()
        if not raw_href or raw_href.lower().startswith(SKIP_LINK_PREFIXES):
            continue
        href = urljoin(base_url, raw_href)
        parsed = urlparse(href)
        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc not in allowed_domains:
            continue
        if "lg=en" in parsed.query.lower():
            continue
        normalized = parsed._replace(fragment="", query=parsed.query).geturl()
        if normalized.lower().endswith(SKIP_LINK_SUFFIXES):
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        links.append(
            (
                _link_priority(
                    url=normalized,
                    anchor_text=tag.get_text(" ", strip=True),
                ),
                index,
                normalized,
            )
        )
    ranked = sorted(links, key=lambda item: (-item[0], item[1]))
    return [item[2] for item in ranked]


def _normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def _postprocess_lines(text: str) -> str:
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned_lines: List[str] = []
    substantive_seen = False

    for line in raw_lines:
        if any(line.startswith(prefix) for prefix in STOP_SECTION_PREFIXES):
            break
        if line in BREADCRUMB_LINES:
            continue
        if line.startswith("当前位置"):
            continue
        if line.startswith("服务热线"):
            continue
        if PUBLISHER_LINE_PATTERN.match(line):
            continue
        if PHONE_LINE_PATTERN.match(line):
            continue
        if not substantive_seen and any(
            line.startswith(prefix) for prefix in LEADING_NOISE_PREFIXES
        ):
            continue
        if _is_forum_list_line(line):
            continue
        if cleaned_lines and line == cleaned_lines[-1]:
            continue
        cleaned_lines.append(line)
        if len(line) >= 18:
            substantive_seen = True

    while cleaned_lines and cleaned_lines[0] in BREADCRUMB_LINES:
        cleaned_lines.pop(0)

    return "\n".join(cleaned_lines)


def _is_forum_list_line(line: str) -> bool:
    if "分论坛" in line:
        return True
    if len(line) <= 18 and line.endswith("论坛"):
        return True
    if any(keyword in line for keyword in ("展示区", "查看更多", "会员查询", "活动展示", "Membership Service")):
        return True
    return False


def _normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return parsed._replace(fragment="", query=parsed.query).geturl()


def _is_noise_element(tag: Tag) -> bool:
    if getattr(tag, "attrs", None) is None:
        return False

    tokens = " ".join(
        filter(
            None,
            [
                tag.name or "",
                tag.get("id", ""),
                " ".join(tag.get("class", [])),
                tag.get("role", ""),
                tag.get("aria-label", ""),
            ],
        )
    )
    return bool(NOISE_PATTERN.search(tokens))


def _prune_noise(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()

    for tag in list(soup.find_all()):
        if _is_noise_element(tag):
            tag.decompose()

    return soup


def _extract_candidate_root(soup: BeautifulSoup) -> Tag:
    candidates: List[Tag] = []
    for selector in CONTENT_SELECTORS:
        candidates.extend(soup.select(selector))

    if not candidates:
        return soup.body or soup

    def score(node: Tag) -> int:
        text = _normalize_text(node.get_text("\n", strip=True))
        paragraph_count = len(node.find_all("p"))
        return len(text) + paragraph_count * 80

    return max(candidates, key=score)


def _readability_summary(html: str) -> str:
    if Document is None:
        return ""

    try:
        return Document(html).summary(html_partial=True) or ""
    except Exception:
        return ""


def _get_meta_content(soup: BeautifulSoup, candidates: Iterable[tuple[str, str]]) -> str:
    for attr, key in candidates:
        tag = soup.find("meta", attrs={attr: key})
        if tag and tag.get("content"):
            return re.sub(r"\s+", " ", tag["content"]).strip()
    return ""


def _extract_title_from_root(root: Tag | BeautifulSoup) -> str:
    heading = root.find(["h1", "h2"])
    if heading:
        return _normalize_text(heading.get_text(" ", strip=True))
    return ""


def _clean_title(title: str) -> str:
    title = re.sub(r"\s+", " ", title).strip()
    title = TITLE_SUFFIX_PATTERN.sub("", title).strip()
    return title


def extract_document_title(html: str, url: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    root = _extract_candidate_root(_prune_noise(BeautifulSoup(html, "lxml")))

    candidates = [
        _get_meta_content(soup, TITLE_META_KEYS),
        _extract_title_from_root(root),
        _readability_short_title(html),
        (soup.title.string or "").strip() if soup.title and soup.title.string else "",
    ]

    cleaned = []
    for item in candidates:
        normalized = _clean_title(item)
        if normalized:
            cleaned.append(normalized)

    for title in cleaned:
        if len(title) >= 8:
            return title
    if cleaned:
        return cleaned[0]
    return url


def _readability_short_title(html: str) -> str:
    if Document is None:
        return ""

    try:
        return str(Document(html).short_title() or "").strip()
    except Exception:
        return ""


def _normalize_date_match(match: re.Match[str]) -> str:
    year, month, day = (int(part) for part in match.groups())
    return date(year, month, day).isoformat()


def _extract_date_from_text(text: str) -> str:
    for pattern in DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            try:
                return _normalize_date_match(match)
            except ValueError:
                continue
    return ""


def extract_published_at(html: str, root: Tag | BeautifulSoup | None = None) -> str:
    soup = BeautifulSoup(html, "lxml")
    meta_value = _get_meta_content(soup, DATE_META_KEYS)
    if meta_value:
        normalized = _extract_date_from_text(meta_value)
        if normalized:
            return normalized

    time_tag = soup.find("time")
    if time_tag:
        time_value = time_tag.get("datetime") or time_tag.get_text(" ", strip=True)
        normalized = _extract_date_from_text(time_value)
        if normalized:
            return normalized

    root = root or _extract_candidate_root(_prune_noise(BeautifulSoup(html, "lxml")))
    root_text = _normalize_text(root.get_text("\n", strip=True))
    return _extract_date_from_text(root_text[:800])


def extract_canonical_url(html: str, url: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    canonical = soup.find("link", attrs={"rel": lambda value: value and "canonical" in value})
    if canonical and canonical.get("href"):
        return _normalize_url(urljoin(url, canonical["href"]))
    return _normalize_url(url)


def build_document_fingerprint(title: str, content: str, published_at: str) -> str:
    payload = "\n".join([title.strip(), published_at.strip(), content[:2000].strip()])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_content_hash(content: str) -> str:
    return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()


def extract_clean_text(html: str) -> str:
    readability_html = _readability_summary(html)
    candidate_html = readability_html or html

    soup = _prune_noise(BeautifulSoup(candidate_html, "lxml"))
    root = _extract_candidate_root(soup)
    text = _postprocess_lines(_normalize_text(root.get_text("\n", strip=True)))

    if len(text) >= 180:
        return text

    fallback_soup = _prune_noise(BeautifulSoup(html, "lxml"))
    fallback_root = _extract_candidate_root(fallback_soup)
    return _postprocess_lines(_normalize_text(fallback_root.get_text("\n", strip=True)))


def extract_document(html: str, url: str) -> dict:
    root = _extract_candidate_root(_prune_noise(BeautifulSoup(html, "lxml")))
    title = extract_document_title(html, url)
    text = extract_clean_text(html)
    published_at = extract_published_at(html, root=root)
    canonical_url = extract_canonical_url(html, url)
    summary = text[:240]
    content_hash = build_content_hash(text)
    doc_type = infer_doc_type(canonical_url=canonical_url, title=title, content=text)
    doc_subtype = infer_doc_subtype(
        canonical_url=canonical_url,
        title=title,
        content=text,
        doc_type=doc_type,
    )

    return {
        "doc_id": canonical_url,
        "title": title,
        "summary": summary,
        "content": text[:8000],
        "doc_type": doc_type,
        "doc_subtype": doc_subtype,
        "published_at": published_at,
        "canonical_url": canonical_url,
        "content_sha256": content_hash,
        "source_name": urlparse(canonical_url).netloc,
        "source_url": canonical_url,
        "tags": ["kb_ingest", urlparse(url).netloc],
    }


def should_keep_document(doc: dict) -> bool:
    url = str(doc.get("source_url", ""))
    parsed = urlparse(url)
    path = parsed.path.strip()
    title = str(doc.get("title", "")).strip()
    content = str(doc.get("content", "")).strip()
    published_at = str(doc.get("published_at", "")).strip()

    if path in {"", "/"}:
        return False
    if "-page-" in path and "/detail/" not in path:
        return False
    if GENERIC_TITLE_PATTERN.match(title) and not published_at:
        return False
    if len(content) < 120:
        return False
    if content.count("\n") >= 18 and len(re.findall(r"20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}", content)) >= 4:
        return False
    if parsed.netloc in {"www.gdjikang.com", "gdjikang.com"}:
        blocked_paths = (
            "/pages_31/",
            "/jobs_79/",
            "/videos_",
            "/down_80/",
            "/pages_15/",
            "/photoes_19/",
        )
        blocked_title_terms = (
            "联系方式",
            "人才招聘",
            "案例视频",
            "合作客户",
            "办公环境",
            "活动图片",
            "版权声明",
            "Download-",
            "Profile-",
            "Partner-",
            "Contact-",
            "Office-",
            "Activity-",
        )
        if "lg=en" in parsed.query.lower():
            return False
        if any(path.startswith(prefix) for prefix in blocked_paths):
            return False
        if any(term in title for term in blocked_title_terms):
            return False
        if sum(1 for char in title if ord(char) < 128) >= max(12, int(len(title) * 0.75)):
            return False
    return True


def infer_doc_type(canonical_url: str, title: str, content: str) -> str:
    path = urlparse(canonical_url).path.lower()
    title = title.strip()
    content_head = content[:1200]
    haystack = " ".join([path, title, content_head]).lower()
    technical_news_markers = (
        "低温除湿干化技术",
        "技术创新",
        "物料特性数据库",
        "湿度梯度控制",
        "热回收系统",
        "食品加工场景",
        "除湿热泵",
        "低温干化",
        "工艺参数",
        "节能改造方案",
        "全密闭循环系统技术",
        "脱水设备技术比较",
    )

    if path in {"/about", "/about/"} or "/about" in path:
        return "about"
    if path in {"/member", "/member/"} or "/member" in path:
        return "member"
    if "gdjikang.com" in canonical_url.lower() and "/news_" in path:
        if any(marker in haystack for marker in technical_news_markers) and not _contains_keywords(
            title.lower(), DOC_TYPE_KEYWORDS["event"]
        ):
            return "internal"
    if "/news/detail/" in path:
        return _infer_news_detail_type(title=title, content=content_head, canonical_url=canonical_url)

    if _contains_keywords(haystack, DOC_TYPE_KEYWORDS["member"]):
        return "member"
    if _contains_keywords(haystack, DOC_TYPE_KEYWORDS["about"]):
        return "about"
    if _contains_keywords(haystack, DOC_TYPE_KEYWORDS["policy"]):
        return "policy"
    if _contains_keywords(haystack, DOC_TYPE_KEYWORDS["event"]):
        return "event"
    if "news" in path or "article" in path or "detail" in path:
        return "news"
    return "internal"


def infer_doc_subtype(canonical_url: str, title: str, content: str, doc_type: str) -> str:
    path = urlparse(canonical_url).path.lower()
    title = title.strip()
    title_lower = title.lower()
    content_head = content[:1200]
    haystack = " ".join([path, title, content_head]).lower()
    normalized_doc_type = doc_type.strip().lower()

    if normalized_doc_type == "policy":
        if _contains_keywords(title_lower, DOC_SUBTYPE_KEYWORDS["policy.bid"]):
            return "policy.bid"
        if _contains_keywords(title_lower, DOC_SUBTYPE_KEYWORDS["policy.notice"]):
            return "policy.notice"
        if _contains_keywords(title_lower, DOC_SUBTYPE_KEYWORDS["policy.guide"]):
            return "policy.guide"
        if _contains_keywords(title_lower, DOC_SUBTYPE_KEYWORDS["policy.standard"]):
            return "policy.standard"
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["policy.bid"]):
            return "policy.bid"
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["policy.notice"]):
            return "policy.notice"
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["policy.guide"]):
            return "policy.guide"
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["policy.standard"]):
            return "policy.standard"
        return "policy"

    if normalized_doc_type == "event":
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["event.annual_meeting"]):
            return "event.annual_meeting"
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["event.forum"]):
            return "event.forum"
        return "event"

    if normalized_doc_type == "member":
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["member.service"]):
            return "member.service"
        return "member"

    if normalized_doc_type == "about":
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["about.organization"]):
            return "about.organization"
        return "about"

    if normalized_doc_type == "internal":
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["internal.case_collection"]):
            return "internal.case_collection"
        if _contains_keywords(haystack, DOC_SUBTYPE_KEYWORDS["internal.technical"]):
            return "internal.technical"
        return "internal"

    return normalized_doc_type


def _infer_news_detail_type(title: str, content: str, canonical_url: str = "") -> str:
    haystack = " ".join([title, content]).lower()
    title_lower = title.lower()
    url_lower = canonical_url.lower()
    technical_markers = (
        "低温除湿干化技术",
        "技术创新",
        "物料特性数据库",
        "湿度梯度控制",
        "热回收系统",
        "食品加工场景",
        "除湿热泵",
        "低温干化",
        "工艺参数",
        "节能改造方案",
    )
    if (
        any(marker in haystack for marker in technical_markers)
        and "gdjikang.com" in url_lower
        and not any(marker in title for marker in ("通知", "公告", "标准", "规范", "技术要求", "指南", "行动方案"))
        and not _contains_keywords(title_lower, DOC_TYPE_KEYWORDS["event"])
    ):
        return "internal"
    event_in_title = _contains_keywords(title_lower, DOC_TYPE_KEYWORDS["event"])
    policy_in_title = _contains_keywords(title_lower, DOC_TYPE_KEYWORDS["policy"])
    policy_subtype_in_title = _contains_keywords(
        title_lower,
        DOC_SUBTYPE_KEYWORDS["policy.bid"]
        + DOC_SUBTYPE_KEYWORDS["policy.notice"]
        + DOC_SUBTYPE_KEYWORDS["policy.guide"]
        + DOC_SUBTYPE_KEYWORDS["policy.standard"],
    )

    if event_in_title and any(
        marker in title for marker in ("召开", "举行", "开幕", "启幕", "闭幕", "结业", "表彰")
    ):
        return "event"
    if policy_subtype_in_title and not event_in_title:
        return "policy"
    if policy_in_title and not event_in_title:
        return "policy"
    if event_in_title and not policy_in_title:
        return "event"

    if policy_in_title:
        return "policy"
    if event_in_title:
        return "event"
    if _contains_keywords(haystack, DOC_TYPE_KEYWORDS["policy"]):
        return "policy"
    if _contains_keywords(haystack, DOC_TYPE_KEYWORDS["event"]) and (
        "成功召开" in title or "盛大召开" in title or "圆满结业" in title
    ):
        return "event"
    return "news"


def _contains_keywords(text: str, keywords: Iterable[str]) -> bool:
    return any(keyword.lower() in text for keyword in keywords)


def _link_priority(url: str, anchor_text: str) -> int:
    haystack = " ".join([url, anchor_text]).lower()
    score = 0
    if "/news/detail/" in haystack:
        score += 1
    if _contains_keywords(haystack, POLICY_LINK_KEYWORDS):
        score += 4
    if _contains_keywords(haystack, EVENT_LINK_KEYWORDS):
        score -= 2
    return score


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    output_dir = Path(settings.kb_processed_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    allowed_domains = {urlparse(url).netloc for url in SEED_URLS}
    domain_order = [urlparse(url).netloc for url in SEED_URLS]
    domain_budget = max(1, math.ceil(args.max_pages / max(len(domain_order), 1)))
    queues: dict[str, Deque[str]] = {
        domain: deque([seed for seed in SEED_URLS if urlparse(seed).netloc == domain])
        for domain in domain_order
    }
    visited: Set[str] = set()
    seen_urls: Set[str] = set()
    seen_fingerprints: Set[str] = set()
    seen_content_hashes: Set[str] = set()
    saved_by_domain: dict[str, int] = {domain: 0 for domain in domain_order}
    saved = 0

    with httpx.Client(timeout=settings.request_timeout_seconds, verify=False) as client:
        while any(queues[domain] for domain in domain_order) and saved < args.max_pages:
            progressed = False
            for domain in domain_order:
                queue = queues[domain]
                while queue and queue[0] in visited:
                    queue.popleft()
                if not queue:
                    continue
                if (
                    saved_by_domain[domain] >= domain_budget
                    and any(
                        queues[other]
                        for other in domain_order
                        if other != domain and saved_by_domain[other] < domain_budget
                    )
                ):
                    continue

                url = queue.popleft()
                if url in visited:
                    continue
                visited.add(url)
                progressed = True

                try:
                    html = fetch_html(client, url)
                except Exception:
                    continue

                for link in extract_links(html, url, allowed_domains):
                    link_domain = urlparse(link).netloc
                    if link not in visited and link_domain in queues:
                        queues[link_domain].append(link)

                doc = extract_document(html, url)
                if not should_keep_document(doc):
                    continue
                fingerprint = build_document_fingerprint(
                    title=str(doc.get("title", "")),
                    published_at=str(doc.get("published_at", "")),
                    content=str(doc.get("content", "")),
                )
                canonical_url = str(doc.get("canonical_url", ""))
                content_hash = str(doc.get("content_sha256", ""))

                if canonical_url in seen_urls:
                    continue
                if fingerprint in seen_fingerprints:
                    continue
                if content_hash in seen_content_hashes:
                    continue

                seen_urls.add(canonical_url)
                seen_fingerprints.add(fingerprint)
                seen_content_hashes.add(content_hash)

                output_path = output_dir / "doc-{0:04d}.json".format(saved + 1)
                output_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
                saved += 1
                saved_by_domain[domain] += 1
                if saved >= args.max_pages:
                    break
            if not progressed:
                break

    print("Ingested {0} pages into {1}".format(saved, output_dir))


if __name__ == "__main__":
    main()
