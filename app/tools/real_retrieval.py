"""Real retrieval tools for external search and local knowledge-base search."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from tavily import TavilyClient

from app.config import Settings, get_settings
from app.rag.embeddings import BaseEmbeddingBackend, resolve_embedding_backend
from app.rag.indexer import INDEX_METADATA_FILENAME, build_docs_signature
from app.rag.vector_store import FaissVectorStore
from app.tools.base import BaseTool, ToolResult
from app.tools.external_collection import ExternalCollector, build_external_queries


def _normalize_query_candidates(candidates: Iterable[str], limit: int = 4) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for item in candidates:
        normalized = re.sub(r"\s+", " ", str(item)).strip()
        if not normalized or normalized in seen:
            continue
        deduped.append(normalized)
        seen.add(normalized)
    return deduped[:limit]


def _intent_terms(query_hints: Dict[str, Any]) -> List[str]:
    return [
        str(item).strip()
        for item in query_hints.get("intent_terms", [])
        if str(item).strip()
    ]


def _technical_profile(query_hints: Dict[str, Any]) -> str:
    return str(query_hints.get("technical_profile", "generic")).strip().lower() or "generic"


def _company_aliases(text: str) -> List[str]:
    normalized = str(text).strip()
    if not normalized:
        return []
    aliases = [normalized]
    if "吉康环境" in normalized:
        aliases.append(normalized.replace("吉康环境", "广东吉康"))
        aliases.append(normalized.replace("吉康环境", "吉康"))
    if "广东吉康" in normalized:
        aliases.append(normalized.replace("广东吉康", "吉康环境"))
        aliases.append(normalized.replace("广东吉康", "吉康"))
    if "吉康" in normalized and "吉康环境" not in normalized and "广东吉康" not in normalized:
        aliases.append(normalized.replace("吉康", "广东吉康"))
        aliases.append(normalized.replace("吉康", "吉康环境"))
    return _normalize_query_candidates(aliases, limit=4)


def _intent_subtype(query_hints: Dict[str, Any]) -> str:
    mapping = {
        "policy_standard": "policy.standard",
        "policy_notice": "policy.notice",
        "policy_bid": "policy.bid",
        "policy_guide": "policy.guide",
        "event_forum": "event.forum",
        "event_annual_meeting": "event.annual_meeting",
        "company_intro": "about.organization",
        "company_advantage": "about.organization",
        "company_technology": "about.organization",
        "company_service": "member.service",
        "company_capability": "about.organization",
        "technical_general": "internal.technical",
    }
    return mapping.get(str(query_hints.get("query_intent", "")).strip().lower(), "")


class TavilyExternalSearchTool(BaseTool):
    """Use Tavily search API as the real external retrieval tool."""

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(
            name="tavily_external_search",
            description="Retrieve real external search results using Tavily.",
        )
        self.settings = settings or get_settings()
        self.client = TavilyClient(api_key=self.settings.tavily_api_key)
        self.fallback_client = ChainedExternalSearchClient(
            [
                DuckDuckGoExternalSearchClient(),
                SogouExternalSearchClient(),
                BingExternalSearchClient(),
            ]
        )

    async def run(self, **kwargs: Any) -> ToolResult:
        queries = kwargs.get("queries", [])
        query_hints = kwargs.get("query_hints", {})
        max_results = int(kwargs.get("max_results", 3))

        try:
            payload = ExternalCollector(client=self.client).collect(
                queries=queries,
                query_hints=query_hints,
                max_results=max_results,
                timeout_seconds=float(self.settings.request_timeout_seconds),
            )

            return ToolResult(
                tool_name=self.name,
                success=True,
                data=payload,
            )
        except Exception as exc:
            try:
                payload = ExternalCollector(client=self.fallback_client).collect(
                    queries=queries,
                    query_hints=query_hints,
                    max_results=min(max_results, 2),
                    timeout_seconds=min(float(self.settings.request_timeout_seconds), 8.0),
                    source_limit=5,
                )
                payload["query_strategy"] = "html_search_fallback_collect_dedupe_extract"
                payload["fallback_reason"] = str(exc)
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    data=payload,
                )
            except Exception as fallback_exc:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error="primary={0}; fallback={1}".format(exc, fallback_exc),
                    data={"items": [], "count": 0},
                )

    def _rewrite_queries(
        self, queries: Iterable[str], query_hints: Dict[str, Any]
    ) -> List[str]:
        return build_external_queries(queries, query_hints)


class DuckDuckGoExternalSearchClient:
    """Small HTML search fallback used when Tavily is unavailable or quota-limited."""

    SEARCH_URL = "https://html.duckduckgo.com/html/"

    def search(self, **kwargs: Any) -> Dict[str, Any]:
        query = str(kwargs.get("query", "")).strip()
        include_domains = [str(item).strip() for item in kwargs.get("include_domains", []) if str(item).strip()]
        max_results = int(kwargs.get("max_results", 3))
        timeout = float(kwargs.get("timeout", 20.0))

        if include_domains:
            query = "{0} {1}".format(
                " OR ".join("site:{0}".format(domain) for domain in include_domains[:3]),
                query,
            ).strip()

        response = httpx.get(
            self.SEARCH_URL,
            params={"q": query},
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                )
            },
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        items: List[Dict[str, Any]] = []

        for node in soup.select(".result")[: max_results * 3]:
            title_node = node.select_one(".result__title a")
            snippet_node = node.select_one(".result__snippet")
            if title_node is None:
                continue
            url = str(title_node.get("href", "")).strip()
            title = title_node.get_text(" ", strip=True)
            snippet = snippet_node.get_text(" ", strip=True) if snippet_node is not None else ""
            if not url or not title:
                continue
            parsed = urlparse(url)
            host = parsed.netloc.lower()
            if include_domains and not any(host == d or host.endswith("." + d) for d in include_domains):
                continue
            items.append(
                {
                    "title": title,
                    "content": snippet,
                    "url": url,
                    "score": 0.0,
                }
            )
            if len(items) >= max_results:
                break

        return {"results": items}


class BingExternalSearchClient:
    """HTML search fallback for environments where DuckDuckGo is unreachable."""

    SEARCH_URL = "https://cn.bing.com/search"

    def search(self, **kwargs: Any) -> Dict[str, Any]:
        query = str(kwargs.get("query", "")).strip()
        include_domains = [str(item).strip() for item in kwargs.get("include_domains", []) if str(item).strip()]
        max_results = int(kwargs.get("max_results", 3))
        timeout = float(kwargs.get("timeout", 20.0))

        if include_domains:
            query = "{0} {1}".format(
                " OR ".join("site:{0}".format(domain) for domain in include_domains[:3]),
                query,
            ).strip()

        response = httpx.get(
            self.SEARCH_URL,
            params={"q": query},
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                )
            },
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        items: List[Dict[str, Any]] = []

        for node in soup.select("li.b_algo")[: max_results * 4]:
            title_node = node.select_one("h2 a")
            snippet_node = node.select_one(".b_caption p") or node.select_one(".b_snippet")
            if title_node is None:
                continue
            url = str(title_node.get("href", "")).strip()
            title = title_node.get_text(" ", strip=True)
            snippet = snippet_node.get_text(" ", strip=True) if snippet_node is not None else ""
            if not url or not title:
                continue
            parsed = urlparse(url)
            host = parsed.netloc.lower()
            if include_domains and not any(host == d or host.endswith("." + d) for d in include_domains):
                continue
            items.append(
                {
                    "title": title,
                    "content": snippet,
                    "url": url,
                    "score": 0.0,
                }
            )
            if len(items) >= max_results:
                break

        return {"results": items}


class SogouExternalSearchClient:
    """HTML search fallback tuned for Chinese-language search results."""

    SEARCH_URL = "https://www.sogou.com/web"

    def search(self, **kwargs: Any) -> Dict[str, Any]:
        query = str(kwargs.get("query", "")).strip()
        include_domains = [str(item).strip() for item in kwargs.get("include_domains", []) if str(item).strip()]
        max_results = int(kwargs.get("max_results", 3))
        timeout = float(kwargs.get("timeout", 20.0))

        if include_domains:
            query = "{0} {1}".format(
                " OR ".join("site:{0}".format(domain) for domain in include_domains[:3]),
                query,
            ).strip()

        response = httpx.get(
            self.SEARCH_URL,
            params={"query": query},
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                )
            },
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        items: List[Dict[str, Any]] = []

        for node in soup.select("div.vrwrap, div.rb")[: max_results * 6]:
            title_node = node.select_one("h3 a") or node.select_one("a[href]")
            if title_node is None:
                continue
            title = title_node.get_text(" ", strip=True)
            text = node.get_text(" ", strip=True)
            url = self._extract_domain_url(text, include_domains)
            if not title or not url:
                continue
            snippet = text[:240]
            items.append(
                {
                    "title": title,
                    "content": snippet,
                    "url": url,
                    "score": 0.0,
                }
            )
            if len(items) >= max_results:
                break

        return {"results": items}

    def _extract_domain_url(self, text: str, include_domains: Sequence[str]) -> str:
        compact = re.sub(r"\s+", "", text)
        for domain in include_domains:
            if domain not in compact:
                continue
            idx = compact.find(domain)
            start = compact.rfind("https://", 0, idx)
            if start == -1:
                start = compact.rfind("http://", 0, idx)
            if start == -1:
                start = idx
                compact = compact[:start] + "https://" + compact[start:]
            rest = compact[start:]
            match = re.match(r"https?://[^\s]+", rest)
            if match:
                candidate = match.group(0)
                candidate = candidate.rstrip("...").rstrip("。，；、)>】]")
                return candidate
        return ""


class ChainedExternalSearchClient:
    """Try multiple real-search fallbacks in order."""

    def __init__(self, clients: Sequence[Any]) -> None:
        self.clients = list(clients)

    def search(self, **kwargs: Any) -> Dict[str, Any]:
        errors: List[str] = []
        for client in self.clients:
            try:
                result = client.search(**kwargs)
                if result.get("results"):
                    return result
                errors.append("{0}: empty results".format(client.__class__.__name__))
            except Exception as exc:
                errors.append("{0}: {1}".format(client.__class__.__name__, exc))
        raise RuntimeError("; ".join(errors) or "all fallback search clients failed")


class LocalKnowledgeBaseSearchTool(BaseTool):
    """Search locally ingested knowledge documents with vector retrieval."""

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(
            name="local_kb_search",
            description="Search locally processed KB documents with vector or lexical ranking.",
        )
        self.settings = settings or get_settings()
        self._validated_index_meta: Dict[str, Any] | None = None

    async def run(self, **kwargs: Any) -> ToolResult:
        queries = kwargs.get("queries", [])
        top_k = int(kwargs.get("top_k", 3))
        max_unique_docs = int(kwargs.get("max_unique_docs", 0))
        query_hints = kwargs.get("query_hints", {})
        exclude_urls = self._normalize_urls(kwargs.get("exclude_urls", []))
        docs = self._load_docs()
        doc_types = self._normalize_doc_types(kwargs.get("doc_types", []))
        search_queries = self._normalize_queries(queries)
        self._validated_index_meta = self._load_index_meta(docs)
        items: List[Dict[str, Any]] = []

        store = self._load_vector_store()
        embedder = self._load_embedder()

        if store is not None and embedder is not None:
            try:
                query_intent = str(query_hints.get("query_intent", "")).strip().lower()
                for query_index, query in enumerate(search_queries):
                    rewrites = self._rewrite_queries(query, query_hints)
                    candidates: Dict[str, Dict[str, Any]] = {}
                    preferred_candidates: Dict[str, Dict[str, Any]] = {}
                    for rewritten in rewrites:
                        query_vector = embedder.transform([rewritten])
                        ranked = store.search(query_vector=query_vector, top_k=max(top_k * 4, 8))
                        for chunk in ranked:
                            chunk_id = str(chunk.get("chunk_id", chunk.get("doc_id", "")))
                            chunk_copy = dict(chunk)
                            existing = candidates.get(chunk_id)
                            if existing is None or float(chunk_copy.get("score", 0.0)) > float(
                                existing.get("vector_score", 0.0)
                            ):
                                chunk_copy["vector_score"] = float(chunk_copy.get("score", 0.0))
                                chunk_copy["matched_queries"] = [rewritten]
                                candidates[chunk_id] = chunk_copy
                            elif rewritten not in existing["matched_queries"]:
                                existing["matched_queries"].append(rewritten)

                            if self._matches_doc_types(chunk_copy, doc_types):
                                preferred_existing = preferred_candidates.get(chunk_id)
                                if preferred_existing is None or float(
                                    chunk_copy.get("score", 0.0)
                                ) > float(preferred_existing.get("vector_score", 0.0)):
                                    preferred_copy = dict(chunk_copy)
                                    preferred_copy["vector_score"] = float(
                                        preferred_copy.get("score", 0.0)
                                    )
                                    preferred_copy["matched_queries"] = [rewritten]
                                    preferred_candidates[chunk_id] = preferred_copy
                                elif rewritten not in preferred_existing["matched_queries"]:
                                    preferred_existing["matched_queries"].append(rewritten)

                    if query_intent == "technical_general" and preferred_candidates:
                        selected_candidates = list(preferred_candidates.values())
                    else:
                        selected_candidates = (
                            list(preferred_candidates.values())
                            if preferred_candidates
                            else list(candidates.values())
                        )
                    selected_candidates = self._augment_company_profile_candidates(
                        candidates=selected_candidates,
                        docs=docs,
                        query_hints=query_hints,
                    )
                    reranked = self._filter_minimum_relevance(
                        query=query,
                        candidates=self._dedupe_by_document(
                            self._rerank_candidates(
                                query=query,
                                candidates=selected_candidates,
                                preferred_doc_types=doc_types,
                                query_hints=query_hints,
                            )
                        ),
                        query_hints=query_hints,
                    )[:top_k]
                    for item_index, chunk in enumerate(reranked):
                        source_doc = self._resolve_source_doc(
                            docs=docs,
                            source_url=str(chunk.get("source_url", chunk.get("doc_id", ""))),
                        )
                        snippet = self._build_internal_snippet(
                            query=query,
                            content=str(
                                source_doc.get("content", chunk.get("content", ""))
                                if source_doc is not None
                                else chunk.get("content", "")
                            ),
                            doc=source_doc or chunk,
                            query_hints=query_hints,
                        )
                        items.append(
                            {
                                "item_id": "internal-real-{0}-{1}".format(
                                    query_index + 1, item_index + 1
                                ),
                                "title": chunk.get("title", "Untitled KB Document"),
                                "summary": snippet,
                                "source_type": "internal",
                                "source_name": chunk.get("source_name", "Local KB"),
                                "query": query,
                                "url": chunk.get("source_url", chunk.get("doc_id", "")),
                                "tags": list(chunk.get("tags", [])) + ["faiss", "vector"],
                                "score": float(chunk.get("rerank_score", 0.0)),
                                "excerpt": snippet,
                                "published_at": str(chunk.get("published_at", "")),
                                "doc_type": str(chunk.get("doc_type", "")),
                                "doc_subtype": str(chunk.get("doc_subtype", "")),
                            }
                        )

                items = self._apply_global_limits(
                    items=items,
                    max_unique_docs=max_unique_docs,
                    exclude_urls=exclude_urls,
                )

                if items:
                    return ToolResult(
                        tool_name=self.name,
                        success=True,
                        data={
                            "items": items,
                            "count": len(items),
                            "mode": "faiss",
                            "query_strategy": "rewrite_rerank_clip",
                        },
                    )
            except Exception:
                items = []

        filtered_docs = self._filter_docs_by_type(docs, doc_types)
        for query_index, query in enumerate(search_queries):
            rewrites = self._rewrite_queries(query, query_hints)
            candidates: Dict[str, Dict[str, Any]] = {}
            for rewritten in rewrites:
                ranked = sorted(
                    filtered_docs,
                    key=lambda doc: self._score(rewritten, doc),
                    reverse=True,
                )
                for doc in ranked[: max(top_k * 4, 8)]:
                    doc_id = str(doc.get("doc_id", doc.get("source_url", "")))
                    doc_copy = dict(doc)
                    doc_copy["vector_score"] = float(self._score(rewritten, doc))
                    existing = candidates.get(doc_id)
                    if existing is None or doc_copy["vector_score"] > float(
                        existing.get("vector_score", 0.0)
                    ):
                        doc_copy["matched_queries"] = [rewritten]
                        candidates[doc_id] = doc_copy
                    elif rewritten not in existing["matched_queries"]:
                        existing["matched_queries"].append(rewritten)

            reranked = self._filter_minimum_relevance(
                query=query,
                candidates=self._dedupe_by_document(
                    self._rerank_candidates(
                        query=query,
                        candidates=self._augment_company_profile_candidates(
                            candidates=list(candidates.values()),
                            docs=docs,
                            query_hints=query_hints,
                        ),
                        preferred_doc_types=doc_types,
                        query_hints=query_hints,
                    )
                ),
                query_hints=query_hints,
            )[:top_k]
            for item_index, doc in enumerate(reranked):
                snippet = self._build_internal_snippet(
                    query=query,
                    content=str(doc.get("content", "")),
                    doc=doc,
                    query_hints=query_hints,
                )
                items.append(
                    {
                        "item_id": "internal-real-{0}-{1}".format(
                            query_index + 1, item_index + 1
                        ),
                        "title": doc.get("title", "Untitled KB Document"),
                        "summary": snippet or doc.get("summary") or doc.get("content", "")[:240],
                        "source_type": "internal",
                        "source_name": doc.get("source_name", "Local KB"),
                        "query": query,
                        "url": doc.get("source_url", doc.get("doc_id", "")),
                        "tags": doc.get("tags", []),
                        "score": float(doc.get("rerank_score", 0.0)),
                        "excerpt": snippet,
                        "published_at": str(doc.get("published_at", "")),
                        "doc_type": str(doc.get("doc_type", "")),
                        "doc_subtype": str(doc.get("doc_subtype", "")),
                    }
                )

        items = self._apply_global_limits(
            items=items,
            max_unique_docs=max_unique_docs,
            exclude_urls=exclude_urls,
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": items,
                "count": len(items),
                "mode": "lexical_fallback",
                "query_strategy": "rewrite_rerank_clip",
            },
        )

    def _resolve_source_doc(
        self,
        *,
        docs: Sequence[Dict[str, Any]],
        source_url: str,
    ) -> Dict[str, Any] | None:
        normalized = str(source_url).strip()
        if not normalized:
            return None
        for doc in docs:
            if normalized in {
                str(doc.get("source_url", "")).strip(),
                str(doc.get("doc_id", "")).strip(),
                str(doc.get("canonical_url", "")).strip(),
            }:
                return doc
        return None

    def _load_docs(self) -> List[Dict[str, Any]]:
        kb_dir = Path(self.settings.kb_processed_dir)
        docs: List[Dict[str, Any]] = []
        if not kb_dir.exists():
            return docs

        for path in sorted(kb_dir.rglob("*.json")):
            try:
                docs.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return docs

    def _score(self, query: str, doc: Dict[str, Any]) -> int:
        haystack = " ".join(
            [
                doc.get("title", ""),
                doc.get("summary", ""),
                doc.get("content", ""),
                " ".join(doc.get("tags", [])),
            ]
        ).lower()
        tokens = self._tokenize(query)
        return sum(1 for token in tokens if token in haystack)

    def _rewrite_queries(self, query: str, query_hints: Dict[str, Any]) -> List[str]:
        topic = str(query_hints.get("topic", "")).strip()
        keywords = [str(item).strip() for item in query_hints.get("keywords", []) if str(item).strip()]
        intent_terms = _intent_terms(query_hints)
        audience = str(query_hints.get("audience", "")).strip()
        goal = str(query_hints.get("goal", "")).strip()
        query_intent = str(query_hints.get("query_intent", "")).strip().lower()

        candidates = [query.strip()]
        compact = "".join(query.split())
        if compact and compact != query:
            candidates.append(compact)
        if topic and topic not in query:
            candidates.append("{0} {1}".format(topic, query).strip())
        if keywords:
            candidates.append(" ".join([query] + keywords[:3]).strip())
            candidates.append(" ".join([topic] + keywords[:3]).strip() if topic else " ".join(keywords[:3]))
        if intent_terms:
            candidates.append(" ".join([query] + intent_terms[:3]).strip())
            candidates.append(" ".join([topic] + intent_terms[:2]).strip() if topic else "")
        if audience and len(query.split()) <= 3:
            candidates.append("{0} {1}".format(query, audience).strip())
        if goal and intent_terms:
            candidates.append(" ".join([query] + intent_terms[:2] + [goal]).strip())
        if query_intent.startswith("company_"):
            alias_seeds = [query, topic] + keywords[:2]
            for seed in alias_seeds:
                for alias in _company_aliases(seed):
                    candidates.append(alias)
            if topic:
                for alias_topic in _company_aliases(topic):
                    if query_intent == "company_advantage":
                        candidates.append("{0} 品牌优势 核心优势".format(alias_topic).strip())
                    elif query_intent == "company_technology":
                        candidates.append("{0} 技术创新 核心技术".format(alias_topic).strip())
                    elif query_intent == "company_case":
                        candidates.append("{0} 客户案例 工程案例".format(alias_topic).strip())
                    elif query_intent == "company_intro":
                        candidates.append("{0} 品牌简介 公司简介".format(alias_topic).strip())

        if query_intent == "technical_general":
            technical_seeds = [query, topic] + keywords[:3]
            normalized_topic = "".join(topic.split())
            if any(term in normalized_topic for term in ("除湿热泵", "低温除湿", "低温干化", "污泥干化")):
                candidates.extend(
                    [
                        "{0} 技术创新 核心技术".format(topic or query).strip(),
                        "{0} 低温干化 闭式循环 40~60℃".format(topic or query).strip(),
                        "{0} 质量控制 质检 交付 改造方案".format(topic or query).strip(),
                        "吉康环境 技术创新 低温干化",
                        "广东吉康 技术改造 质检 交付",
                    ]
                )
            for seed in technical_seeds:
                normalized_seed = str(seed).strip()
                if not normalized_seed:
                    continue
                candidates.append("{0} 技术原理 工艺参数".format(normalized_seed).strip())
                candidates.append("{0} 应用场景 质量控制".format(normalized_seed).strip())

        return _normalize_query_candidates(candidates, limit=4)

    def _rerank_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        preferred_doc_types: List[str] | None = None,
        query_hints: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        query_tokens = self._tokenize(query)
        doc_type_set = set(preferred_doc_types or [])
        normalized_hints = query_hints or {}
        ranked: List[Dict[str, Any]] = []
        for item in candidates:
            title = str(item.get("title", ""))
            content = str(item.get("content", ""))
            haystack = " ".join([title, content]).lower()
            token_hits = sum(1 for token in query_tokens if token and token in haystack)
            title_hits = sum(1 for token in query_tokens if token and token in title.lower())
            topic_bonus = self._topic_overlap_bonus(item, normalized_hints)
            freshness = self._freshness_bonus(str(item.get("published_at", "")))
            generic_penalty = self._generic_page_penalty(item)
            doc_type_bonus = self._doc_type_bonus(item, doc_type_set)
            intent_bonus = self._intent_bonus(item, normalized_hints)
            rerank_score = (
                float(item.get("vector_score", 0.0))
                + token_hits * 0.12
                + title_hits * 0.18
                + topic_bonus
                + freshness
                + doc_type_bonus
                + intent_bonus
                - generic_penalty
            )
            item["rerank_score"] = rerank_score
            ranked.append(item)

        return sorted(
            ranked,
            key=lambda candidate: float(candidate.get("rerank_score", 0.0)),
            reverse=True,
        )

    def _topic_overlap_bonus(self, item: Dict[str, Any], query_hints: Dict[str, Any]) -> float:
        topic = str(query_hints.get("topic", "")).strip().lower()
        if not topic:
            return 0.0
        haystack = " ".join(
            [
                str(item.get("title", "")),
                str(item.get("summary", "")),
                str(item.get("content", "")),
                " ".join(item.get("tags", [])),
            ]
        ).lower()
        topic_terms = [
            token.strip()
            for token in re.split(r"[、，,：:\s和的在与及（）()\-]+", topic)
            if len(token.strip()) >= 2
        ]
        if not topic_terms:
            return 0.0
        hits = sum(1 for term in topic_terms if term in haystack)
        if hits <= 0:
            return -0.65
        return min(hits * 0.16, 0.48)

    def _filter_minimum_relevance(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        query_hints: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        normalized_hints = query_hints or {}
        kept: List[Dict[str, Any]] = []
        for item in candidates:
            if self._passes_minimum_relevance(query=query, item=item, query_hints=normalized_hints):
                kept.append(item)
        return kept

    def _passes_minimum_relevance(
        self,
        *,
        query: str,
        item: Dict[str, Any],
        query_hints: Dict[str, Any],
    ) -> bool:
        haystack = " ".join(
            [
                str(item.get("title", "")),
                str(item.get("summary", "")),
                str(item.get("content", "")),
                " ".join(item.get("tags", [])),
            ]
        ).lower()
        normalized_query = str(query).strip().lower()
        topic = str(query_hints.get("topic", "")).strip().lower()
        blocked_domain_terms = ("药企", "制药", "医药", "生物医药")
        if any(term in normalized_query or term in topic for term in blocked_domain_terms):
            if not any(term in haystack for term in blocked_domain_terms):
                return False

        company_like_query = any(
            detector(normalized_query, topic)
            for detector in (
                self._looks_like_company_intro_query,
                self._looks_like_company_advantage_query,
                self._looks_like_company_technology_query,
                self._looks_like_company_case_query,
            )
        )
        if company_like_query:
            brand_terms = self._extract_company_brand_terms(topic or normalized_query)
            should_require_brand_terms = any(
                term in (topic or normalized_query)
                for term in ("吉康", "广东吉康", "公司", "企业")
            )
            if should_require_brand_terms and brand_terms and not any(term in haystack for term in brand_terms):
                return False
            url = str(item.get("source_url", item.get("doc_id", ""))).lower()
            if any(segment in url for segment in ("/news_29/", "/news_30/")):
                return False
            title = str(item.get("title", ""))
            if any(term in title for term in ("元宵", "春节放假", "祝福", "办公会", "大会", "联盟")):
                return False
            if self._looks_like_company_intro_query(normalized_query, topic):
                if any(
                    term in haystack
                    for term in ("学校", "学子", "讲座", "创业者", "成长励志", "礼堂", "校训")
                ):
                    return False
                if any(term in title for term in ("发货", "项目", "讲座", "学子")):
                    return False
            if self._looks_like_company_advantage_query(normalized_query, topic):
                if not any(
                    term in haystack
                    for term in ("优势", "高效节能", "零臭味", "模块化", "生产自动化", "竞争力")
                ):
                    return False
            if self._looks_like_company_technology_query(normalized_query, topic):
                if not any(
                    term in haystack
                    for term in ("技术创新", "40~60", "极干空气", "低温干化", "闭式循环", "热源")
                ):
                    return False
            if self._looks_like_company_case_query(normalized_query, topic):
                if not any(
                    term in haystack
                    for term in ("案例", "客户案例", "工程案例", "水质净化厂", "污水处理厂")
                ):
                    return False

        if self._looks_like_heat_pump_standard_query(normalized_query, topic):
            url = str(item.get("source_url", item.get("doc_id", ""))).lower()
            if "gdjikang.com" in url:
                return False

        if not company_like_query:
            query_intent = str(query_hints.get("query_intent", "")).strip().lower()
            doc_subtype = str(item.get("doc_subtype", "")).strip().lower()
            doc_type = str(item.get("doc_type", "")).strip().lower()
            if query_intent == "policy_standard":
                query_tokens = self._tokenize(normalized_query)
                token_hits = sum(1 for token in query_tokens if token and token in haystack)
                subtype_terms = ("policy.standard", "policy.guide", "policy.notice", "policy.bid")
                if token_hits > 0 or doc_subtype in subtype_terms:
                    rerank_score = float(item.get("rerank_score", 0.0))
                    return rerank_score >= 0.05
            if query_intent == "technical_general":
                technical_profile = _technical_profile(query_hints)
                if any(
                    term in haystack
                    for term in ("学校", "学子", "讲座", "创业者", "成长励志", "礼堂", "校训")
                ):
                    return False
                if technical_profile == "herb":
                    if any(
                        term in haystack
                        for term in ("夏威夷果", "食品加工", "粮机装备", "喷涂生产", "烟尘处理", "发酵设备")
                    ):
                        return False
                    if not (
                        any(
                            term in haystack
                            for term in ("中药材", "药材", "饮片", "药企", "药材加工", "药材烘干", "制药", "药业", "医药污泥", "医药化工污泥")
                        )
                        or any(
                            term in haystack
                            for term in (
                                "40~60",
                                "极干空气",
                                "闭式循环",
                                "高温热源",
                                "除湿冷源",
                                "冷凝水",
                                "全密闭",
                            )
                        )
                    ):
                        return False
                if technical_profile == "sludge" and any(
                    term in haystack for term in ("中药材", "药材", "饮片", "夏威夷果", "食品加工")
                ):
                    return False
                if technical_profile == "food" and any(
                    term in haystack for term in ("中药材", "药材", "饮片", "污泥", "污水处理厂")
                ):
                    return False
                if doc_subtype == "internal.technical":
                    return True
                if doc_type == "internal" and any(
                    term in haystack
                    for term in (
                        "技术创新",
                        "低温干化",
                        "闭式循环",
                        "40~60",
                        "热回收",
                        "质检",
                        "交付",
                        "改造方案",
                        "现场勘察",
                        "方案优化",
                    )
                ):
                    return True
                return False
            strong_terms = self._extract_strong_topic_terms(
                "{0} {1}".format(topic, normalized_query).strip()
            )
            if strong_terms:
                overlap_hits = sum(1 for term in strong_terms if term in haystack)
                if overlap_hits <= 0:
                    return False

        rerank_score = float(item.get("rerank_score", 0.0))
        return rerank_score >= 0.05

    def _looks_like_company_intro_query(self, query: str, topic: str) -> bool:
        text = " ".join([query, topic]).strip()
        return any(term in text for term in ("公司", "企业", "机构")) and any(
            term in text for term in ("介绍", "了解", "是什么", "简介", "情况")
        )

    def _looks_like_company_advantage_query(self, query: str, topic: str) -> bool:
        text = " ".join([query, topic]).strip()
        has_subject = any(term in text for term in ("吉康", "公司", "企业")) or any(
            term in text for term in ("设备", "系统", "机组", "方案", "低温干化", "污泥低温干化", "低温除湿")
        )
        return has_subject and any(term in text for term in ("优势", "核心优势", "亮点", "竞争力", "卖点"))

    def _looks_like_company_technology_query(self, query: str, topic: str) -> bool:
        text = " ".join([query, topic]).strip()
        has_subject = any(term in text for term in ("吉康", "公司", "企业")) or any(
            term in text for term in ("设备", "系统", "机组", "方案", "低温干化", "污泥低温干化", "低温除湿")
        )
        return has_subject and any(
            term in text for term in ("技术创新", "核心技术", "技术原理", "技术路线", "创新")
        )

    def _looks_like_company_case_query(self, query: str, topic: str) -> bool:
        text = " ".join([query, topic]).strip()
        return any(term in text for term in ("吉康", "公司", "企业")) and any(
            term in text for term in ("案例", "客户案例", "工程案例", "项目案例")
        )

    def _looks_like_heat_pump_standard_query(self, query: str, topic: str) -> bool:
        text = " ".join([query, topic]).strip()
        return "热泵" in text and any(term in text for term in ("标准", "规范", "规程", "技术要求"))

    def _extract_named_entity_terms(self, text: str) -> List[str]:
        generic_terms = {
            "公司",
            "企业",
            "机构",
            "介绍",
            "了解",
            "是什么",
            "简介",
            "情况",
            "方面",
            "这家",
            "当前",
            "刚才",
            "看看",
            "查看",
        }
        terms = [
            token.strip()
            for token in re.split(r"[、，,：:\s和的在与及比如方面这家是什么有哪些了解介绍简介情况（）()\-]+", text)
            if len(token.strip()) >= 2
        ]
        return [
            term
            for term in terms
            if term not in generic_terms and not any(generic in term for generic in generic_terms)
        ]

    def _extract_company_brand_terms(self, text: str) -> List[str]:
        suffixes = (
            "环境系统科技有限公司",
            "环境系统科技",
            "科技有限公司",
            "有限公司",
            "环境",
            "科技",
            "系统",
            "公司",
            "企业",
        )
        candidates = self._extract_named_entity_terms(text)
        normalized: List[str] = []
        seen = set()
        for candidate in candidates:
            value = candidate.strip().lower()
            if len(value) >= 2 and value not in seen:
                normalized.append(value)
                seen.add(value)
            for suffix in suffixes:
                if value.endswith(suffix) and len(value) - len(suffix) >= 2:
                    alias = value[: -len(suffix)]
                    if alias and alias not in seen:
                        normalized.append(alias)
                        seen.add(alias)
            if "吉康" in value and "吉康" not in seen:
                normalized.append("吉康")
                seen.add("吉康")
        return normalized[:8]

    def _extract_strong_topic_terms(self, text: str) -> List[str]:
        generic_terms = {
            "公司",
            "企业",
            "机构",
            "介绍",
            "了解",
            "是什么",
            "有哪些",
            "简介",
            "情况",
            "方面",
            "相关",
            "内容",
            "资料",
            "信息",
        }
        split_terms = [
            token.strip()
            for token in re.split(r"[、，,：:\s和的在与及比如这家当前看看查看（）()\-]+", text)
            if len(token.strip()) >= 2
        ]
        query_tokens = self._tokenize(text)
        combined = split_terms + query_tokens
        normalized: List[str] = []
        seen = set()
        for term in combined:
            value = term.strip().lower()
            if (
                not value
                or len(value) < 2
                or value in seen
                or value in generic_terms
                or any(generic == value for generic in generic_terms)
            ):
                continue
            if value in {"的是", "什么", "一下"}:
                continue
            normalized.append(value)
            seen.add(value)
        return normalized[:12]

    def _dedupe_by_document(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        deduped: List[Dict[str, Any]] = []
        seen = set()
        for item in candidates:
            key = str(item.get("doc_id", item.get("source_url", "")))
            if not key or key in seen:
                continue
            deduped.append(item)
            seen.add(key)
        return deduped

    def _augment_company_profile_candidates(
        self,
        *,
        candidates: List[Dict[str, Any]],
        docs: List[Dict[str, Any]],
        query_hints: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        query_intent = str(query_hints.get("query_intent", "")).strip().lower()
        preferred_urls = self._company_profile_seed_urls(query_intent)
        if not preferred_urls:
            return candidates

        augmented = [dict(item) for item in candidates]
        seen_urls = {
            str(item.get("source_url", item.get("doc_id", ""))).strip()
            for item in augmented
            if str(item.get("source_url", item.get("doc_id", ""))).strip()
        }
        for doc in docs:
            source_url = str(doc.get("source_url", "")).strip()
            if not source_url or source_url in seen_urls:
                continue
            if not any(seed in source_url for seed in preferred_urls):
                continue
            doc_copy = dict(doc)
            doc_copy["vector_score"] = max(float(doc_copy.get("vector_score", 0.0)), 0.06)
            doc_copy["matched_queries"] = []
            augmented.append(doc_copy)
            seen_urls.add(source_url)
        return augmented

    def _company_profile_seed_urls(self, query_intent: str) -> List[str]:
        mapping = {
            "company_intro": ["/pages_7/", "/pages_2/", "/pages_17/", "/pages_33/", "/pages_34/", "/cases_21/"],
            "company_advantage": ["/pages_2/", "/pages_17/", "/pages_33/", "/pages_34/"],
            "company_technology": ["/pages_14/", "/pages_17/", "/pages_33/", "/pages_34/"],
            "company_case": ["/cases_21/"],
            "company_capability": ["/pages_7/", "/pages_2/", "/pages_14/", "/pages_17/", "/pages_33/", "/pages_34/", "/cases_21/"],
        }
        return mapping.get(query_intent, [])

    def _freshness_bonus(self, published_at: str) -> float:
        if not published_at or len(published_at) < 4:
            return 0.0
        try:
            year = int(published_at[:4])
        except ValueError:
            return 0.0
        return max(0.0, min((year - 2020) * 0.02, 0.15))

    def _generic_page_penalty(self, item: Dict[str, Any]) -> float:
        url = str(item.get("source_url", item.get("doc_id", "")))
        parsed = Path(urlparse(url).path)
        title = str(item.get("title", ""))
        content = str(item.get("content", ""))

        penalty = 0.0
        if parsed.as_posix() in {"", ".", "/"}:
            penalty += 0.8
        if "-page-" in parsed.as_posix() and "/detail/" not in parsed.as_posix():
            penalty += 0.5
        if "会员服务" in content or "Activity" in content:
            penalty += 0.4
        if title in {"中国节能协会热泵专业委员会", "广东省节能协会"}:
            penalty += 0.4
        return penalty

    def _doc_type_bonus(self, item: Dict[str, Any], preferred_doc_types: set[str]) -> float:
        if not preferred_doc_types:
            return 0.0
        doc_type = str(item.get("doc_type", "")).strip().lower()
        doc_subtype = str(item.get("doc_subtype", "")).strip().lower()
        if doc_subtype and doc_subtype in preferred_doc_types:
            return 0.28
        if doc_type and doc_type in preferred_doc_types:
            return 0.2
        return 0.0

    def _intent_bonus(self, item: Dict[str, Any], query_hints: Dict[str, Any]) -> float:
        if not query_hints:
            return 0.0

        title = str(item.get("title", "")).lower()
        content = str(item.get("content", "")).lower()
        haystack = " ".join([title, content])
        intent_terms = _intent_terms(query_hints)
        topic = str(query_hints.get("topic", "")).strip().lower()
        normalized_query = " ".join(
            [
                topic,
                " ".join(str(term).strip().lower() for term in intent_terms if str(term).strip()),
            ]
        ).strip()
        doc_subtype = str(item.get("doc_subtype", "")).strip().lower()
        exact_subtype = _intent_subtype(query_hints)

        bonus = 0.0
        if exact_subtype and doc_subtype == exact_subtype:
            bonus += 0.24

        keyword_hits = sum(1 for term in intent_terms if term.lower() in haystack)
        bonus += min(keyword_hits * 0.05, 0.15)

        query_intent = str(query_hints.get("query_intent", "")).strip().lower()
        title = str(item.get("title", ""))
        url = str(item.get("source_url", item.get("doc_id", ""))).lower()
        if query_intent == "company_case":
            if any(term in title for term in ("案例", "客户案例", "工程案例", "项目")):
                bonus += 0.35
            if "/cases_21/" in url:
                bonus += 0.55
            if str(item.get("doc_subtype", "")).strip().lower() == "internal.case_collection":
                bonus += 0.45
            if any(term in url for term in ("/pages_7/", "/pages_2/", "/pages_14/")):
                bonus -= 0.18
            if any(term in title for term in ("简介", "优势", "荣誉", "办公会", "祝福")):
                bonus -= 0.35
        if query_intent == "company_intro":
            if any(term in title for term in ("简介", "品牌简介", "公司简介")):
                bonus += 0.48
            if "/pages_7/" in url:
                bonus += 0.7
            if any(term in url for term in ("/pages_2/", "/pages_17/", "/pages_33/", "/pages_34/")):
                bonus += 0.42
            if "/cases_21/" in url and any(
                term in (topic + normalized_query) for term in ("客户价值", "合作", "案例", "项目")
            ):
                bonus += 0.5
            if any(term in haystack for term in ("四大系列机组", "中小型", "大型", "余热型", "高效节能", "智能可控")):
                bonus += 0.38
            if "/cases_21/" in url and not any(
                term in (topic + normalized_query) for term in ("客户价值", "合作", "案例", "项目")
            ):
                bonus -= 0.2
            if "/pages_16/" in url:
                bonus -= 0.55
            if "/photoes_10/" in url:
                bonus -= 0.95
            if any(term in title for term in ("荣誉", "证书", "流程图")):
                bonus -= 0.45
            if any(term in title for term in ("莅临", "调研指导", "人物专访", "专访", "欢迎", "启动会", "签约", "发货")):
                bonus -= 0.9
        if query_intent == "company_advantage":
            if any(term in title for term in ("优势", "品牌优势", "核心优势")):
                bonus += 0.7
            if "/pages_2/" in url:
                bonus += 0.88
            if any(term in url for term in ("/pages_17/", "/pages_33/", "/pages_34/")):
                bonus += 0.92
            if any(term in title for term in ("污泥干化", "污泥烘干", "低温干化")):
                bonus += 0.32
            if "/news_28/" in url:
                bonus -= 0.65
            if any(term in title for term in ("简介", "技术创新", "案例")):
                bonus -= 0.32
            if any(term in url for term in ("/pages_7/", "/pages_14/", "/cases_21/")):
                bonus -= 0.2
        if query_intent == "company_technology":
            if any(term in title for term in ("技术创新", "核心技术", "技术")):
                bonus += 0.74
            if "/pages_14/" in url:
                bonus += 1.1
            if any(term in url for term in ("/pages_17/", "/pages_33/", "/pages_34/")):
                bonus += 0.48
            if "/news_28/" in url:
                bonus -= 0.65
            if any(term in title for term in ("简介", "优势", "案例")):
                bonus -= 0.3
            if any(term in url for term in ("/pages_7/", "/pages_2/", "/cases_21/")):
                bonus -= 0.2
        if query_intent == "technical_general":
            doc_subtype = str(item.get("doc_subtype", "")).strip().lower()
            technical_profile = _technical_profile(query_hints)
            lowered_query = normalized_query.lower()
            if doc_subtype == "internal.technical":
                bonus += 0.9
            if doc_subtype.startswith("event."):
                bonus -= 0.85
            if doc_subtype.startswith("policy.") and doc_subtype != "policy.guide":
                bonus -= 0.45
            if any(term in title for term in ("技术创新", "低温除湿", "低温干化", "发货", "改造")):
                bonus += 0.35
            if any(term in title for term in ("论坛", "年会", "分论坛", "表彰")):
                bonus -= 0.95
            if technical_profile == "herb":
                if any(term in haystack for term in ("中药材", "药材", "饮片", "药材加工", "质量检测")):
                    bonus += 1.15
                if any(term in haystack for term in ("40~60", "极干空气", "闭式循环", "除湿冷源")):
                    bonus += 0.45
                if any(term in haystack for term in ("夏威夷果", "食品加工", "粮机装备", "喷涂生产", "烟尘处理")):
                    bonus -= 1.2
            if technical_profile == "sludge":
                if any(term in haystack for term in ("污泥", "污泥干化", "污水处理厂", "减量化", "全密闭")):
                    bonus += 1.0
                if any(term in haystack for term in ("中药材", "药材", "饮片", "夏威夷果", "食品加工")):
                    bonus -= 1.1
            if technical_profile == "food":
                if any(term in haystack for term in ("食品", "食品加工", "果蔬", "坚果", "烘干")):
                    bonus += 1.0
                if any(term in haystack for term in ("中药材", "药材", "饮片", "污泥", "污水处理厂")):
                    bonus -= 1.1
            if any(term in lowered_query for term in ("质量控制", "质检", "交付", "改造方案", "现场勘察", "发货", "工艺标准")):
                if any(
                    term in haystack
                    for term in (
                        "质检",
                        "交付",
                        "现场勘察",
                        "方案优化",
                        "发货",
                        "安装调试",
                        "工艺标准",
                    )
                ):
                    bonus += 1.0
                if any(term in haystack for term in ("全密闭", "无气体泄露", "尾气处理", "冷凝水", "排放", "监测")):
                    bonus += 0.75
                if "/news_28/807" in url or "/news_30/552" in url or "/news_30/583" in url:
                    bonus += 1.15
                if any(term in url for term in ("/pages_14/", "/pages_17/")):
                    bonus -= 0.25
            if any(term in lowered_query for term in ("技术原理", "核心技术", "工艺", "参数", "闭式循环", "40~60")):
                if any(term in haystack for term in ("40~60", "极干空气", "闭式循环", "高温热源", "除湿冷源", "热回收")):
                    bonus += 0.95
                if any(term in haystack for term in ("检测", "监测", "测试", "能效", "评估", "含水率", "温度", "湿度")):
                    bonus += 0.55
                if "/pages_14/" in url:
                    bonus += 1.0
                if "/news_28/787" in url or "/news_28/795" in url:
                    bonus += 0.55
        if query_intent == "company_capability":
            if any(term in title for term in ("简介", "优势", "技术创新", "案例", "解决方案")):
                bonus += 0.25
            if any(term in title for term in ("联系方式", "招聘", "视频", "在线计算器", "合作客户")):
                bonus -= 0.35
            if any(term in url for term in ("/pages_7/", "/pages_2/", "/pages_14/", "/cases_21/")):
                bonus += 0.22
            if any(term in url for term in ("/pages_31/", "/jobs_", "/videos_", "/photoes_19/", "/pages_15/")):
                bonus -= 0.32
            if any(term in (topic + normalized_query) for term in ("案例", "客户案例", "项目案例", "工程案例")):
                if "/cases_21/" in url:
                    bonus += 0.45
                if any(term in url for term in ("/pages_7/", "/pages_2/")):
                    bonus -= 0.1
        if query_intent == "company_service":
            if any(term in title for term in ("联系方式", "资料下载", "合作", "服务", "荣誉")):
                bonus += 0.18
        return bonus

    def _clip_citation_snippet(self, query: str, content: str, max_chars: int = 180) -> str:
        blocks = [block.strip() for block in re.split(r"[\n。！？；]+", content) if block.strip()]
        if not blocks:
            return content[:max_chars]

        query_tokens = self._tokenize(query)
        lowered_query = query.lower()

        def score(block: str) -> tuple[int, int]:
            lowered = block.lower()
            token_hits = sum(1 for token in query_tokens if token and token in lowered)
            semantic_hits = sum(
                1
                for token in ("案例", "项目", "优势", "技术", "要求", "标准", "通知", "指南")
                if token in block
            )
            footer_penalty = 0
            if any(
                noise in block
                for noise in ("COPYRIGHT", "版权所有", "全国服务热线", "在线留言", "微信公众号", "免费咨询")
            ):
                footer_penalty = 3
            if re.match(r"^[A-Za-z0-9 ,.;:'\"()\\-]+$", block) and any("\u4e00" <= ch <= "\u9fff" for ch in query):
                footer_penalty += 2
            if "优势" in lowered_query and any(
                phrase in block for phrase in ("高效节能", "零臭味", "模块化", "生产自动化", "降低生产成本")
            ):
                semantic_hits += 4
            if "技术" in lowered_query and any(
                phrase in block for phrase in ("40~60", "极干空气", "闭式循环", "低温干化", "高温热源")
            ):
                semantic_hits += 4
            if "案例" in lowered_query and any(
                phrase in block for phrase in ("广州九龙水质净化厂", "深圳五指耙自来水厂", "白塔污水处理厂")
            ):
                semantic_hits += 4
            return token_hits + semantic_hits - footer_penalty, min(len(block), max_chars)

        best_index = max(range(len(blocks)), key=lambda index: score(blocks[index]))
        best = blocks[best_index]
        if len(best) < 24 and best_index + 1 < len(blocks):
            best = "{0}。{1}".format(best, blocks[best_index + 1])
        return best[:max_chars]

    def _build_internal_snippet(
        self,
        *,
        query: str,
        content: str,
        doc: Dict[str, Any],
        query_hints: Dict[str, Any],
    ) -> str:
        query_intent = str(query_hints.get("query_intent", "")).strip().lower()
        url = str(doc.get("source_url", doc.get("doc_id", ""))).lower()
        if query_intent == "company_case" and "/cases_21/" in url:
            case_snippet = self._build_company_case_snippet(content)
            if case_snippet:
                return case_snippet
        if query_intent == "technical_general":
            technical_snippet = self._build_technical_snippet(query=query, content=content)
            if technical_snippet:
                return technical_snippet
        return self._clip_citation_snippet(query, content)

    def _build_technical_snippet(self, *, query: str, content: str) -> str:
        blocks = [block.strip() for block in re.split(r"[\n。！？；]+", content) if block.strip()]
        if not blocks:
            return ""

        lowered_query = query.lower()
        if any(token in lowered_query for token in ["质量控制", "质检", "交付", "改造方案", "现场勘察"]):
            for block in blocks:
                if any(
                    token in block
                    for token in ["现场勘察", "优化方案", "质检", "交付", "安装调试", "工艺标准"]
                ):
                    return block[:220]

        if any(token in lowered_query for token in ["场景", "痛点", "能耗", "热效率", "应用"]):
            for block in blocks:
                if any(
                    token in block
                    for token in ["天然气消耗量大", "热效率低", "痛点", "应用于食品加工", "改造方案"]
                ):
                    return block[:220]

        if any(token in lowered_query for token in ["技术原理", "核心技术", "工艺", "参数"]):
            for block in blocks:
                if any(
                    token in block
                    for token in ["40~60", "极干空气", "闭式循环", "高温热源", "除湿冷源", "全密闭"]
                ):
                    return block[:220]

        return ""

    def _build_company_case_snippet(self, content: str) -> str:
        focus_segment = self._select_case_focus_segment(content)
        source_text = focus_segment or content
        fields = []
        for label in [
            "项目名称",
            "项目名",
            "施工时间",
            "竣工通水时间",
            "污泥类型",
            "前端脱水方式",
            "干化工艺",
            "污泥干化目标含水率",
            "产泥量",
        ]:
            value = self._extract_case_field(source_text, label)
            if value:
                rendered = "{0}：{1}".format(label, value)
                if rendered not in fields:
                    fields.append(rendered)
        return "；".join(fields[:6])[:260]

    def _select_case_focus_segment(self, content: str) -> str:
        blocks = self._split_case_blocks(content)
        if not blocks:
            return ""
        preferred = self._pick_best_case_block(blocks)
        return preferred[:320]

    def _split_case_blocks(self, content: str) -> List[str]:
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        blocks: List[List[str]] = []
        current: List[str] = []
        started = False
        for line in lines:
            if any(token in line for token in ("在线计算器", "ONLINE", "全国服务热线", "微信公众号", "COPYRIGHT", "版权声明")):
                break
            starts_new = False
            if (
                current
                and not any(marker in line for marker in ("项目名称", "项目名", "施工时间", "竣工通水时间", "污泥类型", "前端脱水方式", "干化工艺", "污泥干化目标含水率", "产泥量", "湿污泥含水率"))
                and not line.endswith(("有限公司", "污水处理厂", "自来水厂", "工程"))
            ):
                starts_new = False
            if (
                current
                and (
                    line.endswith(("有限公司", "污水处理厂", "自来水厂", "工程"))
                    or line.startswith("项目名称")
                    or line.startswith("项目名")
                )
                and any(any(marker in existing for marker in ("施工时间", "污泥类型")) for existing in current)
            ):
                starts_new = True

            if starts_new:
                blocks.append(current)
                current = [line]
                started = True
                continue

            if line in {"工程案例", "客户案例"}:
                continue
            current.append(line)
            started = True

        if current and started:
            blocks.append(current)
        return ["\n".join(block) for block in blocks if block]

    def _pick_best_case_block(self, blocks: Sequence[str]) -> str:
        def score(block: str) -> tuple[int, int]:
            signals = sum(
                1
                for token in (
                    "项目名称",
                    "项目名",
                    "施工时间",
                    "污泥类型",
                    "前端脱水方式",
                    "干化工艺",
                    "污泥干化目标含水率",
                    "产泥量",
                )
                if token in block
            )
            industrial_bonus = 0
            if any(token in block for token in ("电镀", "表面处理", "工业污泥", "石油化工")):
                industrial_bonus += 3
            if any(token in block for token in ("有限公司", "项目名称", "项目名")):
                industrial_bonus += 1
            if any(token in block for token in ("前端脱水方式", "污泥干化目标含水率", "产泥量")):
                industrial_bonus += 1
            return signals + industrial_bonus, len(block)

        return max(blocks, key=score)

    def _extract_case_field(self, content: str, label: str) -> str:
        escaped = re.escape(label)
        next_label = r"(?:项目名称|项目名|施工时间|竣工通水时间|污泥类型|前端脱水方式|干化工艺|污泥干化目标含水率|产泥量)"
        pattern = r"{0}[：:]\s*(.*?)(?=(?:\n|{1}[：:]|$))".format(escaped, next_label)
        match = re.search(pattern, content, flags=re.S)
        if not match:
            return ""
        value = re.sub(r"\s+", "", match.group(1))
        return value.strip("；;，,。.")

    def _tokenize(self, query: str) -> List[str]:
        query = query.lower().strip()
        if not query:
            return []

        whitespace_tokens = [token for token in query.split() if token]
        if len(whitespace_tokens) > 1:
            return whitespace_tokens

        compact = "".join(query.split())
        if len(compact) <= 4:
            return [compact]

        char_tokens = {compact[i : i + 2] for i in range(len(compact) - 1)}
        char_tokens.add(compact)
        return sorted(char_tokens, key=len, reverse=True)

    def _normalize_queries(self, raw_queries: Iterable[Any], limit: int = 6) -> List[str]:
        normalized: List[str] = []
        seen = set()
        for item in raw_queries:
            value = " ".join(str(item).split()).strip()
            if not value or value in seen:
                continue
            normalized.append(value)
            seen.add(value)
        return normalized[:limit]

    def _normalize_doc_types(self, raw_doc_types: Iterable[Any]) -> List[str]:
        normalized: List[str] = []
        seen = set()
        for item in raw_doc_types:
            value = str(item).strip().lower()
            if not value or value in seen:
                continue
            normalized.append(value)
            seen.add(value)
        return normalized

    def _normalize_urls(self, raw_urls: Iterable[Any]) -> set[str]:
        normalized = set()
        for item in raw_urls:
            value = str(item).strip()
            if value:
                normalized.add(value)
        return normalized

    def _apply_global_limits(
        self,
        items: List[Dict[str, Any]],
        max_unique_docs: int,
        exclude_urls: set[str],
    ) -> List[Dict[str, Any]]:
        if not items:
            return items

        best_by_url: Dict[str, Dict[str, Any]] = {}
        passthrough_items: List[Dict[str, Any]] = []
        for item in items:
            url = str(item.get("url", "")).strip()
            if url and url in exclude_urls:
                continue
            if not url:
                passthrough_items.append(item)
                continue
            existing = best_by_url.get(url)
            item_score = float(item.get("score", item.get("rerank_score", 0.0)))
            existing_score = float(
                existing.get("score", existing.get("rerank_score", 0.0))
            ) if existing is not None else 0.0
            if existing is None:
                best_by_url[url] = item
                continue
            if item_score > existing_score:
                chosen = dict(item)
                chosen["summary"] = self._merge_item_text(
                    str(item.get("summary", "")),
                    str(existing.get("summary", "")),
                )
                chosen["excerpt"] = self._merge_item_text(
                    str(item.get("excerpt", "")),
                    str(existing.get("excerpt", "")),
                )
                best_by_url[url] = chosen
                continue
            existing["summary"] = self._merge_item_text(
                str(existing.get("summary", "")),
                str(item.get("summary", "")),
            )
            existing["excerpt"] = self._merge_item_text(
                str(existing.get("excerpt", "")),
                str(item.get("excerpt", "")),
            )

        ranked = sorted(
            list(best_by_url.values()),
            key=lambda item: float(item.get("score", item.get("rerank_score", 0.0))),
            reverse=True,
        )
        if max_unique_docs > 0:
            ranked = ranked[:max_unique_docs]

        if passthrough_items and (max_unique_docs <= 0 or len(ranked) < max_unique_docs):
            remaining = max(0, max_unique_docs - len(ranked)) if max_unique_docs > 0 else len(
                passthrough_items
            )
            ranked.extend(passthrough_items[:remaining])

        for index, item in enumerate(ranked, start=1):
            item["item_id"] = "internal-real-global-{0}".format(index)

        return ranked

    def _merge_item_text(self, primary: str, secondary: str) -> str:
        first = str(primary).strip()
        second = str(secondary).strip()
        if not first:
            return second
        if not second or second == first or second in first:
            return first
        if first in second:
            return second
        return "{0}；{1}".format(first.rstrip("；。 "), second.rstrip("；。 "))

    def _matches_doc_types(self, item: Dict[str, Any], doc_types: List[str]) -> bool:
        if not doc_types:
            return True
        doc_type = str(item.get("doc_type", "")).strip().lower()
        doc_subtype = str(item.get("doc_subtype", "")).strip().lower()
        preferred = set(doc_types)
        if doc_subtype and doc_subtype in preferred:
            return True
        return bool(doc_type) and doc_type in preferred

    def _filter_docs_by_type(
        self, docs: List[Dict[str, Any]], doc_types: List[str]
    ) -> List[Dict[str, Any]]:
        if not doc_types:
            return docs

        filtered = [doc for doc in docs if self._matches_doc_types(doc, doc_types)]
        return filtered or docs

    def _load_vector_store(self) -> FaissVectorStore | None:
        if self._validated_index_meta is None:
            return None

        vector_dir = Path(self.settings.vector_store_dir)
        index_path = vector_dir / "kb.index"
        metadata_path = vector_dir / "kb_chunks.json"
        if not index_path.exists() or not metadata_path.exists():
            return None
        try:
            return FaissVectorStore.load(index_path=index_path, metadata_path=metadata_path)
        except Exception:
            return None

    def _load_embedder(self) -> BaseEmbeddingBackend | None:
        if self._validated_index_meta is None:
            return None

        vector_dir = Path(self.settings.vector_store_dir)
        meta = self._validated_index_meta
        try:
            backend_name = str(meta.get("backend", "auto"))
            artifact_name = str(meta.get("artifact_path", ""))
            artifact_path = vector_dir / artifact_name if artifact_name else None
            model_name = str(meta.get("model_name", ""))
            device = str(meta.get("device", "cpu"))

            if artifact_path and artifact_path.exists():
                return resolve_embedding_backend(
                    backend_name=backend_name,
                    model_name=model_name,
                    device=device,
                    artifact_path=artifact_path,
                )
        except Exception:
            return None

        return None

    def _load_index_meta(self, docs: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        vector_dir = Path(self.settings.vector_store_dir)
        meta_path = vector_dir / INDEX_METADATA_FILENAME
        if not meta_path.exists():
            return None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

        source_signature = str(meta.get("source_signature", ""))
        if source_signature and source_signature != build_docs_signature(docs):
            return None

        return meta
