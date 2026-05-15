"""ChatDoc knowledge-base retrieval tool."""

from __future__ import annotations

import base64
import hashlib
import hmac
from time import time
from typing import Any, Dict, Iterable, List

import httpx

from app.config import Settings, get_settings
from app.tools.base import BaseTool, ToolResult


class ChatDocKnowledgeBaseSearchTool(BaseTool):
    """Retrieve internal evidence from iFlytek ChatDoc file/repo search."""

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(
            name="chatdoc_kb_search",
            description="Search iFlytek ChatDoc knowledge base as internal retrieval backend.",
        )
        self.settings = settings or get_settings()

    async def run(self, **kwargs: Any) -> ToolResult:
        queries = self._normalize_queries(kwargs.get("queries", []))
        if not queries:
            return ToolResult(
                tool_name=self.name,
                success=True,
                data={"items": [], "count": 0, "mode": "chatdoc"},
            )

        if not self.settings.chatdoc_ready:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error="ChatDoc is not configured. Missing appId/apiSecret/repoId-or-fileIds.",
                data={"items": [], "count": 0},
            )

        top_n = int(kwargs.get("top_k", 3) or self.settings.chatdoc_top_n or 5)
        payload_base = self._build_search_payload(top_n=top_n)
        headers = self._build_auth_headers()
        timeout = float(self.settings.request_timeout_seconds)
        items: List[Dict[str, Any]] = []

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                for query_index, query in enumerate(queries):
                    payload = dict(payload_base)
                    payload["content"] = query
                    response = await client.post(
                        self._search_url(),
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    body = response.json()
                    code = int(body.get("code", -1))
                    if code != 0:
                        return ToolResult(
                            tool_name=self.name,
                            success=False,
                            error="ChatDoc vector search failed with code {0}: {1}".format(
                                code, body.get("desc", "")
                            ),
                            data={"items": [], "count": 0},
                        )
                    for item_index, row in enumerate(body.get("data", [])[:top_n], start=1):
                        content = str(row.get("content", "")).strip()
                        file_id = str(row.get("fileId", "")).strip()
                        chunk_index = row.get("index", row.get("dataIndex", -1))
                        score = float(row.get("score", 0.0))
                        excerpt = self._clip_excerpt(content)
                        items.append(
                            {
                                "item_id": "chatdoc-{0}-{1}".format(query_index + 1, item_index),
                                "title": "ChatDoc文件 {0} 分块#{1}".format(
                                    file_id or "unknown", chunk_index
                                ),
                                "summary": excerpt,
                                "source_type": "internal",
                                "source_name": "iFlytek ChatDoc",
                                "source_id": "chatdoc_repo",
                                "source_category": "internal",
                                "coverage_hit": True,
                                "query": query,
                                "url": "chatdoc://file/{0}#chunk-{1}".format(
                                    file_id or "unknown",
                                    chunk_index,
                                ),
                                "tags": ["chatdoc", "wiki", str(row.get("type", "vector"))],
                                "score": score,
                                "excerpt": excerpt,
                                "published_at": "",
                                "doc_type": "internal",
                                "doc_subtype": "internal.technical",
                                "subtype_reason": "Retrieved from ChatDoc vector search.",
                            }
                        )
        except Exception as exc:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error="ChatDoc request failed: {0}".format(exc),
                data={"items": [], "count": 0},
            )

        deduped = self._dedupe_items(items)
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "items": deduped,
                "count": len(deduped),
                "mode": "chatdoc",
                "query_strategy": "chatdoc_vector_search",
            },
        )

    def _normalize_queries(self, raw_queries: Iterable[Any], limit: int = 6) -> List[str]:
        deduped: List[str] = []
        seen = set()
        for item in raw_queries:
            normalized = " ".join(str(item).split()).strip()
            if not normalized or normalized in seen:
                continue
            deduped.append(normalized)
            seen.add(normalized)
        return deduped[:limit]

    def _search_url(self) -> str:
        return "https://{0}/openapi/v1/vector/search".format(self.settings.chatdoc_domain)

    def _build_auth_headers(self) -> Dict[str, str]:
        app_id = self.settings.chatdoc_effective_app_id
        secret = self.settings.chatdoc_effective_api_secret
        timestamp = str(int(time()))
        digest = hashlib.md5("{0}{1}".format(app_id, timestamp).encode("utf-8")).hexdigest()
        signature = base64.b64encode(
            hmac.new(
                secret.encode("utf-8"),
                digest.encode("utf-8"),
                digestmod=hashlib.sha1,
            ).digest()
        ).decode("utf-8")
        return {
            "appId": app_id,
            "timestamp": timestamp,
            "signature": signature,
        }

    def _build_search_payload(self, *, top_n: int) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "topN": max(1, min(top_n, 10)),
            "embedding": True,
            "es": False,
            "chatExtends": {
                "retrievalFilterPolicy": "REGULAR",
            },
        }
        if self.settings.chatdoc_default_repo_id:
            payload["repoId"] = self.settings.chatdoc_default_repo_id
        else:
            payload["fileIds"] = self.settings.chatdoc_file_ids
        return payload

    def _clip_excerpt(self, content: str, max_chars: int = 220) -> str:
        normalized = " ".join(content.split()).strip()
        if len(normalized) <= max_chars:
            return normalized
        return normalized[:max_chars].rstrip() + "..."

    def _dedupe_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        best_by_url: Dict[str, Dict[str, Any]] = {}
        for item in items:
            url = str(item.get("url", "")).strip()
            if not url:
                continue
            current = best_by_url.get(url)
            if current is None or float(item.get("score", 0.0)) > float(current.get("score", 0.0)):
                best_by_url[url] = item
        return sorted(
            best_by_url.values(),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )
