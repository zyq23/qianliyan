"""Expand local KB from sitemap-backed sources with lightweight filters.

Example:
    ./qianliyan/bin/python3.11 scripts/expand_kb_from_sitemaps.py \
      --gdjikang-limit 120 \
      --chpa-limit 80 \
      --rebuild-index
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.rag.indexer import build_kb_index
from scripts.ingest_kb import extract_document, should_keep_document

SITEMAP_SOURCES = {
    "gdjikang": "https://www.gdjikang.com/sitemap.xml",
    "chpa": "https://www.chpa.org.cn/sitemap.xml",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Expand KB from sitemap sources.")
    parser.add_argument("--gdjikang-limit", type=int, default=120, help="Max gdjikang docs to ingest.")
    parser.add_argument("--chpa-limit", type=int, default=80, help="Max chpa docs to ingest.")
    parser.add_argument("--kb-dir", default="", help="Optional kb_processed override.")
    parser.add_argument("--vector-dir", default="", help="Optional vector_store override.")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild vector index after ingest.")
    return parser


def _load_sitemap_urls(url: str) -> list[str]:
    text = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    root = ET.fromstring(text)
    return [element.text.strip() for element in root.iter() if element.tag.endswith("loc") and element.text]


def _keep_gdjikang_url(url: str) -> bool:
    if url.rstrip("/") == "https://www.gdjikang.com":
        return False
    if "-page-" in url:
        return False
    if any(blocked in url for blocked in ["/photoes_", "/jobs_", "/videos_", "/down_80/", "/pages_15/"]):
        return False
    return any(token in url for token in ["/pages_", "/cases_", "/news_"])


def _keep_chpa_url(url: str) -> bool:
    if url.rstrip("/") == "https://www.chpa.org.cn":
        return False
    if "-page-" in url:
        return False
    return "/news/" in url


def _priority(url: str) -> tuple[int, int]:
    if "gdjikang.com" in url:
        if "/cases_" in url and url.endswith(".html"):
            return (0, 0)
        if "/cases_" in url:
            return (1, 0)
        if "/pages_" in url:
            return (2, 0)
        if "/news_" in url and url.endswith(".html"):
            return (3, 0)
        return (4, 0)
    if "chpa.org.cn" in url:
        if "/detail/" in url:
            return (0, 0)
        return (1, 0)
    return (9, 0)


def _iter_candidate_urls(source_id: str) -> list[str]:
    urls = _load_sitemap_urls(SITEMAP_SOURCES[source_id])
    if source_id == "gdjikang":
        urls = [url for url in urls if _keep_gdjikang_url(url)]
    elif source_id == "chpa":
        urls = [url for url in urls if _keep_chpa_url(url)]
    urls = sorted(set(urls), key=_priority)
    return urls


def _next_doc_path(kb_dir: Path) -> Path:
    existing = sorted(kb_dir.glob("doc-*.json"))
    next_index = 1
    if existing:
        stem = existing[-1].stem
        try:
            next_index = int(stem.split("-")[-1]) + 1
        except ValueError:
            next_index = len(existing) + 1
    return kb_dir / "doc-{0:04d}.json".format(next_index)


def _existing_urls(kb_dir: Path) -> set[str]:
    seen: set[str] = set()
    for path in kb_dir.glob("doc-*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        url = str(payload.get("source_url") or payload.get("doc_id") or "").strip()
        if url:
            seen.add(url)
    return seen


def _ingest_urls(urls: list[str], *, kb_dir: Path, limit: int) -> dict[str, object]:
    written = 0
    checked = 0
    kept: list[dict[str, str]] = []
    existing = _existing_urls(kb_dir)

    with requests.Session() as session:
        session.headers.update({"User-Agent": "Mozilla/5.0"})
        for url in urls:
            if written >= limit:
                break
            if url in existing:
                continue
            checked += 1
            try:
                response = session.get(url, timeout=18)
                if response.status_code != 200:
                    continue
                doc = extract_document(response.text, str(response.url))
                doc_url = str(doc.get("source_url", "")).strip()
                if not doc_url or doc_url in existing:
                    continue
                if not should_keep_document(doc):
                    continue
                if _looks_like_expand_noise(doc):
                    continue
                output_path = _next_doc_path(kb_dir)
                output_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
                existing.add(doc_url)
                written += 1
                kept.append(
                    {
                        "title": doc.get("title", ""),
                        "url": doc_url,
                        "doc_type": doc.get("doc_type", ""),
                        "doc_subtype": doc.get("doc_subtype", ""),
                    }
                )
            except Exception:
                continue

    return {"checked": checked, "written": written, "examples": kept[:20]}


def _looks_like_expand_noise(doc: dict[str, object]) -> bool:
    title = str(doc.get("title", "")).strip()
    content = str(doc.get("content", "")).strip()
    url = str(doc.get("source_url", "")).strip().lower()
    doc_type = str(doc.get("doc_type", "")).strip().lower()
    doc_subtype = str(doc.get("doc_subtype", "")).strip().lower()

    if "gdjikang.com" in url:
        if any(term in title for term in ["见证发货", "发货快讯", "重磅出货", "签约", "荣誉称号", "热烈祝贺"]):
            if doc_subtype != "internal.case_collection":
                return True
        if any(term in title for term in ["价格", "违法犯罪典型案例", "版权声明"]):
            return True
        if doc_type == "policy" and not any(term in content for term in ["标准", "规范", "通知", "指南", "要求"]):
            return True

    if "chpa.org.cn" in url:
        if doc_type == "event" and doc_subtype not in {"event.forum", "event.annual_meeting"}:
            return True
        if any(term in title for term in ["优秀合伙人峰会", "庆典", "巡检", "温暖校园"]):
            return True

    return False


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()

    kb_dir = Path(args.kb_dir or settings.kb_processed_dir)
    vector_dir = Path(args.vector_dir or settings.vector_store_dir)
    kb_dir.mkdir(parents=True, exist_ok=True)

    gdjikang_urls = _iter_candidate_urls("gdjikang")
    chpa_urls = _iter_candidate_urls("chpa")

    gdjikang_result = _ingest_urls(gdjikang_urls, kb_dir=kb_dir, limit=args.gdjikang_limit)
    chpa_result = _ingest_urls(chpa_urls, kb_dir=kb_dir, limit=args.chpa_limit)

    payload: dict[str, object] = {
        "kb_dir": str(kb_dir),
        "vector_dir": str(vector_dir),
        "gdjikang": gdjikang_result,
        "chpa": chpa_result,
        "rebuild_index": False,
    }

    if args.rebuild_index:
        payload["rebuild_index"] = True
        payload["index_result"] = build_kb_index(
            kb_processed_dir=str(kb_dir),
            vector_store_dir=str(vector_dir),
            embedding_backend="tfidf",
            embedding_model=settings.kb_embedding_model,
            embedding_device=settings.kb_embedding_device,
        )

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
