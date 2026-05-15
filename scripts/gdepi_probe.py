"""Probe current public accessibility of gdepi.com content routes.

This does not ingest content. It records whether the known dynamic routes
expose stable detail/list pages or only shell HTML.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


TEST_URLS = [
    "http://www.gdepi.com/",
    "http://www.gdepi.com/article/22_-1_0_0.html?siteId=168&jumpType=1",
    "http://www.gdepi.com/article/55_-1_0_0.html?siteId=168&jumpType=1",
    "http://www.gdepi.com/article/13_-1_0_0.html?siteId=168&jumpType=1",
]

ASSET_PATTERN = re.compile(r'https://static\.xiehuiyi\.com[^"\']+\.js')


def _shell_like(html: str) -> bool:
    if "window.__NUXT__" not in html:
        return False
    if re.search(r"<a[^>]+href=", html, flags=re.I):
        return False
    return True


def _waf_blocked(body: str) -> bool:
    markers = [
        "请求已被站点的安全策略拦截",
        "Restricted Access",
        "Protected by Tencent Cloud EdgeOne",
        "EdgeOne",
    ]
    return any(marker in body for marker in markers)


def _extract_asset_urls(html: str) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for match in ASSET_PATTERN.findall(html):
        if match in seen:
            continue
        urls.append(match)
        seen.add(match)
    return urls


def _probe_asset(url: str, headers: dict[str, str]) -> dict[str, object]:
    try:
        response = requests.get(url, timeout=20, headers=headers)
        body = response.text
        return {
            "url": url,
            "status_code": response.status_code,
            "body_length": len(body),
            "waf_blocked": _waf_blocked(body),
            "contains_route_logic": "/article/" in body or "getCategorySns" in body,
        }
    except Exception as exc:
        return {"url": url, "error": repr(exc)}


def main() -> None:
    results = []
    headers = {"User-Agent": "Mozilla/5.0"}
    homepage_html = ""
    for url in TEST_URLS:
        try:
            response = requests.get(url, timeout=20, headers=headers)
            html = response.text
            if url == TEST_URLS[0]:
                homepage_html = html
            results.append(
                {
                    "url": url,
                    "status_code": response.status_code,
                    "final_url": response.url,
                    "html_length": len(html),
                    "waf_blocked": _waf_blocked(html),
                    "has_nuxt_state": "window.__NUXT__" in html,
                    "has_visible_anchor_links": bool(re.search(r"<a[^>]+href=", html, flags=re.I)),
                    "shell_like_only": _shell_like(html),
                    "has_category_name": "categoryName:" in html,
                    "sample_flags": {
                        "资讯中心": "资讯中心" in html,
                        "法规政策": "法规政策" in html,
                        "行业资讯": "行业资讯" in html,
                        "协会通知": "协会通知" in html,
                    },
                }
            )
        except Exception as exc:
            results.append({"url": url, "error": repr(exc)})

    asset_urls = _extract_asset_urls(homepage_html)
    asset_results = [
        _probe_asset(url, headers)
        for url in asset_urls[:6]
    ]

    payload = {
        "site": "gdepi.com",
        "summary": (
            "Current probe checks whether gdepi routes expose stable crawlable content, "
            "only Nuxt shell HTML, or WAF-blocked JS/assets."
        ),
        "results": results,
        "asset_probe": {
            "asset_count": len(asset_urls),
            "sample_assets": asset_results,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
