"""Tests for KB ingest domain seeding and company-site extraction assumptions."""

from scripts.ingest_kb import SEED_URLS
from scripts.gdepi_probe import _extract_asset_urls, _waf_blocked


def test_ingest_seeds_include_jikang_company_site() -> None:
    assert "https://www.gdjikang.com/" in SEED_URLS
    assert "http://www.gdepi.com/" not in SEED_URLS


def test_gdepi_probe_detects_edgeone_waf_page() -> None:
    blocked_html = "请求已被站点的安全策略拦截。由 Tencent Cloud EdgeOne 提供防护"
    assert _waf_blocked(blocked_html) is True


def test_gdepi_probe_extracts_static_asset_urls() -> None:
    html = """
    <script src="https://static.xiehuiyi.com/pcWeb_nuxt3/prod/_nuxt/entry.js"></script>
    <script src="https://static.xiehuiyi.com/pcWeb_nuxt3/prod/_nuxt/index.js"></script>
    <script src="https://static.xiehuiyi.com/pcWeb_nuxt3/prod/_nuxt/index.js"></script>
    """
    assert _extract_asset_urls(html) == [
        "https://static.xiehuiyi.com/pcWeb_nuxt3/prod/_nuxt/entry.js",
        "https://static.xiehuiyi.com/pcWeb_nuxt3/prod/_nuxt/index.js",
    ]
