"""Tests for the dedicated external coverage demo CLI helpers."""

from argparse import Namespace

import pytest

from app.external_coverage_main import (
    build_coverage_table,
    render_external_coverage_report,
    run_external_coverage_demo,
)


def _build_args(**overrides) -> Namespace:
    base = {
        "topic": "热泵行业政策动态",
        "keywords": ["热泵", "政策", "趋势"],
        "audience": "市场推广负责人",
        "goal": "输出真实来源 coverage 专项演示",
        "query_intent": "policy_guide",
        "task_type": "trend",
        "max_results": 3,
        "source_limit": 6,
        "json": False,
        "use_real_tools": True,
    }
    base.update(overrides)
    return Namespace(**base)


class FakeClient:
    def search(
        self,
        *,
        query,
        search_depth,
        topic,
        max_results,
        include_domains,
        include_raw_content,
        timeout,
    ):
        domain = include_domains[0]
        if domain == "gov.cn":
            return {
                "results": [
                    {
                        "title": "国务院办公厅关于推进热泵应用的通知",
                        "content": "围绕热泵应用推广、节能改造和重点场景落地提出部署。",
                        "url": "https://www.gov.cn/zhengce/2026-04/01/content_123.htm",
                        "published_date": "2026-04-01",
                    }
                ]
            }
        if domain == "ndrc.gov.cn":
            return {
                "results": [
                    {
                        "title": "国家发展改革委印发热泵应用实施指南",
                        "content": "提出热泵推广路径、重点行业应用方向和实施机制。",
                        "url": "https://www.ndrc.gov.cn/xxgk/zcfb/tz/202604/t20260402_123.html",
                        "published_date": "2026-04-02",
                    }
                ]
            }
        if domain == "miit.gov.cn":
            return {
                "results": [
                    {
                        "title": "工业和信息化部发布热泵产业发展指导意见",
                        "content": "围绕高端装备、工业热泵和绿色制造提出指导意见。",
                        "url": "https://www.miit.gov.cn/zwgk/zcwj/wjfb/art/2026/art_123.html",
                        "published_date": "2026-04-03",
                    }
                ]
            }
        if domain == "std.samr.gov.cn":
            return {
                "results": [
                    {
                        "title": "热泵安装、维修、存储和运输技术要求国家标准",
                        "content": "国家标准明确安装、维修、存储和运输等关键技术要求。",
                        "url": "https://std.samr.gov.cn/gb/search/gbDetailed?id=std-123456",
                        "published_date": "2026-04-04",
                    }
                ]
            }
        if domain == "chpa.org.cn":
            return {
                "results": [
                    {
                        "title": "热泵行业高质量发展论坛召开",
                        "content": "论坛围绕热泵行业发展趋势和应用案例展开交流。",
                        "url": "https://www.chpa.org.cn/news/detail/9001.html",
                        "published_date": "2026-04-05",
                    }
                ]
            }
        if domain == "news.cn":
            return {
                "results": [
                    {
                        "title": "热泵产业观察：政策与市场双轮驱动",
                        "content": "新华社关注热泵产业政策推进和市场扩容。",
                        "url": "https://www.news.cn/energy/20260406/abcdef.htm",
                        "published_date": "2026-04-06",
                    }
                ]
            }
        return {"results": []}


def test_run_external_coverage_demo_reports_all_six_registered_sources() -> None:
    payload = run_external_coverage_demo(_build_args(), client=FakeClient())

    assert payload["source_coverage_count"] == 6
    assert len(payload["source_coverage_details"]) == 6
    assert len(payload["selected_sources"]) == 6
    assert payload["rewritten_queries"]
    by_source = {item["source_id"]: item for item in payload["source_coverage_details"]}
    assert by_source["gov_cn_policy"]["matched_titles"] == ["国务院办公厅关于推进热泵应用的通知"]
    assert by_source["samr_standard"]["matched_doc_subtypes"] == ["policy.standard"]
    assert "title_notice_term=通知" in by_source["gov_cn_policy"]["matched_reason_lines"][0]


def test_render_external_coverage_report_includes_table_and_hit_titles() -> None:
    payload = run_external_coverage_demo(_build_args(), client=FakeClient())

    table = build_coverage_table(payload)
    report = render_external_coverage_report(payload)

    assert "| source_id | category | hit | matched_items | doc_subtypes | domains |" in table
    assert "gov_cn_policy" in report
    assert "coverage_table:" in report
    assert "hit_details:" in report
    assert "国务院办公厅关于推进热泵应用的通知" in report
    assert "reasons:" in report


def test_run_external_coverage_demo_requires_explicit_real_mode() -> None:
    with pytest.raises(RuntimeError, match="--use-real-tools"):
        run_external_coverage_demo(_build_args(use_real_tools=False))
