"""Tests for natural-language publish-plan parsing."""

from datetime import datetime

from app.scheduler import PublishPlanBuilder
from app.schemas.publish_plan import ContentTaskType


def test_publish_plan_builder_parses_multiple_clauses_and_content_types() -> None:
    builder = PublishPlanBuilder(
        base_time=datetime.fromisoformat("2026-04-23T08:00:00+08:00")
    )

    plan = builder.build_from_message(
        "下周一 09:00 发一篇热泵政策解读公众号文章；下周三 10:30 做一期低温除湿干化技术方案文章"
    )

    assert len(plan.items) == 2
    assert plan.items[0].content_type == ContentTaskType.POLICY
    assert plan.items[0].scheduled_for.isoformat() == "2026-04-27T09:00:00+08:00"
    assert "热泵政策解读" in plan.items[0].topic
    assert plan.items[1].content_type == ContentTaskType.TECHNICAL
    assert plan.items[1].scheduled_for.isoformat() == "2026-04-29T10:30:00+08:00"


def test_publish_plan_builder_falls_back_to_immediate_single_item_when_schedule_is_missing() -> None:
    base_time = datetime.fromisoformat("2026-04-23T08:00:00+08:00")
    builder = PublishPlanBuilder(base_time=base_time)

    plan = builder.build_from_message("帮我做一个低温除湿干化行业动态内容计划")

    assert len(plan.items) == 1
    assert plan.items[0].scheduled_for.isoformat() == "2026-04-23T09:00:00+08:00"
    assert plan.items[0].content_type == ContentTaskType.EVENT


def test_publish_plan_builder_splits_chinese_comma_delimited_schedule_clauses() -> None:
    builder = PublishPlanBuilder(
        base_time=datetime.fromisoformat("2026-05-07T08:00:00+08:00")
    )

    plan = builder.build_from_message(
        "下周一09:00发一篇热泵政策解读公众号文章，周三15:00发一篇热泵技术趋势文章"
    )

    assert len(plan.items) == 2
    assert [item.topic for item in plan.items] == ["热泵政策解读", "热泵技术趋势"]
