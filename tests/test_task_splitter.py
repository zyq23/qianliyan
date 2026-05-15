"""Tests for publish-plan splitting into executable content tasks."""

from datetime import datetime

from app.scheduler import TaskSplitter
from app.schemas.publish_plan import ContentTaskType, PublishPlan, PublishPlanItem
from app.schemas.task_card import ContentChannel


def test_task_splitter_builds_ordered_planned_tasks_from_publish_plan() -> None:
    plan = PublishPlan(
        name="五一前公众号推广计划",
        audience="工业客户",
        goal="围绕低温除湿干化能力连续输出市场推广内容",
        channel=ContentChannel.WECHAT,
        tone="professional",
        default_keywords=["吉康环境", "低温除湿干化"],
        items=[
            PublishPlanItem(
                topic="热泵行业最新政策与吉康机会",
                scheduled_for=datetime.fromisoformat("2026-04-25T09:00:00+08:00"),
                content_type=ContentTaskType.POLICY,
                keywords=["热泵"],
            ),
            PublishPlanItem(
                topic="低温除湿干化技术趋势观察",
                scheduled_for=datetime.fromisoformat("2026-04-24T09:00:00+08:00"),
                content_type=ContentTaskType.TECHNICAL,
                keywords=["技术趋势"],
            ),
        ],
    )

    tasks = TaskSplitter().split(plan)

    assert len(tasks) == 2
    assert [task.sequence for task in tasks] == [1, 2]
    assert [task.topic for task in tasks] == [
        "低温除湿干化技术趋势观察",
        "热泵行业最新政策与吉康机会",
    ]
    assert tasks[0].task_card.channel == ContentChannel.WECHAT
    assert tasks[0].task_card.tone == "professional"
    assert tasks[0].task_card.require_internal_knowledge is True
    assert tasks[0].task_card.require_external_research is True


def test_task_splitter_applies_content_type_specific_goal_keywords_and_requirements() -> None:
    plan = PublishPlan(
        name="行业内容计划",
        audience="渠道合作伙伴",
        goal="输出稳定的市场推广内容",
        default_keywords=["吉康"],
        notes=["输出结果需包含标题、正文、配图建议"],
        items=[
            PublishPlanItem(
                topic="协会大会释放了哪些市场信号",
                scheduled_for=datetime.fromisoformat("2026-05-01T10:00:00+08:00"),
                content_type=ContentTaskType.EVENT,
                extra_requirements=["突出事件后的市场机会判断"],
            ),
            PublishPlanItem(
                topic="低温除湿干化技术升级路径",
                scheduled_for=datetime.fromisoformat("2026-05-02T10:00:00+08:00"),
                content_type=ContentTaskType.TECHNICAL,
                angle="从技术升级与方案能力切入",
                require_external_research=False,
            ),
            PublishPlanItem(
                topic="最新节能政策对干化场景的影响",
                scheduled_for=datetime.fromisoformat("2026-05-03T10:00:00+08:00"),
                content_type=ContentTaskType.POLICY,
                goal_override="输出一篇公众号政策影响分析推文",
                keywords=["节能政策"],
            ),
        ],
    )

    tasks = TaskSplitter().split(plan)

    event_task, technical_task, policy_task = tasks

    assert event_task.task_card.goal == "输出一篇公众号事件解读推文"
    assert "事件" in event_task.task_card.keywords
    assert "突出事件与吉康业务、行业趋势的关联性" in event_task.task_card.extra_requirements
    assert "突出事件后的市场机会判断" in event_task.task_card.extra_requirements

    assert technical_task.task_card.goal == "输出一篇公众号技术解读推文"
    assert "技术" in technical_task.task_card.keywords
    assert technical_task.task_card.require_external_research is False
    assert "内容角度: 从技术升级与方案能力切入" in technical_task.task_card.extra_requirements

    assert policy_task.task_card.goal == "输出一篇公众号政策影响分析推文"
    assert "政策" in policy_task.task_card.keywords
    assert "节能政策" in policy_task.task_card.keywords
    assert "给出政策影响、落地建议与业务关联分析" in policy_task.task_card.extra_requirements
