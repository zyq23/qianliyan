"""Build publish plans from lightweight natural-language requests."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import List, Optional

from app.schemas.publish_plan import ContentTaskType, PublishPlan, PublishPlanItem
from app.schemas.task_card import ContentChannel


class PublishPlanBuilder:
    """Rule-based publish-plan parser for the competition mainline."""

    DEFAULT_HOUR = 9
    WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}

    def __init__(self, *, base_time: Optional[datetime] = None) -> None:
        self.base_time = base_time

    def build_from_message(self, user_message: str) -> PublishPlan:
        base_time = self.base_time or datetime.now().astimezone()
        clauses = self._split_clauses(user_message)
        items = [
            self._build_plan_item(clause=clause, base_time=base_time)
            for clause in clauses
            if clause.strip()
        ]
        if not items:
            items = [self._build_plan_item(clause=user_message, base_time=base_time)]
        return PublishPlan(
            name=self._build_plan_name(user_message, items),
            audience="行业从业者",
            goal="执行公众号发布计划并自动生成市场推广内容",
            channel=ContentChannel.WECHAT,
            require_internal_knowledge=True,
            require_external_research=True,
            items=items,
            notes=["生成结果需包含标题、正文、配图建议、基础评估与修改建议"],
        )

    def _build_plan_item(self, *, clause: str, base_time: datetime) -> PublishPlanItem:
        content_type = self._infer_content_type(clause)
        scheduled_for = self._extract_datetime(clause, base_time=base_time)
        topic = self._extract_topic(clause, content_type=content_type)
        angle = self._infer_angle(content_type)
        return PublishPlanItem(
            topic=topic,
            scheduled_for=scheduled_for,
            content_type=content_type,
            angle=angle,
            keywords=self._infer_keywords(clause, content_type=content_type),
        )

    def _split_clauses(self, user_message: str) -> List[str]:
        normalized = str(user_message).replace("；", ";").replace("\n", ";")
        normalized = re.sub(
            r"[，,](?=\s*(?:下周|本周|这周|周|星期|今天|明天|后天|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}月\d{1,2}))",
            ";",
            normalized,
        )
        if ";" in normalized:
            return [item.strip(" ，。") for item in normalized.split(";") if item.strip(" ，。")]
        return [normalized.strip()]

    def _infer_content_type(self, text: str) -> ContentTaskType:
        normalized = str(text)
        if any(keyword in normalized for keyword in ("政策", "通知", "标准", "指南", "解读")):
            return ContentTaskType.POLICY
        if any(keyword in normalized for keyword in ("技术", "方案", "应用", "产品", "工艺")):
            return ContentTaskType.TECHNICAL
        return ContentTaskType.EVENT

    def _extract_datetime(self, text: str, *, base_time: datetime) -> datetime:
        tzinfo = base_time.tzinfo
        explicit = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})(?:\s+(\d{1,2}:\d{2}))?", text)
        if explicit:
            hour, minute = self._parse_clock(explicit.group(4))
            return datetime(
                int(explicit.group(1)),
                int(explicit.group(2)),
                int(explicit.group(3)),
                hour,
                minute,
                tzinfo=tzinfo,
            )

        month_day = re.search(r"(\d{1,2})月(\d{1,2})[日号]?(?:\s*(\d{1,2}:\d{2}))?", text)
        if month_day:
            hour, minute = self._parse_clock(month_day.group(3))
            return datetime(
                base_time.year,
                int(month_day.group(1)),
                int(month_day.group(2)),
                hour,
                minute,
                tzinfo=tzinfo,
            )

        if "后天" in text:
            target = base_time + timedelta(days=2)
            hour, minute = self._parse_clock(self._extract_clock(text))
            return target.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if "明天" in text:
            target = base_time + timedelta(days=1)
            hour, minute = self._parse_clock(self._extract_clock(text))
            return target.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if "今天" in text:
            hour, minute = self._parse_clock(self._extract_clock(text))
            return base_time.replace(hour=hour, minute=minute, second=0, microsecond=0)

        weekday_match = re.search(
            r"(下周|本周|这周|周|星期)([一二三四五六日天])(?:\s*(\d{1,2}:\d{2}))?",
            text,
        )
        if weekday_match:
            target = self._resolve_weekday(
                base_time=base_time,
                target_weekday=self.WEEKDAY_MAP[weekday_match.group(2)],
                next_week=weekday_match.group(1) == "下周",
            )
            hour, minute = self._parse_clock(weekday_match.group(3))
            return target.replace(hour=hour, minute=minute, second=0, microsecond=0)

        hour, minute = self._parse_clock(self._extract_clock(text))
        return base_time.replace(hour=hour, minute=minute, second=0, microsecond=0)

    def _resolve_weekday(
        self,
        *,
        base_time: datetime,
        target_weekday: int,
        next_week: bool,
    ) -> datetime:
        current_weekday = base_time.weekday()
        delta = target_weekday - current_weekday
        if next_week:
            delta += 7 if delta <= 0 else 7
        elif delta < 0:
            delta += 7
        return base_time + timedelta(days=delta)

    def _parse_clock(self, clock_text: Optional[str]) -> tuple[int, int]:
        if not clock_text:
            return self.DEFAULT_HOUR, 0
        hour_text, minute_text = clock_text.split(":")
        return int(hour_text), int(minute_text)

    def _extract_clock(self, text: str) -> Optional[str]:
        match = re.search(r"(\d{1,2}:\d{2})", text)
        return match.group(1) if match else None

    def _extract_topic(self, text: str, *, content_type: ContentTaskType) -> str:
        cleaned = str(text)
        patterns = (
            r"\d{4}-\d{1,2}-\d{1,2}(?:\s+\d{1,2}:\d{2})?",
            r"\d{1,2}月\d{1,2}[日号]?(?:\s*\d{1,2}:\d{2})?",
            r"(下周|本周|这周|周|星期)[一二三四五六日天](?:\s*\d{1,2}:\d{2})?",
            r"(今天|明天|后天)(?:\s*\d{1,2}:\d{2})?",
        )
        for pattern in patterns:
            cleaned = re.sub(pattern, " ", cleaned)
        fillers = (
            "帮我做一个",
            "帮我安排",
            "发布计划",
            "内容计划",
            "排期",
            "发一篇",
            "做一期",
            "安排一篇",
            "公众号",
            "推文",
            "文章",
            "在",
        )
        for item in fillers:
            cleaned = cleaned.replace(item, " ")
        topic = " ".join(cleaned.split()).strip(" ，。")
        if topic:
            return topic
        mapping = {
            ContentTaskType.EVENT: "行业事件推广内容",
            ContentTaskType.TECHNICAL: "技术方案推广内容",
            ContentTaskType.POLICY: "政策解读推广内容",
        }
        return mapping[content_type]

    def _infer_keywords(self, text: str, *, content_type: ContentTaskType) -> List[str]:
        defaults = {
            ContentTaskType.EVENT: ["事件", "行业动态"],
            ContentTaskType.TECHNICAL: ["技术", "方案"],
            ContentTaskType.POLICY: ["政策", "解读"],
        }
        keywords = list(defaults[content_type])
        for token in ("热泵", "低温除湿干化", "吉康", "节能", "政策", "技术", "行业"):
            if token in text and token not in keywords:
                keywords.append(token)
        return keywords

    def _infer_angle(self, content_type: ContentTaskType) -> str:
        mapping = {
            ContentTaskType.EVENT: "从事件信号与市场机会切入",
            ContentTaskType.TECHNICAL: "从技术升级与方案落地切入",
            ContentTaskType.POLICY: "从政策影响与落地建议切入",
        }
        return mapping[content_type]

    def _build_plan_name(self, user_message: str, items: List[PublishPlanItem]) -> str:
        if items:
            seed = items[0].topic
        else:
            seed = str(user_message).strip()
        seed = seed[:18].strip() or "公众号"
        return "{0}发布计划".format(seed)
