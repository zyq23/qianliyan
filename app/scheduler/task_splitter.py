"""Deterministic splitter from publish plans into executable TaskCards."""

from __future__ import annotations

from typing import List

from app.schemas.publish_plan import ContentTaskType, PlannedTask, PublishPlan, PublishPlanItem
from app.schemas.task_card import TaskCard


class TaskSplitter:
    """Convert a publish plan into ordered planned tasks.

    This is intentionally rule-based for now so we can land the competition
    mainline first: "publish plan -> executable content tasks".
    """

    CONTENT_TYPE_KEYWORDS = {
        ContentTaskType.EVENT: ["事件", "行业动态", "热点"],
        ContentTaskType.TECHNICAL: ["技术", "方案", "应用"],
        ContentTaskType.POLICY: ["政策", "解读", "落地建议"],
    }

    CONTENT_TYPE_GOALS = {
        ContentTaskType.EVENT: "输出一篇公众号事件解读推文",
        ContentTaskType.TECHNICAL: "输出一篇公众号技术解读推文",
        ContentTaskType.POLICY: "输出一篇公众号政策解读推文",
    }

    CONTENT_TYPE_REQUIREMENTS = {
        ContentTaskType.EVENT: ["突出事件与吉康业务、行业趋势的关联性"],
        ContentTaskType.TECHNICAL: ["结合企业方案能力与外部技术进展组织内容"],
        ContentTaskType.POLICY: ["给出政策影响、落地建议与业务关联分析"],
    }

    def split(self, plan: PublishPlan) -> List[PlannedTask]:
        ordered_items = sorted(plan.items, key=lambda item: item.scheduled_for)
        planned_tasks: List[PlannedTask] = []
        for sequence, item in enumerate(ordered_items, start=1):
            task_card = self._build_task_card(plan=plan, item=item)
            planned_tasks.append(
                PlannedTask(
                    plan_id=plan.plan_id,
                    plan_name=plan.name,
                    sequence=sequence,
                    scheduled_for=item.scheduled_for,
                    content_type=item.content_type,
                    topic=item.topic,
                    task_card=task_card,
                )
            )
        return planned_tasks

    def _build_task_card(self, *, plan: PublishPlan, item: PublishPlanItem) -> TaskCard:
        goal = item.goal_override.strip() or self.CONTENT_TYPE_GOALS[item.content_type]
        extra_requirements = [
            "计划名称: {0}".format(plan.name),
            "计划发布时间: {0}".format(item.scheduled_for.isoformat()),
            "内容类型: {0}".format(item.content_type.value),
        ]
        if item.angle:
            extra_requirements.append("内容角度: {0}".format(item.angle))
        extra_requirements.extend(self.CONTENT_TYPE_REQUIREMENTS[item.content_type])
        extra_requirements.extend(plan.notes)
        extra_requirements.extend(item.extra_requirements)

        return TaskCard(
            topic=item.topic,
            audience=plan.audience,
            goal=goal,
            channel=plan.channel,
            keywords=self._merge_keywords(
                plan.default_keywords,
                self.CONTENT_TYPE_KEYWORDS[item.content_type],
                item.keywords,
            ),
            tone=plan.tone,
            require_internal_knowledge=self._resolve_internal_requirement(plan=plan, item=item),
            require_external_research=self._resolve_external_requirement(plan=plan, item=item),
            extra_requirements=self._dedupe(extra_requirements),
        )

    def _resolve_internal_requirement(self, *, plan: PublishPlan, item: PublishPlanItem) -> bool:
        if item.require_internal_knowledge is not None:
            return item.require_internal_knowledge
        return plan.require_internal_knowledge

    def _resolve_external_requirement(self, *, plan: PublishPlan, item: PublishPlanItem) -> bool:
        if item.require_external_research is not None:
            return item.require_external_research
        return plan.require_external_research

    def _merge_keywords(self, *groups: List[str]) -> List[str]:
        merged: List[str] = []
        for group in groups:
            for item in group:
                normalized = str(item).strip()
                if normalized and normalized not in merged:
                    merged.append(normalized)
        return merged

    def _dedupe(self, values: List[str]) -> List[str]:
        deduped: List[str] = []
        for item in values:
            normalized = " ".join(str(item).split()).strip()
            if normalized and normalized not in deduped:
                deduped.append(normalized)
        return deduped
