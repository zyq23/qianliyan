"""Tests for ask pipeline follow-up retrieval strategy."""

import asyncio

from app.agents.ask_pipeline import AskPipeline
from app.schemas.conversation import ConversationIntent, ConversationIntentType, SessionState
from app.schemas.evidence import EvidenceItem, EvidenceSourceType
from app.tools.base import BaseTool, ToolResult


class SequencedInternalSearchTool(BaseTool):
    def __init__(self, responses):
        super().__init__("local_kb_search", "Sequenced local KB responses for ask pipeline tests.")
        self.responses = list(responses)
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        data = self.responses.pop(0) if self.responses else {"items": [], "count": 0}
        return ToolResult(tool_name=self.name, success=True, data=data)


def _build_evidence(url: str, doc_subtype: str, title: str, summary: str) -> EvidenceItem:
    return EvidenceItem(
        item_id=url.replace("://", "-"),
        title=title,
        summary=summary,
        source_type=EvidenceSourceType.INTERNAL,
        source_name="Local KB",
        query="热泵标准",
        url=url,
        doc_type="policy",
        doc_subtype=doc_subtype,
    )


def test_ask_pipeline_follow_up_uses_weak_dedup_and_adjacent_recall() -> None:
    tool = SequencedInternalSearchTool(
        responses=[
            {
                "items": [
                    {
                        "item_id": "r1",
                        "title": "热泵安装技术要求标准",
                        "summary": "标准正文仍是实施影响判断的基础锚点。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 实施影响",
                        "url": "kb://standard",
                        "doc_type": "policy",
                        "doc_subtype": "policy.standard",
                    }
                ],
                "count": 1,
            },
            {
                "items": [
                    {
                        "item_id": "r2",
                        "title": "热泵安装实施通知",
                        "summary": "通知补充了实施节奏和配套准备动作。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 通知 公告",
                        "url": "kb://notice",
                        "doc_type": "policy",
                        "doc_subtype": "policy.notice",
                    },
                    {
                        "item_id": "r3",
                        "title": "热泵大讲堂第十一期成功召开",
                        "summary": "活动提到行业趋势和政策导向，但本身不是通知或指南。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 通知 公告",
                        "url": "kb://event",
                        "doc_type": "news",
                        "doc_subtype": "",
                    }
                ],
                "count": 2,
            },
        ]
    )
    pipeline = AskPipeline(tools=[tool])
    session = SessionState(
        current_subject="热泵安装技术要求标准",
        current_question_facet="core_requirements",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
        retrieved_evidence=[
            _build_evidence(
                "kb://standard",
                "policy.standard",
                "热泵安装技术要求标准",
                "标准正文给出核心技术要求。",
            ),
            _build_evidence(
                "kb://guide",
                "policy.guide",
                "热泵安装实施指南",
                "指南已在上一轮出现，应优先弱去重。",
            ),
        ],
    )
    intent = ConversationIntent(
        intent_type=ConversationIntentType.ASK_STANDARD,
        subject="热泵安装技术要求标准",
        facet="implementation_impact",
    )

    result = asyncio.run(pipeline.run(intent, session_state=session))

    assert tool.calls[0]["exclude_urls"] == ["kb://guide"]
    assert tool.calls[0]["max_unique_docs"] == 4
    assert "指南" in tool.calls[0]["query_hints"]["intent_terms"]
    assert "通知" in tool.calls[0]["query_hints"]["intent_terms"]
    assert len(tool.calls) == 2
    assert tool.calls[1]["doc_types"] == ["policy.guide", "policy.notice"]
    assert any("零碳工厂" in query for query in tool.calls[1]["queries"])
    assert [item.url for item in result.evidence] == ["kb://standard", "kb://guide", "kb://notice"]
    assert "实施影响" in result.direct_answer.answer


def test_ask_pipeline_follow_up_filters_event_like_adjacent_candidates() -> None:
    tool = SequencedInternalSearchTool(
        responses=[
            {"items": [], "count": 0},
            {
                "items": [
                    {
                        "item_id": "r4",
                        "title": "热泵行业年会成功召开",
                        "summary": "年会提到行动方案和政策趋势，但这仍然是活动新闻。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 通知 公告",
                        "url": "kb://annual-meeting",
                        "doc_type": "news",
                        "doc_subtype": "",
                    }
                ],
                "count": 1,
            },
        ]
    )
    pipeline = AskPipeline(tools=[tool])
    session = SessionState(
        current_subject="热泵安装技术要求标准",
        current_question_facet="core_requirements",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
        retrieved_evidence=[
            _build_evidence(
                "kb://standard",
                "policy.standard",
                "热泵安装技术要求标准",
                "标准正文仍可作为 follow-up 的主证据兜底。",
            )
        ],
    )
    intent = ConversationIntent(
        intent_type=ConversationIntentType.ASK_STANDARD,
        subject="热泵安装技术要求标准",
        facet="implementation_impact",
    )

    result = asyncio.run(pipeline.run(intent, session_state=session))

    assert len(tool.calls) == 4
    assert tool.calls[2]["doc_types"] == ["policy.guide"]
    assert tool.calls[3]["doc_types"] == ["policy.notice"]
    assert [item.url for item in result.evidence] == ["kb://standard"]
    assert "kb://annual-meeting" not in [item.url for item in result.evidence]


def test_ask_pipeline_follow_up_filters_event_like_secondary_evidence() -> None:
    tool = SequencedInternalSearchTool(
        responses=[
            {
                "items": [
                    {
                        "item_id": "r5",
                        "title": "热泵安装技术要求标准",
                        "summary": "标准正文仍是实施影响判断的基础锚点。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 实施影响",
                        "url": "kb://standard",
                        "doc_type": "policy",
                        "doc_subtype": "policy.standard",
                    },
                    {
                        "item_id": "r6",
                        "title": "热泵大讲堂第十一期成功召开",
                        "summary": "活动提到行业趋势和政策导向，但本身不是通知或指南。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 实施影响",
                        "url": "kb://event",
                        "doc_type": "news",
                        "doc_subtype": "",
                    },
                ],
                "count": 2,
            },
            {"items": [], "count": 0},
        ]
    )
    pipeline = AskPipeline(tools=[tool])
    session = SessionState(
        current_subject="热泵安装技术要求标准",
        current_question_facet="core_requirements",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
        retrieved_evidence=[
            _build_evidence(
                "kb://standard",
                "policy.standard",
                "热泵安装技术要求标准",
                "标准正文给出核心技术要求。",
            )
        ],
    )
    intent = ConversationIntent(
        intent_type=ConversationIntentType.ASK_STANDARD,
        subject="热泵安装技术要求标准",
        facet="implementation_impact",
    )

    result = asyncio.run(pipeline.run(intent, session_state=session))

    assert len(tool.calls) == 4
    assert tool.calls[2]["doc_types"] == ["policy.guide"]
    assert tool.calls[3]["doc_types"] == ["policy.notice"]
    assert [item.url for item in result.evidence] == ["kb://standard"]
    assert "kb://event" not in [item.url for item in result.evidence]


def test_ask_pipeline_follow_up_reuses_primary_evidence_when_recall_is_sparse() -> None:
    tool = SequencedInternalSearchTool(
        responses=[
            {"items": [], "count": 0},
            {"items": [], "count": 0},
        ]
    )
    pipeline = AskPipeline(tools=[tool])
    session = SessionState(
        current_subject="热泵安装技术要求标准",
        current_question_facet="core_requirements",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
        retrieved_evidence=[
            _build_evidence(
                "kb://standard",
                "policy.standard",
                "热泵安装技术要求标准",
                "标准正文仍可作为 follow-up 的主证据兜底。",
            )
        ],
    )
    intent = ConversationIntent(
        intent_type=ConversationIntentType.ASK_STANDARD,
        subject="热泵安装技术要求标准",
        facet="implementation_impact",
    )

    result = asyncio.run(pipeline.run(intent, session_state=session))

    assert tool.calls[0]["exclude_urls"] == []
    assert len(tool.calls) == 4
    assert tool.calls[2]["doc_types"] == ["policy.guide"]
    assert tool.calls[3]["doc_types"] == ["policy.notice"]
    assert len(result.evidence) == 1
    assert result.evidence[0].url == "kb://standard"
    assert "当前没有检索到足够的标准相关证据" not in result.direct_answer.answer


def test_ask_pipeline_follow_up_completes_guide_notice_standard_combo() -> None:
    tool = SequencedInternalSearchTool(
        responses=[
            {
                "items": [
                    {
                        "item_id": "r7",
                        "title": "热泵安装技术要求标准",
                        "summary": "标准正文仍是实施影响判断的基础锚点。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 实施影响",
                        "url": "kb://standard",
                        "doc_type": "policy",
                        "doc_subtype": "policy.standard",
                    }
                ],
                "count": 1,
            },
            {
                "items": [
                    {
                        "item_id": "r8",
                        "title": "热泵相关实施指南",
                        "summary": "指南补充了实施步骤和配套路径。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵 微电网 建设 应用 指南",
                        "url": "kb://guide",
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    }
                ],
                "count": 1,
            },
            {
                "items": [
                    {
                        "item_id": "r9",
                        "title": "热泵相关通知",
                        "summary": "通知补充了近期推进节奏和要求。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵 零碳工厂 指导意见 通知",
                        "url": "kb://notice",
                        "doc_type": "policy",
                        "doc_subtype": "policy.notice",
                    }
                ],
                "count": 1,
            },
        ]
    )
    pipeline = AskPipeline(tools=[tool])
    session = SessionState(
        current_subject="热泵安装技术要求标准",
        current_question_facet="core_requirements",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
        retrieved_evidence=[
            _build_evidence(
                "kb://standard",
                "policy.standard",
                "热泵安装技术要求标准",
                "标准正文给出核心技术要求。",
            )
        ],
    )
    intent = ConversationIntent(
        intent_type=ConversationIntentType.ASK_STANDARD,
        subject="热泵安装技术要求标准",
        facet="implementation_impact",
    )

    result = asyncio.run(pipeline.run(intent, session_state=session))

    assert len(tool.calls) == 3
    assert tool.calls[2]["doc_types"] == ["policy.notice"]
    assert any("零碳工厂" in query for query in tool.calls[2]["queries"])
    assert [item.doc_subtype for item in result.evidence] == [
        "policy.standard",
        "policy.guide",
        "policy.notice",
    ]
    assert "标准原文提供了实施影响判断的基线" in result.direct_answer.answer
    assert "配套指南把实施影响进一步落到应用方向" in result.direct_answer.answer
    assert "相关通知体现了近期推进节奏和配套要求" in result.direct_answer.answer


def test_ask_pipeline_follow_up_keeps_adjacent_guide_until_finalize() -> None:
    tool = SequencedInternalSearchTool(
        responses=[
            {
                "items": [
                    {
                        "item_id": "r10",
                        "title": "热泵安装技术要求标准",
                        "summary": "标准正文仍是实施影响判断的基础锚点。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 实施影响",
                        "url": "kb://standard",
                        "doc_type": "policy",
                        "doc_subtype": "policy.standard",
                    },
                    {
                        "item_id": "r11",
                        "title": "热泵行业大讲堂活动回顾",
                        "summary": "活动新闻会混入首轮召回，但不应挤掉后续补到的指南。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 实施影响",
                        "url": "kb://event",
                        "doc_type": "policy",
                        "doc_subtype": "policy",
                    },
                ],
                "count": 2,
            },
            {
                "items": [
                    {
                        "item_id": "r12",
                        "title": "热泵相关实施通知",
                        "summary": "通知补充近期推进节奏。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵 零碳工厂 指导意见 通知",
                        "url": "kb://notice",
                        "doc_type": "policy",
                        "doc_subtype": "policy.notice",
                    },
                    {
                        "item_id": "r13",
                        "title": "热泵相关实施指南",
                        "summary": "指南补充实施路径与配套动作。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵 微电网 建设 应用 指南",
                        "url": "kb://guide",
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    },
                ],
                "count": 2,
            },
        ]
    )
    pipeline = AskPipeline(tools=[tool])
    session = SessionState(
        current_subject="热泵安装技术要求标准",
        current_question_facet="core_requirements",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
        retrieved_evidence=[
            _build_evidence(
                "kb://standard",
                "policy.standard",
                "热泵安装技术要求标准",
                "标准正文给出核心技术要求。",
            )
        ],
    )
    intent = ConversationIntent(
        intent_type=ConversationIntentType.ASK_STANDARD,
        subject="热泵安装技术要求标准",
        facet="implementation_impact",
    )

    result = asyncio.run(pipeline.run(intent, session_state=session))

    assert len(tool.calls) == 2
    assert [item.url for item in result.evidence] == ["kb://standard", "kb://guide", "kb://notice"]


def test_ask_pipeline_follow_up_recommendations_complete_notice_guide_standard_combo() -> None:
    tool = SequencedInternalSearchTool(
        responses=[
            {
                "items": [
                    {
                        "item_id": "r14",
                        "title": "热泵安装技术要求标准",
                        "summary": "标准正文仍是建议整理时的基础锚点。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 落地建议",
                        "url": "kb://standard",
                        "doc_type": "policy",
                        "doc_subtype": "policy.standard",
                    },
                    {
                        "item_id": "r15",
                        "title": "热泵行业论坛活动回顾",
                        "summary": "活动型资料会出现在首轮结果中。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵安装技术要求标准 落地建议",
                        "url": "kb://event",
                        "doc_type": "policy",
                        "doc_subtype": "policy",
                    },
                ],
                "count": 2,
            },
            {"items": [], "count": 0},
            {
                "items": [
                    {
                        "item_id": "r16",
                        "title": "热泵相关通知",
                        "summary": "通知补充阶段性推进要求。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵 零碳工厂 指导意见 通知",
                        "url": "kb://notice",
                        "doc_type": "policy",
                        "doc_subtype": "policy.notice",
                    }
                ],
                "count": 1,
            },
            {
                "items": [
                    {
                        "item_id": "r17",
                        "title": "热泵相关实施指南",
                        "summary": "指南补充落地步骤和配套抓手。",
                        "source_type": "internal",
                        "source_name": "Local KB",
                        "query": "热泵 微电网 建设 应用 指南",
                        "url": "kb://guide",
                        "doc_type": "policy",
                        "doc_subtype": "policy.guide",
                    }
                ],
                "count": 1,
            },
        ]
    )
    pipeline = AskPipeline(tools=[tool])
    session = SessionState(
        current_subject="热泵安装技术要求标准",
        current_question_facet="recommendations",
        current_intent_type=ConversationIntentType.ASK_STANDARD.value,
        retrieved_evidence=[
            _build_evidence(
                "kb://standard",
                "policy.standard",
                "热泵安装技术要求标准",
                "标准正文给出核心技术要求。",
            )
        ],
    )
    intent = ConversationIntent(
        intent_type=ConversationIntentType.ASK_STANDARD,
        subject="热泵安装技术要求标准",
        facet="recommendations",
    )

    result = asyncio.run(pipeline.run(intent, session_state=session))

    assert len(tool.calls) == 4
    assert tool.calls[2]["doc_types"] == ["policy.notice"]
    assert tool.calls[3]["doc_types"] == ["policy.guide"]
    assert [item.doc_subtype for item in result.evidence] == [
        "policy.notice",
        "policy.guide",
        "policy.standard",
    ]
    assert "优先可执行的准备动作，更多体现在近期通知里" in result.direct_answer.answer
    assert "中期落地路径，更多由配套指南来展开" in result.direct_answer.answer
    assert "而具体执行边界，仍要回到标准原文" in result.direct_answer.answer
