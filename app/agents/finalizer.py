"""Finalize and export agent."""

from datetime import datetime
from pathlib import Path
import re
from typing import Optional

from app.agents.base import AgentResult, BaseAgent
from app.config import Settings, get_settings
from app.presentation.indexes import render_exports_index
from app.presentation.rendering import build_display_html, build_display_markdown
from app.schemas.package import (
    CoverAssetPackage,
    EvidenceDigest,
    EvidenceSourceSummary,
    ExternalCoverageEntry,
    GeneratedArticlePackage,
    PresentationCoverageHighlight,
    PresentationEvaluationSummary,
    PresentationEvidenceSummary,
    PresentationSummary,
    PrimaryCitation,
    RuntimeSummary,
)
from app.tools.base import BaseTool
from app.tools.export_tool import FileExportTool
from app.schemas.task_card import RunState, TaskStatus


class FinalizeAgent(BaseAgent):
    """Persist finalized workflow outputs to disk."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        tools: Optional[list[BaseTool]] = None,
    ) -> None:
        super().__init__(
            name="finalizer",
            description="Export finalized draft and state artifacts to disk.",
            tools=tools or [FileExportTool()],
        )
        self.settings = settings or get_settings()

    async def run(self, state: RunState) -> AgentResult:
        if not state.draft_article:
            raise ValueError("FinalizeAgent requires draft_article before export.")
        if state.review_report is None or not state.review_report.passed:
            raise ValueError("FinalizeAgent requires a passed review_report before export.")
        self._validate_demo_readiness(state)

        export_dir = self._resolve_export_dir()
        slug = self._build_slug(state)
        package = self._build_package(state)
        cover_svg = self._build_cover_svg(package.cover_asset)
        package.export_paths = self._provisional_export_paths(export_dir=export_dir, slug=slug)
        package.cover_asset.cover_svg_path = package.export_paths["cover_svg"]
        display_markdown = build_display_markdown(package)
        display_html = build_display_html(package)

        result = await self.get_tool("file_export").run(
            output_dir=str(export_dir),
            slug=slug,
            markdown=state.draft_article,
            package_payload=package.model_dump(mode="json"),
            cover_svg=cover_svg,
            display_markdown=display_markdown,
            display_html=display_html,
        )
        if not result.success:
            raise RuntimeError("Finalize export failed: {0}".format(result.error))

        state.export_paths = {
            "markdown": result.data["markdown_path"],
            "json": result.data["json_path"],
            "cover_svg": result.data["cover_svg_path"],
            "display_markdown": result.data["display_markdown_path"],
            "display_html": result.data["display_html_path"],
            "latest": result.data["latest_path"],
            "package_index": str(export_dir / "index.html"),
        }
        package.cover_asset.cover_svg_path = result.data["cover_svg_path"]
        package.export_paths = dict(state.export_paths)
        state.generated_package = package
        state.advance(next_node="finalizer", status=TaskStatus.FINALIZED)

        # Rewrite the exported package json so it contains the final resolved export paths.
        Path(result.data["json_path"]).write_text(
            package.model_dump_json(indent=2), encoding="utf-8"
        )
        render_exports_index(str(export_dir))

        return AgentResult(
            agent_name=self.name,
            success=True,
            updated_fields=["generated_package", "export_paths", "status", "current_node"],
            messages=[
                "Exported markdown to {0}, package json to {1}, and cover svg to {2}.".format(
                    result.data["markdown_path"], result.data["json_path"]
                    , result.data["cover_svg_path"]
                )
            ],
            next_node=None,
        )

    def _validate_demo_readiness(self, state: RunState) -> None:
        if (
            state.task_card.require_external_research
            and state.external_retrieval_mode not in {"mock_external", "none"}
            and not state.external_context
        ):
            raise ValueError(
                "FinalizeAgent blocked export: external research was required, "
                "but no external evidence was retained after filtering."
            )
        if (
            state.task_card.require_external_research
            and state.external_retrieval_mode not in {"mock_external", "none"}
            and int(state.external_collection_summary.get("source_coverage_count", 0)) <= 0
        ):
            raise ValueError(
                "FinalizeAgent blocked export: external research was required, "
                "but source coverage count is still 0."
            )

    def _resolve_export_dir(self) -> Path:
        return Path(self.settings.exports_dir)

    def _build_slug(self, state: RunState) -> str:
        topic = state.task_card.topic.strip().replace(" ", "-")
        topic = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in topic)
        topic = "-".join(part for part in topic.split("-") if part) or "article"
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return "{0}-{1}".format(timestamp, topic[:50])

    def _build_package(self, state: RunState) -> GeneratedArticlePackage:
        title = self._extract_title(state)
        content_type = self._infer_content_type(state)
        runtime_summary = self._build_runtime_summary(state)
        evidence_digest = self._build_evidence_digest(state)
        cover_asset = self._build_cover_asset(state, title=title, content_type=content_type)
        return GeneratedArticlePackage(
            run_id=state.run_id,
            task_id=state.task_card.task_id,
            topic=state.task_card.topic,
            channel=state.task_card.channel.value,
            audience=state.task_card.audience,
            title=title,
            body_markdown=state.draft_article or "",
            body_plaintext_excerpt=self._build_plaintext_excerpt(state.draft_article or ""),
            cover_asset=cover_asset,
            evaluation=state.review_report,
            evidence_digest=evidence_digest,
            runtime_summary=runtime_summary,
            presentation_summary=self._build_presentation_summary(
                title=title,
                runtime_summary=runtime_summary,
                evidence_digest=evidence_digest,
                review_report=state.review_report,
            ),
            export_paths=dict(state.export_paths),
        )

    def _provisional_export_paths(self, *, export_dir: Path, slug: str) -> dict[str, str]:
        return {
            "markdown": str(export_dir / "{0}.md".format(slug)),
            "json": str(export_dir / "{0}.json".format(slug)),
            "cover_svg": str(export_dir / "{0}.cover.svg".format(slug)),
            "display_markdown": str(export_dir / "{0}.display.md".format(slug)),
            "display_html": str(export_dir / "{0}.display.html".format(slug)),
            "latest": str(export_dir / "latest.json"),
            "package_index": str(export_dir / "index.html"),
        }

    def _build_runtime_summary(self, state: RunState) -> RuntimeSummary:
        internal_mode = state.internal_retrieval_mode or "none"
        external_mode = state.external_retrieval_mode or "none"
        warnings = list(dict.fromkeys(state.runtime_warnings))
        if state.requested_use_real_tools and external_mode == "mock_external":
            warnings.append(
                "Real external retrieval was requested, but the run fell back to mock external search."
            )
        if state.requested_use_llm and state.planner_mode != "spark":
            warnings.append("Spark planning was requested, but the planner fell back to rules mode.")
        if state.requested_use_llm and state.writer_mode != "spark":
            warnings.append("Spark writing was requested, but the writer fell back to rules mode.")
        if state.requested_use_llm and state.reviewer_mode != "spark":
            warnings.append("Spark review was requested, but the reviewer fell back to rules mode.")
        return RuntimeSummary(
            planner_mode=state.planner_mode or "rules",
            writer_mode=state.writer_mode or "rules",
            reviewer_mode=state.reviewer_mode or "rules",
            internal_retrieval_mode=internal_mode,
            external_retrieval_mode=external_mode,
            used_real_tools=state.used_real_tools,
            used_llm=state.used_llm,
            requested_use_real_tools=state.requested_use_real_tools,
            requested_use_llm=state.requested_use_llm,
            warnings=list(dict.fromkeys(warnings)),
        )

    def _build_evidence_digest(self, state: RunState) -> EvidenceDigest:
        internal_sources = [
            EvidenceSourceSummary(
                title=item.title,
                source_name=item.source_name,
                source_id=item.source_id,
                source_category=item.source_category,
                url=item.url,
                published_at=item.published_at,
                doc_subtype=item.doc_subtype,
                subtype_reason=item.subtype_reason,
            )
            for item in state.internal_context[:5]
        ]
        external_sources = [
            EvidenceSourceSummary(
                title=item.title,
                source_name=item.source_name,
                source_id=item.source_id,
                source_category=item.source_category,
                url=item.url,
                published_at=item.published_at,
                doc_subtype=item.doc_subtype,
                subtype_reason=item.subtype_reason,
            )
            for item in state.external_context[:5]
        ]
        external_source_coverage = [
            ExternalCoverageEntry.model_validate(item)
            for item in state.external_collection_summary.get("source_coverage_details", [])
        ]
        primary_citations: list[PrimaryCitation] = []
        if state.writer_material_pack is not None:
            for section in state.writer_material_pack.sections:
                if not section.selected_evidence:
                    continue
                item = section.selected_evidence[0]
                primary_citations.append(
                    PrimaryCitation(
                        section_heading=section.heading,
                        title=item.title,
                        source_name=item.source_name,
                        url=item.url,
                        doc_subtype=item.doc_subtype,
                    )
                )
        source_coverage_count = int(
            state.external_collection_summary.get("source_coverage_count", len(external_source_coverage))
        )
        return EvidenceDigest(
            internal_sources=internal_sources,
            external_sources=external_sources,
            external_source_coverage=external_source_coverage,
            coverage_report_lines=self._build_coverage_report_lines(external_source_coverage),
            primary_citations=primary_citations,
            source_coverage_count=source_coverage_count,
        )

    def _build_presentation_summary(
        self,
        *,
        title: str,
        runtime_summary: RuntimeSummary,
        evidence_digest: EvidenceDigest,
        review_report,
    ) -> PresentationSummary:
        mode_badge = self._mode_badge(runtime_summary)
        mode_explanation_lines = self._mode_explanation_lines(runtime_summary)
        evidence_summary = PresentationEvidenceSummary(
            internal_source_count=len(evidence_digest.internal_sources),
            external_source_count=len(evidence_digest.external_sources),
            source_coverage_count=evidence_digest.source_coverage_count,
            primary_citation_titles=[
                item.title for item in evidence_digest.primary_citations[:4]
            ],
            summary_lines=self._evidence_summary_lines(evidence_digest),
        )
        coverage_highlights = [
            PresentationCoverageHighlight(
                source_id=item.source_id,
                source_name=item.source_name,
                source_category=item.source_category,
                summary_line=self._coverage_highlight_line(item),
            )
            for item in evidence_digest.external_source_coverage
            if item.coverage_hit
        ][:6]
        return PresentationSummary(
            mode_badge=mode_badge,
            mode_explanation_lines=mode_explanation_lines,
            evaluation_summary=PresentationEvaluationSummary(
                passed=review_report.passed,
                score=review_report.score,
                strengths=review_report.strengths[:5],
                issues=review_report.issues[:5],
                revision_actions=review_report.revision_actions[:5],
            ),
            evidence_summary=evidence_summary,
            coverage_highlights=coverage_highlights,
            demo_talking_points=self._demo_talking_points(
                title=title,
                runtime_summary=runtime_summary,
                evidence_summary=evidence_summary,
                review_report=review_report,
            ),
        )

    def _mode_badge(self, runtime_summary: RuntimeSummary) -> str:
        if (
            runtime_summary.planner_mode == "spark"
            and runtime_summary.writer_mode == "spark"
            and runtime_summary.reviewer_mode == "spark"
            and runtime_summary.requested_use_llm
            and runtime_summary.external_retrieval_mode not in {"mock_external", "none"}
        ):
            return "真实模式"
        if runtime_summary.used_llm or runtime_summary.used_real_tools:
            return "部分降级"
        return "规则兜底"

    def _mode_explanation_lines(self, runtime_summary: RuntimeSummary) -> list[str]:
        lines = [
            "planner={0}; writer={1}; reviewer={2}".format(
                runtime_summary.planner_mode,
                runtime_summary.writer_mode,
                runtime_summary.reviewer_mode,
            ),
            "internal={0}; external={1}; requested_use_llm={2}; requested_use_real_tools={3}".format(
                runtime_summary.internal_retrieval_mode,
                runtime_summary.external_retrieval_mode,
                str(runtime_summary.requested_use_llm).lower(),
                str(runtime_summary.requested_use_real_tools).lower(),
            ),
        ]
        if runtime_summary.warnings:
            lines.extend(runtime_summary.warnings[:5])
        return lines

    def _evidence_summary_lines(self, evidence_digest: EvidenceDigest) -> list[str]:
        lines = [
            "内部证据 {0} 条，外部证据 {1} 条，coverage 命中来源 {2} 个。".format(
                len(evidence_digest.internal_sources),
                len(evidence_digest.external_sources),
                evidence_digest.source_coverage_count,
            )
        ]
        if evidence_digest.primary_citations:
            lines.append(
                "主引用章节涉及：{0}。".format(
                    "；".join(
                        "{0} <- {1}".format(item.section_heading, item.title)
                        for item in evidence_digest.primary_citations[:4]
                    )
                )
            )
        if evidence_digest.coverage_report_lines:
            lines.append("coverage 摘要：{0}".format(evidence_digest.coverage_report_lines[0]))
        return lines

    def _coverage_highlight_line(self, item: ExternalCoverageEntry) -> str:
        title_text = "；".join(item.matched_titles[:2]) if item.matched_titles else "-"
        subtype_text = "、".join(item.matched_doc_subtypes[:3]) if item.matched_doc_subtypes else "-"
        reason_text = "；".join(item.matched_reason_lines[:1]) if item.matched_reason_lines else "-"
        return "{0} [{1}] matched_items={2}; subtypes={3}; titles={4}; reasons={5}".format(
            item.source_id,
            item.source_category,
            item.matched_items,
            subtype_text,
            title_text,
            reason_text,
        )

    def _demo_talking_points(
        self,
        *,
        title: str,
        runtime_summary: RuntimeSummary,
        evidence_summary: PresentationEvidenceSummary,
        review_report,
    ) -> list[str]:
        points = [
            "本次产物标题为《{0}》，最终 package 已同时导出文章、JSON、封面和展示页。".format(title),
            "运行模式为 {0}，planner={1}、writer={2}、reviewer={3}。".format(
                self._mode_badge(runtime_summary),
                runtime_summary.planner_mode,
                runtime_summary.writer_mode,
                runtime_summary.reviewer_mode,
            ),
            "评审结果 passed={0}，score={1}。".format(
                str(review_report.passed).lower(),
                review_report.score,
            ),
            "证据层共汇总内部 {0} 条、外部 {1} 条，coverage 命中 {2} 个来源。".format(
                evidence_summary.internal_source_count,
                evidence_summary.external_source_count,
                evidence_summary.source_coverage_count,
            ),
        ]
        if review_report.revision_actions:
            points.append("修改建议已随 package 固化，可直接展示 reviewer 给出的后续优化动作。")
        if runtime_summary.warnings:
            points.append("若存在降级或告警，也会在展示页直接说明，不会把兜底结果伪装成真实模式。")
        return points[:6]

    def _build_coverage_report_lines(
        self,
        coverage_entries: list[ExternalCoverageEntry],
    ) -> list[str]:
        lines: list[str] = []
        for entry in coverage_entries:
            status = "hit" if entry.coverage_hit else "miss"
            subtype_text = ", ".join(entry.matched_doc_subtypes) if entry.matched_doc_subtypes else "-"
            domain_text = ", ".join(entry.selected_domains) if entry.selected_domains else "-"
            reason_text = " | ".join(entry.matched_reason_lines[:2]) if entry.matched_reason_lines else "-"
            lines.append(
                "{0} [{1}] {2}; matched_items={3}; subtypes={4}; reasons={5}; domains={6}".format(
                    entry.source_id,
                    entry.source_category,
                    status,
                    entry.matched_items,
                    subtype_text,
                    reason_text,
                    domain_text,
                )
            )
        return lines

    def _extract_title(self, state: RunState) -> str:
        draft = state.draft_article or ""
        for line in draft.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        if state.content_plan is not None and state.content_plan.proposed_title:
            return state.content_plan.proposed_title
        return state.task_card.topic

    def _build_plaintext_excerpt(self, markdown: str, max_chars: int = 180) -> str:
        text = re.sub(r"^#+\s*", "", markdown, flags=re.MULTILINE)
        text = re.sub(r"`+", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"[*_>-]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]

    def _infer_content_type(self, state: RunState) -> str:
        combined = " ".join(
            [
                state.task_card.topic,
                state.task_card.goal,
                " ".join(state.task_card.keywords),
            ]
        )
        if re.search(r"政策|标准|通知|指南|解读|意见|方案", combined):
            return "policy"
        if re.search(r"论坛|年会|大会|活动|峰会|发布会", combined):
            return "event"
        return "technical"

    def _build_cover_asset(
        self, state: RunState, *, title: str, content_type: str
    ) -> CoverAssetPackage:
        palette_map = {
            "policy": ["#0F2747", "#1E4E8C", "#DCE8F7"],
            "technical": ["#0B2239", "#118AB2", "#D9F0FF"],
            "event": ["#431D3B", "#D65A31", "#FCE8D5"],
        }
        direction_map = {
            "policy": "稳重政务风",
            "technical": "技术蓝图风",
            "event": "活动海报风",
        }
        palette = palette_map.get(content_type, palette_map["technical"])
        labels = self._cover_labels(state, content_type)
        layout_notes = [
            "顶部保留主标题区，强调公众号封面可读性。",
            "中部使用两层色块与短标签强化主题识别。",
            "底部预留品牌或渠道说明位置。",
        ]
        image_prompt = (
            "为公众号文章《{0}》生成一张{1}封面图，主色使用 {2}，"
            "包含这些标签元素：{3}，整体强调专业、清晰、适合市场推广展示。"
        ).format(title, direction_map.get(content_type, "技术蓝图风"), ", ".join(palette), " / ".join(labels))
        return CoverAssetPackage(
            cover_title=title,
            visual_direction=direction_map.get(content_type, "技术蓝图风"),
            palette=palette,
            layout_notes=layout_notes,
            image_prompt=image_prompt,
        )

    def _cover_labels(self, state: RunState, content_type: str) -> list[str]:
        labels = [content_type.upper()]
        labels.extend(keyword for keyword in state.task_card.keywords[:2] if keyword)
        if not state.task_card.keywords:
            labels.append(state.task_card.channel.value.upper())
        return labels[:3]

    def _build_cover_svg(self, cover_asset: CoverAssetPackage) -> str:
        width = 1080
        height = 1440
        title = self._escape_xml(cover_asset.cover_title)
        subtitle = self._escape_xml(cover_asset.visual_direction)
        label_nodes = []
        for index, label in enumerate(cover_asset.layout_notes[:2] + [cover_asset.visual_direction]):
            safe_label = self._escape_xml(label[:26])
            y = 1020 + index * 72
            label_nodes.append(
                '<rect x="84" y="{0}" rx="18" ry="18" width="912" height="52" fill="rgba(255,255,255,0.14)" />'
                '<text x="116" y="{1}" fill="#FFFFFF" font-size="24" font-family="Arial, sans-serif">{2}</text>'.format(
                    y - 36,
                    y,
                    safe_label,
                )
            )
        return "\n".join(
            [
                '<svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}" viewBox="0 0 {0} {1}">'.format(
                    width, height
                ),
                "  <defs>",
                '    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">',
                '      <stop offset="0%" stop-color="{0}"/>'.format(cover_asset.palette[0]),
                '      <stop offset="55%" stop-color="{0}"/>'.format(cover_asset.palette[1]),
                '      <stop offset="100%" stop-color="{0}"/>'.format(cover_asset.palette[2]),
                "    </linearGradient>",
                "  </defs>",
                '  <rect width="100%" height="100%" fill="url(#bg)"/>',
                '  <rect x="72" y="96" width="936" height="1248" rx="36" ry="36" fill="rgba(255,255,255,0.08)" stroke="rgba(255,255,255,0.24)"/>',
                '  <text x="96" y="188" fill="#FFFFFF" font-size="30" font-family="Arial, sans-serif" opacity="0.88">Qianliyan Auto Cover</text>',
                '  <text x="96" y="302" fill="#FFFFFF" font-size="76" font-weight="700" font-family="Arial, sans-serif">{0}</text>'.format(
                    title
                ),
                '  <text x="96" y="410" fill="#EAF4FF" font-size="34" font-family="Arial, sans-serif">{0}</text>'.format(
                    subtitle
                ),
                '  <circle cx="910" cy="270" r="110" fill="rgba(255,255,255,0.12)"/>',
                '  <circle cx="820" cy="980" r="160" fill="rgba(255,255,255,0.08)"/>',
                "  " + "\n  ".join(label_nodes),
                "</svg>",
            ]
        )

    def _escape_xml(self, value: str) -> str:
        return (
            str(value)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )
