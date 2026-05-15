"""File export tool for finalized content outputs."""

import json
from pathlib import Path
from typing import Any

from app.tools.base import BaseTool, ToolResult


class FileExportTool(BaseTool):
    """Persist finalized workflow outputs to local files."""

    def __init__(self) -> None:
        super().__init__(
            name="file_export",
            description="Write markdown/json export files to the local filesystem.",
        )

    async def run(self, **kwargs: Any) -> ToolResult:
        output_dir = Path(kwargs["output_dir"])
        slug = kwargs["slug"]
        markdown = kwargs["markdown"]
        package_payload = kwargs["package_payload"]
        cover_svg = kwargs.get("cover_svg", "")
        display_markdown = kwargs.get("display_markdown", "")
        display_html = kwargs.get("display_html", "")

        output_dir.mkdir(parents=True, exist_ok=True)
        md_path = output_dir / "{0}.md".format(slug)
        json_path = output_dir / "{0}.json".format(slug)
        svg_path = output_dir / "{0}.cover.svg".format(slug)
        display_md_path = output_dir / "{0}.display.md".format(slug)
        display_html_path = output_dir / "{0}.display.html".format(slug)
        latest_path = output_dir / "latest.json"

        md_path.write_text(markdown, encoding="utf-8")
        json_path.write_text(
            json.dumps(package_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if cover_svg:
            svg_path.write_text(cover_svg, encoding="utf-8")
        if display_markdown:
            display_md_path.write_text(display_markdown, encoding="utf-8")
        if display_html:
            display_html_path.write_text(display_html, encoding="utf-8")
        latest_path.write_text(
            json.dumps(
                {
                    "markdown": str(md_path),
                    "json": str(json_path),
                    "cover_svg": str(svg_path),
                    "display_markdown": str(display_md_path),
                    "display_html": str(display_html_path),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "markdown_path": str(md_path),
                "json_path": str(json_path),
                "cover_svg_path": str(svg_path),
                "display_markdown_path": str(display_md_path),
                "display_html_path": str(display_html_path),
                "latest_path": str(latest_path),
            },
        )
