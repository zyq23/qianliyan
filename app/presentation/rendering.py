"""Deterministic rendering helpers for package-oriented demo outputs."""

from __future__ import annotations

from html import escape
import os
from pathlib import Path
import re

from app.schemas.package import GeneratedArticlePackage


def build_display_markdown(package: GeneratedArticlePackage) -> str:
    summary = package.presentation_summary
    lines: list[str] = [
        "# {0}".format(package.title),
        "",
        "## 展示摘要",
        "",
        "- mode: {0}".format(summary.mode_badge),
        "- review: passed={0}; score={1}".format(
            package.evaluation.passed,
            package.evaluation.score,
        ),
        "- evidence: internal={0}; external={1}; covered_sources={2}".format(
            summary.evidence_summary.internal_source_count,
            summary.evidence_summary.external_source_count,
            summary.evidence_summary.source_coverage_count,
        ),
        "",
        "## 运行模式说明",
        "",
    ]
    lines.extend("- {0}".format(line) for line in summary.mode_explanation_lines)
    lines.extend(
        [
            "",
            "## 正文",
            "",
            package.body_markdown,
            "",
            "## 评估结果",
            "",
            "- passed: {0}".format(package.evaluation.passed),
            "- score: {0}".format(package.evaluation.score),
        ]
    )
    if package.evaluation.strengths:
        lines.append("- strengths: {0}".format("；".join(package.evaluation.strengths[:5])))
    if package.evaluation.issues:
        lines.append("- issues: {0}".format("；".join(package.evaluation.issues[:5])))
    if package.evaluation.revision_actions:
        lines.append(
            "- revision_actions: {0}".format("；".join(package.evaluation.revision_actions[:5]))
        )

    lines.extend(
        [
            "",
            "## 证据摘要",
            "",
        ]
    )
    lines.extend("- {0}".format(line) for line in summary.evidence_summary.summary_lines)

    if summary.coverage_highlights:
        lines.extend(
            [
                "",
                "## 来源 Coverage",
                "",
            ]
        )
        lines.extend(
            "- {0}".format(item.summary_line)
            for item in summary.coverage_highlights
        )

    if summary.demo_talking_points:
        lines.extend(
            [
                "",
                "## 答辩口播要点",
                "",
            ]
        )
        lines.extend("- {0}".format(item) for item in summary.demo_talking_points)

    lines.extend(
        [
            "",
            "## 导出产物",
            "",
        ]
    )
    lines.extend(
        "- {0}: {1}".format(key, value)
        for key, value in sorted(package.export_paths.items())
        if value
    )
    return "\n".join(lines).strip() + "\n"


def build_display_html(package: GeneratedArticlePackage) -> str:
    summary = package.presentation_summary
    cover_rel_path = _relative_path(package.export_paths.get("display_html", ""), package.cover_asset.cover_svg_path)
    body_html = markdown_to_html(package.body_markdown)
    evidence_lines = "".join(
        '<li>{0}</li>'.format(escape(line)) for line in summary.evidence_summary.summary_lines
    )
    coverage_cards = "".join(
        (
            '<article class="mini-card">'
            '<h4>{0}</h4>'
            '<p>{1}</p>'
            "</article>"
        ).format(escape(item.source_name or item.source_id), escape(item.summary_line))
        for item in summary.coverage_highlights
    )
    talking_points = "".join(
        '<li>{0}</li>'.format(escape(item)) for item in summary.demo_talking_points
    )
    mode_lines = "".join(
        '<li>{0}</li>'.format(escape(item)) for item in summary.mode_explanation_lines
    )
    strengths = "".join(
        '<li>{0}</li>'.format(escape(item)) for item in package.evaluation.strengths[:6]
    )
    issues = "".join(
        '<li>{0}</li>'.format(escape(item)) for item in package.evaluation.issues[:6]
    )
    actions = "".join(
        '<li>{0}</li>'.format(escape(item)) for item in package.evaluation.revision_actions[:6]
    )
    export_links = "".join(
        '<li><span>{0}</span><code>{1}</code></li>'.format(escape(key), escape(value))
        for key, value in sorted(package.export_paths.items())
        if value
    )
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    :root {{
      --ink: #10233b;
      --muted: #57708b;
      --line: rgba(16, 35, 59, 0.14);
      --panel: rgba(255, 255, 255, 0.9);
      --page: linear-gradient(180deg, #eef5fb 0%, #f7f2e7 100%);
      --accent: {accent};
      --accent-soft: {accent_soft};
      --accent-warm: {accent_warm};
      --shadow: 0 24px 60px rgba(16, 35, 59, 0.12);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Noto Serif SC", "Source Han Serif SC", "PingFang SC", serif;
      color: var(--ink);
      background: var(--page);
    }}
    .page {{
      max-width: 1240px;
      margin: 0 auto;
      padding: 32px 20px 56px;
    }}
    .hero {{
      display: grid;
      gap: 20px;
      grid-template-columns: 1.2fr 0.8fr;
      align-items: stretch;
      margin-bottom: 24px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 28px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }}
    .hero-copy {{
      padding: 34px;
      background:
        radial-gradient(circle at top left, rgba(255,255,255,0.85), transparent 42%),
        linear-gradient(135deg, rgba(255,255,255,0.6), rgba(255,255,255,0.18)),
        linear-gradient(130deg, var(--accent-soft), rgba(255,255,255,0.72));
    }}
    .badge {{
      display: inline-flex;
      padding: 8px 14px;
      border-radius: 999px;
      font-size: 13px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      background: rgba(16, 35, 59, 0.08);
    }}
    h1 {{
      margin: 18px 0 12px;
      font-size: clamp(32px, 4vw, 56px);
      line-height: 1.08;
      font-weight: 700;
    }}
    .lede {{
      margin: 0;
      color: var(--muted);
      font-size: 17px;
      line-height: 1.8;
    }}
    .hero-stats {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 26px;
    }}
    .stat {{
      padding: 16px;
      border-radius: 18px;
      background: rgba(255,255,255,0.7);
      border: 1px solid rgba(255,255,255,0.64);
    }}
    .stat .label {{
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .stat .value {{
      margin-top: 8px;
      font-size: 26px;
      font-weight: 700;
    }}
    .cover-frame {{
      min-height: 100%;
      padding: 18px;
      background:
        linear-gradient(180deg, rgba(16,35,59,0.04), rgba(16,35,59,0.12)),
        linear-gradient(120deg, rgba(255,255,255,0.6), rgba(255,255,255,0.1));
    }}
    .cover-frame img {{
      display: block;
      width: 100%;
      border-radius: 20px;
      border: 1px solid var(--line);
      background: #fff;
    }}
    .grid {{
      display: grid;
      gap: 18px;
      grid-template-columns: repeat(12, minmax(0, 1fr));
    }}
    .span-7 {{ grid-column: span 7; }}
    .span-5 {{ grid-column: span 5; }}
    .span-6 {{ grid-column: span 6; }}
    .section {{
      padding: 28px;
    }}
    h2 {{
      margin: 0 0 18px;
      font-size: 24px;
    }}
    h3 {{
      margin: 20px 0 12px;
      font-size: 18px;
    }}
    .article-body {{
      line-height: 1.9;
      font-size: 16px;
    }}
    .article-body h1,
    .article-body h2,
    .article-body h3 {{
      font-size: 24px;
      line-height: 1.3;
      margin: 24px 0 12px;
    }}
    .article-body ul {{
      padding-left: 20px;
    }}
    .list,
    .export-list {{
      margin: 0;
      padding-left: 20px;
      line-height: 1.8;
    }}
    .cards {{
      display: grid;
      gap: 12px;
    }}
    .mini-card {{
      padding: 16px 18px;
      border-radius: 18px;
      background: linear-gradient(180deg, rgba(255,255,255,0.8), rgba(242,247,251,0.95));
      border: 1px solid var(--line);
    }}
    .mini-card h4 {{
      margin: 0 0 8px;
      font-size: 16px;
    }}
    .mini-card p {{
      margin: 0;
      color: var(--muted);
      line-height: 1.7;
      font-size: 14px;
    }}
    .export-list code {{
      display: block;
      margin-top: 4px;
      padding: 6px 10px;
      border-radius: 10px;
      background: rgba(16,35,59,0.06);
      color: var(--ink);
      word-break: break-all;
      font-family: "Iosevka", "SFMono-Regular", monospace;
    }}
    .muted {{
      color: var(--muted);
    }}
    @media (max-width: 980px) {{
      .hero {{
        grid-template-columns: 1fr;
      }}
      .span-7,
      .span-6,
      .span-5 {{
        grid-column: span 12;
      }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <div class="panel hero-copy">
        <span class="badge">{mode_badge}</span>
        <h1>{title}</h1>
        <p class="lede">{excerpt}</p>
        <div class="hero-stats">
          <div class="stat"><div class="label">Review Score</div><div class="value">{score}</div></div>
          <div class="stat"><div class="label">Coverage</div><div class="value">{coverage_count}</div></div>
          <div class="stat"><div class="label">External Evidence</div><div class="value">{external_count}</div></div>
        </div>
      </div>
      <div class="panel cover-frame">
        <img src="{cover_src}" alt="cover preview" />
      </div>
    </section>

    <section class="grid">
      <article class="panel section span-7">
        <h2>正文展示</h2>
        <div class="article-body">{body_html}</div>
      </article>
      <aside class="panel section span-5">
        <h2>模式与评估</h2>
        <h3>运行模式说明</h3>
        <ul class="list">{mode_lines}</ul>
        <h3>评审结果</h3>
        <p><strong>passed={passed}</strong> · score={score}</p>
        <p class="muted">优势、问题与修改建议均来自现有 reviewer 输出，没有新增评审链。</p>
        <h3>评审优势</h3>
        <ul class="list">{strengths}</ul>
        <h3>问题项</h3>
        <ul class="list">{issues}</ul>
        <h3>修改建议</h3>
        <ul class="list">{actions}</ul>
      </aside>

      <section class="panel section span-6">
        <h2>证据摘要</h2>
        <ul class="list">{evidence_lines}</ul>
        <h3>答辩口播要点</h3>
        <ul class="list">{talking_points}</ul>
      </section>
      <section class="panel section span-6">
        <h2>来源 Coverage</h2>
        <div class="cards">{coverage_cards}</div>
      </section>

      <section class="panel section span-12">
        <h2>导出产物</h2>
        <ul class="export-list">{export_links}</ul>
      </section>
    </section>
  </main>
</body>
</html>
""".format(
        title=escape(package.title),
        accent=package.cover_asset.palette[0],
        accent_soft=package.cover_asset.palette[1],
        accent_warm=package.cover_asset.palette[2],
        mode_badge=escape(summary.mode_badge),
        excerpt=escape(package.body_plaintext_excerpt),
        score=package.evaluation.score,
        coverage_count=summary.evidence_summary.source_coverage_count,
        external_count=summary.evidence_summary.external_source_count,
        cover_src=escape(cover_rel_path or package.cover_asset.cover_svg_path or ""),
        body_html=body_html,
        mode_lines=mode_lines or "<li>无</li>",
        passed=str(package.evaluation.passed).lower(),
        strengths=strengths or "<li>无</li>",
        issues=issues or "<li>无</li>",
        actions=actions or "<li>无</li>",
        evidence_lines=evidence_lines or "<li>无</li>",
        talking_points=talking_points or "<li>无</li>",
        coverage_cards=coverage_cards or '<article class="mini-card"><h4>无命中</h4><p>当前 package 未记录 coverage highlight。</p></article>',
        export_links=export_links or "<li>无</li>",
    )


def markdown_to_html(markdown: str) -> str:
    blocks = [block.strip() for block in markdown.split("\n\n") if block.strip()]
    html_blocks: list[str] = []
    for block in blocks:
        if block.startswith("# "):
            html_blocks.append("<h1>{0}</h1>".format(escape(block[2:].strip())))
            continue
        if block.startswith("## "):
            html_blocks.append("<h2>{0}</h2>".format(escape(block[3:].strip())))
            continue
        if block.startswith("### "):
            html_blocks.append("<h3>{0}</h3>".format(escape(block[4:].strip())))
            continue
        if all(line.startswith("- ") for line in block.splitlines() if line.strip()):
            items = "".join(
                "<li>{0}</li>".format(_inline_markdown(line[2:].strip()))
                for line in block.splitlines()
                if line.strip()
            )
            html_blocks.append("<ul>{0}</ul>".format(items))
            continue
        text = "<br />".join(_inline_markdown(line.strip()) for line in block.splitlines())
        html_blocks.append("<p>{0}</p>".format(text))
    return "\n".join(html_blocks)


def build_index_html(
    *,
    title: str,
    subtitle: str,
    cards: list[dict[str, str]],
) -> str:
    card_html = "".join(
        """<article class="card">
  <div class="eyebrow">{eyebrow}</div>
  <h2>{title}</h2>
  <p>{summary}</p>
  <dl>{meta}</dl>
  {link}
</article>""".format(
            eyebrow=escape(card.get("eyebrow", "")),
            title=escape(card.get("title", "")),
            summary=escape(card.get("summary", "")),
            meta="".join(
                "<div><dt>{0}</dt><dd>{1}</dd></div>".format(
                    escape(item.get("label", "")),
                    escape(item.get("value", "")),
                )
                for item in card.get("meta_items", [])
            ),
            link=(
                '<a href="{0}" class="link">打开展示页</a>'.format(escape(card["href"]))
                if card.get("href")
                else '<span class="link disabled">暂无展示页</span>'
            ),
        )
        for card in cards
    )
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    :root {{
      --ink: #10233b;
      --muted: #60778f;
      --line: rgba(16,35,59,0.12);
      --card: rgba(255,255,255,0.88);
      --page: linear-gradient(180deg, #edf4fb 0%, #f5efe0 100%);
      --accent: #1e4e8c;
      --shadow: 0 18px 48px rgba(16,35,59,0.1);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Noto Serif SC", "Source Han Serif SC", "PingFang SC", serif;
      background: var(--page);
      color: var(--ink);
    }}
    main {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 40px 20px 56px;
    }}
    header {{
      margin-bottom: 28px;
    }}
    h1 {{
      margin: 0 0 10px;
      font-size: clamp(34px, 4vw, 56px);
    }}
    .subtitle {{
      margin: 0;
      max-width: 860px;
      color: var(--muted);
      line-height: 1.8;
    }}
    .grid {{
      display: grid;
      gap: 18px;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    }}
    .card {{
      padding: 24px;
      border-radius: 24px;
      background: var(--card);
      border: 1px solid var(--line);
      box-shadow: var(--shadow);
    }}
    .eyebrow {{
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    h2 {{
      margin: 14px 0 10px;
      font-size: 24px;
      line-height: 1.35;
    }}
    p {{
      margin: 0 0 18px;
      color: var(--muted);
      line-height: 1.75;
    }}
    dl {{
      margin: 0 0 18px;
      display: grid;
      gap: 10px;
    }}
    dl div {{
      padding-top: 10px;
      border-top: 1px solid var(--line);
    }}
    dt {{
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    dd {{
      margin: 6px 0 0;
      font-size: 16px;
    }}
    .link {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 10px 16px;
      border-radius: 999px;
      text-decoration: none;
      color: white;
      background: var(--accent);
    }}
    .disabled {{
      background: #93a3b5;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>{title}</h1>
      <p class="subtitle">{subtitle}</p>
    </header>
    <section class="grid">{card_html}</section>
  </main>
</body>
</html>
""".format(
        title=escape(title),
        subtitle=escape(subtitle),
        card_html=card_html,
    )


def _inline_markdown(text: str) -> str:
    escaped = escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    return escaped


def _relative_path(from_path: str, to_path: str) -> str:
    if not from_path or not to_path:
        return to_path
    try:
        return os.path.relpath(
            str(Path(to_path).resolve()),
            start=str(Path(from_path).resolve().parent),
        )
    except Exception:
        return to_path
