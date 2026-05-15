"""Render package-oriented demo pages and lightweight index pages."""

from __future__ import annotations

import argparse

from app.presentation.indexes import (
    render_acceptance_index,
    render_exports_index,
    render_package_artifacts,
    render_plan_index,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render package demo pages and summary indexes.")
    parser.add_argument("--package-json", help="Render one package json into display artifacts.")
    parser.add_argument(
        "--exports-dir",
        default="./data/exports",
        help="Directory used to scan package exports and write index pages.",
    )
    parser.add_argument(
        "--acceptance-json",
        help="Existing real acceptance JSON payload used to render an acceptance index page.",
    )
    parser.add_argument(
        "--publish-store-dir",
        default="./data/publish_scheduler",
        help="Directory used to scan persisted plan status and run history.",
    )
    parser.add_argument(
        "--render-index",
        action="store_true",
        help="Scan the export directory and render a package index page.",
    )
    parser.add_argument(
        "--render-plan-index",
        action="store_true",
        help="Render a plan-status index page from the persisted scheduler store.",
    )
    parser.add_argument(
        "--render-acceptance-index",
        action="store_true",
        help="Render an acceptance summary index page from an acceptance JSON report.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.package_json:
        payload = render_package_artifacts(args.package_json)
        print("display_markdown={0}".format(payload["display_markdown"]))
        print("display_html={0}".format(payload["display_html"]))
        print("package_index={0}".format(payload["package_index"]))
    if args.render_index:
        print("package_index={0}".format(render_exports_index(args.exports_dir)))
    if args.render_acceptance_index:
        if not args.acceptance_json:
            raise ValueError("--acceptance-json is required with --render-acceptance-index")
        print("acceptance_index={0}".format(render_acceptance_index(args.acceptance_json)))
    if args.render_plan_index:
        print("plan_index={0}".format(render_plan_index(args.publish_store_dir)))


if __name__ == "__main__":
    main()
