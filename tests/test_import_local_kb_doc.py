"""Tests for local text/markdown KB import utility."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def test_import_local_kb_doc_writes_processed_doc_and_rebuilds_index(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_processed"
    vector_dir = tmp_path / "vector_store"
    source = tmp_path / "company_case.md"
    source.write_text(
        "# 吉康环境客户案例补充资料\n\n项目名称：佛山某项目。\n施工时间：2024年6月。\n客户价值：缩短调试周期并提升质量稳定性。\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            "./qianliyan/bin/python3.11",
            "scripts/import_local_kb_doc.py",
            "--input",
            str(source),
            "--title",
            "吉康环境客户案例补充资料",
            "--doc-type",
            "internal",
            "--doc-subtype",
            "internal.case_collection",
            "--source-name",
            "Local Import",
            "--rebuild-index",
        ],
        cwd="/data/zyq/qianliyan",
        env={
            "KB_PROCESSED_DIR": str(kb_dir),
            "VECTOR_STORE_DIR": str(vector_dir),
        },
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    written_doc = Path(payload["written_doc"])
    assert written_doc.exists()
    doc = json.loads(written_doc.read_text(encoding="utf-8"))
    assert doc["title"] == "吉康环境客户案例补充资料"
    assert doc["doc_subtype"] == "internal.case_collection"
    assert (vector_dir / "kb.index").exists()
    assert (vector_dir / "kb_chunks.json").exists()
