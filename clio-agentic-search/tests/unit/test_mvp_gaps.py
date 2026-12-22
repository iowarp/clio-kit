"""File filtering, configured CORS origins and the index command on real data."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pytest import CaptureFixture

from clio_agentic_search.cli.main import main
from clio_agentic_search.connectors.filesystem.connector import FilesystemConnector
from clio_agentic_search.storage.duckdb_store import DuckDBStorage


def test_connector_indexes_text_skips_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "readme.md").write_text("hello world", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG\r\n")
    git_dir = root / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text("ref: refs/heads/main")

    monkeypatch.setenv("CLIO_STORAGE_PATH", str(tmp_path / "test.duckdb"))
    storage = DuckDBStorage(tmp_path / "test.duckdb")
    connector = FilesystemConnector(namespace="test", root=root, storage=storage)
    connector.connect()
    try:
        report = connector.index()
        assert report.indexed_files == 1
        assert report.scanned_files == 1
    finally:
        connector.teardown()


def test_cors_headers_for_a_configured_origin() -> None:
    # CORS origins are read when the app is built, so build it in a fresh process.
    script = (
        "from fastapi.testclient import TestClient\n"
        "from clio_agentic_search.api.app import app\n"
        "r = TestClient(app, base_url='http://127.0.0.1').options('/health', headers={"
        "'Origin': 'http://localhost:3000', 'Access-Control-Request-Method': 'GET'})\n"
        "print(r.headers.get('access-control-allow-origin'))\n"
    )
    env = {**os.environ, "CLIO_CORS_ORIGINS": "http://localhost:3000"}
    output = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    ).stdout
    assert output.strip() == "http://localhost:3000"


def test_index_command_runs(
    capsys: CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sample.txt").write_text("indexing test content", encoding="utf-8")
    monkeypatch.setenv("CLIO_LOCAL_ROOT", str(docs_dir))
    monkeypatch.setenv("CLIO_STORAGE_PATH", str(tmp_path / "idx.duckdb"))

    exit_code = main(["index", "--namespace", "local_fs"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "namespace=local_fs,indexed=1" in captured.out
