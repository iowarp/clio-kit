"""Listing indexed documents and paginating query results on real data."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pytest import CaptureFixture

from clio_agentic_search.api.app import _registry, app
from clio_agentic_search.cli.main import main


class TestListCommand:
    def test_list_shows_indexed_documents(
        self,
        capsys: CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "alpha.txt").write_text("alpha content", encoding="utf-8")
        (docs_dir / "beta.md").write_text("beta content", encoding="utf-8")
        monkeypatch.setenv("CLIO_LOCAL_ROOT", str(docs_dir))
        monkeypatch.setenv("CLIO_STORAGE_PATH", str(tmp_path / "list2.duckdb"))

        main(["index", "--namespace", "local_fs"])
        exit_code = main(["list", "--namespace", "local_fs"])
        captured = capsys.readouterr()

        assert exit_code == 0
        assert "alpha.txt" in captured.out
        assert "beta.md" in captured.out
        assert "Total: 2 documents" in captured.out


class TestDocumentsEndpoint:
    def test_documents_endpoint_returns_list(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "test.txt").write_text("api document listing test", encoding="utf-8")
        monkeypatch.setenv("CLIO_LOCAL_ROOT", str(docs_dir))
        monkeypatch.setenv("CLIO_STORAGE_PATH", str(tmp_path / "docs-api.duckdb"))
        _registry.cache_clear()

        client = TestClient(app)
        # First index via query
        client.post("/query", json={"namespace": "local_fs", "query": "test"})
        # Then list
        response = client.get("/documents", params={"namespace": "local_fs"})

        assert response.status_code == 200
        payload = response.json()
        assert payload["total_documents"] >= 1
        assert payload["total_chunks"] >= 1
        assert any(d["uri"] == "test.txt" for d in payload["documents"])

        _registry().teardown()
        _registry.cache_clear()


class TestQueryPagination:
    def test_pagination_offset_skips_results(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "a.txt").write_text("content for pagination offset test", encoding="utf-8")
        monkeypatch.setenv("CLIO_LOCAL_ROOT", str(docs_dir))
        monkeypatch.setenv("CLIO_STORAGE_PATH", str(tmp_path / "pag2.duckdb"))
        _registry.cache_clear()

        client = TestClient(app)
        # Get all results first
        full = client.post(
            "/query",
            json={"namespace": "local_fs", "query": "content", "offset": 0, "limit": 100},
        ).json()
        # Then with high offset
        offset = client.post(
            "/query",
            json={
                "namespace": "local_fs",
                "query": "content",
                "offset": full["total_count"],
                "limit": 100,
            },
        ).json()

        assert offset["total_count"] == full["total_count"]
        assert len(offset["citations"]) == 0

        _registry().teardown()
        _registry.cache_clear()
