"""stage_resource only fetches allowed schemes and only writes under the artifacts root."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from ndp_mcp import server


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.test/x"])
async def test_stage_resource_rejects_non_http_schemes(
    url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLIO_KIT_ARTIFACTS", str(tmp_path))
    async with Client(server.mcp) as client:
        with pytest.raises(ToolError):
            await client.call_tool("stage_resource", {"url": url})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("candidate", ["../../escape.bin", "/elsewhere/escape.bin"])
def test_output_path_is_confined_to_the_artifacts_root(tmp_path: Path, candidate: str) -> None:
    root = tmp_path / "root"
    target = server._validate_output_path(candidate, default_name="resource.bin", output_dir=root)
    assert target == root.resolve() / "escape.bin"
