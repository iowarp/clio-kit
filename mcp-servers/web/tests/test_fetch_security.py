"""Security boundaries of ``fetch``: SSRF guard, scheme allow-list, size and redirect caps,
and artifact-path confinement.

The redirect and size-cap cases serve the remote side with pytest-httpx; the guards under
test are the server's own code.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from pytest_httpx import HTTPXMock, IteratorStream

from web_mcp import fetch_utils
from web_mcp.server import REASON_BLOCKED_HOST, mcp


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",  # cloud metadata
        "http://127.0.0.1:8080/internal",
        "http://10.0.0.5/admin",
        "http://192.168.1.1/",
        "http://localhost/secret",
        "http://[::1]/",
    ],
)
async def test_fetch_blocks_private_and_metadata_hosts(url: str) -> None:
    """A literal loopback/private/link-local host (or localhost) is refused before any request."""
    async with Client(mcp) as client:
        with pytest.raises(ToolError) as excinfo:
            await client.call_tool("fetch", {"target": url})
    assert REASON_BLOCKED_HOST in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["file:///etc/passwd", "ftp://example.test/x"])
async def test_fetch_refuses_non_http_schemes(target: str) -> None:
    async with Client(mcp) as client:
        with pytest.raises(ToolError):
            await client.call_tool("fetch", {"target": target})


@pytest.mark.asyncio
async def test_fetch_blocks_redirect_into_metadata(httpx_mock: HTTPXMock) -> None:
    """A public url that 302-redirects to the metadata IP is blocked at the hop (redirect SSRF)."""
    httpx_mock.add_response(
        url="https://public.test/go",
        status_code=302,
        headers={"location": "http://169.254.169.254/latest/meta-data/"},
    )
    async with Client(mcp) as client:
        with pytest.raises(ToolError) as excinfo:
            await client.call_tool("fetch", {"target": "https://public.test/go"})
    assert REASON_BLOCKED_HOST in str(excinfo.value)


@pytest.mark.asyncio
async def test_fetch_rejects_redirect_loop(httpx_mock: HTTPXMock) -> None:
    """The explicit redirect cap terminates cyclic public redirects."""
    for _ in range(6):
        httpx_mock.add_response(
            url="https://x.test/loop",
            status_code=302,
            headers={"location": "https://x.test/loop"},
        )
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="5 redirects"):
            await client.call_tool("fetch", {"target": "https://x.test/loop"})


@pytest.mark.asyncio
async def test_fetch_size_cap_content_length(httpx_mock: HTTPXMock) -> None:
    """An advertised content-length over the cap is refused."""
    httpx_mock.add_response(
        url="https://example.test/big.txt",
        content=b"x" * 100,
        headers={"content-type": "text/plain"},
    )
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="10 bytes"):
            await client.call_tool(
                "fetch", {"target": "https://example.test/big.txt", "max_bytes": 10}
            )


@pytest.mark.asyncio
async def test_fetch_size_cap_mid_stream(httpx_mock: HTTPXMock) -> None:
    """A body without content-length that exceeds the cap mid-stream is refused."""
    httpx_mock.add_response(
        url="https://example.test/stream",
        stream=IteratorStream([b"a" * 8, b"b" * 8]),
        headers={"content-type": "text/plain"},
    )
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="10 bytes"):
            await client.call_tool(
                "fetch", {"target": "https://example.test/stream", "max_bytes": 10}
            )


def test_validate_output_path_accepts_inside_and_confines_outside(tmp_path: Path) -> None:
    """Absolute artifact paths are accepted only when they stay under the configured root."""
    inside = tmp_path / "nested" / "inside.md"
    assert (
        fetch_utils.validate_output_path(
            inside,
            default_name="default.md",
            configured_root=str(tmp_path),
        )
        == inside.resolve()
    )
    outside = tmp_path.parent / "outside.md"
    assert (
        fetch_utils.validate_output_path(
            outside,
            default_name="default.md",
            configured_root=str(tmp_path),
        )
        == (tmp_path / "outside.md").resolve()
    )
