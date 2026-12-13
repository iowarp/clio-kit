"""Tool-profile boundary of the Spack MCP server."""

from __future__ import annotations

import importlib

import pytest

from spack_mcp import server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        (
            "user",
            {
                "spack_find",
                "spack_locate",
                "spack_search",
                "spack_info",
                "spack_site_query",
            },
        ),
        ("admin", {"spack_environment", "spack_install"}),
        (
            "all",
            {
                "spack_find",
                "spack_locate",
                "spack_search",
                "spack_info",
                "spack_site_query",
                "spack_install",
                "spack_environment",
            },
        ),
    ],
)
async def test_profiles_enforce_real_fastmcp_tool_surface(
    profile: str,
    expected: set[str],
) -> None:
    fresh_server = importlib.reload(server)
    try:
        fresh_server.apply_tool_profile(profile)
        tools = await fresh_server.mcp.list_tools(run_middleware=False)
        assert {tool.name for tool in tools} == expected
    finally:
        importlib.reload(server)


def test_unknown_profile_fails_closed() -> None:
    with pytest.raises(ValueError):
        server.apply_tool_profile("operator")
