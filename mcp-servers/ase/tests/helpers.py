"""Call the server's tools in memory (fastmcp Client)."""

from __future__ import annotations

from typing import Any


async def call(name: str, args: dict[str, Any]) -> Any:
    from fastmcp import Client

    from ase_mcp.server import mcp

    async with Client(mcp) as client:
        return await client.call_tool(name, args)
