"""Shared pytest configuration for the JARVIS MCP tests."""

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def reset_server_manager_cache():
    """Clear the lazy server manager cache around every test."""
    with patch("jarvis_mcp.server._manager", None):
        yield
