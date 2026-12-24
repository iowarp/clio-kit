"""Model-weights cache directory resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from decimer_mcp import recognize


def test_cache_dir_prefers_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "custom-decimer"
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("DECIMER_MCP_CACHE", f"  {explicit}  ")
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))

    assert recognize.cache_dir() == explicit


def test_cache_dir_uses_kit_cache_dir_when_override_absent_or_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.setenv("DECIMER_MCP_CACHE", "   ")
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", f"  {kit_cache}  ")

    assert recognize.cache_dir() == kit_cache / "decimer-mcp"


def test_cache_dir_falls_back_to_platform_user_cache_when_unset_or_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform_cache = tmp_path / "platform-decimer-cache"
    monkeypatch.delenv("DECIMER_MCP_CACHE", raising=False)
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", "   ")
    monkeypatch.setattr(recognize, "user_cache_dir", lambda app, author: str(platform_cache))

    assert recognize.cache_dir() == platform_cache


def test_prepare_env_points_pystow_home_to_kit_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit_cache = tmp_path / "kit-cache"
    monkeypatch.delenv("DECIMER_MCP_CACHE", raising=False)
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(kit_cache))
    monkeypatch.delenv("PYSTOW_HOME", raising=False)

    recognize._prepare_env()

    assert Path(os.environ["PYSTOW_HOME"]) == kit_cache / "decimer-mcp"
