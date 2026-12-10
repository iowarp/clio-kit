"""The front with no engine: what a host sees before anything heavy exists."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastmcp import Client

from slicer3d_mcp import config, engine_env, server
from slicer3d_mcp.engine import memory
from slicer3d_mcp.engine_link import Engine

TOOLS = {
    "capture",
    "export_label_volume",
    "open_view",
    "run_slicer_script",
    "save_scene",
    "view_status",
}


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLICER3D_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv(config.ENDPOINT_ENV, raising=False)
    monkeypatch.setattr(server, "_engine", Engine())


def _header(path: Path, side: int) -> Path:
    path.write_text(
        "NRRD0004\ntype: uint8\ndimension: 3\n"
        f"sizes: {side} {side} {side}\nencoding: raw\ndata file: none.raw\n"
    )
    return path


async def test_the_tools_and_the_view_are_listed_with_nothing_installed(
    tmp_path: Path,
) -> None:
    async with Client(server.mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        page = (await client.read_resource(server.VIEW_URI))[0].text
    assert set(tools) == TOOLS
    assert tools["open_view"].meta["ui"]["resourceUri"] == server.VIEW_URI
    assert tools["view_status"].meta["ui"]["visibility"] == ["app"]
    assert set(tools["save_scene"].meta["ui"]["visibility"]) == {"model", "app"}
    assert "<iframe" in page
    assert not (tmp_path / "cache").exists(), "listing installed something"


async def test_the_server_version_is_the_inventory_version() -> None:
    import tomllib

    inventory = tomllib.loads(
        (Path(__file__).resolve().parents[3] / "mcp-server-versions.toml").read_text("utf-8")
    )
    assert server.mcp.version == config.SERVER_VERSION == inventory["servers"]["slicer3d"]


async def test_view_status_says_the_engine_is_not_running() -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("view_status", {"since": -1})
    assert result.structured_content["state"] == "gone"


async def test_a_missing_file_is_refused_before_anything_is_installed(
    tmp_path: Path,
) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("open_view", {"path": str(tmp_path / "no.nrrd")})
    assert result.is_error and "[no_such_file]" in result.content[0].text
    assert not (tmp_path / "cache").exists()


async def test_a_volume_past_free_memory_needs_confirming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory, "free_bytes", lambda: 1 << 30)
    volume = _header(tmp_path / "big.nhdr", 1024)
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("open_view", {"path": str(volume)})
    shown = result.structured_content
    text = result.content[0].text
    assert not result.is_error
    assert shown["loaded"] is False and shown["needs"] == "confirm_memory"
    assert shown["volume_bytes"] == 1024**3
    assert shown["expected_peak_bytes"] == int(1024**3 * memory.PEAK_FACTOR)
    assert shown["free_bytes"] == 1 << 30
    for word in ("remote node", "cropped", "downsampled", "confirm_memory=true"):
        assert word in text
    assert not (tmp_path / "cache").exists(), "the refusal installed the engine"


async def test_an_unsupported_system_is_a_typed_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "system_key", lambda: ("linux", "riscv64"))
    monkeypatch.setattr(memory, "free_bytes", lambda: 1 << 40)
    volume = _header(tmp_path / "small.nhdr", 8)
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("open_view", {"path": str(volume)})
    assert result.is_error and "[unsupported_system]" in result.content[0].text


def test_linux_without_a_renderer_is_a_typed_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes.util

    monkeypatch.setattr(config, "system_key", lambda: ("linux", "x86_64"))
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    with pytest.raises(engine_env.EnvironmentError_) as caught:
        engine_env.check_system()
    assert caught.value.code == "no_renderer"


async def test_an_endpoint_record_off_loopback_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "endpoint.json"
    record.write_text(json.dumps({"address": "10.0.0.5:9000", "token": "t"}))
    monkeypatch.setenv(config.ENDPOINT_ENV, str(record))
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("run_slicer_script", {"code": "result = 1"})
    assert result.is_error and "[endpoint_not_loopback]" in result.content[0].text
    assert "t" != result.content[0].text  # the token is never what is shown


def test_state_goes_where_a_confining_host_lets_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLICER3D_STATE_DIR")
    assert config.state_folder() == tmp_path / "cache" / "slicer3d-state"
    monkeypatch.delenv("CLIO_KIT_CACHE_DIR")
    assert config.state_folder().name == "slicer3d"
