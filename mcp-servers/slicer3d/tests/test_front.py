"""The front with no engine: what a host sees before anything heavy exists."""

from __future__ import annotations

import json
import socket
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


# -- an engine served elsewhere, named by its endpoint record -----------------------------


class _FakeEngine:
    """An engine's routes on a loopback port, behind a bearer token, recording each command."""

    TOKEN = "s3cret-engine-token-0123456789abcdef"

    def __init__(self) -> None:
        import http.server
        import threading

        fake = self
        self.commands: list[dict] = []

        class Routes(http.server.BaseHTTPRequestHandler):
            def _answer(self, document: dict, status: int = 200) -> None:
                body = json.dumps(document).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _allowed(self) -> bool:
                if self.headers.get("Authorization") == f"Bearer {fake.TOKEN}":
                    return True
                self._answer({"error": "A valid token is required."}, 401)
                return False

            def do_GET(self) -> None:
                if not self._allowed():
                    return
                if self.path.startswith("/clio/revision"):
                    self._answer({"revision": 1, "segments": [], "volume": {}, "saved": None})
                else:
                    self._answer({"pid": 1, "loaded": None, "revision": 1})

            def do_POST(self) -> None:
                if not self._allowed():
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.commands.append(body)
                if body["op"] == "probe":
                    result = {"bytes": 1000, "basis": "its header", "peak": 3500, "free": 10**9}
                elif body["op"] == "open":
                    result = {
                        "dimensions": [4, 5, 6],
                        "spacing": [0.1, 0.1, 0.1],
                        "scalar_type": "unsigned short",
                        "bytes": 240,
                        "scene_target": "/site/state/scene/scene.mrb",
                        "already_open": False,
                    }
                elif body["op"] == "script":
                    result = {"result": 1, "printed": "", "seconds": 0.0}
                else:
                    result = {
                        "path": body.get("path"),
                        "dimensions": [4, 5, 6],
                        "spacing": [0.1, 0.1, 0.1],
                        "segments": {"void": 7},
                    }
                self._answer({"ok": True, "revision": 1, **result})

            def log_message(self, *_: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Routes)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def record(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"address": f"127.0.0.1:{self.port}", "token": self.TOKEN, "where": "node07"}
            )
        )
        return path

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def served_engine() -> object:
    fake = _FakeEngine()
    yield fake
    fake.close()


async def test_the_path_arguments_follow_the_engine_a_call_names() -> None:
    async with Client(server.mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    for name, argument in (
        ("open_view", "path"),
        ("open_view", "scene"),
        ("export_label_volume", "path"),
    ):
        declared = tools[name].meta[server.PATHS_META][argument]
        assert declared["machine"] == "local" and declared["remote_when_set"] == "engine"
        assert "engine" in tools[name].input_schema["properties"]


async def test_open_view_attaches_through_a_named_record_and_keeps_the_secret(
    tmp_path: Path, served_engine: _FakeEngine
) -> None:
    named = served_engine.record(tmp_path / "workspace" / "slicer3d-endpoint.json")
    site_path = "/mnt/data/scan/part.nrrd"
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("open_view", {"path": site_path, "engine": str(named)})
        again = await client.call_tool_mcp("open_view", {"path": site_path, "engine": str(named)})
        exported = await client.call_tool_mcp(
            "export_label_volume", {"path": "/mnt/data/out/labels.nrrd", "engine": str(named)}
        )
    assert not result.is_error, result.content[0].text
    assert not again.is_error, again.content[0].text
    kept = tmp_path / "state" / "attached" / "endpoint.json"
    # The secret is in one place: the server's own folder. The named file is gone.
    assert not named.exists() and json.loads(kept.read_text())["token"] == served_engine.TOKEN
    # The site's paths reach the engine as they were given, and the scene stays on the site.
    opened = [command for command in served_engine.commands if command["op"] == "open"]
    assert opened[0]["path"] == site_path and opened[0]["scene_dir"] is None
    export = [command for command in served_engine.commands if command["op"] == "export"]
    assert export[0]["path"] == "/mnt/data/out/labels.nrrd" and not exported.is_error
    shown = result.content[0].text + json.dumps(result.structured_content)
    assert "node07" in shown and served_engine.TOKEN not in shown
    # The host gets the service for its own route, and what to replay names the kept record.
    assert result.meta[server.SERVICE_META] == {
        "port": served_engine.port,
        "token": served_engine.TOKEN,
    }
    assert result.meta[server.REOPEN_META]["arguments"] == {
        "path": site_path,
        "scene": "/site/state/scene/scene.mrb",
        "engine": str(kept),
    }


async def test_a_replay_names_the_kept_record(tmp_path: Path, served_engine: _FakeEngine) -> None:
    kept = served_engine.record(tmp_path / "state" / "attached" / "endpoint.json")
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp(
            "open_view", {"path": "/mnt/data/scan.nrrd", "engine": str(kept)}
        )
    assert not result.is_error, result.content[0].text
    assert kept.is_file(), "the server's own copy is never removed"


async def test_a_named_record_that_is_not_there_is_a_typed_refusal(tmp_path: Path) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp(
            "open_view", {"path": "/mnt/data/scan.nrrd", "engine": str(tmp_path / "missing.json")}
        )
    assert result.is_error and "[endpoint_missing]" in result.content[0].text
    assert "slicer3d-endpoint.json" in result.content[0].text


async def test_the_named_engine_stays_in_use_by_a_new_server(
    tmp_path: Path, served_engine: _FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = served_engine.record(tmp_path / "workspace" / "slicer3d-endpoint.json")
    async with Client(server.mcp) as client:
        first = await client.call_tool_mcp(
            "open_view", {"path": "/mnt/data/scan.nrrd", "engine": str(named)}
        )
    assert not first.is_error, first.content[0].text
    # A new server process: nothing in memory, only its own folder.
    monkeypatch.setattr(server, "_engine", Engine())
    async with Client(server.mcp) as client:
        script = await client.call_tool_mcp("run_slicer_script", {"code": "result = 1"})
        again = await client.call_tool_mcp(
            "open_view", {"path": "/mnt/data/scan.nrrd", "engine": str(named)}
        )
    # A call with no path works on the named engine, never on a new one started here.
    assert [command["op"] for command in served_engine.commands].count("script") == 1
    assert not again.is_error, again.content[0].text
    assert not script.is_error, script.content[0].text
    assert server._engine.attached and server._engine.process is None


async def test_a_local_file_opens_here_once_the_named_engine_has_gone(
    tmp_path: Path, served_engine: _FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = served_engine.record(tmp_path / "workspace" / "slicer3d-endpoint.json")
    async with Client(server.mcp) as client:
        await client.call_tool_mcp(
            "open_view", {"path": "/mnt/data/scan.nrrd", "engine": str(named)}
        )
    served_engine.close()
    monkeypatch.setattr(server, "_engine", Engine())
    monkeypatch.setattr(memory, "free_bytes", lambda: 10)
    local = _header(tmp_path / "here.nrrd", 64)
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("open_view", {"path": str(local)})
    # The record is dropped and the call goes on as a local one (here: the memory report).
    assert not config.attached_record().exists()
    assert not result.is_error and result.structured_content["needs"] == "confirm_memory"


@pytest.mark.parametrize(
    "name", ["slice_0001.tif", "SLICE_0001.TIFF", "a.png", "/mnt/scan/s_0000.tif"]
)
async def test_a_slice_image_is_refused_before_any_engine(tmp_path: Path, name: str) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp("open_view", {"path": name})
    assert result.is_error and "[slice_images_not_read]" in result.content[0].text
    assert "NRRD" in result.content[0].text
    assert not (tmp_path / "cache").exists() and server._engine.process is None


async def test_a_forward_that_moved_is_reached_by_the_address_given(
    tmp_path: Path, served_engine: _FakeEngine
) -> None:
    """The record keeps the port named at the start; the forward may listen on another."""
    named = tmp_path / "scratch" / "slicer3d-endpoint.json"
    named.parent.mkdir(parents=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        stale = probe.getsockname()[1]
    written = {"address": f"127.0.0.1:{stale}", "token": served_engine.TOKEN, "where": "node07"}
    named.write_text(json.dumps(written))
    site_path = "/mnt/data/scan/part.nrrd"
    async with Client(server.mcp) as client:
        refused = await client.call_tool_mcp("open_view", {"path": site_path, "engine": str(named)})
        assert refused.is_error and "[endpoint_not_answering]" in refused.content[0].text
        assert "engine_address" in refused.content[0].text
        opened = await client.call_tool_mcp(
            "open_view",
            {
                "path": site_path,
                "engine": str(named),
                "engine_address": f"127.0.0.1:{served_engine.port}",
            },
        )
        again = await client.call_tool_mcp("open_view", {"path": site_path, "engine": str(named)})
    assert not opened.is_error, opened.content[0].text
    assert not again.is_error, again.content[0].text
    kept = tmp_path / "state" / "attached" / "endpoint.json"
    # The record is as the service wrote it; the address given is kept beside it.
    assert json.loads(kept.read_text()) == written and not named.exists()
    assert kept.with_name("address.txt").read_text() == f"127.0.0.1:{served_engine.port}"
    assert opened.meta[server.SERVICE_META]["port"] == served_engine.port
    assert served_engine.TOKEN not in opened.content[0].text


async def test_a_new_record_drops_the_address_given_for_the_last(
    tmp_path: Path, served_engine: _FakeEngine
) -> None:
    first = served_engine.record(tmp_path / "scratch" / "one.json")
    async with Client(server.mcp) as client:
        await client.call_tool_mcp(
            "open_view",
            {
                "path": "/mnt/a.nrrd",
                "engine": str(first),
                "engine_address": f"127.0.0.1:{served_engine.port}",
            },
        )
        note = tmp_path / "state" / "attached" / "address.txt"
        assert note.is_file()
        second = served_engine.record(tmp_path / "scratch" / "two.json")
        result = await client.call_tool_mcp(
            "open_view", {"path": "/mnt/a.nrrd", "engine": str(second)}
        )
    assert not result.is_error, result.content[0].text
    assert not note.exists()


@pytest.mark.parametrize("address", ["10.0.0.5:8080", "127.0.0.1", "127.0.0.1:0", "node07:41077"])
async def test_an_engine_address_off_loopback_is_refused(
    tmp_path: Path, served_engine: _FakeEngine, address: str
) -> None:
    named = served_engine.record(tmp_path / "scratch" / "slicer3d-endpoint.json")
    async with Client(server.mcp) as client:
        result = await client.call_tool_mcp(
            "open_view",
            {"path": "/mnt/a.nrrd", "engine": str(named), "engine_address": address},
        )
    assert result.is_error and "[endpoint_not_loopback]" in result.content[0].text
    assert named.is_file(), "a refused call takes nothing"
