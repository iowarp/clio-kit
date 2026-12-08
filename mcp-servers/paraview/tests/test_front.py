"""The front without ParaView: tools, the view resource, attach decisions."""

from __future__ import annotations

import io
import json
import os
import tarfile
from importlib import resources
from pathlib import Path

import pytest
from fastmcp import Client

from paraview_mcp import attach, config, present
from paraview_mcp import server as server_module
from paraview_mcp.config import Settings, Target
from paraview_mcp.errors import ParaViewError, no_paraview
from paraview_mcp.server import mcp
from paraview_mcp.transport import LocalTransport, classify_ssh_failure

EXPECTED_TOOLS = {
    "open_view",
    "run_scene_script",
    "set_timestep",
    "set_camera",
    "fit_camera",
    "inspect_selection",
    "measure_field",
    "capture",
    "export_artifact",
    "export_animation",
    "export_scene",
    "scene_state",
    "watch_steps",
    "measure_over_time",
    "view_status",
    "stop_view_relaunch",
}


async def test_tools_list_without_paraview() -> None:
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    assert set(tools) == EXPECTED_TOOLS
    assert tools["open_view"].meta["ui"]["resourceUri"] == "ui://paraview/view"
    # Only the opening call carries the view; the view's own check is for it alone.
    assert tools["view_status"].meta["ui"] == {"visibility": ["app"]}
    assert tools["stop_view_relaunch"].meta["ui"] == {"visibility": ["app"]}
    assert all(
        "ui" not in (t.meta or {})
        for n, t in tools.items()
        if n not in ("open_view", "view_status", "stop_view_relaunch")
    )
    assert not any("connect" in name for name in tools)


async def test_a_view_that_cannot_reach_paraview_learns_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The view asks view_status; a node half whose pvserver went says why."""

    class Gone:
        def status(self, scene: str | None = None) -> dict[str, str]:
            return {"state": "lost", "code": "pvserver_lost", "text": "It stopped."}

    monkeypatch.setattr(server_module, "_attachers", {"": Gone()})
    async with Client(mcp) as client:
        result = await client.call_tool("view_status", {"scene": "s1"})
        none = await client.call_tool("view_status", {})
    assert result.structured_content == {
        "state": "lost",
        "code": "pvserver_lost",
        "text": "It stopped.",
    }
    assert none.structured_content["state"] == "lost"
    monkeypatch.setattr(server_module, "_attachers", {})
    async with Client(mcp) as client:
        closed = await client.call_tool("view_status", {})
    assert closed.structured_content["state"] == "closed"


def test_a_call_whose_node_half_ends_under_it_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The node half's watchdog ends it once its pvserver has gone mid-call: the call
    fails at once with that reason, not with a retry hint after a long wait."""
    from types import SimpleNamespace

    from fastmcp.exceptions import ToolError

    from paraview_mcp.link import LinkError

    class Client:
        def __init__(self, error: LinkError) -> None:
            self.error = error

        def command(self, *_args: object, **_kwargs: object) -> None:
            raise self.error

    class Ended:
        def __init__(self, error: LinkError, state: str) -> None:
            self.link = SimpleNamespace(client=Client(error))
            self.state = state

        def ensure(self, opening: bool = False, **_: object) -> object:
            return self.link

        def status(self, scene: str | None = None) -> dict[str, str]:
            return {"state": self.state, "code": "pvserver_lost", "text": "It stopped."}

    monkeypatch.setattr(server_module, "actor", lambda: "agent")
    reset = LinkError("Remote end closed connection without response")
    monkeypatch.setattr(server_module, "_attachers", {"": Ended(reset, "lost")})
    with pytest.raises(ToolError, match=r"It stopped\. \[pvserver_lost\]"):
        server_module.command("capture", {})
    busy = LinkError("timed out", busy=True)
    monkeypatch.setattr(server_module, "_attachers", {"": Ended(busy, "lost")})
    with pytest.raises(ToolError, match=r"\[link_lost\]"):
        server_module.command("capture", {})
    monkeypatch.setattr(server_module, "_attachers", {"": Ended(reset, "running")})
    with pytest.raises(ToolError, match=r"\[link_lost\]"):
        server_module.command("capture", {})


async def test_path_arguments_are_declared_where_paraview_runs() -> None:
    """CLIO reads ``ai.iowarp.clio/paths`` to tell a path on the ParaView machine from one
    on its own: no provenance warning for a remote open, no sandbox note for a remote
    denial, and never a local file mistaken for the remote one."""
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    declared = {
        name: (tool.meta or {}).get("ai.iowarp.clio/paths")
        for name, tool in tools.items()
        if (tool.meta or {}).get("ai.iowarp.clio/paths")
    }
    # The test process sets no address: ParaView runs on this machine. open_view's path
    # and its view descriptor's path are read by the pvserver a call joins; the exports
    # are written by the node half.
    joined = {"machine": "local", "remote_when_set": "pvserver", "access": "read"}
    assert declared == {
        "open_view": {"path": joined, "view.path": joined},
        "export_artifact": {"path": {"machine": "local", "access": "write"}},
        "export_animation": {"path": {"machine": "local", "access": "write"}},
        "export_scene": {"path": {"machine": "local", "access": "write"}},
    }
    assert tools["open_view"].meta["ui"]["resourceUri"] == "ui://paraview/view"
    remote = server_module.path_arguments(Target(address="node08"), path="read")
    assert remote == {
        "ai.iowarp.clio/paths": {
            "path": {"machine": "remote", "host": "node08", "access": "read"}
        }
    }
    # A connector that joins a pvserver reads the data on that pvserver's machine.
    forwarded = server_module.path_arguments(
        Target(), pvserver="127.0.0.1:54748", remote_when_set="pvserver", path="read"
    )
    assert forwarded["ai.iowarp.clio/paths"]["path"] == {
        "machine": "remote",
        "host": "127.0.0.1:54748",
        "remote_when_set": "pvserver",
        "access": "read",
    }


async def test_view_resource_is_an_mcp_app() -> None:
    async with Client(mcp) as client:
        listed = await client.list_resources()
        content = await client.read_resource("ui://paraview/view")
    assert [r.mime_type for r in listed] == ["text/html;profile=mcp-app"]
    html = content[0].text
    assert "ui/initialize" in html
    assert "ai.iowarp.clio/service" in html
    assert "ui/update-model-context" in html
    assert "'fullscreen'" in html
    # Context reports are throttled to ten a second.
    assert "100 - (Date.now() - lastSent)" in html
    assert "127.0.0.1" not in html and "localhost" not in html
    # A page that never reaches ParaView asks the server why, and says so.
    assert "name: 'view_status'" in html
    assert "Not drawn yet" in html


def test_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARAVIEW_ADDRESS", "node08")
    monkeypatch.setenv("PARAVIEW_VIA", "${need.via}")
    monkeypatch.setenv("PARAVIEW_PREPARE", "  module load paraview ")
    monkeypatch.setenv("PARAVIEW_IDLE_SECONDS", "5")
    settings = config.from_environment()
    assert settings.target == Target("node08", None, "module load paraview")
    assert settings.idle_seconds == 5.0
    assert settings.target.describe() == "on node08"
    assert Target("node08", "login").describe() == "on node08 through login"
    monkeypatch.delenv("PARAVIEW_ADDRESS")
    assert not config.from_environment().target.remote


def test_platform_tags() -> None:
    pip, uv = attach.platform_tags(
        {"platform": "linux-x86_64", "machine": "x86_64", "libc": ["glibc", "2.39"]}
    )
    assert "manylinux_2_28_x86_64" in pip and "manylinux2014_x86_64" in pip
    assert uv == "x86_64-manylinux_2_28"
    pip, uv = attach.platform_tags(
        {"platform": "linux-aarch64", "machine": "aarch64", "libc": ["glibc", "2.17"]}
    )
    assert uv == "aarch64-manylinux_2_17" and "manylinux_2_28_aarch64" not in pip
    pip, uv = attach.platform_tags(
        {"platform": "macosx-11.0-arm64", "machine": "arm64"}
    )
    assert pip == ["macosx_11_0_arm64"] and uv == "aarch64-apple-darwin"


def test_build_script_pins_packages_and_targets_pvpython_python() -> None:
    script = attach.build_script(
        "/home/u/.clio/paraview/3.1.0",
        {"python": "3.12", "platform": "linux-x86_64", "machine": "x86_64"},
        "/opt/pv/bin/pvpython",
    )
    for package in config.NODE_PACKAGES:
        assert package in script
    assert "--python-version 3.12" in script
    assert "--only-binary=:all:" in script
    assert "CLIO_BUILD=ok" in script


def test_code_bundle_carries_the_node_half() -> None:
    bundle, digest = attach.code_bundle()
    _, same = attach.code_bundle()
    assert digest == same and len(digest) == 16
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as archive:
        names = set(archive.getnames())
    assert {
        "run_node.py",
        "HASH",
        "paraview_node/main.py",
        "paraview_node/engine.py",
    } <= names


def test_parse_markers() -> None:
    marks = attach.parse_markers(
        "noise\nCLIO_DIR=/h/.clio\nCLIO_PVPYTHON=\nCLIO_X=a=b\n"
    )
    assert marks == {"DIR": "/h/.clio", "PVPYTHON": "", "X": "a=b"}


def test_node_slot_leaves_another_namespaces_node_half_alone() -> None:
    ours = '{"pid": 7, "net": "11"}'
    theirs = '{"pid": 29, "net": "22"}'
    # No namespace id (not Linux): the one shared record, as before.
    assert attach.node_slot({"NODE": theirs}) == ("node", {"pid": 29, "net": "22"})
    # Our own node half, or one from before the record named its namespace.
    assert attach.node_slot({"NS": "11", "NODE": ours, "LOCKED": "1"})[0] == "node"
    assert attach.node_slot({"NS": "11", "NODE": '{"pid": 7}'})[0] == "node"
    # Another namespace's node half still holds the folder: run our own beside it.
    assert attach.node_slot({"NS": "11", "NODE": theirs, "LOCKED": "1"}) == (
        "node-11",
        None,
    )
    assert attach.node_slot({"NS": "11", "LOCKED": "1"}) == ("node-11", None)
    # Its record is stale and the lock is free: take the shared record over.
    assert attach.node_slot({"NS": "11", "NODE": theirs, "LOCKED": "0"}) == (
        "node",
        None,
    )
    # Ours already runs beside it.
    assert attach.node_slot(
        {"NS": "11", "NODE": theirs, "LOCKED": "1", "OWNNODE": ours}
    ) == ("node-11", {"pid": 7, "net": "11"})


def test_node_slot_shares_a_node_half_only_behind_one_fence() -> None:
    # Windows: each front's NS is its own, and the fence names its AppContainer.
    a = '{"pid": 7, "net": "", "fence": "ac:S-1-15-2-1"}'
    marks = {"NS": "w9", "NODE": a, "LOCKED": "1"}
    assert attach.node_slot({**marks, "FENCE": "ac:S-1-15-2-1"})[0] == "node"
    assert attach.node_slot({**marks, "FENCE": "ac:S-1-15-2-2"}) == ("node-w9", None)
    # No AppContainer on either side: the host's loopback is shared.
    plain = '{"pid": 7, "net": "", "fence": ""}'
    assert attach.node_slot({"NS": "w9", "NODE": plain, "FENCE": ""})[0] == "node"


def test_link_error_tells_busy_from_unreachable() -> None:
    import urllib.error

    from paraview_mcp.link import _phase

    # The answer did not come: the node half took the request and holds its loop.
    assert _phase(TimeoutError("timed out")) == (True, False)
    # The connect was dropped (another sandbox's loopback): nothing to wait for.
    assert _phase(urllib.error.URLError(TimeoutError("timed out"))) == (False, True)
    assert _phase(urllib.error.URLError(ConnectionRefusedError())) == (False, False)


def test_native_stop_asks_a_node_half_it_cannot_signal(tmp_path: Path) -> None:
    from paraview_mcp import native
    from paraview_mcp.node.main import _try_lock

    folder = str(tmp_path)
    marks = native.probe(folder)
    assert marks["NS"] == f"w{os.getpid()}" and marks["LOCKED"] == "0"
    # Another sandbox's node half holds the folder and has lost its record.
    held = open(tmp_path / "node.lock", "a")  # noqa: SIM115 - closed below
    assert _try_lock(held)
    try:
        marks = native.probe(folder)
        assert marks["LOCKED"] == "1" and not native.lock_free(folder, "node")
        assert attach.node_slot(marks) == (native.own_slot(), None)
        # It neither answers a signal nor reads the request: the slot stays taken.
        assert native.stop(folder, 0, "node", wait=0.5) is False
        assert (tmp_path / "node.stop").exists()
    finally:
        held.close()
    assert native.stop(folder, 0, "node", wait=0.5) is True
    assert not (tmp_path / "node.stop").exists()


@pytest.mark.parametrize(
    ("stderr", "code"),
    [
        (
            "user@locked: Permission denied (password,keyboard-interactive).",
            "interactive_sign_in",
        ),
        ("user@host: Permission denied (publickey).", "key_rejected"),
        ("Host key verification failed.", "host_key_unknown"),
        (
            "ssh: Could not resolve hostname nowhere: Name or service not known",
            "unknown_host",
        ),
        ("ssh: connect to host 10.0.0.1 port 22: Connection timed out", "unreachable"),
        ("something else", "ssh_failed"),
    ],
)
def test_ssh_failures_are_typed(stderr: str, code: str) -> None:
    error = classify_ssh_failure("locked", stderr)
    assert error.code == code
    assert "locked" in error.message


def test_no_paraview_message_says_how_to_point_the_connector() -> None:
    error = no_paraview("on this machine")
    assert error.code == "no_paraview"
    assert "Where ParaView runs" in error.message
    assert "Command to run first" in error.message
    assert "no Kitware build pinned for this machine" in error.message
    remote = no_paraview("on ares", remote=True)
    assert "only to the machine it runs on" in remote.message
    assert "clear `address`" in remote.message


def test_local_attach_without_pvpython_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # AQ35: a PATH with no pvpython on it.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("CLIO_KIT_CACHE_DIR", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    # A machine Kitware has no pinned build for, so nothing is fetched.
    monkeypatch.setattr(attach.client, "machine", lambda: "linux-riscv64")
    attacher = attach.Attacher(Settings(target=Target()))
    with pytest.raises(ParaViewError) as caught:
        attacher.ensure()
    assert caught.value.code == "no_paraview"
    assert "on this machine" in caught.value.message
    folder = (
        tmp_path / ".local" / "share" / "clio-kit" / "paraview" / config.SERVER_VERSION
    )
    assert attach.local_folder(config.SERVER_VERSION) == str(folder)
    assert folder.is_dir()
    assert oct(os.stat(folder).st_mode)[-3:] == "700"


def test_no_paraview_here_fetches_the_pinned_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nothing by hand: a machine with a pinned build fetches it, and keeps the choice.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(attach.client, "machine", lambda: "windows-x86_64")
    waited: list[str] = []

    def wait(version: str, watch: object, why: str) -> str:
        waited.append(version)
        raise ParaViewError("client_fetch_failed", "stand-in")

    monkeypatch.setattr(attach.client, "wait", wait)
    attacher = attach.Attacher(Settings(target=Target()))
    with pytest.raises(ParaViewError) as caught:
        attacher.ensure()
    assert caught.value.code == "client_fetch_failed"
    assert waited == ["5.13.3"]
    assert attacher.settings.version == "5.13.3"
    assert attach.client.chosen() == "5.13.3"


def test_a_chosen_build_moves_to_the_newest_of_its_series_once_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A machine that chose 5.13.1 keeps it until 5.13.3 is here, then moves to it.
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(attach.client, "machine", lambda: "windows-x86_64")
    root = attach.client.cache_root()
    name = "pvpython.exe" if os.name == "nt" else "pvpython"

    def fetched(version: str) -> None:
        bin_dir = root / version / "ParaView" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / name).write_text("")
        (root / version / "READY").write_text("")

    fetched("5.13.1")
    attach.client.remember("5.13.1")
    assert attach.client.chosen() == "5.13.1"
    assert attach.client.newest_of("5.13.1") == "5.13.3"
    fetched("5.13.3")
    assert attach.client.chosen() == "5.13.3"
    assert attach.client.installed_of("5.13.1") == (
        "5.13.3",
        str(root / "5.13.3" / "ParaView" / "bin" / name),
    )


def test_local_folder_follows_the_host_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A confining host grants CLIO_KIT_CACHE_DIR, not the per-launch profile.
    monkeypatch.setenv("CLIO_KIT_CACHE_DIR", str(tmp_path))
    expected = tmp_path / "paraview-node" / config.SERVER_VERSION
    assert attach.local_folder(config.SERVER_VERSION) == str(expected)


async def test_scene_tool_without_paraview_returns_the_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paraview_mcp import server

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv("PARAVIEW_ADDRESS", raising=False)
    monkeypatch.setattr(server, "_attachers", {})
    monkeypatch.setattr("paraview_mcp.client.machine", lambda: "linux-riscv64")
    async with Client(mcp) as client:
        result = await client.call_tool(
            "open_view", {"path": "/data/x.vti"}, raise_on_error=False
        )
    assert result.is_error
    text = result.content[0].text
    assert "No ParaView was found on this machine" in text
    assert "[no_paraview]" in text
    # The connector's values are named by key, so the agent knows it can set them.
    for key in ("`address`", "`via`", "`prepare`"):
        assert key in text


def test_prepare_line_runs_first(tmp_path: Path) -> None:
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "pvpython").write_text("#!/bin/sh\necho fake\n")
    (fake / "pvpython").chmod(0o755)
    transport = LocalTransport(Target(prepare=f"export PATH={fake}:$PATH"))
    done = transport.run("command -v pvpython")
    assert done.stdout.strip() == str(fake / "pvpython")


def test_present_scene_text_names_the_scene_and_keeps_no_secret() -> None:
    summary = {
        "scene": "wave-1",
        "dataset": {"path": "/d/wave.vti", "growing": True},
        "objects": [
            {
                "id": "o1",
                "label": "wave.vti",
                "kind": "reader",
                "type": "XMLImageDataReader",
                "display": {"visible": True, "representation": "Outline"},
                "data": {
                    "points": 8,
                    "cells": 1,
                    "arrays": [
                        {
                            "name": "p",
                            "association": "POINTS",
                            "components": 1,
                            "range": [0.0, 1.0],
                        }
                    ],
                },
            }
        ],
        "time": {
            "steps": 4,
            "index": 1,
            "time": 0.5,
            "follow_latest": False,
            "newer_steps": 2,
            "latest_time": 1.5,
        },
        "view": {"mode": "remote", "geometry_mb": 30.0, "threshold_mb": 20.0},
    }
    text = present.scene_text(summary, "on node08")
    assert "Scene wave-1 on node08" in text
    assert "step 2 of 4" in text and "2 newer step(s)" in text
    assert "remote rendering" in text and "30.00 MB" in text
    volume = present.view_line(
        {"mode": "remote", "reason": "volume", "geometry_mb": 0.2, "threshold_mb": 20.0}
    )
    assert "a volume is shown, which only ParaView draws" in volume
    assert "scene='wave-1'" in text


def test_scene_text_names_an_empty_scene() -> None:
    text = present.scene_text(
        {"scene": "empty", "dataset": {}, "objects": [], "time": {}, "view": {}},
        "on node08",
    )
    assert "an empty scene; add sources with run_scene_script" in text


def test_measure_text() -> None:
    text = present.measure_text(
        {
            "field": "p",
            "association": "POINTS",
            "component": "magnitude",
            "object": "o1",
            "label": "wave",
            "count": 3,
            "finite": 3,
            "min": 0.0,
            "max": 2.0,
            "mean": 1.0,
            "median": 1.0,
            "std": 0.8,
            "histogram": {"edges": [0.0, 1.0, 2.0], "counts": [1, 2]},
        }
    )
    assert "min 0, max 2, mean 1" in text and "[1, 2): 2" in text


def test_scene_ids_are_stable_per_path() -> None:
    from paraview_mcp.node import manifest

    a = manifest.scene_id_for("/data/run/wave.vti")
    assert a == manifest.scene_id_for("/data/run/wave.vti")
    assert a != manifest.scene_id_for("/data/other/wave.vti")
    assert a.startswith("wave-")


def test_prune_slots_removes_only_unheld_old_slots(tmp_path: Path) -> None:
    fcntl = pytest.importorskip("fcntl")
    import time

    from paraview_mcp.node.main import prune_slots

    old = time.time() - 3600
    for name in ("node-1", "node-2", "node-3", "node"):
        for suffix in (".json", ".log", ".lock"):
            (tmp_path / f"{name}{suffix}").write_text("")
            if name != "node-3":
                os.utime(tmp_path / f"{name}{suffix}", (old, old))
    with open(tmp_path / "node-2.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert prune_slots(tmp_path, "node-9") == ["node-1"]
    assert not (tmp_path / "node-1.json").exists()
    assert not (tmp_path / "node-1.lock").exists()
    assert (tmp_path / "node-2.json").exists()
    assert (tmp_path / "node-3.json").exists()
    assert (tmp_path / "node.json").exists()


def test_manifest_round_trip(tmp_path: Path) -> None:
    from paraview_mcp.node import manifest

    scene = manifest.new_scene("s-1", {"path": "/x", "growing": False})
    scene["objects"] = [
        {"id": "o1", "kind": "reader"},
        {"id": "o2", "kind": "filter", "input": "o1", "label": "iso"},
        {"id": "o3", "kind": "filter", "input": "o2"},
        {"id": "o4", "kind": "filter", "input": "o1"},
    ]
    path = manifest.write(tmp_path, scene)
    assert json.loads(path.read_text())["updated"]
    assert manifest.read(tmp_path, "s-1")["objects"] == scene["objects"]
    assert manifest.known_scenes(tmp_path) == ["s-1"]
    assert manifest.descendants(scene, "o2") == ["o2", "o3"]
    assert manifest.find_object(scene, "iso")["id"] == "o2"
    with pytest.raises(ValueError):
        manifest.scene_dir(tmp_path, "../escape")


def test_reported_version_matches_the_node_folder_version() -> None:
    from paraview_mcp import server

    assert server.mcp.version == config.SERVER_VERSION


def _fake_ssh(tmp_path: Path, script: str) -> None:
    fake = tmp_path / "ssh"
    fake.write_text("#!/bin/sh\n" + script)
    fake.chmod(0o755)


def test_the_via_value_is_used_only_without_a_config_jump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paraview_mcp.transport import SshTransport

    _fake_ssh(tmp_path, 'case "$*" in *" -G node"*) echo "proxyjump login";; esac\n')
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    configured = SshTransport(Target("node", "other"))
    bare = SshTransport(Target("bare", "other"))
    try:
        assert configured.jump_host() == "login"
        assert bare.config_jump() is None and bare.jump_host() == "other"
    finally:
        configured.close()
        bare.close()


def test_a_password_host_fails_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paraview_mcp.transport import SshTransport

    _fake_ssh(
        tmp_path,
        'case "$*" in *" -G "*) exit 0;; esac\n'
        'echo "u@locked: Permission denied (password)." >&2; exit 255\n',
    )
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    transport = SshTransport(Target("locked"))
    with pytest.raises(ParaViewError) as caught:
        transport.open()
    assert caught.value.code == "interactive_sign_in"
    assert not transport.folder.exists()


class _FakeClient:
    def __init__(self, results: dict) -> None:
        self.results = results
        self.calls: list[tuple[str, dict]] = []
        self.actors: list[str] = []

    def command(self, name: str, args: dict, by: str = "agent", **_: object) -> dict:
        self.calls.append((name, args))
        self.actors.append(by)
        return self.results[name]


class _FakeLink:
    local_port = 43210
    token = "secret-token-value"

    def __init__(self, client: _FakeClient) -> None:
        self.client = client

    def port_for(self, remote: object) -> int:
        return self.local_port


class _FakeAttacher:
    def __init__(self, client: _FakeClient) -> None:
        import threading

        self.link = _FakeLink(client)
        self.settings = Settings(target=Target("node", "login"))
        self.cancel = threading.Event()
        self.progress = None
        self.scene = None
        self.opened: list[bool] = []

    def ensure(self, opening: bool = False, **_: object) -> _FakeLink:
        self.opened.append(opening)
        return self.link

    def remember(self, scene: str, remote: object, local: int) -> None:
        pass

    def let_go(self, scene: str) -> bool:
        # Its ParaView still shows the scene, so the scene stays here.
        return False

    def describe(self) -> dict:
        return {"where": "on node through login", "paraview": "6.2.1", "folder": "/f"}


SUMMARY = {
    "scene": "cube-1",
    "dataset": {"path": "/d/cube.vti", "growing": False},
    "objects": [
        {
            "id": "o1",
            "label": "cube.vti",
            "kind": "reader",
            "type": "XMLImageDataReader",
            "display": {"visible": True, "representation": "Outline"},
        }
    ],
    "time": {"steps": 1},
    "view": {"mode": "local", "geometry_mb": 0.1, "threshold_mb": 20.0},
    "camera": {"position": [0, 0, 1], "focal_point": [0, 0, 0], "view_up": [0, 1, 0]},
}


async def test_tools_pass_one_command_and_keep_the_token_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from paraview_mcp import server

    png = "iVBORw0KGgo="
    client = _FakeClient(
        {
            "open_view": SUMMARY,
            "run_scene_script": {
                "step": {"id": "s2", "label": "shell", "lines": 1},
                "added": [
                    {**SUMMARY["objects"][0], "id": "o3", "kind": "made", "by": "s2"}
                ],
                "scene": SUMMARY,
            },
            "measure_field": {
                "field": "p",
                "association": "POINTS",
                "component": "magnitude",
                "object": "o1",
                "count": 2,
                "finite": 2,
                "min": 0.0,
                "max": 1.0,
                "mean": 0.5,
                "median": 0.5,
                "std": 0.5,
                "histogram": {"edges": [0.0, 1.0], "counts": [2]},
            },
            "capture": {
                "png_base64": png,
                "path": "/f/c.png",
                "camera": SUMMARY["camera"],
            },
            "scene_state": SUMMARY,
            "inspect_selection": {"selection": None, "message": "Nothing is picked."},
        }
    )
    monkeypatch.setattr(server, "_attachers", {"": _FakeAttacher(client)})
    async with Client(mcp) as mcp_client:
        opened = await mcp_client.call_tool("open_view", {"path": "/d/cube.vti"})
        built = await mcp_client.call_tool(
            "run_scene_script",
            {"code": "Contour(Input=objects['o1'])", "label": "shell"},
        )
        assert "Ran script s2 shell" in built.content[0].text
        assert "made by script s2" in built.content[0].text
        measured = await mcp_client.call_tool("measure_field", {"field": "p"})
        captured = await mcp_client.call_tool("capture", {})
        state = await mcp_client.call_tool("scene_state", {})
        picked = await mcp_client.call_tool("inspect_selection", {})
    service = opened.meta["ai.iowarp.clio/service"]
    assert service == {"port": 43210, "token": "secret-token-value"}
    # A reopen replays the scene, whatever the call was (new=true would empty it).
    assert opened.meta["ai.iowarp.clio/reopen"] == {"arguments": {"scene": "cube-1"}}
    visible = json.dumps([c.model_dump() for c in opened.content]) + json.dumps(
        opened.structured_content
    )
    assert "secret-token-value" not in visible
    assert "Scene cube-1 on node through login" in opened.content[0].text
    assert client.calls[0] == (
        "open_view",
        {"path": "/d/cube.vti", "growing": False, "new": False},
    )
    assert client.calls[1] == (
        "run_scene_script",
        {"code": "Contour(Input=objects['o1'])", "label": "shell"},
    )
    assert "mean 0.5" in measured.content[0].text
    assert [c.type for c in captured.content] == ["text", "image"]
    assert "Attached on node through login" in state.content[0].text
    assert picked.content[0].text == "Nothing is picked."


async def test_a_call_the_host_marks_as_a_views_is_the_persons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JR-P12: a dashboard's linked chart moves the time; the change log says the person."""
    from paraview_mcp import server

    client = _FakeClient({"set_timestep": {"time": {"steps": 1}}})
    monkeypatch.setattr(server, "_attachers", {"": _FakeAttacher(client)})
    async with Client(mcp) as mcp_client:
        await mcp_client.call_tool("set_timestep", {"index": 2})
        await mcp_client.call_tool(
            "set_timestep", {"index": 3}, meta={server.ORIGIN_META: "view"}
        )
        await mcp_client.call_tool(
            "set_timestep", {"index": 4}, meta={server.ORIGIN_META: "something else"}
        )
    assert client.actors == ["agent", "person", "agent"]


async def test_a_final_read_after_the_run_ended_reaches_the_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relay keeps a bound view up after its run; one final read shows the last step."""
    from paraview_mcp import server

    ended = {
        "time": {"steps": 3, "index": 2, "time": 2.0, "follow_latest": True},
        "ended": True,
    }
    client = _FakeClient({"set_timestep": ended})
    monkeypatch.setattr(server, "_attachers", {"": _FakeAttacher(client)})
    async with Client(mcp) as mcp_client:
        result = await mcp_client.call_tool("set_timestep", {"final": True})
    assert client.calls[0][1]["final"] is True
    assert result.content[0].text.startswith("The run has ended; read once more.")


async def test_open_view_declares_what_its_view_reports() -> None:
    """FP-D11: the keys a dashboard links by, and the tool that sets the time."""
    from paraview_mcp import server

    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    declared = tools["open_view"].meta[server.STATE_META]
    assert {
        "key": "time",
        "tool": "set_timestep",
        "description": "The shown time value.",
    } in (declared)
    view = (resources.files("paraview_mcp") / "view.html").read_text()
    for entry in declared:
        assert f"{entry['key']}:" in view, entry["key"]
    set_timestep = tools["set_timestep"].input_schema["properties"]
    assert all(
        e.get("tool") != "set_timestep" or e["key"] in set_timestep for e in declared
    )


async def test_every_tool_declares_its_behaviour_and_tags() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()
    for tool in tools:
        hints = tool.annotations.model_dump(by_alias=True) if tool.annotations else {}
        for hint in ("readOnlyHint", "destructiveHint", "idempotentHint"):
            assert isinstance(hints.get(hint), bool), (tool.name, hint)
        assert tool.meta and tool.meta["fastmcp"]["tags"], tool.name
    by_name = {tool.name: tool.annotations for tool in tools}
    # What only reads the scene says so; what writes files over a path says that.
    for name in ("inspect_selection", "measure_field", "capture", "scene_state"):
        assert by_name[name].readOnlyHint is True
    for name in (
        "run_scene_script",
        "export_artifact",
        "export_animation",
        "export_scene",
    ):
        assert by_name[name].readOnlyHint is False
        assert by_name[name].destructiveHint is True


async def test_the_explore_prompt_walks_the_scene_tools() -> None:
    async with Client(mcp) as client:
        prompts = {prompt.name for prompt in await client.list_prompts()}
        result = await client.get_prompt("explore_dataset", {"path": "/data/run.vti"})
    assert prompts == {"explore_dataset"}
    text = result.messages[0].content.text
    assert "/data/run.vti" in text
    for tool in ("open_view", "scene_state", "measure_field", "capture"):
        assert tool in text
