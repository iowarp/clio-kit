"""The front without ParaView: declared paths, node slots, bundles and manifests."""

from __future__ import annotations

import io
import json
import os
import tarfile
import time
from pathlib import Path

import pytest
from fastmcp import Client

from paraview_mcp import attach
from paraview_mcp import server as server_module
from paraview_mcp.config import Target
from paraview_mcp.node import manifest
from paraview_mcp.node.main import _try_lock, prune_slots
from paraview_mcp.server import mcp
from paraview_mcp.transport import classify_ssh_failure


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


@pytest.mark.windows
def test_native_stop_asks_a_node_half_it_cannot_signal(tmp_path: Path) -> None:
    from paraview_mcp import native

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
    assert classify_ssh_failure("locked", stderr).code == code


def test_scene_ids_are_stable_per_path() -> None:
    a = manifest.scene_id_for("/data/run/wave.vti")
    assert a == manifest.scene_id_for("/data/run/wave.vti")
    assert a != manifest.scene_id_for("/data/other/wave.vti")
    assert a.startswith("wave-")


def test_prune_slots_removes_only_unheld_old_slots(tmp_path: Path) -> None:
    old = time.time() - 3600
    for name in ("node-1", "node-2", "node-3", "node"):
        for suffix in (".json", ".log", ".lock"):
            (tmp_path / f"{name}{suffix}").write_text("")
            if name != "node-3":
                os.utime(tmp_path / f"{name}{suffix}", (old, old))
    with open(tmp_path / "node-2.lock", "a") as held:
        assert _try_lock(held)
        assert prune_slots(tmp_path, "node-9") == ["node-1"]
    assert not (tmp_path / "node-1.json").exists()
    assert not (tmp_path / "node-1.lock").exists()
    assert (tmp_path / "node-2.json").exists()
    assert (tmp_path / "node-3.json").exists()
    assert (tmp_path / "node.json").exists()


def test_manifest_round_trip(tmp_path: Path) -> None:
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
