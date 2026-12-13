"""Server discovery: what the kit ships and how each server starts.

Discovery decides which servers exist at all, so a server it cannot see is a
server nobody can run. The descriptor replaced a string match over
``pyproject.toml`` that could be won by any unrelated line and could never see
a non-Python server.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from clio_kit.discovery import (
    RUNTIME_LOCKS,
    discover_servers_in,
    is_servers_root,
    read_server_descriptor,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write_server(
    root: Path, name: str, descriptor: str | None, pyproject: str
) -> Path:
    server_dir = root / name
    server_dir.mkdir(parents=True)
    (server_dir / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    if descriptor is not None:
        (server_dir / "clio-server.toml").write_text(descriptor, encoding="utf-8")
    return server_dir


def test_a_descriptor_naming_the_wrong_lock_is_refused(tmp_path: Path) -> None:
    """The lock follows from the runtime, so a per-server choice is a mistake."""
    server = tmp_path / "crystal"
    server.mkdir()
    (server / "clio-server.toml").write_text(
        'name = "crystal"\nruntime = "node"\n'
        'lock = "yarn.lock"\nentry = "bundle/server.js"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="package-lock.json"):
        read_server_descriptor(server)


def test_one_malformed_descriptor_does_not_hide_the_others(tmp_path: Path) -> None:
    """A broken server must cost only itself, not the whole catalogue."""
    _write_server(tmp_path, "broken", 'runtime = "python"\n', "[project]\nname='b'\n")
    _write_server(
        tmp_path,
        "hdf5",
        'name = "hdf5"\nruntime = "python"\nentry = "hdf5-mcp"\n',
        "[project]\nname='h'\n",
    )

    entry_commands, _ = discover_servers_in(tmp_path)

    assert set(entry_commands) == {"hdf5"}


def test_a_servers_root_may_hold_only_descriptors(tmp_path: Path) -> None:
    """A non-Python server has no pyproject.toml to be recognised by."""
    root = tmp_path / "servers"
    server = root / "crystal"
    server.mkdir(parents=True)
    (server / "clio-server.toml").write_text(
        'name = "crystal"\nruntime = "node"\nentry = "crystal"\n', encoding="utf-8"
    )

    assert is_servers_root(root)
    assert not is_servers_root(tmp_path / "nothing-here")


def test_every_shipped_server_describes_itself() -> None:
    """A shipped server with no descriptor falls back; one with a wrong one lies."""
    servers_root = REPOSITORY_ROOT / "mcp-servers"
    # Python servers by their manifest, hosted Node and Go ones by descriptor.
    shipped = sorted(
        {
            path.parent
            for pattern in ("*/pyproject.toml", "*/clio-server.toml")
            for path in servers_root.glob(pattern)
        }
    )
    assert shipped

    for server_dir in shipped:
        descriptor = read_server_descriptor(server_dir)
        assert descriptor is not None, f"{server_dir.name} has no clio-server.toml"
        assert descriptor["name"] == server_dir.name
        python = (server_dir / "pyproject.toml").is_file()
        assert (descriptor["runtime"] == "python") == python
        assert (server_dir / RUNTIME_LOCKS[descriptor["runtime"]]).is_file()

    entry_commands, directories = discover_servers_in(servers_root)
    assert set(entry_commands) == {server.name for server in shipped}
    assert all(directories[name] == name for name in entry_commands)
