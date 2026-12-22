"""Servers that run one third-party MCP server exactly as published ([upstream]).

Each such server is a thin wrapper: its manifest depends on the upstream release
named in mcp-server-versions.toml, pinned exactly, and its lock resolves that
release; no upstream code is copied into the repository. These checks keep the
inventory, the manifest and the lock saying the same thing.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = tomllib.loads(
    (ROOT / "mcp-server-versions.toml").read_text(encoding="utf-8")
)
UPSTREAM: dict[str, dict] = INVENTORY.get("upstream", {})


def test_upstream_servers_are_registered_servers() -> None:
    assert UPSTREAM
    assert set(UPSTREAM) <= set(INVENTORY["servers"])


@pytest.mark.parametrize("server", sorted(UPSTREAM))
def test_the_manifest_pins_exactly_that_release_and_the_lock_resolves_it(
    server: str,
) -> None:
    record, folder = UPSTREAM[server], ROOT / "mcp-servers" / server
    package, version = record["package"], record["version"]
    if record["registry"] == "pypi":
        manifest = tomllib.loads(
            (folder / "pyproject.toml").read_text(encoding="utf-8")
        )
        dependencies = [Requirement(d) for d in manifest["project"]["dependencies"]]
        assert [(d.name, str(d.specifier)) for d in dependencies] == [
            (package, f"=={version}")
        ]
        lock = tomllib.loads((folder / "uv.lock").read_text(encoding="utf-8"))
        locked = {row["name"]: row["version"] for row in lock["package"]}
        assert locked[package] == version
    else:
        manifest = json.loads((folder / "package.json").read_text(encoding="utf-8"))
        assert manifest["dependencies"] == {package: version}
        lock = json.loads((folder / "package-lock.json").read_text(encoding="utf-8"))
        assert lock["packages"][f"node_modules/{package}"]["version"] == version
