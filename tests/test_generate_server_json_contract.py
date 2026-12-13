"""Output invariants of the registry and marketplace generator."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import IO, Any

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _load_generator() -> ModuleType:
    script = REPOSITORY_ROOT / "scripts" / "generate_server_json.py"
    spec = importlib.util.spec_from_file_location("clio_kit_manifest_generator", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load manifest generator: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GENERATOR = _load_generator()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _shipped_servers() -> list[Path]:
    return sorted(
        path
        for path in (REPOSITORY_ROOT / "mcp-servers").iterdir()
        if GENERATOR.is_server_dir(path)
    )


def _marketplace_server_entries(versions: dict[str, str]) -> dict[str, Any]:
    marketplace = _read_json(REPOSITORY_ROOT / ".claude-plugin" / "marketplace.json")
    return {
        plugin["name"].removeprefix("clio-"): plugin
        for plugin in marketplace["plugins"]
        if isinstance(plugin["source"], str)
        and plugin["source"].startswith("./plugins/")
        and plugin["name"].removeprefix("clio-") in versions
    }


def test_json_writer_emits_identical_lf_bytes_on_every_platform(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Generated release metadata must remain byte-identical on Windows."""
    real_open = open
    observed: dict[str, Any] = {}

    def checked_open(*args: Any, **kwargs: Any) -> IO[str]:
        observed["newline"] = kwargs.get("newline")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(GENERATOR, "open", checked_open, raising=False)
    output = tmp_path / "manifest.json"
    GENERATOR._write_json(output, {"name": "demo", "args": ["a", "b"]})

    assert observed["newline"] == "\n"
    assert output.read_bytes() == (
        b'{\n  "name": "demo",\n  "args": [\n    "a",\n    "b"\n  ]\n}\n'
    )


def test_every_server_record_has_a_runnable_package_coordinate() -> None:
    """Registry, plugin and marketplace records all launch the exact server."""
    root_version = GENERATOR.read_root_version(REPOSITORY_ROOT)
    versions = GENERATOR.read_server_versions(REPOSITORY_ROOT)
    servers = _shipped_servers()
    marketplace = _marketplace_server_entries(versions)

    assert servers
    assert {server.name for server in servers} == set(versions) == set(marketplace)
    for server in servers:
        name = server.name
        manifest = _read_json(server / "server.json")
        plugin_root = REPOSITORY_ROOT / "plugins" / f"clio-{name}"
        plugin = _read_json(plugin_root / ".claude-plugin" / "plugin.json")
        launch = _read_json(plugin_root / ".mcp.json")

        assert manifest["packages"] == [
            {
                "registryType": "pypi",
                "identifier": "clio-kit",
                "version": root_version,
                "transport": {"type": "stdio"},
                "packageArguments": [
                    {"type": "positional", "value": "mcp-server"},
                    {"type": "positional", "value": name},
                ],
            }
        ], name
        assert launch == {
            f"clio-{name}": {"command": "clio-kit", "args": ["mcp-server", name]}
        }
        assert manifest["version"] == plugin["version"] == versions[name]
        assert marketplace[name]["version"] == versions[name]


def test_bundles_partition_the_shipped_servers() -> None:
    """Every shipped server sits in exactly one bundle; holes are refused."""
    shipped = {server.name for server in _shipped_servers()}
    bundles = GENERATOR.read_bundles(REPOSITORY_ROOT)

    GENERATOR.assert_bundles_partition_servers(bundles, shipped)
    placed = [server for bundle in bundles.values() for server in bundle["servers"]]
    assert sorted(placed) == sorted(shipped)

    first, *rest = bundles
    with pytest.raises(ValueError, match="unplaced"):
        GENERATOR.assert_bundles_partition_servers(
            {name: bundles[name] for name in rest}, shipped
        )
    duplicated = dict(bundles)
    duplicated["clio-duplicate"] = {"servers": list(bundles[first]["servers"][:1])}
    with pytest.raises(ValueError, match="duplicated"):
        GENERATOR.assert_bundles_partition_servers(duplicated, shipped)


def test_published_scope_matches_mcp_server_versions() -> None:
    """server.json scope, marketplace category and registry selection agree."""
    versions = GENERATOR.read_server_versions(REPOSITORY_ROOT)
    scopes = GENERATOR.read_server_classification(REPOSITORY_ROOT, versions)
    publish = GENERATOR.read_registry_publish_servers(REPOSITORY_ROOT)
    marketplace = _marketplace_server_entries(versions)

    assert set(scopes) == set(versions)
    assert set(scopes.values()) == {"scientific", "general"}
    for name, scope in scopes.items():
        manifest = _read_json(REPOSITORY_ROOT / "mcp-servers" / name / "server.json")
        assert manifest["scope"] == scope, name
        assert marketplace[name]["category"] == scope, name
    assert publish
    assert len(set(publish)) == len(publish)
    assert set(publish) <= set(versions)
