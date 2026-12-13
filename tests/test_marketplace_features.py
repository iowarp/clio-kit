"""Regressions from actual installation and contribution audit failures."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from clio_kit.community import read_community_entries
from clio_kit.federation import refresh_marketplace
from clio_kit.plugins import build_community_entry


def test_contribution_roundtrips_quotes_newlines_and_unicode(tmp_path: Path) -> None:
    manifest = {
        "name": "crystal",
        "description": 'Tools for "crystals".\nPath C:\\data; λ',
        "author": {"name": 'A "Lab"'},
        "keywords": ['a"b', "x\ny"],
    }
    entries = tmp_path / "community" / "entries"
    entries.mkdir(parents=True)
    (entries / "crystal.toml").write_text(
        build_community_entry(manifest, "lab/crystal")
    )
    result = read_community_entries(tmp_path)[0]
    assert result["description"] == manifest["description"]
    assert result["keywords"] == manifest["keywords"]
    assert result["metadata"]["maintainer"] == manifest["author"]["name"]


def _git(directory: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(directory), *args], text=True
    ).strip()


def _publish(directory: Path, plugins: list[str]) -> str:
    for name in plugins:
        manifest = directory / "plugins" / name / ".claude-plugin" / "plugin.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps({"name": name, "description": name, "version": "1.0.0"})
        )
        (manifest.parent.parent / "agents").mkdir(exist_ok=True)
        (manifest.parent.parent / "agents" / "review.md").write_text(
            "---\nname: review\ndescription: Review data\n---\nReview the provided data.\n"
        )
    index = directory / ".claude-plugin" / "marketplace.json"
    index.parent.mkdir(exist_ok=True)
    index.write_text(
        json.dumps(
            {
                "name": "lab",
                "owner": {"name": "Lab"},
                "plugins": [
                    {"name": name, "source": f"./plugins/{name}"} for name in plugins
                ],
            }
        )
    )
    _git(directory, "add", ".")
    _git(
        directory,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "Update catalogue",
    )
    return _git(directory, "rev-parse", "HEAD")


def test_federation_fetch_update_removal_and_atomic_failure(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q")
    revision = _publish(upstream, ["crystal"])
    root = tmp_path / "kit"
    entries = root / "community" / "entries"
    entries.mkdir(parents=True)
    (entries / "lab.toml").write_text(
        f'name="lab"\nkind="marketplace"\ndescription="Lab"\n[source]\ntype="url"\nurl="{upstream.as_uri()}"\n'
    )
    index = root / ".claude-plugin" / "marketplace.json"
    index.parent.mkdir()
    index.write_text(
        json.dumps({"name": "clio-kit", "owner": {"name": "Kit"}, "plugins": []})
    )
    lock = refresh_marketplace(root)
    plugin = json.loads(index.read_text())["plugins"][0]
    assert lock["imported_names"] == ["crystal"]
    assert plugin["source"]["sha"] == revision
    assert plugin["source"]["path"] == "plugins/crystal"
    _publish(upstream, ["wave"])
    refresh_marketplace(root)
    assert [p["name"] for p in json.loads(index.read_text())["plugins"]] == ["wave"]
    # Federation may preserve another Clio product's names, but cannot
    # replace a maintained plugin with an external source.
    current = json.loads(index.read_text())
    owned = {"name": "clio-hpc", "source": "./plugins/clio-hpc"}
    current["plugins"].append(owned)
    index.write_text(json.dumps(current))
    before = index.read_bytes()
    lock_path = index.with_name("federation.lock.json")
    before_lock = lock_path.read_bytes()
    _publish(upstream, ["clio-hpc"])
    with pytest.raises(ValueError, match="collision"):
        refresh_marketplace(root)
    assert index.read_bytes() == before
    assert lock_path.read_bytes() == before_lock
    (entries / "lab.toml").unlink()
    refresh_marketplace(root)
    assert json.loads(index.read_text())["plugins"] == [owned]


@pytest.mark.parametrize(
    "source",
    [
        {"source": "github", "repo": "owner/repo;touch-injected"},
        {
            "source": "git-subdir",
            "url": "https://example.org/repo.git",
            "path": "../outside",
        },
        {"source": "url", "url": "ext::sh -c injected"},
        {"source": "npm", "package": "bad package"},
    ],
)
def test_external_sources_reject_unsafe_coordinates(source):
    from clio_kit.community import validate_source_location

    with pytest.raises(ValueError):
        validate_source_location(source)


def test_external_marketplace_command_quotes_url_metacharacters():
    import shlex
    from clio_kit.community import marketplace_add_command

    target = "https://example.org/repo.git?token=x&other=y"
    assert shlex.split(marketplace_add_command({"source": "url", "url": target})) == [
        "claude",
        "plugin",
        "marketplace",
        "add",
        target,
    ]
