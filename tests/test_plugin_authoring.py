"""Contributor-facing plugin authoring: scaffold, check, submit.

The marketplace indexes outside plugins rather than vendoring them, so a
contributor's directory never passes through this repository's CI. These checks
are the only thing standing between a malformed plugin and a user's install.
"""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from clio_kit.community import read_community_entries, read_federated_marketplaces
from clio_kit.plugins import (
    plugin_group,
    validate_plugin,
)


def _scaffold(directory: Path, name: str | None = None) -> None:
    args = ["init", str(directory)]
    if name is not None:
        args += ["--name", name]
    result = CliRunner().invoke(plugin_group, args)
    assert result.exit_code == 0, result.output


def test_scaffold_is_valid_the_moment_it_is_created(tmp_path: Path) -> None:
    """A contributor's first `validate` must pass, or the tool taught nothing."""
    plugin_dir = tmp_path / "materials-lab"
    _scaffold(plugin_dir)

    manifest, problems = validate_plugin(plugin_dir)

    assert problems == []
    assert manifest["name"] == "materials-lab"
    # The conventional layout is picked up on its own. Emitting component path
    # fields would hand every contributor one more thing that can point
    # somewhere that does not survive installation.
    assert not {"skills", "agents", "commands", "hooks"} & set(manifest)
    assert (plugin_dir / "skills" / "materials-lab-workflow" / "SKILL.md").is_file()
    assert not (plugin_dir / ".mcp.json").exists()  # no fictitious executable


def test_validation_catches_what_breaks_only_after_install(tmp_path: Path) -> None:
    """A path out of the plugin root works locally and fails on a user's machine."""
    plugin_dir = tmp_path / "materials-lab"
    _scaffold(plugin_dir)
    manifest_path = plugin_dir / ".claude-plugin" / "plugin.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["skills"] = "../shared/skills"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    _, problems = validate_plugin(plugin_dir)

    assert any("leaves the plugin directory" in problem for problem in problems)


def test_submit_round_trips_into_a_marketplace_entry(tmp_path: Path) -> None:
    """What `submit` writes must be what the generator reads back."""
    plugin_dir = tmp_path / "plugin" / "materials-lab"
    _scaffold(plugin_dir)
    manifest_path = plugin_dir / ".claude-plugin" / "plugin.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["description"] = "Crystal structure skills."
    manifest["author"] = {"name": "some-lab"}
    manifest["keywords"] = ["materials"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    checkout = tmp_path / "clio-kit"
    entry_path = checkout / "community" / "entries" / "materials-lab.toml"
    entry_path.parent.mkdir(parents=True)
    result = CliRunner().invoke(
        plugin_group,
        [
            "submit",
            str(plugin_dir),
            "--repo",
            "some-lab/materials-agent-skills",
            "--output",
            str(entry_path),
        ],
    )
    assert result.exit_code == 0, result.output

    entries = read_community_entries(checkout)

    assert len(entries) == 1
    assert entries[0]["source"] == {
        "source": "github",
        "repo": "some-lab/materials-agent-skills",
    }
    assert entries[0]["metadata"] == {"maintainer": "some-lab", "indexed": True}


# --- submitting a whole catalogue rather than one plugin --------------------
#
# The tier that makes this a meta-marketplace rather than a catalogue of our
# own work. It had no CLI path at all: a contributor hand-wrote the TOML and
# found out at review, while the other two tiers got init/validate/submit.


def _scaffold_marketplace(
    directory: Path, *, description: str = "A lab's tools."
) -> Path:
    manifest = directory / ".claude-plugin" / "marketplace.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "name": "materials-lab",
                "owner": {"name": "Materials Lab"},
                "metadata": {
                    "description": description,
                    "keywords": ["materials"],
                    "category": "materials-science",
                },
                "plugins": [{"name": "crystal", "source": "./plugins/crystal"}],
            }
        ),
        encoding="utf-8",
    )
    return directory


def test_submitting_a_marketplace_round_trips_into_a_referral(tmp_path: Path) -> None:
    """What `submit --kind marketplace` writes must read back as a referral."""
    catalogue = _scaffold_marketplace(tmp_path / "catalogue")
    checkout = tmp_path / "clio-kit"
    entry_path = checkout / "community" / "entries" / "materials-lab.toml"
    entry_path.parent.mkdir(parents=True)

    result = CliRunner().invoke(
        plugin_group,
        [
            "submit",
            str(catalogue),
            "--repo",
            "some-lab/materials-agent-skills",
            "--kind",
            "marketplace",
            "--output",
            str(entry_path),
        ],
    )
    assert result.exit_code == 0, result.output

    # Published as a referral, and specifically *not* among the installable
    # plugins -- a marketplace listed there resolves to nothing on install.
    assert read_community_entries(checkout) == []
    federated = read_federated_marketplaces(checkout)
    assert [entry["name"] for entry in federated] == ["materials-lab"]
    assert (
        federated[0]["add_command"]
        == "claude plugin marketplace add some-lab/materials-agent-skills"
    )
