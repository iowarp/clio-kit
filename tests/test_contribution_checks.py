"""Mistakes a contributor can make that validation used to wave through."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from clio_kit.plugins import plugin_group, validate_plugin


def scaffold(directory: Path, *options: str) -> Path:
    result = CliRunner().invoke(plugin_group, ["init", str(directory), *options])
    assert result.exit_code == 0, result.output
    return directory


def test_hook_handler_file_must_ship_with_the_plugin(tmp_path):
    plugin = scaffold(tmp_path / "lab", "--hook")
    assert validate_plugin(plugin)[1] == []
    (plugin / "hooks/session_start.py").unlink()
    assert any("session_start.py" in p for p in validate_plugin(plugin)[1])
    # A system executable or a path only the shell can resolve is not judged.
    config = plugin / "hooks/hooks.json"
    config.write_text(config.read_text().replace("${CLAUDE_PLUGIN_ROOT}", "$HOME"))
    assert validate_plugin(plugin)[1] == []


def test_linked_content_is_rejected_by_plugin_validation(tmp_path):
    plugin = scaffold(tmp_path / "lab")
    (plugin / "notes.md").symlink_to(plugin / ".claude-plugin/plugin.json")
    assert any("notes.md is a link" in p for p in validate_plugin(plugin)[1])


def test_submit_refuses_placeholders_and_prints_only_the_entry(tmp_path):
    plugin = scaffold(tmp_path / "lab")
    arguments = ["submit", str(plugin), "--repo", "owner/lab"]
    result = CliRunner().invoke(plugin_group, arguments)
    assert result.exit_code != 0 and "placeholder" in result.output
    path = plugin / ".claude-plugin/plugin.json"
    manifest = json.loads(path.read_text())
    manifest.update(description="Crystal checks.", author={"name": "Lab"})
    path.write_text(json.dumps(manifest))
    result = CliRunner().invoke(plugin_group, arguments)
    assert result.exit_code == 0, result.output
    assert "Add this as" in result.stderr
    import tomllib

    assert tomllib.loads(result.stdout)["source"] == {
        "type": "github",
        "repo": "owner/lab",
    }
