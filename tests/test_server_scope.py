"""Tests for the published scope the launcher groups its server listing by."""

from click.testing import CliRunner

from clio_kit import main


def test_scope_filter_lists_only_the_requested_surface() -> None:
    """`--scope` is the subset a config generator would consume."""
    result = CliRunner().invoke(main, ["mcp-servers", "--scope", "general"])

    assert result.exit_code == 0, result.output
    assert "- web" in result.output
    assert "- hdf5" not in result.output
