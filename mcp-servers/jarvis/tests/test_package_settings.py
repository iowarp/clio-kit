"""Package setting projection from JARVIS menu metadata."""

from __future__ import annotations

import pytest

from jarvis_mcp.server import _setting_from_menu_item


def test_setting_projection_rejects_unversioned_or_open_input_bindings() -> None:
    """File staging authority comes only from the exact closed descriptor."""
    with pytest.raises(ValueError, match="invalid package configuration input binding"):
        _setting_from_menu_item(
            {
                "name": "input_deck",
                "type": str,
                "input_binding": {
                    "kind": "local_file",
                    "structure": "regular_file",
                    "untrusted": True,
                },
            }
        )


def test_package_setting_preserves_agent_relevant_parser_metadata() -> None:
    """Package-owned choices, requirements, and aliases survive discovery."""

    assert _setting_from_menu_item(
        {
            "name": "mode",
            "msg": "Execution mode",
            "type": str,
            "default": "service",
            "choices": ("service", "batch"),
            "required": True,
            "aliases": ("execution_mode",),
        }
    ) == {
        "name": "mode",
        "description": "Execution mode",
        "type": "str",
        "default": "service",
        "choices": ["service", "batch"],
        "required": True,
        "nullable": False,
        "aliases": ["execution_mode"],
    }


def test_null_default_is_explicitly_advertised_as_nullable() -> None:
    """Agents can distinguish an omitted default from an invalid null value."""

    assert _setting_from_menu_item(
        {
            "name": "optional_label",
            "msg": "Optional label",
            "type": str,
            "default": None,
        }
    ) == {
        "name": "optional_label",
        "description": "Optional label",
        "type": "str",
        "default": None,
        "required": False,
        "nullable": True,
    }
