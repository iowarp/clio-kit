"""SMILES input bounds, no model needed."""

from __future__ import annotations

from decimer_mcp import recognize


def test_check_smiles_overlong() -> None:
    assert recognize.check_smiles("C" * 5000)["valid"] is False
    assert recognize.check_smiles("")["valid"] is False
