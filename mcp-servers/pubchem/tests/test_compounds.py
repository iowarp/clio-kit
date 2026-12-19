"""Parsing of PubChem SDF records."""

from __future__ import annotations

from pubchem_mcp import compounds


def test_sdf_atom_count() -> None:
    sdf = "7809\n  -OEChem-\n\n 18 18  0     0  0  0  0  0  0999 V2000\n"
    assert compounds.sdf_atom_count(sdf) == 18
