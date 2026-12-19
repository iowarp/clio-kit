"""NWChem input written by ASE from the calculator settings (no NWChem needed)."""

from __future__ import annotations

from pathlib import Path

from ase.build import molecule

from ase_mcp import calculators
from ase_mcp.schemas import parse_calculator


def resolved(spec: dict) -> dict:
    return parse_calculator(spec).resolved()


def _nwchem_input(tmp_path: Path, spec: dict, charge: int, mult: int) -> str:
    from ase.io.nwchem.nwwriter import write_nwchem_in

    kwargs = calculators.nwchem_kwargs(resolved(spec), charge, mult, tmp_path, "nwchem")
    kwargs.pop("command")
    path = tmp_path / "in.nwi"
    with path.open("w") as fh:
        write_nwchem_in(fh, molecule("OH"), properties=["energy", "forces"], **kwargs)
    return path.read_text()


def test_nwchem_input_dft_triplet_anion(tmp_path: Path) -> None:
    text = _nwchem_input(tmp_path, {"type": "nwchem", "method": "PBE0", "basis": "def2-SVP"}, -1, 3)
    assert "charge -1" in text
    assert "mult 3" in text
    assert "xc PBE0" in text
    assert "def2-SVP" in text


def test_nwchem_input_scf_open_shell(tmp_path: Path) -> None:
    text = _nwchem_input(tmp_path, {"type": "nwchem", "theory": "scf"}, 0, 2)
    assert "nopen 1" in text and "uhf" in text
