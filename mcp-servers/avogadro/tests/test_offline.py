"""Reading Avogadro's CJSON into a formula, a selection and an XYZ file."""

from __future__ import annotations

from ase.io import read

from avogadro_mcp import cjson

CJSON = {
    "chemicalJson": 1,
    "atoms": {
        "elements": {"number": [8, 1, 1]},
        "coords": {"3d": [0, 0, 0.117, 0, 0.757, -0.469, 0, -0.757, -0.469]},
        "selected": [False, True, True],
    },
}


def test_cjson_gives_formula_selection_and_xyz(tmp_path):
    mol = cjson.read(CJSON)
    assert mol["formula"] == "H2O" and mol["selected"] == [1, 2]
    cjson.write_xyz(tmp_path / "w.xyz", mol, "c")
    assert read(str(tmp_path / "w.xyz")).get_chemical_formula() == "H2O"
