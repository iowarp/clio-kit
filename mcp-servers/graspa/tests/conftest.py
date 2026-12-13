"""Fixtures: small framework CIFs and the workspace folder. ``graspa_cuda_co2_mfi_stdout.txt``
is an excerpt of the CO2-MFI example output shipped with snurr-group/gRASPA (MIT)."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CLIO_KIT_ARTIFACTS", str(tmp_path / "ws"))
    return tmp_path / "ws"


def _cif(path: Path, a: float, charges: bool = False) -> Path:
    """A small cubic SiO2-like P1 framework; with charges, an _atom_site_charge column."""
    sites = [
        ("Si", 0, 0, 0, 1.2),
        ("Si", 0.5, 0.5, 0.5, 1.2),
        ("O", 0.25, 0, 0, -0.6),
        ("O", 0.75, 0, 0, -0.6),
        ("O", 0, 0.25, 0.5, -0.6),
        ("O", 0.5, 0.75, 0, -0.6),
    ]
    head = [
        f"data_{path.stem}",
        f"_cell_length_a {a}",
        f"_cell_length_b {a}",
        f"_cell_length_c {a}",
        "_cell_angle_alpha 90",
        "_cell_angle_beta 90",
        "_cell_angle_gamma 90",
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
    ]
    if charges:
        head.append("_atom_site_charge")
    rows = [
        f"{el}{i} {el} {x} {y} {z}" + (f" {q}" if charges else "")
        for i, (el, x, y, z, q) in enumerate(sites)
    ]
    path.write_text("\n".join(head + rows) + "\n")
    return path


@pytest.fixture
def frameworks(tmp_path: Path) -> dict[str, Path]:
    d = tmp_path / "cifs"
    d.mkdir()
    return {"small": _cif(d / "small.cif", 9.0), "large": _cif(d / "large.cif", 27.0)}


@pytest.fixture
def charged_cif(tmp_path: Path) -> Path:
    return _cif(tmp_path / "charged.cif", 9.0, charges=True)
