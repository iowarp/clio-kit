"""Fixtures: real structures written with ASE, and the workspace folder."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CLIO_KIT_ARTIFACTS", str(tmp_path / "ws"))
    return tmp_path / "ws"


@pytest.fixture
def copper_cif(tmp_path: Path) -> Path:
    from ase.build import bulk
    from ase.io import write

    path = tmp_path / "cu.cif"
    write(str(path), bulk("Cu", "fcc", a=3.61, cubic=True))
    return path


@pytest.fixture
def feo6_xyz(tmp_path: Path) -> Path:
    from ase import Atoms
    from ase.io import write

    d = 2.0
    pos = [(0, 0, 0), (d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, d), (0, 0, -d)]
    path = tmp_path / "feo6.xyz"
    write(str(path), Atoms("FeO6", positions=pos))
    return path
