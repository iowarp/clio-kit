"""Shared fixtures: an output folder and small molecules written to disk."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An output folder; CLIO_KIT_ARTIFACTS points at it so nothing lands in the cwd."""
    monkeypatch.setenv("CLIO_KIT_ARTIFACTS", str(tmp_path))
    return tmp_path


@pytest.fixture
def water(tmp_path: Path) -> Path:
    from ase.build import molecule
    from ase.io import write

    path = tmp_path / "water.xyz"
    write(str(path), molecule("H2O"))
    return path


@pytest.fixture
def ethane(tmp_path: Path) -> Path:
    from ase.build import molecule
    from ase.io import write

    path = tmp_path / "ethane.xyz"
    write(str(path), molecule("C2H6"))
    return path
