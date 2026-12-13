"""run_ase end to end with EMT: the worker process, the files, the one result format.

EMT is not a molecular method; these tests check the machinery, not chemistry."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from ase.io import read

from .helpers import call


def rows(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


async def test_energy(out: Path, water: Path) -> None:
    r = await call("run_ase", {"structure": str(water), "calculator": "emt"})
    d = r.structured_content
    assert d["schema"] == "ase-mcp/run@1" and d["status"] == "completed"
    assert d["energy"]["kJ_mol"] == pytest.approx(d["energy"]["eV"] * 96.4853321, rel=1e-6)
    assert "optimization" not in d and "final_structure" not in d
    assert Path(d["results_file"]).parent == out / "chemistry" / "ase" / "water-energy-emt"
    assert json.loads(Path(d["results_file"]).read_text())["energy"] == d["energy"]


async def test_opt_writes_trajectory_and_steps_csv(out: Path, water: Path) -> None:
    d = (
        await call(
            "run_ase",
            {"structure": str(water), "calculator": {"type": "emt"}, "driver": "opt", "fmax": 0.01},
        )
    ).structured_content
    opt = d["optimization"]
    assert opt["converged"] is True
    steps = rows(opt["steps_csv"]["path"])
    assert list(steps[0]) == ["step", "energy_eV", "fmax_eV_per_A"]
    frames = read(opt["trajectory"]["path"], index=":")
    assert len(frames) == len(steps) == opt["steps"] + 1
    assert frames[-1].info["energy_eV"] == pytest.approx(float(steps[-1]["energy_eV"]))
    assert float(steps[-1]["fmax_eV_per_A"]) < 0.01
    assert d["final_structure"]["n_atoms"] == 3


async def test_thermo_files_and_numbers(out: Path, water: Path) -> None:
    r = await call(
        "run_ase",
        {
            "structure": str(water),
            "calculator": "emt",
            "driver": "thermo",
            "multiplicity": 3,
            "run_name": "w",
        },
    )
    d = r.structured_content
    vib = d["vibrations"]
    assert vib["n_modes"] == 3
    freq = rows(vib["frequencies_csv"]["path"])
    assert list(freq[0]) == ["mode", "frequency_cm1", "imaginary", "label", "energy_meV"]
    anim = read(vib["modes"][0]["animation"], index=":")
    assert len(anim) == 20
    th = d["thermochemistry"]
    assert th["multiplicity"] == 3 and th["spin_S"] == 1.0 and th["symmetry_number"] == 2
    assert {"eV", "kJ_mol"} <= set(th["gibbs_free_energy"])


async def test_constraint_holds_dihedral(out: Path, ethane: Path) -> None:
    d = (
        await call(
            "run_ase",
            {
                "structure": str(ethane),
                "calculator": "emt",
                "driver": "opt",
                "constraints": [{"type": "dihedral", "indices": [2, 0, 1, 5], "value_deg": 0}],
            },
        )
    ).structured_content
    held = d["final_constraint_values"][0]["value"]
    assert abs(held) < 0.05
    assert d["constraints"][0]["value_deg"] == pytest.approx(0.0, abs=1e-6)
