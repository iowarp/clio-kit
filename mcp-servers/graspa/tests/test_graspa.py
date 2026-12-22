from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client

from graspa_mcp import parse
from graspa_mcp.inputs import cell_replication, read_framework
from graspa_mcp.server import mcp

from .conftest import FIXTURES


async def call(name: str, args: dict) -> tuple[str, dict]:
    async with Client(mcp) as client:
        res = await client.call_tool(name, args)
    return res.content[0].text, res.structured_content


def test_cells_cover_twice_the_cutoff(frameworks):
    assert cell_replication(read_framework(frameworks["small"]), 12.8) == [3, 3, 3]
    assert cell_replication(read_framework(frameworks["large"]), 12.8) == [1, 1, 1]


def test_cuda_output_takes_the_adsorbate_block_by_name():
    text = (FIXTURES / "graspa_cuda_co2_mfi_stdout.txt").read_text()
    got = parse.read_loading(text, "CO2", None, None)
    assert got["flavour"] == "graspa"
    assert got["uptake_mol_kg"] == pytest.approx(0.44065)  # not the framework's 0.02167
    assert got["uptake_error_mol_kg"] == pytest.approx(0.00884)
    assert got["molecules_in_box"] == pytest.approx(20.3334)
    assert got["uptake_mg_per_g"] == pytest.approx(19.38806)
    assert got["unit_cells"] == [1, 1, 1]


def test_sycl_output_converts_molecules_with_the_framework_mass():
    got = parse.read_loading("UnitCells 0 2 2 2\nOverall: Average: 12.011,\n", "H2O", None, 1.5015)
    assert got["flavour"] == "graspa-sycl"
    assert got["uptake_mol_kg"] == pytest.approx(12.011 / (1.5015 * 8) * 1000)


async def test_prepare_writes_the_input_with_cif_charges(charged_cif, out):
    _, d = await call(
        "prepare_graspa",
        {"structure": str(charged_cif), "adsorbate": "CO2", "framework_charges": "cif"},
    )
    inp = (Path(d["run_dir"]) / "simulation.input").read_text()
    assert "UseChargesFromCIFFile yes" in inp and "UnitCells 0 3 3 3" in inp
    assert d["notes"] == []


async def test_prepare_then_read_from_another_machine(frameworks, out):
    _, d = await call("prepare_graspa", {"structure": str(frameworks["large"]), "adsorbate": "H2O"})
    run = Path(d["run_dir"])
    assert not (run / "result.json").exists()
    (run / "graspa_stdout.txt").write_text("UnitCells 0 1 1 1\nOverall: Average: 6.0,\n")
    _, r = await call("read_graspa", {"run_dir": str(run / "run.json")})
    mass = r["structure"]["framework_mass_g_mol"]
    assert r["loading"]["uptake_mol_kg"] == pytest.approx(6.0 / mass * 1000)


async def test_rank_by_working_capacity_excludes_incomplete(frameworks, out):
    async def point(name: str, pressure: float, molecules: float) -> None:
        _, d = await call(
            "prepare_graspa",
            {"structure": str(frameworks[name]), "adsorbate": "CO2", "pressure": pressure},
        )
        Path(d["run_dir"], "graspa_stdout.txt").write_text(f"Overall: Average: {molecules},\n")
        await call("read_graspa", {"run_dir": d["run_dir"]})

    await point("small", 100000, 40)
    await point("small", 10000, 10)
    await point("large", 100000, 30)  # no desorption run
    _, d = await call(
        "rank_frameworks",
        {
            "results": [str(out / "chemistry/graspa")],
            "adsorption": {"temperature_K": 298.15, "pressure_Pa": 100000},
            "desorption": {"temperature_K": 298.15, "pressure_Pa": 10000},
        },
    )
    assert d["ranked"] == 1 and d["top"][0]["framework"] == "small"
    assert d["top"][0]["working_capacity"] > 0
    assert len(d["excluded"]) == 1
    assert Path(d["csv"]).read_text().splitlines()[0] == (
        "rank,framework,uptake_ads,uptake_des,working_capacity,repeats,structure"
    )
