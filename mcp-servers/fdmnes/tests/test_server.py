"""Reading and comparing real spectrum files end to end through an in-memory MCP client."""

from __future__ import annotations

from pathlib import Path

from fastmcp import Client

from fdmnes_mcp.server import mcp


async def call(name: str, args: dict) -> tuple[str, dict]:
    async with Client(mcp) as client:
        res = await client.call_tool(name, args)
    return res.content[0].text, res.structured_content


async def test_read_and_compare(out, tmp_path):
    import numpy as np

    e = np.arange(-40.0, 80.0, 0.5)
    mu = 0.1 + 2.0 / (1 + np.exp(-e / 1.5))
    calc = tmp_path / "calc_conv.txt"
    calc.write_text("Energy <xanes>\n" + "\n".join(f"{a} {b}" for a, b in zip(e, mu)))
    meas = tmp_path / "measured.csv"
    meas.write_text("E,mu\n" + "\n".join(f"{a + 7112},{3 * b}" for a, b in zip(e, mu)))
    _, d = await call("read_spectrum", {"path": str(meas)})
    assert d["normalized"] and abs(d["e0_eV"] - 7112) < 0.6
    _, d = await call(
        "compare_spectra",
        {"paths": [str(calc), str(meas)], "labels": ["FDMNES", "measured"], "align": True},
    )
    assert d["spectra"][1]["correlation_vs_first"] > 0.999
    assert Path(d["csv"]).read_text().splitlines()[0] == "energy_eV,FDMNES,measured"
