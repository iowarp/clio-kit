"""The saved slice of the fixture G-code: toolpaths, layer statistics, export and compare."""

from __future__ import annotations

import base64
import struct
from array import array
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from slicer_mcp.server import mcp

from .conftest import make_record


def decode(b64: str, typecode: str) -> array:
    values = array(typecode)
    values.frombytes(base64.b64decode(b64))
    return values


async def test_slice_layers_payload_decodes_to_the_toolpaths(saved: dict[str, Any]) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "slice_layers", {"slice_id": saved["slice_id"], "first": 0, "last": 14}
        )
        with_travel = await client.call_tool(
            "slice_layers", {"slice_id": saved["slice_id"], "first": 3, "last": 3, "travel": True}
        )
    data = result.structured_content
    assert [layer["layer"] for layer in data["layers"]] == list(range(15))
    assert data["next"] is None
    layer = data["layers"][3]
    assert "travel" not in layer["paths"]
    outer = layer["paths"]["external_perimeter"]
    xy, counts, lines = (
        decode(outer["xy"], "f"),
        decode(outer["counts"], "I"),
        decode(outer["lines"], "I"),
    )
    assert len(xy) == 2 * sum(counts) and len(lines) == len(counts)
    assert layer["z"] == pytest.approx(0.8)
    assert data["vertices"] == sum(
        f.get("vertices", 0)
        for row in saved["layers"]
        for k, f in row["features"].items()
        if k != "travel"
    )
    assert "travel" in with_travel.structured_content["layers"][0]["paths"]
    assert struct.calcsize("f") == 4


async def test_layer_stats_export_and_compare(
    saved: dict[str, Any], home: Path, tmp_path: Path
) -> None:
    other = make_record(home)
    async with Client(mcp) as client:
        stats = await client.call_tool(
            "layer_stats", {"slice_id": saved["slice_id"], "first_layer": 0, "last_layer": 2}
        )
        out = tmp_path / "out"
        out.mkdir()
        csv_result = await client.call_tool(
            "export", {"slice_id": saved["slice_id"], "format": "csv", "path": str(out)}
        )
        gcode_result = await client.call_tool(
            "export",
            {"slice_id": saved["slice_id"], "format": "gcode", "path": str(out / "t.gcode")},
        )
        with pytest.raises(ToolError) as exists:
            await client.call_tool(
                "export",
                {"slice_id": saved["slice_id"], "format": "gcode", "path": str(out / "t.gcode")},
            )
        compared = await client.call_tool(
            "compare_slices", {"slice_ids": [saved["slice_id"], other["slice_id"]]}
        )
    data = stats.structured_content
    assert (data["first_layer"], data["last_layer"], len(data["layers"])) == (0, 2, 3)
    assert data["by_feature"][0]["time_s"] >= data["by_feature"][-1]["time_s"]
    assert sum(f["time_share"] for f in data["by_feature"]) == pytest.approx(1.0, abs=0.01)
    x0, y0, x1, y1 = data["layers"][2]["extents"]["external_perimeter"]
    assert x1 - x0 == pytest.approx(16.0, abs=0.6) and y1 - y0 == pytest.approx(16.0, abs=0.6)
    assert "travel" not in data["layers"][2]["extents"]
    rows = (out / "tube.layers.csv").read_text().splitlines()
    assert rows[0].startswith("layer,z_mm,height_mm,time_s,filament_g,time_s_external_perimeter")
    assert len(rows) == 16 and csv_result.structured_content["rows"] == 15
    assert (out / "t.gcode").read_bytes() == Path(saved["gcode"]).read_bytes()
    assert gcode_result.structured_content["bytes"] > 100_000
    assert "[export_exists]" in str(exists.value)
    assert compared.structured_content["slices"][1]["print_time_s_change"] == 0.0
