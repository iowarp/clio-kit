"""show_on_globe views: saving, reopening, editing and the store boundary."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from geo_mcp.server import mcp

POINTS = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"station": f"S{i}", "note": "x" * 50},
            "geometry": {"type": "Point", "coordinates": [-121.0 - i * 0.123456, 46.0 + i * 0.1]},
        }
        for i in range(5)
    ],
}
AREA = {
    "type": "Polygon",
    "coordinates": [[[-122.5, 45.5], [-120.5, 45.5], [-120.5, 47.0], [-122.5, 45.5]]],
}


@pytest.fixture(autouse=True)
def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    store = tmp_path / "views"
    monkeypatch.setenv("GEO_MCP_GLOBE_DIR", str(store))
    return store


def _layers() -> list[dict[str, Any]]:
    return [
        {"name": "stations", "geojson": POINTS, "id_property": "station"},
        {"name": "area", "geojson": AREA, "style": {"facecolor": "orange", "alpha": 0.2}},
    ]


async def _call(name: str, args: dict[str, Any]) -> Any:
    async with Client(mcp) as client:
        return await client.call_tool(name, args)


async def test_reopening_by_id_re_reads_a_file(tmp_path: Path) -> None:
    path = tmp_path / "stations.geojson"
    path.write_text(json.dumps(POINTS))
    first = await _call("show_on_globe", {"files": [str(path)]})
    view_id = first.structured_content["view"]
    assert first.structured_content["layers"][0]["name"] == "stations"
    grown = {"type": "FeatureCollection", "features": POINTS["features"] * 2}
    path.write_text(json.dumps(grown))
    again = await _call("show_on_globe", {"view": view_id})
    assert again.structured_content["view"] == view_id
    assert again.structured_content["layers"][0]["features"] == 10
    saved = json.loads((Path(os.environ["GEO_MCP_GLOBE_DIR"]) / f"{view_id}.json").read_text())
    assert saved["layers"][0]["geojson"] == str(path.resolve())  # the path, not the content


async def test_edits_are_saved_and_reopen_shows_them() -> None:
    first = await _call("show_on_globe", {"layers": _layers()})
    view_id = first.structured_content["view"]
    track = {"name": "track", "geojson": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}}
    added = await _call("edit_globe_view", {"view": view_id, "action": "add", "layer": track})
    assert added.structured_content["layer"]["features"] == 1
    styled = await _call(
        "edit_globe_view",
        {
            "view": view_id,
            "action": "style",
            "name": "area",
            "style": {"facecolor": "red", "alpha": None},
        },
    )
    assert styled.structured_content["layer"]["style"]["fill"] == "#ff0000"
    assert styled.structured_content["layer"]["style"]["alpha"] == 0.6  # removed key: default
    removed = await _call(
        "edit_globe_view", {"view": view_id, "action": "remove", "name": "stations"}
    )
    assert removed.structured_content == {"view": view_id, "removed": "stations"}
    again = await _call("show_on_globe", {"view": view_id})
    names = [layer["name"] for layer in again.structured_content["layers"]]
    assert names == ["area", "track"]
    assert again.structured_content["layers"][0]["style"]["fill"] == "#ff0000"


async def test_a_view_id_cannot_name_a_path_outside_the_store() -> None:
    with pytest.raises(ToolError, match="view_id_invalid"):
        await _call("show_on_globe", {"view": "../etc/passwd"})
