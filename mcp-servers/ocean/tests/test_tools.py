"""Tools through a real MCP client on synthetic inputs with known answers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastmcp import Client

from ocean_mcp.server import mcp


async def call(tool: str, **arguments: object) -> dict:
    async with Client(mcp) as client:
        reply = await client.call_tool(tool, arguments)
    assert reply.content[0].text == reply.structured_content["summary"]
    return reply.structured_content


async def test_casts_to_water_masses_to_section(
    cast_files: list[Path], whp_file: Path
) -> None:
    read = await call("ctd_read", paths=[str(whp_file)], name="a16n")
    table = read["outputs"][0]["path"]
    assert read["profiles"] == 1 and read["formats"] == ["whp-exchange"]
    masses = await call("water_masses", profiles=table)
    assert masses["definition"]["name"] == "atlantic_emery_meincke_1986"
    assert {c["water_mass"] for c in masses["cores"]} >= {
        "Mediterranean Water",
        "North Atlantic Deep Water",
    }
    casts = await call("ctd_read", paths=[str(p) for p in cast_files], name="casts")
    sec = await call(
        "section",
        variables=["CT", "SA"],
        profiles=casts["outputs"][0]["path"],
        order="latitude",
    )
    assert sec["columns"] == 3 and sec["path"]["type"] == "LineString"
    assert Path(sec["outputs"][0]["path"]).suffix == ".nc"


async def test_particles_follow_uniform_flow(surface_flow: Path) -> None:
    out = await call(
        "particles",
        grid=str(surface_flow),
        station=[2.0, 0.0],
        days=5,
        direction="forward",
        count=50,
        radius_km=1.0,
        dt_minutes=60,
        output_hours=24,
    )
    # 0.1 m/s for 5 days is 43.2 km.
    assert out["median_displacement_km"] == pytest.approx(43.2, rel=0.05)
    trajectories = pd.read_parquet(out["outputs"][0]["path"])
    assert trajectories["particle"].nunique() == 50


def _glider_like(tmp_path: Path) -> Path:
    """Two transect casts on pressure levels, one sample flagged as a spike."""
    rows = []
    for k, profile in enumerate(("p1", "p2")):
        for pressure in (5.0, 15.0, 25.0, 35.0):
            rows.append(
                {
                    "profile": profile,
                    "time": pd.Timestamp("2020-09-15", tz="UTC")
                    + pd.Timedelta(hours=k),
                    "latitude": 17.9,
                    "longitude": -64.8 + 0.05 * k,
                    "pressure": pressure,
                    "temperature": 28.0 - pressure / 10,
                    "salinity": 35.5,
                    "transect": 18,
                    "suspect": "temperature spike"
                    if (k, pressure) == (1, 15.0)
                    else "",
                }
            )
    path = tmp_path / "glider.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


async def test_a_section_drops_the_samples_a_fetch_flagged(tmp_path: Path) -> None:
    profiles = _glider_like(tmp_path)
    out = await call(
        "section", variables=["CT"], profiles=str(profiles), output_dir=str(tmp_path)
    )
    assert out["suspect_dropped"] == {"temperature spike": 1}
    kept = await call(
        "section",
        variables=["CT"],
        profiles=str(profiles),
        keep_suspect=True,
        name="kept",
        output_dir=str(tmp_path),
    )
    assert kept["suspect_dropped"] == {}


def test_track_paths_say_where_each_track_began_and_drifted() -> None:
    from ocean_mcp.tools_altimetry import track_paths

    tracks = pd.DataFrame(
        {
            "track": ["A1"] * 3 + ["C2"] * 2,
            "polarity": ["anticyclonic"] * 3 + ["cyclonic"] * 2,
            "time": pd.to_datetime(
                ["2026-07-01", "2026-07-20", "2026-08-09", "2026-07-01", "2026-07-11"]
            ),
            "longitude": [-87.6, -88.2, -88.9, -85.0, -85.0],
            "latitude": [26.4, 26.8, 27.1, 24.6, 24.0],
        }
    )
    rows = track_paths(tracks)
    assert [row["track"] for row in rows] == ["A1", "C2"]  # longest first
    first = rows[0]
    assert first["start"] == "2026-07-01" and first["days"] == 40
    assert first["start_position"] == [-87.6, 26.4]
    assert first["drift_east_km"] < -100 < 0 < first["drift_north_km"]
