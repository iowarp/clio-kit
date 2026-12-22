"""Known-answer tests for the terrain server on real DEM and point-cloud files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastmcp import Client

from terrain_mcp.server import mcp


@pytest.mark.asyncio
async def test_dem_terrain_elevation_filter(dem_csv: Path) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "dem_terrain",
            {"filepath": str(dem_csv), "elevation_min": 14.0},
        )
    data = result.data
    # Columns with elevation >= 14 are cols 2,3,4 -> 3 cols * 5 rows = 15 cells.
    assert data["suitable_cell_count"] == 15


@pytest.mark.asyncio
async def test_pointcloud_read_runs_and_writes_dem(
    points_csv: Path, tmp_path: Path
) -> None:
    out_dem = tmp_path / "gridded.csv"
    async with Client(mcp) as client:
        result = await client.call_tool(
            "pointcloud_read",
            {
                "filepath": str(points_csv),
                "grid_cell_size": 1.0,
                "output_dem_path": str(out_dem),
            },
        )
    data = result.data
    assert data["ok"] is True
    assert data["point_count"] == 16
    assert data["grid_shape"] == [4, 4]
    assert data["filled_cell_count"] == 16
    assert data["output_dem_path"] == str(out_dem)
    assert out_dem.is_file()
    written = np.loadtxt(out_dem, delimiter=",")
    assert written.shape == (4, 4)


@pytest.mark.asyncio
async def test_default_install_reads_geotiff_dem_and_laz_points(tmp_path: Path) -> None:
    """GeoTIFF and LAZ are base formats: no extra needed, as a launcher install has none."""
    import laspy
    import rasterio
    from rasterio.transform import from_origin

    dem = tmp_path / "dem.tif"
    grid = np.tile(np.arange(30, dtype="float32") * 0.5 + 1900.0, (20, 1))
    with rasterio.open(
        dem,
        "w",
        driver="GTiff",
        height=20,
        width=30,
        count=1,
        dtype="float32",
        crs="EPSG:26910",
        transform=from_origin(750000, 4320000, 1, 1),
    ) as out:
        out.write(grid, 1)
    header = laspy.LasHeader(point_format=3, version="1.4")
    header.scales = [0.01, 0.01, 0.01]
    cloud = laspy.LasData(header)
    cloud.x = np.array([0.0, 1.0, 2.0, 3.0])
    cloud.y = np.array([0.0, 1.0, 2.0, 3.0])
    cloud.z = np.array([10.0, 11.0, 12.0, 13.0])
    laz = tmp_path / "points.laz"
    cloud.write(laz)
    async with Client(mcp) as client:
        analysed = (await client.call_tool("dem_terrain", {"filepath": str(dem)})).data
        gridded = (
            await client.call_tool("pointcloud_read", {"filepath": str(laz)})
        ).data
    assert analysed["shape"] == [20, 30]
    assert analysed["elevation"]["min"] == pytest.approx(1900.0)
    assert gridded["point_count"] == 4


@pytest.mark.asyncio
async def test_slope_next_to_nodata_is_excluded_not_computed_from_a_fill(
    tmp_path: Path,
) -> None:
    rows, cols = np.mgrid[0:20, 0:30]
    plane = 100.0 + 0.5 * cols  # slope = atan(0.5) = 26.565 degrees everywhere
    plane[10, 15] = -9999.0
    path = tmp_path / "nodata.npy"
    np.save(path, plane)
    async with Client(mcp) as client:
        data = (
            await client.call_tool(
                "dem_terrain", {"filepath": str(path), "nodata": -9999}
            )
        ).data
        strict = (
            await client.call_tool(
                "dem_terrain",
                {"filepath": str(path), "nodata": -9999, "slope_max_degrees": 30},
            )
        ).data
    assert data["valid_cell_count"] == 599
    # The no-data cell and its four gradient neighbours have no defined slope.
    assert data["slope_degrees"]["count"] == data["aspect_degrees"]["count"] == 595
    assert data["slope_degrees"]["min"] == pytest.approx(26.565, abs=1e-3)
    assert data["slope_degrees"]["max"] == pytest.approx(26.565, abs=1e-3)
    assert data["suitable_cell_count"] == 599  # no slope criterion: elevation only
    assert strict["suitable_cell_count"] == 595
