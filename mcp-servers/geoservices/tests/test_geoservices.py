"""Behaviour of each protocol against local fixtures; no public service is contacted."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from geoservices_mcp.implementation import arcgis, common
from geoservices_mcp.implementation.common import GeoServiceError, Region
from geoservices_mcp.server import mcp

TAHOE = [-120.30, 38.70, -119.80, 39.35]


async def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    async with Client(mcp) as client:
        return (await client.call_tool(name, args)).data


# --- common -----------------------------------------------------------------------------


def test_region_parses_lists_and_strings_and_refuses_inverted_boxes() -> None:
    assert Region.parse("-120.3, 38.7, -119.8, 39.35") == Region(
        -120.3, 38.7, -119.8, 39.35
    )
    assert Region.parse(None) is None
    with pytest.raises(GeoServiceError):
        Region.parse([10, 0, 5, 1])
    with pytest.raises(GeoServiceError):
        Region.parse([1, 2, 3])


@pytest.mark.parametrize(
    ("url", "kind"),
    [
        (
            "https://maps.example.org/server/rest/services/Wildlife/MapServer/8",
            "arcgis",
        ),
        (
            "https://s.arcgis.com/x/arcgis/rest/services/Perims/FeatureServer/0/query?f=json",
            "arcgis",
        ),
        (
            "https://gs.example.org/geoserver/ows?service=WCS&request=GetCapabilities",
            "wcs",
        ),
        ("https://gs.example.org/geoserver/wfs", "wfs"),
        ("https://gs.example.org/geoserver/ows", "ows"),
        ("https://bucket.example/PROJ/ept.json", "ept"),
        ("https://x.example/a.copc.laz", "copc"),
        ("https://topo.example/raster/TAHOE/TAHOE_be.vrt", "raster"),
        ("https://topo.example/raster/NE/NE_be/w001001.adf", "raster"),
        ("https://earth-search.example/v1/search", "stac"),
        (
            'https://usgs.entwine.io/data/view.html?r="https://bucket.example/PROJ"',
            "ept",
        ),
    ],
)
def test_classify_names_the_protocol(url: str, kind: str) -> None:
    assert common.classify(url) == kind


def test_outputs_stay_inside_the_artifacts_root(artifacts: Path) -> None:
    path = common.output_path("../../etc/passwd", "x", ".geojson")
    assert path.parent == artifacts.resolve() and path.name == "passwd.geojson"


# --- ArcGIS -----------------------------------------------------------------------------


def test_projected_extent_is_transformed() -> None:
    box, caveat = arcgis.extent_wgs84(
        {
            "xmin": 750000,
            "ymin": 4319000,
            "xmax": 751000,
            "ymax": 4320000,
            "spatialReference": {"wkid": 26910},
        }
    )
    assert caveat is None and box[0] == pytest.approx(-120.1138, abs=1e-3)


def test_esri_rings_become_polygons_with_holes() -> None:
    outer = [[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]]  # clockwise: outer
    hole = [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]  # counter-clockwise: hole
    (feature,) = arcgis.esri_to_geojson(
        [{"geometry": {"rings": [outer, hole]}, "attributes": {"a": 1}}]
    )
    assert feature["geometry"] == {
        "type": "MultiPolygon",
        "coordinates": [[outer, hole]],
    }


# --- rasters ---------------------------------------------------------------------------


def _tile(
    path: Path, crs: str, left: float, top: float, value: float, size: int = 200
) -> None:
    import rasterio
    from rasterio.transform import from_origin

    data = np.full((size, size), value, dtype="float32")
    data[:, -20:] = -9999.0  # an unsurveyed strip, as on real tile edges
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(left, top, 5, 5),
        nodata=-9999.0,
    ) as out:
        out.write(data, 1)


async def test_raster_window_mosaics_two_utm_zones_and_reports_decimation(
    tmp_path: Path,
) -> None:
    west, east = tmp_path / "zone10.tif", tmp_path / "zone11.tif"
    _tile(west, "EPSG:26910", 760000, 4300000, 2000.0)  # just west of -120
    _tile(east, "EPSG:26911", 238000, 4300000, 2500.0)  # just east of -120
    result = await call(
        "read_raster_window",
        {
            "sources": [str(west), str(east)],
            "bbox": [-120.02, 38.80, -119.97, 38.82],
            "max_cells": 20000,
        },
    )
    assert result["crs"] == "EPSG:26910" and result["sources_used"] == 2
    assert result["decimation"] > 1
    assert result["statistics"]["min"] == pytest.approx(2000.0, abs=1)
    assert result["statistics"]["max"] == pytest.approx(2500.0, abs=1)
    assert 0 < result["valid_fraction"] < 1


async def test_raster_window_names_the_part_no_tile_covers(tmp_path: Path) -> None:
    """A missing neighbour tile is reported, not left as a silent empty strip."""
    from rasterio.warp import transform_bounds

    tile = tmp_path / "north.tif"
    _tile(tile, "EPSG:26910", 760000, 4300000, 2000.0)
    west, south, east, north = transform_bounds(
        "EPSG:26910", "EPSG:4326", 760000, 4299000, 761000, 4300000
    )
    inside = [west + 0.001, south + 0.001, east - 0.001, north - 0.001]
    whole = await call("read_raster_window", {"sources": [str(tile)], "bbox": inside})
    assert whole["region_not_covered"] is None
    below = [inside[0], south - 0.01, inside[2], inside[3]]
    result = await call("read_raster_window", {"sources": [str(tile)], "bbox": below})
    gap = result["region_not_covered"]
    assert 0.3 < gap["fraction"] < 0.9
    assert gap["bbox_wgs84"][1] == pytest.approx(south - 0.01, abs=0.001)
    assert gap["bbox_wgs84"][3] == pytest.approx(south, abs=0.001)


def test_signed_urls_lose_their_signature_in_provenance() -> None:
    from geoservices_mcp.implementation.provenance import Source, redact_url

    signed = (
        "https://acct.blob.core.windows.net/3dep/n40w121.tif"
        "?st=2026-11-16&se=2026-11-17&sp=rl&sv=2025-07-05&sr=c&sig=SECRET%3D"
    )
    record = Source(
        name="n40w121.tif?sig=SECRET", kind="file", reference=signed
    ).as_dict()
    assert "SECRET" not in json.dumps(record)
    assert record["reference"] == (
        "https://acct.blob.core.windows.net/3dep/n40w121.tif?signature=removed"
    )
    aws = "https://b.s3.amazonaws.com/k.tif?X-Amz-Signature=abc&X-Amz-Credential=x&v=2"
    assert redact_url(aws) == "https://b.s3.amazonaws.com/k.tif?v=2&signature=removed"
    plain = "https://services.example/arcgis/rest/services/Fires/FeatureServer/0?f=json"
    assert redact_url(plain) == plain


async def test_integer_raster_decimated_keeps_nodata_as_nan(tmp_path: Path) -> None:
    """An int16 DEM read below native resolution becomes float with NaN nodata."""
    import rasterio
    from rasterio.transform import from_origin

    path = tmp_path / "int16.tif"
    data = np.full((400, 400), 1500, dtype="int16")
    data[:, :100] = -32768
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=400,
        width=400,
        count=1,
        dtype="int16",
        crs="EPSG:26910",
        transform=from_origin(760000, 4300000, 5, 5),
        nodata=-32768,
    ) as out:
        out.write(data, 1)
    from rasterio.warp import transform_bounds

    box = transform_bounds("EPSG:26910", "EPSG:4326", 760000, 4298000, 762000, 4300000)
    inside = [box[0] + 0.001, box[1] + 0.001, box[2] - 0.001, box[3] - 0.001]
    result = await call(
        "read_raster_window",
        {"sources": [str(path)], "bbox": inside, "max_cells": 10_000},
    )
    assert result["decimation"] > 1 and result["nodata"] is None
    assert result["statistics"]["min"] == pytest.approx(1500)
    assert 0.5 < result["valid_fraction"] < 0.9


async def test_a_read_over_the_byte_budget_stops_with_the_way_through(
    tmp_path: Path,
) -> None:
    import re

    tile = tmp_path / "big.tif"
    _tile(tile, "EPSG:26910", 760000, 4300000, 5.0)
    args = {"sources": [str(tile)], "bbox": [-120.02, 38.80, -120.005, 38.81]}
    with pytest.raises(ToolError) as stopped:
        await call("read_raster_window", args | {"max_read_bytes": 1000})
    # The caller decides: the message names the budget that lets the same read through.
    needed = int(re.search(r"max_read_bytes=(\d+)", str(stopped.value)).group(1))
    assert needed > 1000
    result = await call("read_raster_window", args | {"max_read_bytes": needed})
    assert result["shape"][0] > 0 and result["shape"][1] > 0
