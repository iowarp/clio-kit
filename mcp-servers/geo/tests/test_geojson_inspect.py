"""Unit tests for the stdlib GeoJSON inspection helpers."""

from __future__ import annotations

from pathlib import Path

from geo_mcp.implementation import (
    compute_bbox,
    inspect_geojson,
    summarize_geojson,
    validate_geojson,
)

from .conftest import FEATURE_COLLECTION, POINT_FEATURE


# ---------------------------------------------------------------------------
# inspect_geojson
# ---------------------------------------------------------------------------
def test_inspect_feature_collection(collection_file: Path) -> None:
    info = inspect_geojson(str(collection_file))
    assert info["geojson_type"] == "FeatureCollection"
    assert info["feature_count"] == 3
    assert info["geometry_types"] == {"Point": 1, "LineString": 1, "Polygon": 1}
    assert info["bbox"] == [-118.5, 34.0, -117.5, 35.0]
    assert info["total_vertices"] == 1 + 3 + 5
    assert set(info["property_keys"]) >= {"name", "value", "length_km", "code"}


# ---------------------------------------------------------------------------
# validate_geojson
# ---------------------------------------------------------------------------
def test_validate_all_geometry_types_ok() -> None:
    payload = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {}, "geometry": g}
            for g in (
                {"type": "Point", "coordinates": [0, 0]},
                {"type": "MultiPoint", "coordinates": [[0, 0], [1, 1]]},
                {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
                {"type": "MultiLineString", "coordinates": [[[0, 0], [1, 1]]]},
                {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
                {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]]},
                {
                    "type": "GeometryCollection",
                    "geometries": [{"type": "Point", "coordinates": [0, 0]}],
                },
            )
        ],
    }
    assert validate_geojson(payload) == {"valid": True, "errors": []}


def test_validate_malformed(malformed_file: Path) -> None:
    result = validate_geojson(str(malformed_file))
    assert result["valid"] is False
    assert len(result["errors"]) >= 2
    assert any("coordinates" in e for e in result["errors"])


def test_validate_non_finite_coordinate() -> None:
    # NaN survives json round-trips via Python's json module; ensure it is rejected.
    result = validate_geojson({"type": "Point", "coordinates": [float("nan"), 1.0]})
    assert result["valid"] is False


# ---------------------------------------------------------------------------
# summarize_geojson
# ---------------------------------------------------------------------------
def test_summarize_collection(collection_file: Path) -> None:
    result = summarize_geojson(str(collection_file))
    assert result["feature_count"] == 3
    assert result["bbox"] == [-118.5, 34.0, -117.5, 35.0]


def test_compute_bbox_handles_geometrycollection() -> None:
    payload = {
        "type": "GeometryCollection",
        "geometries": [
            {"type": "Point", "coordinates": [-10.0, -5.0]},
            {"type": "Point", "coordinates": [10.0, 5.0]},
        ],
    }
    assert compute_bbox(payload) == [-10.0, -5.0, 10.0, 5.0]


def test_list_of_features() -> None:
    info = inspect_geojson([POINT_FEATURE, FEATURE_COLLECTION])
    # 1 from the bare feature + 3 from the collection.
    assert info["feature_count"] == 4
