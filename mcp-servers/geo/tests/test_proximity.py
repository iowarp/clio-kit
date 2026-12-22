"""Distance filtering of point files around a centre."""

from __future__ import annotations

import json

import pytest
from geo_mcp.implementation import filter_points_by_radius, haversine_km

# Reference center: downtown Los Angeles area.
CENTER_LAT = 34.05
CENTER_LON = -118.25

# Three nearby points (increasing distance) and one clearly far point.
NEAR = (34.06, -118.26, "near")  # ~1.4 km
MID = (34.10, -118.30, "mid")  # ~7 km
FAR_IN = (34.20, -118.40, "far_in")  # ~21 km
OUT = (40.71, -74.01, "out")  # New York, thousands of km


def _write_csv(path, *, lat_header="latitude", lon_header="longitude"):
    lines = [f"name,{lat_header},{lon_header}"]
    for lat, lon, name in (NEAR, MID, FAR_IN, OUT):
        lines.append(f"{name},{lat},{lon}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_haversine_known_distance():
    # LA to NYC is roughly 3936 km.
    d = haversine_km(34.05, -118.25, 40.71, -74.01)
    assert d == pytest.approx(3936, rel=0.02)


def test_within_radius_selection_sorted_by_distance(tmp_path):
    csv_path = _write_csv(tmp_path / "pts.csv")
    result = filter_points_by_radius(str(csv_path), CENTER_LAT, CENTER_LON, 25.0)
    assert [p["name"] for p in result["points"]] == ["near", "mid", "far_in"]
    distances = [p["distance_km"] for p in result["points"]]
    assert distances == sorted(distances)
    assert result["within_radius_count"] == 3
    assert result["total_points"] == 4
    narrow = filter_points_by_radius(str(csv_path), CENTER_LAT, CENTER_LON, 5.0)
    assert [p["name"] for p in narrow["points"]] == ["near"]


def test_limit_caps_results_after_sort(tmp_path):
    csv_path = _write_csv(tmp_path / "pts.csv")
    result = filter_points_by_radius(str(csv_path), CENTER_LAT, CENTER_LON, 25.0, limit=2)
    assert result["count"] == 2
    assert result["within_radius_count"] == 3
    assert [p["name"] for p in result["points"]] == ["near", "mid"]


def test_autodetect_lat_lon_long_aliases(tmp_path):
    csv_path = _write_csv(tmp_path / "pts.csv", lat_header="LAT", lon_header="Long")
    result = filter_points_by_radius(str(csv_path), CENTER_LAT, CENTER_LON, 25.0)
    assert result["lat_column"] == "LAT"
    assert result["lon_column"] == "Long"
    assert result["count"] == 3


def test_skips_unparseable_rows(tmp_path):
    path = tmp_path / "pts.csv"
    path.write_text(
        "name,latitude,longitude\nnear,34.06,-118.26\nbad,not_a_num,-118.0\n",
        encoding="utf-8",
    )
    result = filter_points_by_radius(str(path), CENTER_LAT, CENTER_LON, 25.0)
    assert result["count"] == 1
    assert result["skipped_invalid"] == 1


def test_geojson_points_input(tmp_path):
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "near"},
                "geometry": {"type": "Point", "coordinates": [-118.26, 34.06]},
            },
            {
                "type": "Feature",
                "properties": {"name": "out"},
                "geometry": {"type": "Point", "coordinates": [-74.01, 40.71]},
            },
        ],
    }
    path = tmp_path / "pts.geojson"
    path.write_text(json.dumps(fc), encoding="utf-8")
    result = filter_points_by_radius(str(path), CENTER_LAT, CENTER_LON, 25.0)
    assert result["source_format"] == "geojson"
    assert [p["name"] for p in result["points"]] == ["near"]
