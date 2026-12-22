"""The view's filter forms without ParaView: defaults from the data, sliders, the
pipeline order and per-field colour maps."""

from __future__ import annotations

import math

import pytest

from paraview_mcp.node import filters

WAVELET = {
    "data_type": "vtkImageData",
    "points": 9261,
    "cells": 8000,
    "bounds": [-10.0, 10.0, -10.0, 10.0, -10.0, 10.0],
    "memory_kb": 300,
    "arrays": [
        {
            "name": "RTData",
            "association": "POINTS",
            "components": 1,
            "range": [37.4, 276.8],
        },
        {"name": "velocity", "association": "POINTS", "components": 3, "range": [0, 2]},
        {"name": "id", "association": "CELLS", "components": 1, "range": [0, 7999]},
    ],
}


def test_form_defaults_come_from_the_data() -> None:
    contour = {f["key"]: f for f in filters.form("Contour", WAVELET)}
    assert contour["ContourBy"]["value"] == "POINTS:RTData"
    assert float(contour["Isosurfaces"]["value"]) == pytest.approx(157.1)
    # Contour by a one-component point field only: ParaView reads past a vector.
    assert [i["value"] for i in contour["ContourBy"]["items"]] == ["POINTS:RTData"]
    slice_ = {f["key"]: f["value"] for f in filters.form("Slice", WAVELET)}
    assert slice_ == {
        "SliceType.Origin": [0.0, 0.0, 0.0],
        "SliceType.Normal": [1.0, 0.0, 0.0],
    }
    threshold = filters.properties(
        filters.form("Threshold", WAVELET),
        {"Scalars": "CELLS:id", "LowerThreshold": "10", "UpperThreshold": 20},
    )
    assert threshold == {
        "Scalars": ["CELLS", "id"],
        "LowerThreshold": 10.0,
        "UpperThreshold": 20.0,
    }
    assert filters.properties(
        filters.form("Contour", WAVELET),
        {"ContourBy": "POINTS:RTData", "Isosurfaces": "100, 200"},
    )["Isosurfaces"] == [100.0, 200.0]


def test_the_pipeline_lists_each_object_under_its_input() -> None:
    from paraview_mcp.node.workbench import pipeline_order

    objects = [
        {"id": "o1"},
        {"id": "o2", "input": "o1"},
        {"id": "o3", "input": "o1"},
        {"id": "o4", "input": "o2"},
        {"id": "o5", "input": "o3"},
    ]
    assert [(o["id"], d) for o, d in pipeline_order(objects)] == [
        ("o1", 0),
        ("o2", 1),
        ("o4", 2),
        ("o3", 1),
        ("o5", 2),
    ]


def test_colour_map_and_legend_are_per_field() -> None:
    from paraview_mcp.node import colors

    scene = {
        "objects": [
            {"id": "o1", "display": {"color_by": None}},
            {"id": "o2", "display": {"color_by": ["POINTS", "p"], "scalar_bar": True}},
            {"id": "o3", "display": {"color_by": ["POINTS", "p"], "scalar_bar": False}},
            {"id": "o4", "display": {"color_by": ["CELLS", "q"], "scalar_bar": False}},
        ]
    }
    assert colors.fields(scene) == ["p", "q"]
    assert colors.legend_wanted(scene, ["POINTS", "p"]) is True
    assert colors.legend_wanted(scene, ["CELLS", "q"]) is False
    colors.share(scene, ["POINTS", "p"], "colormap", "Inferno")
    assert [o["display"].get("colormap") for o in scene["objects"]] == [
        None,
        "Inferno",
        "Inferno",
        None,
    ]


def test_a_filter_is_edited_with_its_own_form_filled_in() -> None:
    fields = filters.filled(
        filters.form("Contour", WAVELET),
        {"ContourBy": ["POINTS", "RTData"], "Isosurfaces": [120.0, 200.5]},
    )
    by_key = {f["key"]: f for f in fields}
    assert by_key["ContourBy"]["value"] == "POINTS:RTData"
    assert by_key["Isosurfaces"]["value"] == "120, 200.5"
    assert by_key["Isosurfaces"]["range"] == [37.4, 276.8]  # the slider's span
    assert by_key["Isosurfaces"]["slider"] == {
        "scale": "linear",
        "min": 37.4,
        "max": 276.8,
    }
    values = {f["key"]: f["value"] for f in fields}
    assert filters.properties(fields, values) == {
        "ContourBy": ["POINTS", "RTData"],
        "Isosurfaces": [120.0, 200.5],
    }


def test_a_field_spanning_decades_gets_a_log_slider() -> None:
    clouds = {
        **WAVELET,
        "arrays": [
            {
                "name": "CLWC",
                "association": "POINTS",
                "components": 1,
                "range": [0, 6.7e-4],
            }
        ],
    }
    field = {f["key"]: f for f in filters.form("Contour", clouds)}["Isosurfaces"]
    assert field["slider"]["scale"] == "log"
    assert field["slider"]["max"] == pytest.approx(math.log10(6.7e-4))
    assert field["slider"]["min"] == pytest.approx(math.log10(6.7e-8))
    # Both isosurfaces (1e-5, 1e-4) sit well inside the track, not in its first pixels.
    span = field["slider"]["max"] - field["slider"]["min"]
    for value in (1e-5, 1e-4):
        assert 0.2 < (math.log10(value) - field["slider"]["min"]) / span < 0.95
    assert filters.slider([-5.0, 5.0])["scale"] == "linear"
