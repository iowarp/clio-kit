"""Pandas tools on small real files, checked against exact computed values."""

import asyncio

import numpy as np
import pandas as pd
import pytest
from fastmcp import Client

from pandas_mcp.implementation.csv_profiling import profile_csv
from pandas_mcp.implementation.data_cleaning import handle_missing_data
from pandas_mcp.implementation.data_io import load_data_file, save_data_file
from pandas_mcp.implementation.filtering import filter_data
from pandas_mcp.server import mcp


def call(tool, arguments):
    async def exchange():
        async with Client(mcp) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False)

    return asyncio.run(exchange())


@pytest.fixture
def orders(tmp_path):
    path = tmp_path / "orders.csv"
    pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-20", "2026-02-03", "2026-02-03", "oops"],
            "region": ["east", "east", "east", "east", None],
            "revenue": [10.0, 30.0, 99999.0, 99999.0, 5.0],
        }
    ).to_csv(path, index=False)
    return str(path)


def test_aggregate_is_read_only_and_buckets_dedupes_and_filters(orders, tmp_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    result = call(
        "aggregate",
        {
            "file_path": orders,
            "group_by": ["region", "date:month"],
            "operations": {"revenue": "sum,count"},
            "drop_duplicates": True,
        },
    )
    assert not result.is_error, result
    data = result.structured_content
    assert data["duplicates_dropped"] == 1
    assert data["results"] == [
        {
            "region": "east",
            "date_month": "2026-01",
            "rows": 2,
            "revenue_sum": 40.0,
            "revenue_count": 2,
        },
        {
            "region": "east",
            "date_month": "2026-02",
            "rows": 1,
            "revenue_sum": 99999.0,
            "revenue_count": 1,
        },
        {
            "region": None,
            "date_month": None,
            "rows": 1,
            "revenue_sum": 5.0,
            "revenue_count": 1,
        },
    ]
    filtered = call(
        "aggregate",
        {
            "file_path": orders,
            "group_by": ["region"],
            "operations": {"revenue": "max"},
            "filter_condition": "revenue < 50000",
            "sort_by": "revenue_max",
            "descending": True,
        },
    ).structured_content
    assert filtered["rows_filtered_out"] == 2
    assert [row["revenue_max"] for row in filtered["results"]] == [30.0, 5.0]
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_profile_and_validation_point_at_offending_rows(orders):
    profile = call("profile_data", {"file_path": orders}).structured_content
    outliers = profile["column_analysis"]["revenue"]["outliers"]
    assert [item["row"] for item in outliers["most_extreme"][:2]] == [2, 3]
    validation = call(
        "validate_data",
        {"file_path": orders, "validation_rules": {"revenue": {"max_value": 25}}},
    ).structured_content
    violation = validation["validation_results"]["revenue"]["violations"][0]
    assert violation["examples"] == [
        {"row": 2, "value": 99999.0},
        {"row": 3, "value": 99999.0},
        {"row": 1, "value": 30.0},
    ]


def test_pivot_keeps_empty_cells_missing(tmp_path):
    path = tmp_path / "w.csv"
    pd.DataFrame(
        {
            "g": list("AABBAACC"),
            "c": list("uuvvuuvu"),
            "x": [10.0, 11.0, 9.5, 10.5, 12.0, 8.0, 10.0, 100.0],
            "y": [12.5, 13.0, 12.0, 14.5, 15.0, 11.0, 13.5, 14.0],
        }
    ).to_csv(path, index=False)
    result = call(
        "pivot_table", {"file_path": str(path), "index": ["g"], "columns": ["c"]}
    )
    assert not result.is_error
    rows = {row["g"]: row for row in result.structured_content["pivot_table"]}
    assert rows["A"]["y_u"] == pytest.approx(12.875)
    assert rows["A"]["y_v"] is None  # no (A, v) rows: missing, not 0
    assert rows["B"]["x_u"] is None
    assert rows["C"]["x_u"] == 100.0


def test_profile_csv_counts_types_nulls_and_numeric_summary(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame(
        {
            "col_int": [1, 2, 3, 4, 5],
            "col_float": [1.5, 2.5, 3.5, 4.5, 5.5],
            "col_text": ["a", "b", "c", "d", "e"],
            "col_sparse": [10.0, None, 30.0, None, 50.0],
            "flag": ["true", "false", "true", "false", "true"],
            "blank": [None] * 5,
            "tokens": ["1", "NA", "n/a", "NULL", "5"],
        }
    ).to_csv(path, index=False)
    result = profile_csv(str(path))
    assert (result["row_count"], result["column_count"]) == (5, 7)
    assert result["dtypes"] == {
        "col_int": "integer",
        "col_float": "float",
        "col_text": "string",
        "col_sparse": "float",
        "flag": "boolean",
        "blank": "empty",
        "tokens": "integer",
    }
    assert result["null_counts"] == {
        "col_int": 0,
        "col_float": 0,
        "col_text": 0,
        "col_sparse": 2,
        "flag": 0,
        "blank": 5,
        "tokens": 3,
    }
    numeric = result["numeric_summary"]
    assert set(numeric) == {"col_int", "col_float", "col_sparse", "tokens"}
    assert (numeric["col_int"]["min"], numeric["col_int"]["max"]) == (1.0, 5.0)
    assert numeric["col_int"]["mean"] == 3.0
    assert numeric["col_sparse"]["count"] == 3
    assert numeric["col_sparse"]["mean"] == pytest.approx(30.0)
    assert numeric["tokens"]["count"] == 2


def test_profile_csv_profiles_at_most_max_rows(tmp_path):
    path = tmp_path / "rows.csv"
    pd.DataFrame({"x": range(100), "y": range(100, 200)}).to_csv(path, index=False)
    result = profile_csv(str(path), max_rows=10)
    assert (result["row_count"], result["rows_profiled"]) == (100, 10)
    assert result["profile_limited"] is True
    assert result["numeric_summary"]["x"]["count"] == 10
    assert result["numeric_summary"]["x"]["max"] == 9.0


def test_load_data_returns_at_most_100_rows(tmp_path):
    path = tmp_path / "large.csv"
    pd.DataFrame({f"col{c}": range(2000) for c in range(6)}).to_csv(path, index=False)
    result = call("load_data", {"file_path": str(path)}).structured_content
    assert len(result["data"]) == 100
    assert result["total_rows"] == 2000
    assert result["data"][99]["col5"] == 99


@pytest.mark.parametrize("file_format", ["csv", "json", "parquet"])
def test_saved_records_load_back_unchanged(tmp_path, file_format):
    records = [
        {"id": 1, "name": "Item_1", "value": 10.5},
        {"id": 2, "name": "Item_2", "value": 20.25},
    ]
    path = tmp_path / f"items.{file_format}"
    saved = save_data_file(records, str(path), file_format=file_format, index=False)
    assert saved["rows_saved"] == 2
    loaded = load_data_file(str(path), file_format=file_format)
    assert loaded["data"] == records


@pytest.mark.parametrize(
    "name,file_format", [("data.h5", "hdf5"), ("data.h5", None), ("data.hdf5", None)]
)
def test_hdf5_is_never_read_through_pickle_capable_pytables(
    tmp_path, name, file_format
):
    path = tmp_path / name
    path.write_bytes(b"\x89HDF\r\n\x1a\n")
    result = load_data_file(str(path), file_format=file_format)
    assert not result["success"]
    assert result["error_type"] == "UnsupportedFormat"


@pytest.mark.parametrize(
    "method,expected",
    [
        ("forward_fill", [1, 1, 3, 3, 5]),
        ("backward_fill", [1, 3, 3, 5, 5]),
        ("mean", [1, 3, 3, 3, 5]),
    ],
)
def test_imputation_fills_exact_values_without_touching_input(
    tmp_path, method, expected
):
    source = tmp_path / "measurements.csv"
    pd.DataFrame({"value": [1, np.nan, 3, np.nan, 5]}).to_csv(source, index=False)
    original = source.read_bytes()
    result = handle_missing_data(str(source), "impute", method)
    assert result["success"], result
    assert pd.read_csv(result["output_file"])["value"].tolist() == expected
    assert result["imputation_info"]["value"]["imputed_count"] == 2
    assert source.read_bytes() == original


def test_mode_fills_categories_and_reports_only_values_actually_filled(tmp_path):
    source = tmp_path / "categories.csv"
    pd.DataFrame(
        {"category": ["red", None, "red", "blue"], "empty": [np.nan] * 4}
    ).to_csv(source, index=False)
    result = handle_missing_data(str(source), "impute", "mode")
    assert result["success"], result
    output = pd.read_csv(result["output_file"])
    assert output["category"].tolist() == ["red", "red", "red", "blue"]
    assert output["empty"].isna().all()
    assert result["imputation_info"]["category"]["imputed_count"] == 1
    assert result["imputation_info"]["empty"]["imputed_count"] == 0


@pytest.mark.parametrize(
    "condition", [{"eq": "gamma"}, {"operator": "eq", "value": "gamma"}, "gamma"]
)
def test_filter_saves_exactly_the_matching_rows(tmp_path, condition):
    source = tmp_path / "runs.csv"
    source.write_text("machine,size\nalpha,8000\ngamma,4000\ngamma,8000\ngamma,8000\n")
    result = filter_data(str(source), {"machine": condition, "size": {"eq": 8000}})
    assert result["success"]
    saved = pd.read_csv(result["output_file"])
    assert saved.to_dict("records") == [{"machine": "gamma", "size": 8000}] * 2


def test_filter_applies_both_bounds_and_regex(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("name,value\nalpha,1\nalpha,2\nbeta,3\nalpha,4\n")
    result = filter_data(
        str(source),
        {"name": {"regex": "^a"}, "value": {"min_value": 2, "max_value": 3}},
    )
    assert result["success"]
    assert result["preview"] == [{"name": "alpha", "value": 2}]
