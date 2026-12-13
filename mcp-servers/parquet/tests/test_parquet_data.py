"""Parquet handlers on real files written with pyarrow, checked against exact values."""

import json
import math

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from parquet_mcp.capabilities.parquet_handler import (
    aggregate_column,
    get_column_preview,
    read_slice,
    summarize,
)

pytestmark = pytest.mark.asyncio

INTS = [1, 2, 3, 4, 5, 10, 20, 30, 40, 50]


@pytest.fixture
def table_file(tmp_path):
    path = tmp_path / "aggregate_test.parquet"
    table = pa.table(
        {
            "int_col": INTS,
            "str_col": ["a", "b"] * 5,
            "null_col": [1, None, 3, None, 5, None, 7, None, 9, None],
            "batch_id": [1] * 5 + [2] * 5,
        }
    )
    pq.write_table(table, path)
    return str(path)


@pytest.fixture
def text_file(tmp_path):
    path = tmp_path / "text.parquet"
    pq.write_table(pa.table({"text": ["x" * 200] * 100}), path)
    return str(path)


async def run(handler, *args, **kwargs):
    return json.loads(await handler(*args, **kwargs))


async def test_aggregates_are_exact(table_file):
    result = await run(
        aggregate_column, table_file, "int_col", "min,max,sum,mean,count,std"
    )
    assert result["status"] == "success"
    stats = result["result"]
    assert (stats["min"], stats["max"], stats["sum"], stats["count"]) == (
        1,
        50,
        165,
        10,
    )
    assert stats["mean"] == 16.5
    assert stats["std"] == pytest.approx(math.sqrt(283.25))  # population, ddof=0
    distinct = await run(aggregate_column, table_file, "str_col", "count_distinct")
    assert distinct["result"] == 2
    nulls = await run(aggregate_column, table_file, "null_col", "mean,max,count")
    assert nulls["result"] == {"mean": 5.0, "max": 9, "count": 5}
    assert nulls["metadata"]["null_count"] == 5


async def test_filters_and_row_ranges_select_the_aggregated_rows(table_file):
    batch = await run(
        aggregate_column,
        table_file,
        "int_col",
        "sum",
        filter_json=json.dumps({"column": "batch_id", "op": "equal", "value": 1}),
    )
    assert (batch["result"], batch["metadata"]["rows_processed"]) == (15, 5)
    both = await run(
        aggregate_column,
        table_file,
        "int_col",
        "sum",
        filter_json=json.dumps(
            {
                "and": [
                    {"column": "batch_id", "op": "equal", "value": 2},
                    {"column": "int_col", "op": "greater", "value": 20},
                ]
            }
        ),
    )
    assert both["result"] == 120
    ranged = await run(
        aggregate_column, table_file, "int_col", "sum", start_row=5, end_row=8
    )
    assert ranged["result"] == 60


async def test_group_by_reports_each_group_sorted(table_file):
    result = await run(
        aggregate_column, table_file, "null_col", "count,sum", group_by="str_col"
    )
    assert result["group_count"] == 2
    assert result["groups"] == [
        {"key": "a", "rows": 5, "result": {"count": 5, "sum": 25}},
        {"key": "b", "rows": 5, "result": {"count": 0, "sum": None}},
    ]


async def test_group_by_respects_filter_and_dictionary_keys(tmp_path):
    path = tmp_path / "dict.parquet"
    table = pa.table(
        {
            "station": pa.array(["s2", "s1", "s2", "s1"]).dictionary_encode(),
            "energy": [4.0, 1.0, 8.0, 3.0],
            "ok": [True, True, True, False],
        }
    )
    pq.write_table(table, path)
    result = await run(
        aggregate_column,
        str(path),
        "energy",
        "mean",
        filter_json='{"column": "ok", "op": "equal", "value": true}',
        group_by="station",
    )
    assert [(g["key"], g["result"]) for g in result["groups"]] == [
        ("s1", 1.0),
        ("s2", 6.0),
    ]


async def test_group_by_returns_at_most_1000_groups(tmp_path):
    path = tmp_path / "many.parquet"
    pq.write_table(pa.table({"k": list(range(1001)), "v": list(range(1001))}), path)
    result = await run(aggregate_column, str(path), "v", "sum", group_by="k")
    assert result["group_count"] == 1001
    assert result["groups_truncated"] is True
    assert len(result["groups"]) == 1000
    assert result["groups"][-1] == {"key": 999, "rows": 1, "result": 999}


async def test_summary_counts_rows_and_nulls_across_row_groups(tmp_path):
    path = tmp_path / "nulls.parquet"
    table = pa.table({"x": [1, None, 3, None, None, 6], "y": list("abcdef")})
    pq.write_table(table, path, row_group_size=2)
    data = await run(summarize, str(path))
    columns = {c["name"]: c for c in data["schema"]["columns"]}
    assert (data["num_rows"], data["num_row_groups"]) == (6, 3)
    assert columns["x"]["null_count"] == 3
    assert columns["y"]["null_count"] == 0


async def test_read_slice_returns_the_requested_rows_and_columns(table_file):
    data = await run(read_slice, table_file, 4, 7, columns=["int_col", "str_col"])
    assert data["data"] == [
        {"int_col": 5, "str_col": "a"},
        {"int_col": 10, "str_col": "b"},
        {"int_col": 20, "str_col": "a"},
    ]
    assert data["shape"] == {"rows": 3, "columns": 2}


async def test_read_slice_refuses_payloads_over_16_kib(text_file):
    # 100 rows of {"text": <200 chars>} serialize to 21,400 bytes.
    refused = await run(read_slice, text_file, 0, 100)
    assert refused["status"] == "error"
    assert refused["metadata"]["actual_size_bytes"] == 21_400
    assert refused["metadata"]["suggested_safe_rows"] == 68
    allowed = await run(read_slice, text_file, 0, 68)
    assert allowed["status"] == "success"
    assert allowed["metadata"]["payload_size_bytes"] <= 16_384


async def test_column_preview_refuses_payloads_over_16_kib(text_file):
    # 100 quoted 200-character strings serialize to 20,400 bytes.
    refused = await run(get_column_preview, text_file, "text", max_items=100)
    assert refused["status"] == "error"
    assert refused["metadata"]["payload_size_bytes"] == 20_400
    assert refused["metadata"]["recommended_max_items"] == 80
    allowed = await run(get_column_preview, text_file, "text", max_items=80)
    assert allowed["status"] == "success"
    assert allowed["pagination"] == {
        "start_index": 0,
        "end_index": 80,
        "num_items": 80,
        "total_values": 100,
        "has_more": True,
    }
