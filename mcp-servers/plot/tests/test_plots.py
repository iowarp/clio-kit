"""Plot tools driven over MCP on real CSV files, checking the files they write."""

import asyncio
import base64
import io
from datetime import datetime

import matplotlib.pyplot as plt
import pytest
from fastmcp import Client
from PIL import Image

from plot_mcp.implementation.plot_capabilities import (
    _infer_x_axis,
    create_timeseries_plot,
)
from plot_mcp.server import mcp

RAW = "configuration,trial,runtime_s\n" + "".join(
    f"{name},{trial},{value}\n"
    for name, values in (("tuned", (9, 10, 8, 11)), ("baseline", (12, 13, 11, 14)))
    for trial, value in enumerate(values, 1)
)
DAYS = [datetime(2024, 1, 1), datetime(2024, 1, 2)]
LINE = {"x_column": "trial", "y_column": "runtime_s"}


def call(tool, arguments):
    async def exchange():
        async with Client(mcp) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False)

    return asyncio.run(exchange())


@pytest.fixture
def runs(tmp_path):
    path = tmp_path / "runs.csv"
    path.write_text(RAW)
    return str(path)


def test_line_plot_writes_png_and_returns_bounded_preview(runs, tmp_path):
    output = tmp_path / "line.png"
    result = call("line_plot", LINE | {"file_path": runs, "output_path": str(output)})
    assert not result.is_error, result.content
    assert result.structured_content["output_path"] == str(output)
    assert result.structured_content["data_points"] == 8
    with Image.open(output) as full:
        assert full.format == "PNG" and full.width > 800
    image = next(c for c in result.content if c.type == "image")
    with Image.open(io.BytesIO(base64.b64decode(image.data))) as preview:
        assert preview.format == "PNG" and preview.width == 800


@pytest.mark.parametrize("suffix,magic", [(".svg", b"<?xml"), (".pdf", b"%PDF")])
def test_vector_output_is_written_in_the_requested_format(
    suffix, magic, runs, tmp_path
):
    output = tmp_path / f"plot{suffix}"
    result = call("line_plot", LINE | {"file_path": runs, "output_path": str(output)})
    assert not result.is_error, result.content
    assert output.read_bytes().startswith(magic)
    assert not any(c.type == "image" for c in result.content)


def test_bar_plot_draws_the_mean_of_repeated_categories(runs, tmp_path, monkeypatch):
    drawn = {}
    real_bar = plt.bar

    def bar(x, height, **kwargs):
        drawn.update(zip(x, height))
        return real_bar(x, height, **kwargs)

    monkeypatch.setattr(plt, "bar", bar)
    arguments = {"x_column": "configuration", "y_column": "runtime_s"}
    output = tmp_path / "bar.png"
    result = call(
        "bar_plot", arguments | {"file_path": runs, "output_path": str(output)}
    )
    assert result.structured_content["aggregated"] is True
    assert drawn == {"baseline": 12.5, "tuned": 9.5}  # the mean, not the max 14 / 11
    assert output.stat().st_size > 0


@pytest.mark.parametrize(
    "values,kind,numbers",
    [
        (["2024-01-01", "2024-01-02", "2024-01-03"], "datetime", None),
        (["1704067200000", "1704153600000"], "epoch_milliseconds", DAYS),
        (["1704067200", "1704153600"], "epoch_seconds", DAYS),
        (["1", "2", "3", "4"], "numeric", [1.0, 2.0, 3.0, 4.0]),
        (["a", "b", "c"], "categorical", [0, 1, 2]),
        ([], "row_index", []),
    ],
)
def test_x_axis_kind_is_inferred_from_values(values, kind, numbers):
    axis = _infer_x_axis(values)
    assert axis["kind"] == kind
    if numbers is not None:
        assert axis["values"] == numbers


def test_timeseries_cap_stops_reading_before_malformed_rows(tmp_path):
    """The rows past max_rows are malformed, so a reader that parses the whole
    file before slicing fails; a capped read does not."""
    path = tmp_path / "long.csv"
    rows = ["t,v", *(f"{i},{i * 0.5}" for i in range(10)), *(["bad,row,extra"] * 3)]
    path.write_text("\n".join(rows) + "\n")
    output = tmp_path / "out.png"

    result = create_timeseries_plot(str(path), "t", "v", None, str(output), max_rows=5)

    assert result["status"] == "success", result
    assert (result["data_points"], result["truncated"]) == (5, True)
    assert result["x_axis"]["kind"] == "numeric"
    assert output.stat().st_size > 0
