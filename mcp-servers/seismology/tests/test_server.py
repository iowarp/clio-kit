"""In-memory MCP tests: the waveform tools run on real SAC fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client

from seismology_mcp.server import mcp


@pytest.mark.asyncio
async def test_inspect_archive_on_archive(sac_archive: Path) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "inspect_archive", {"filepath": str(sac_archive)}
        )
    data = result.data
    assert data["status"] == "success"
    assert data["sac_trace_count"] == 3  # notes.txt ignored
    assert "P" in data["phases"]
    assert "S" in data["phases"]


@pytest.mark.asyncio
async def test_compute_trace_statistics(sac_archive: Path) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "compute_trace_statistics", {"filepath": str(sac_archive), "max_traces": 2}
        )
    data = result.data
    assert data["status"] == "success"
    assert data["sac_trace_count"] == 3
    assert data["traces_analyzed"] == 2
    assert data["traces_truncated"] is True
    first = data["traces"][0]
    for key in ("min", "max", "mean", "std", "peak_abs", "npts", "delta_s"):
        assert key in first
    assert first["peak_abs"] >= abs(first["max"]) - 1e-6


@pytest.mark.asyncio
async def test_compute_statistics_on_single_file(sac_file: Path) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "compute_trace_statistics", {"filepath": str(sac_file)}
        )
    data = result.data
    assert data["traces_analyzed"] == 1
    assert data["traces"][0]["npts"] == 200
    assert data["traces"][0]["delta_s"] == pytest.approx(0.01, rel=1e-4)


def _sac_with_header(station: bytes = b"", phase: bytes = b"") -> bytes:
    from .conftest import make_sac_bytes

    payload = bytearray(make_sac_bytes([0.0, 1.0, -1.0]))
    payload[440:448] = station.ljust(8)  # KSTNM
    payload[480:488] = phase.ljust(8)  # KA (first-arrival phase)
    return bytes(payload)


@pytest.mark.asyncio
async def test_station_and_phase_come_from_the_sac_header(tmp_path: Path) -> None:
    event_dir = tmp_path / "ev1"
    event_dir.mkdir()
    labelled = event_dir / "one.sac"
    labelled.write_bytes(_sac_with_header(b"AAA", b"Pn"))
    unset = event_dir / "XX.BBB.00.BHN.sac"
    unset.write_bytes(_sac_with_header(b"-12345"))
    async with Client(mcp) as client:
        inspected = (
            await client.call_tool("inspect_archive", {"filepath": str(labelled)})
        ).data
        stats = (
            await client.call_tool(
                "compute_trace_statistics", {"filepath": str(labelled)}
            )
        ).data["traces"][0]
        fallback = (
            await client.call_tool("compute_trace_statistics", {"filepath": str(unset)})
        ).data["traces"][0]
    assert (inspected["stations"], inspected["phases"]) == (["AAA"], ["Pn"])
    assert inspected["station_sources"] == inspected["phase_sources"] == ["header"]
    assert (stats["station"], stats["station_source"]) == ("AAA", "header")
    assert (stats["phase"], stats["phase_source"]) == ("Pn", "header")
    assert (fallback["station"], fallback["station_source"]) == ("BBB", "path")
    assert fallback["phase_source"] == "path"
