"""Unit tests for SAC parsing, archive iteration, and statistics."""

from __future__ import annotations

import struct

import pytest

from seismology_mcp.implementation import (
    trace_statistics,
)
from seismology_mcp.implementation.sac_io import (
    clean_positive_int,
    member_phase,
    member_station,
    parse_sac_trace,
)

from .conftest import make_sac_bytes


def test_parse_roundtrip() -> None:
    samples = [float(i) for i in range(-5, 5)]
    trace = parse_sac_trace(
        "X/IU.ANMO.00.BHZ.sac", make_sac_bytes(samples, delta=0.02, begin=1.0)
    )
    assert trace.npts == 10
    assert trace.delta_s == pytest.approx(0.02)
    assert trace.begin_s == pytest.approx(1.0)
    assert trace.station == "ANMO"  # bits[-3] of IU.ANMO.00.BHZ
    assert trace.phase == "X"
    assert trace.samples[0] == pytest.approx(-5.0)


def test_big_endian_detection() -> None:
    # Construct a big-endian SAC payload and confirm it still parses.
    le = make_sac_bytes([1.0, 2.0, 3.0])
    floats = list(struct.unpack("<70f", le[:280]))
    ints = list(struct.unpack("<40i", le[280:440]))
    header = struct.pack(">70f", *floats) + struct.pack(">40i", *ints) + le[440:632]
    payload = header + struct.pack(">3f", 1.0, 2.0, 3.0)
    trace = parse_sac_trace("a.sac", payload)
    assert trace.npts == 3
    assert trace.samples == pytest.approx((1.0, 2.0, 3.0))


def test_statistics_values() -> None:
    trace = parse_sac_trace("a.sac", make_sac_bytes([-2.0, 0.0, 2.0]))
    stats = trace_statistics(trace)
    assert stats["min"] == pytest.approx(-2.0)
    assert stats["max"] == pytest.approx(2.0)
    assert stats["mean"] == pytest.approx(0.0)
    assert stats["peak_abs"] == pytest.approx(2.0)


def test_member_helpers() -> None:
    assert member_phase("P/IU.ANMO.00.BHZ.sac") == "P"
    assert member_station("IU.ANMO.00.BHZ.sac") == "ANMO"  # bits[-3]
    assert member_station("flat.sac") == "unknown"


def test_clean_positive_int_bounds() -> None:
    assert clean_positive_int(None, default=5, max_value=10) == 5
    assert clean_positive_int("100", default=5, max_value=10) == 10
    assert clean_positive_int(0, default=5, max_value=10) == 1
    assert clean_positive_int("nope", default=5, max_value=10) == 5
    assert clean_positive_int(True, default=5, max_value=10) == 5
