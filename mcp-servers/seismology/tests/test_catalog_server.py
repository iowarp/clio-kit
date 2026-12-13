"""Seismic science (Mc, b-value, Omori decay) verified on synthetic catalogs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client

from seismology_mcp.implementation import (
    _b_value,
    _magnitude_of_completeness,
    _omori_decay,
)
from seismology_mcp.server import mcp

from .conftest import gr_magnitudes, mainshock_aftershock_events


# ----------------------------- science -----------------------------------


def test_b_value_recovers_known_slope() -> None:
    mags = gr_magnitudes(b=1.0, mc=2.0)
    stats = _b_value(mags, mc=2.0)
    assert stats["b_value"] is not None
    assert 0.85 <= stats["b_value"] <= 1.15, stats


def test_mc_estimates_near_true_completeness() -> None:
    mags = gr_magnitudes(b=1.0, mc=2.0)
    mc = _magnitude_of_completeness(mags)
    assert mc is not None and abs(mc - 2.0) <= 0.4, mc


def test_omori_decay_is_monotonic_for_aftershocks() -> None:
    events = mainshock_aftershock_events()
    t0 = max(events, key=lambda e: e["mag"])["time_ms"]
    decay = _omori_decay(events, t0)
    rates = [b["rate_per_day"] for b in decay["rate_buckets"][:5]]
    assert rates[0] > rates[-1]  # decaying
    assert decay["omori_p_estimate"] is not None and decay["omori_p_estimate"] > 0


# ----------------------------- analyze_sequence ---------------------------


@pytest.mark.asyncio
async def test_analyze_measures_the_sequence(
    aftershock_geojson: Path,
) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "analyze_sequence", {"catalog_path": str(aftershock_geojson)}
        )
    res = result.data
    st = res["statistics"]
    assert st["largest_event"]["magnitude"] == 6.5
    assert st["bath_gap"] is not None and st["bath_gap"] > 1.0
    # The fixture has one smaller event simultaneous with the largest event.
    assert st["events_after_largest"] == res["event_count"] - 2
    assert st["fraction_after_largest"] == round(
        (res["event_count"] - 2) / res["event_count"], 3
    )
    assert st["temporal_decay"]["omori_p_estimate"] is not None


@pytest.mark.asyncio
async def test_analyze_reads_feature_collection(
    aftershock_feature_collection: Path,
) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "analyze_sequence", {"catalog_path": str(aftershock_feature_collection)}
        )
    assert result.data["statistics"]["largest_event"]["magnitude"] == 6.5


@pytest.mark.asyncio
async def test_analyze_reads_csv(aftershock_csv: Path) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "analyze_sequence", {"catalog_path": str(aftershock_csv)}
        )
    res = result.data
    assert res["event_count"] == 25
    assert res["statistics"]["largest_event"]["magnitude"] == 6.5
