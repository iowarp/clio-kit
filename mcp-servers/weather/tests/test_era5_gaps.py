"""ERA5 time steps empty in the store are found, not passed off as data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from weather_mcp.implementation import fetch


def _grid() -> xr.Dataset:
    time = pd.date_range("2026-11-08", periods=4, freq="12h")
    values = np.ones((4, 2, 2))
    values[2] = np.nan
    ds = xr.Dataset(
        {"mean_sea_level_pressure": (("time", "latitude", "longitude"), values)},
        coords={"time": time, "latitude": [10.0, 20.0], "longitude": [130.0, 140.0]},
    )
    ds.attrs["arco_valid_time_stop_era5t"] = "2026-11-11"
    return ds


def test_empty_times_lists_steps_with_no_values() -> None:
    assert fetch.empty_times(_grid()) == ["2026-11-09T00:00:00"]
