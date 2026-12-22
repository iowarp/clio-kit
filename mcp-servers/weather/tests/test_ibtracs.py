"""Track scores against an IBTrACS best track name the agencies its values came from."""

from __future__ import annotations

import pandas as pd


def test_track_score_names_the_best_track_agencies() -> None:
    from weather_mcp.implementation import verification

    observed = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-11-06 06:00", "2026-11-07 06:00"], utc=True),
            "latitude": [18.0, 20.0],
            "longitude": [149.0, 142.8],
            "mslp_hpa": [1007.0, 999.0],
            "wind_kt": [25.0, 40.0],
            "mslp_agency": ["usa", "usa"],
            "wind_agency": ["usa", "wmo"],
        }
    )
    forecasts = pd.DataFrame(
        {
            "model": ["X"],
            "time": pd.to_datetime(["2026-11-06 18:00"], utc=True),
            "lead_hours": [12],
            "latitude": [19.0],
            "longitude": [146.0],
            "mslp_hpa": [1000.0],
            "wind_kt": [30.0],
        }
    )
    _, numbers = verification.track_score(forecasts, observed)
    assert numbers["best_track_mslp_agency"] == ["usa"]
    assert numbers["best_track_wind_agency"] == ["usa", "wmo"]
