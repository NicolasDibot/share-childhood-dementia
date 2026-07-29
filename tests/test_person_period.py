from __future__ import annotations

import pandas as pd
from data_mgt_longi import build_person_period


def test_person_period_stops_after_first_incident_transition() -> None:
    interviews = pd.DataFrame(
        [
            ["A", 1, 0, 2004, 6, "France", 0],
            ["A", 2, 0, 2006, 6, "France", 0],
            ["A", 4, 1, 2008, 6, "France", 0],
            ["A", 5, 1, 2010, 6, "France", 0],
            ["B", 1, 0, 2004, 6, "Italy", 1],
            ["B", 2, 0, 2006, 6, "Italy", 1],
            ["B", 4, 0, 2008, 6, "Italy", 1],
        ],
        columns=[
            "mergeid",
            "phase",
            "predict_dem_bin",
            "iwy",
            "iwm",
            "country_name",
            "ragender",
        ],
    )

    result = build_person_period(interviews)

    assert len(result) == 4
    assert result["event_01"].sum() == 1
    assert result.loc[result["mergeid"].eq("A"), "phase_t1"].tolist() == [2, 4]
    assert (result["duration_months"] > 0).all()


def test_duplicate_wave_keeps_latest_interview() -> None:
    interviews = pd.DataFrame(
        [
            ["A", 1, 0, 2004, 3, "France", 0],
            ["A", 1, 1, 2004, 8, "France", 0],
            ["A", 2, 1, 2006, 6, "France", 0],
        ],
        columns=[
            "mergeid",
            "phase",
            "predict_dem_bin",
            "iwy",
            "iwm",
            "country_name",
            "ragender",
        ],
    )

    result = build_person_period(interviews)

    assert result.empty
