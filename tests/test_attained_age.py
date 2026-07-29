from __future__ import annotations

import pandas as pd
import pytest
from attained_age import add_age_band_dummies, split_followup_on_age_bands


def test_non_event_followup_is_split_at_age_boundary() -> None:
    frame = pd.DataFrame(
        {
            "mergeid": ["A"],
            "age_w6": [64.0],
            "duration_months": [24.0],
            "duration_days": [730.5],
            "event_01": [0],
            "stay_00": [1],
        }
    )

    split = split_followup_on_age_bands(frame)

    assert len(split) == 2
    assert split["duration_months"].sum() == pytest.approx(24.0)
    assert split["event_01"].sum() == 0
    assert split["attained_age_band"].tolist() == ["60-64", "65-69"]


def test_age_band_dummies_preserve_rows() -> None:
    frame = pd.DataFrame({"attained_age_mid": [63.0, 68.0, 73.0]})
    result = add_age_band_dummies(frame)
    assert len(result) == 3
    assert any(column.startswith("attained_age_band_") for column in result)
