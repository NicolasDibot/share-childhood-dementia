"""Helpers for attained-age time-scale sensitivity analyses."""

from __future__ import annotations

import numpy as np
import pandas as pd

AGE_BAND_BINS = [0, 55, 60, 65, 70, 75, 80, 85, 90, 95, 125]
AGE_BAND_LABELS = [
    "<55",
    "55-59",
    "60-64",
    "65-69",
    "70-74",
    "75-79",
    "80-84",
    "85-89",
    "90-94",
    "95+",
]


def add_age_band_dummies(frame: pd.DataFrame) -> pd.DataFrame:
    age = pd.to_numeric(frame["attained_age_mid"], errors="coerce")
    bands = pd.cut(
        age,
        bins=AGE_BAND_BINS,
        labels=AGE_BAND_LABELS,
        right=False,
    )
    dummies = pd.get_dummies(
        bands,
        prefix="attained_age_band",
        drop_first=True,
    )
    return pd.concat([frame, dummies], axis=1)


def _age_band_label(age: float) -> str:
    index = int(np.searchsorted(AGE_BAND_BINS, age, side="right") - 1)
    index = max(0, min(index, len(AGE_BAND_LABELS) - 1))
    return AGE_BAND_LABELS[index]


def split_followup_on_age_bands(frame: pd.DataFrame) -> pd.DataFrame:
    """Split follow-up at five-year attained-age boundaries.

    For an incident case, onset is placed at the observation-interval midpoint,
    matching the sensitivity analysis reported in the supplementary material.
    """

    plan: list[dict[str, object]] = []
    ages = pd.to_numeric(frame.get("age_w6"), errors="coerce").to_numpy()
    durations = pd.to_numeric(
        frame.get("duration_months"),
        errors="coerce",
    ).to_numpy()
    events = pd.to_numeric(frame.get("event_01"), errors="coerce").to_numpy()

    for original_position, (age_start, duration_months, event) in enumerate(
        zip(ages, durations, events, strict=True)
    ):
        if (
            not np.isfinite(age_start)
            or not np.isfinite(duration_months)
            or duration_months <= 0
        ):
            continue

        is_event = bool(event == 1)
        age_end = age_start + (
            duration_months / 24.0 if is_event else duration_months / 12.0
        )
        if not np.isfinite(age_end) or age_end <= age_start:
            continue

        boundaries = [
            boundary
            for boundary in AGE_BAND_BINS[1:-1]
            if age_start < boundary < age_end
        ]
        stops = [*boundaries, age_end]
        current = float(age_start)
        for position, stop in enumerate(stops):
            if stop <= current:
                continue
            midpoint = (current + float(stop)) / 2.0
            split_event = int(is_event and position == len(stops) - 1)
            plan.append(
                {
                    "orig_pos": original_position,
                    "attained_age_start": current,
                    "attained_age_end": float(stop),
                    "attained_age_mid": midpoint,
                    "attained_age_band": _age_band_label(midpoint),
                    "duration_months": (float(stop) - current) * 12.0,
                    "duration_days": (float(stop) - current) * 365.25,
                    "event_01": split_event,
                    "stay_00": int(split_event == 0),
                }
            )
            current = float(stop)

    if not plan:
        return frame.iloc[0:0].copy()

    plan_frame = pd.DataFrame(plan)
    out = frame.iloc[plan_frame["orig_pos"].to_numpy()].reset_index(drop=True)
    for column in [
        "attained_age_start",
        "attained_age_end",
        "attained_age_mid",
        "attained_age_band",
        "duration_months",
        "event_01",
    ]:
        out[column] = plan_frame[column].to_numpy()
    if "duration_days" in out.columns:
        out["duration_days"] = plan_frame["duration_days"].to_numpy()
    if "stay_00" in out.columns:
        out["stay_00"] = plan_frame["stay_00"].to_numpy()
    return out
