"""Construct the person-period panel used by the discrete-time models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def _make_intervals(group: pd.DataFrame) -> pd.DataFrame:
    group = group.reset_index(drop=True)
    group["phase_t0"] = group["phase"]
    group["phase_t1"] = group["phase"].shift(-1)
    group["state_t0"] = group["predict_dem_bin"]
    group["state_t1"] = group["predict_dem_bin"].shift(-1)
    group["date_t0"] = group["_date"]
    group["date_t1"] = group["_date"].shift(-1)
    group["country_t0"] = group.get("country_name", pd.NA)
    group["ragender"] = group["ragender"].ffill().bfill()

    columns = [
        "ragender",
        "mergeid",
        "country_t0",
        "phase_t0",
        "phase_t1",
        "date_t0",
        "date_t1",
        "state_t0",
        "state_t1",
    ]
    out = group.loc[group["phase_t1"].notna(), columns].copy()
    elapsed = out["date_t1"] - out["date_t0"]
    out["duration_days"] = elapsed.dt.days
    out["duration_months"] = (elapsed.dt.days / 30.4375).round(2)
    out["event_01"] = (out["state_t0"].eq(0) & out["state_t1"].eq(1)).astype(int)
    out["stay_00"] = (out["state_t0"].eq(0) & out["state_t1"].eq(0)).astype(int)
    return out


def _keep_until_first_event(group: pd.DataFrame) -> pd.DataFrame:
    group = group.reset_index(drop=True)
    event_positions = group.index[group["event_01"].eq(1)].tolist()
    if not event_positions:
        return group.loc[group["stay_00"].eq(1)]
    first = event_positions[0]
    keep = ((group.index < first) & group["stay_00"].eq(1)) | (group.index == first)
    return group.loc[keep]


def build_person_period(interviews: pd.DataFrame) -> pd.DataFrame:
    """Build consecutive 0-to-0 and first 0-to-1 participant intervals."""

    required = {
        "mergeid",
        "phase",
        "predict_dem_bin",
        "iwy",
        "iwm",
        "country_name",
    }
    missing = sorted(required - set(interviews.columns))
    if missing:
        raise ValueError(f"Interview panel is missing: {', '.join(missing)}")

    frame = interviews.copy()
    if "ragender" not in frame.columns:
        frame["ragender"] = pd.NA
    frame["mergeid"] = frame["mergeid"].astype("string")
    frame["phase"] = pd.to_numeric(frame["phase"], errors="coerce").astype("Int64")
    frame["predict_dem_bin"] = pd.to_numeric(
        frame["predict_dem_bin"],
        errors="coerce",
    ).astype("Int64")
    frame["iwy"] = pd.to_numeric(frame["iwy"], errors="coerce").astype("Int64")
    frame["iwm"] = pd.to_numeric(frame["iwm"], errors="coerce").astype("Int64")
    frame = frame.loc[frame["predict_dem_bin"].isin([0, 1])].copy()

    frame["_date"] = pd.to_datetime(
        {
            "year": frame["iwy"],
            "month": frame["iwm"].fillna(6),
            "day": 15,
        },
        errors="coerce",
    )
    frame = (
        frame.sort_values(["mergeid", "phase", "_date"])
        .drop_duplicates(["mergeid", "phase"], keep="last")
        .copy()
    )

    has_date = frame["_date"].notna()
    frame["_order_key"] = list(
        zip(
            has_date.astype(int),
            frame["_date"].fillna(pd.Timestamp.min),
            frame["phase"].fillna(-10),
            strict=True,
        )
    )
    frame = frame.sort_values(["mergeid", "_order_key"])

    interval_blocks = [
        _make_intervals(group) for _, group in frame.groupby("mergeid", sort=True)
    ]
    intervals = (
        pd.concat(interval_blocks, ignore_index=True)
        if interval_blocks
        else pd.DataFrame()
    )
    period_blocks = [
        _keep_until_first_event(group)
        for _, group in intervals.groupby("mergeid", sort=True)
    ]
    person_period = (
        pd.concat(period_blocks, ignore_index=True)
        if period_blocks
        else intervals.copy()
    )

    invalid_duration = person_period["duration_months"].notna() & (
        person_period["duration_months"] <= 0
    )
    if invalid_duration.any():
        raise ValueError("Non-positive follow-up duration found in person-period data")
    return person_period


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "predictions_share.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "predictions_share_longi.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    interviews = pd.read_csv(args.input, dtype={"mergeid": "string"})
    person_period = build_person_period(interviews)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    person_period.to_csv(args.output, index=False)
    print(
        "Person-period panel complete: "
        f"{person_period['mergeid'].nunique():,} participants, "
        f"{len(person_period):,} intervals, "
        f"{int(person_period['event_01'].sum()):,} first incident events."
    )


if __name__ == "__main__":
    main()
