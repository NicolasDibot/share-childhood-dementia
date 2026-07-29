#!/usr/bin/env python3
"""Generate non-identifying inputs for classifier and person-period smoke tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "pipeline"))

from predict_share import XGB_FEATURES  # noqa: E402

BINARY_FUNCTIONAL_FEATURES = {
    "cogimp",
    "cogothp",
    "batha",
    "dressa",
    "toilta",
    "beda",
    "eata",
    "chaira",
    "phonea",
    "medsa",
    "moneya",
    "shopa",
    "mealsa",
    "mapa",
    "housewka",
    "laundrya",
    "leavhsa",
    "walk100a",
    "climsa",
    "clim1a",
    "stoopa",
    "pusha",
    "armsa",
    "sita",
}


def generate(
    *,
    participants: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    phases = [1, 2, 4, 5, 6, 7]
    countries = ["Austria", "France", "Germany", "Italy", "Spain"]
    rows: list[dict[str, object]] = []

    for person in range(participants):
        mergeid = f"SYN-{person:05d}"
        sex = int(person % 2)
        base_age = float(rng.integers(50, 86))
        latent = rng.normal()
        country = countries[person % len(countries)]
        for sequence, phase in enumerate(phases):
            age = base_age + 2.1 * sequence
            impairment = latent + 0.055 * (age - 65) + rng.normal(0, 0.45)
            row: dict[str, object] = {
                "mergeid": mergeid,
                "phase": phase,
                "country_name": country,
                "iwy": 2004 + 2 * sequence,
                "iwm": 6,
                "ragender": sex,
                "agey": age,
                "raedyrs": int(rng.integers(6, 19)),
                "bmi": float(rng.normal(26.5, 4.2)),
                "eurod": int(np.clip(round(2.5 + impairment), 0, 12)),
                "smokev": int(rng.random() < 0.55),
                "smoken": int(rng.random() < 0.18),
            }
            for feature in XGB_FEATURES:
                if feature in row:
                    continue
                if feature in BINARY_FUNCTIONAL_FEATURES:
                    probability = 1.0 / (1.0 + np.exp(-(impairment - 0.7)))
                    row[feature] = int(rng.random() < probability)
                elif feature in {"imrc", "dlrc"}:
                    row[feature] = float(
                        np.clip(6.2 - 1.4 * impairment + rng.normal(), 0, 10)
                    )
                elif feature == "verbf":
                    row[feature] = float(
                        np.clip(20 - 4 * impairment + rng.normal(0, 2), 0, 45)
                    )
                elif feature in {"mo", "dy", "yr", "dw"}:
                    row[feature] = int(rng.random() > 0.18 + 0.12 * impairment)
                elif feature == "numer_s":
                    row[feature] = int(np.clip(round(3.2 - 0.7 * impairment), 0, 5))
                elif feature == "tr20":
                    row[feature] = int(np.clip(round(4.0 - 0.9 * impairment), 0, 5))
                elif feature == "slfmem":
                    row[feature] = int(np.clip(round(2.5 + 0.8 * impairment), 1, 5))
                else:
                    row[feature] = float(rng.normal())
            row["_latent_label"] = impairment
            rows.append(row)

    features = pd.DataFrame(rows)
    reference = features.loc[features["phase"].isin([1, 2])].copy()
    reference["dem_bin"] = (
        reference["_latent_label"] + 0.04 * (reference["agey"] - 65) > 0.9
    ).astype(int)
    if reference["dem_bin"].nunique() != 2:
        threshold = reference["_latent_label"].median()
        reference["dem_bin"] = reference["_latent_label"].gt(threshold).astype(int)

    labels = reference[["mergeid", "phase", "dem_bin"]].copy()
    features = features.drop(columns="_latent_label")
    return features, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT_DIR / "data",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.participants < 20:
        raise SystemExit("--participants must be at least 20")
    features, labels = generate(
        participants=args.participants,
        seed=args.seed,
    )
    restricted_dir = args.data_dir / "restricted"
    restricted_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(
        args.data_dir / "share_interview_features.csv",
        index=False,
    )
    labels.to_csv(
        restricted_dir / "dementia_reference_labels.csv",
        index=False,
    )
    print(
        f"Wrote {len(features):,} synthetic interviews and "
        f"{len(labels):,} synthetic reference labels."
    )


if __name__ == "__main__":
    main()
