#!/usr/bin/env python3
"""Validate the non-distributed inputs required by the article pipeline."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PIPELINE_DIR = ROOT_DIR / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

from predict_share import KEY_COLUMNS, XGB_FEATURES  # noqa: E402

FEATURE_PATH = ROOT_DIR / "data" / "share_interview_features.csv"
LABEL_PATH = ROOT_DIR / "data" / "restricted" / "dementia_reference_labels.csv"

DOWNSTREAM_FEATURES = [
    "raedyrs",
    "bmi",
    "eurod",
    "smokev",
    "smoken",
]

RAW_FILES = [
    "sharew4_rel9-0-0_ALL_datasets_stata/sharew4_rel9-0-0_dn.dta",
    "sharew5_rel9-0-0_ALL_datasets_stata/sharew5_rel9-0-0_dn.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_gv_health.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_ph.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_ac.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_br.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_dn.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_cv_r.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_dropoff.dta",
    "sharew6_rel9-0-0_ALL_datasets_stata/sharew6_rel9-0-0_ho.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_cc.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_gl.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_rh.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_hs.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_dn.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_ho.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_ph.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_br.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_mh.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_ac.dta",
    "sharew7_rel9-0-0_ALL_datasets_stata/sharew7_rel9-0-0_gv_weights.dta",
]

PYTHON_MODULES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "statsmodels",
    "matplotlib",
    "xgboost",
    "shap",
    "docx",
    "PIL",
]


def _check_csv(
    path: Path,
    required_columns: list[str],
    errors: list[str],
) -> None:
    if not path.exists():
        errors.append(f"Missing input: {path.relative_to(ROOT_DIR)}")
        return
    try:
        columns = pd.read_csv(path, nrows=0).columns
    except Exception as exc:
        errors.append(f"Cannot read {path.relative_to(ROOT_DIR)}: {exc}")
        return
    missing = sorted(set(required_columns) - set(columns))
    if missing:
        errors.append(
            f"{path.relative_to(ROOT_DIR)} lacks columns: {', '.join(missing)}"
        )


def validate_data() -> list[str]:
    errors: list[str] = []
    _check_csv(
        FEATURE_PATH,
        [
            *KEY_COLUMNS,
            "country_name",
            "iwy",
            "iwm",
            *XGB_FEATURES,
            *DOWNSTREAM_FEATURES,
        ],
        errors,
    )
    if FEATURE_PATH.exists():
        feature_columns = pd.read_csv(FEATURE_PATH, nrows=0).columns
        if "dem_bin" in feature_columns:
            errors.append("data/share_interview_features.csv must not contain dem_bin")
    _check_csv(LABEL_PATH, [*KEY_COLUMNS, "dem_bin"], errors)

    raw_root = ROOT_DIR / "data" / "share_raw"
    for relative in RAW_FILES:
        path = raw_root / relative
        if not path.exists():
            errors.append(f"Missing SHARE file: {path.relative_to(ROOT_DIR)}")
    return errors


def validate_environment() -> list[str]:
    errors: list[str] = []
    for module in PYTHON_MODULES:
        if importlib.util.find_spec(module) is None:
            errors.append(f"Missing Python module: {module}")

    rscript = shutil.which("Rscript")
    if not rscript:
        errors.append("Rscript is not available on PATH")
        return errors
    check = subprocess.run(
        [
            rscript,
            "-e",
            (
                "p <- c('mice','psych','polycor'); "
                "q(status=ifelse(all(vapply(p, requireNamespace, "
                "quietly=TRUE, FUN.VALUE=logical(1))),0,1))"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode:
        errors.append("R packages mice, psych, and polycor are required")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment-only",
        action="store_true",
        help="Check software only, without checking non-distributed data.",
    )
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Check data only, without checking the software environment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.environment_only and args.data_only:
        raise SystemExit("Choose at most one of --environment-only and --data-only")

    errors: list[str] = []
    if not args.data_only:
        errors.extend(validate_environment())
    if not args.environment_only:
        errors.extend(validate_data())

    if errors:
        print("Input validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        raise SystemExit(1)
    print("Input and environment validation passed.")


if __name__ == "__main__":
    main()
