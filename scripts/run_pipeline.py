#!/usr/bin/env python3
"""Run the article analysis in its documented order."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    description: str


STAGES = [
    Stage(
        "classifier",
        "pipeline/predict_share.py",
        "Extend dementia labels and export XGBoost/SHAP diagnostics",
    ),
    Stage(
        "person-period",
        "pipeline/data_mgt_longi.py",
        "Build consecutive person-period intervals",
    ),
    Stage(
        "wave6",
        "pipeline/prepare_w6_covariates.py",
        "Prepare adult Wave 6 covariates",
    ),
    Stage(
        "wave7",
        "pipeline/prepare_w7_childhood.py",
        "Prepare Wave 7 retrospective childhood inputs",
    ),
    Stage(
        "imputation",
        "pipeline/prepare_analysis_data.py",
        "Assemble the analytic panel, run MICE, and create descriptives",
    ),
    Stage(
        "primary",
        "pipeline/finance_clean_sensitivity.py",
        "Fit clean 4-item primary model and clean 3-item sensitivity",
    ),
    Stage(
        "sensitivities",
        "pipeline/article_clean4_missing_analyses.py",
        "Fit complete-case and attained-age sensitivity models",
    ),
    Stage(
        "outputs",
        "pipeline/article_clean4_lancet_outputs.py",
        "Generate article tables and 300 dpi JPEG figures",
    ),
    Stage(
        "verify",
        "scripts/verify_outputs.py",
        "Verify structural consistency of final article outputs",
    ),
]


def _stage_index(name: str) -> int:
    names = [stage.name for stage in STAGES]
    try:
        return names.index(name)
    except ValueError as exc:
        raise SystemExit(
            f"Unknown stage {name!r}. Choose from: {', '.join(names)}"
        ) from exc


def selected_stages(start: str, stop: str) -> list[Stage]:
    first = _stage_index(start)
    last = _stage_index(stop)
    if first > last:
        raise SystemExit("--from-stage must precede --to-stage")
    return STAGES[first : last + 1]


def _code_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(
        [
            *ROOT_DIR.glob("pipeline/*.py"),
            *ROOT_DIR.glob("scripts/*.py"),
            *ROOT_DIR.glob("scripts/*.R"),
        ]
    ):
        digest.update(path.relative_to(ROOT_DIR).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def write_manifest(completed: list[str]) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit or "uncommitted",
        "code_sha256": _code_digest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {
            package: _version(package)
            for package in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "statsmodels",
                "xgboost",
                "shap",
                "matplotlib",
                "python-docx",
            ]
        },
        "completed_stages": completed,
    }
    output_dir = ROOT_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-stage",
        default=STAGES[0].name,
        choices=[stage.name for stage in STAGES],
    )
    parser.add_argument(
        "--to-stage",
        default=STAGES[-1].name,
        choices=[stage.name for stage in STAGES],
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip the input and environment preflight.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = selected_stages(args.from_stage, args.to_stage)
    commands: list[list[str]] = []
    if not args.skip_validation and args.from_stage == STAGES[0].name:
        commands.append([sys.executable, "scripts/validate_inputs.py"])
    commands.extend([sys.executable, stage.script] for stage in stages)

    for command in commands:
        print("+", " ".join(command))
        if args.dry_run:
            continue
        environment = os.environ.copy()
        environment.setdefault("PYTHONHASHSEED", "0")
        environment.setdefault("MPLBACKEND", "Agg")
        subprocess.run(
            command,
            cwd=ROOT_DIR,
            env=environment,
            check=True,
        )

    if not args.dry_run:
        write_manifest([stage.name for stage in stages])


if __name__ == "__main__":
    main()
