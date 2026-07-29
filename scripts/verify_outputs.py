#!/usr/bin/env python3
"""Verify that final outputs match the prespecified article structure."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from docx import Document
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs" / "article_clean4_lancet"
MODEL_PATH = (
    ROOT_DIR
    / "outputs"
    / "finance_clean_sensitivity"
    / "main_model_clean_finance_coefficients.csv"
)

EXPECTED_PARTICIPANTS = 46_338
EXPECTED_EVENTS = 2_702
EXPECTED_HRS = {
    "age_w6_c": 1.099418,
    "books_0_10_vs_more": 1.113246,
    "phactiv_w6": 3.132615,
    "score_finance_enf_z": 1.048295,
}
HR_TOLERANCE = 0.001


def main() -> None:
    errors: list[str] = []
    if not MODEL_PATH.exists():
        errors.append(f"Missing {MODEL_PATH.relative_to(ROOT_DIR)}")
    else:
        model = pd.read_csv(MODEL_PATH)
        primary = model.loc[model["finance_spec"].eq("clean4")]
        if primary.empty:
            errors.append("Primary clean4 model is absent")
        else:
            participants = int(primary["n_individuals"].dropna().iloc[0])
            events = int(primary["n_events"].dropna().iloc[0])
            if participants != EXPECTED_PARTICIPANTS:
                errors.append(
                    f"Participant count is {participants:,}, expected "
                    f"{EXPECTED_PARTICIPANTS:,}"
                )
            if events != EXPECTED_EVENTS:
                errors.append(
                    f"Event count is {events:,}, expected {EXPECTED_EVENTS:,}"
                )
            if not primary["variable"].str.startswith("phase_t0_").any():
                errors.append(
                    "Wave-phase coefficients are absent from the primary model"
                )
            for variable, expected_hr in EXPECTED_HRS.items():
                coefficient = primary.loc[primary["variable"].eq(variable), "hr"]
                if coefficient.empty:
                    errors.append(f"Expected coefficient is absent: {variable}")
                    continue
                observed_hr = float(coefficient.iloc[0])
                if abs(observed_hr - expected_hr) > HR_TOLERANCE:
                    errors.append(
                        f"{variable} HR is {observed_hr:.6f}, "
                        f"expected {expected_hr:.6f} +/- {HR_TOLERANCE}"
                    )

    document_path = OUTPUT_DIR / "clean4_phase_lancet_tables_figures.docx"
    required = [
        document_path,
        OUTPUT_DIR / "figure1_forest_clean4_phase_300dpi.jpg",
        OUTPUT_DIR / "figure2_country_paf_clean4_phase_300dpi.jpg",
        OUTPUT_DIR / "figure_s1_study_flow_300dpi.jpg",
        OUTPUT_DIR / "figure_s2_xgb_importance_300dpi.jpg",
        OUTPUT_DIR / "figure_s3_shap_summary_300dpi.jpg",
        OUTPUT_DIR / "paf_w7target_clean4_phase_overall.csv",
        OUTPUT_DIR / "paf_w7target_clean4_phase_overall_groups.csv",
    ]
    for path in required:
        if not path.exists():
            errors.append(f"Missing {path.relative_to(ROOT_DIR)}")

    if document_path.exists():
        document = Document(document_path)
        if len(document.tables) != 20:
            errors.append(
                f"Final Word file contains {len(document.tables)} tables, expected 20"
            )
        if len(document.inline_shapes) != 5:
            errors.append(
                "Final Word file contains "
                f"{len(document.inline_shapes)} figures, expected 5"
            )

    for path in required:
        if path.suffix.lower() not in {".jpg", ".jpeg"} or not path.exists():
            continue
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0))
            if not dpi or min(dpi) < 299:
                errors.append(f"{path.relative_to(ROOT_DIR)} is not encoded at 300 dpi")
            if image.format != "JPEG":
                errors.append(f"{path.relative_to(ROOT_DIR)} is not a JPEG image")

    if errors:
        print("Output verification failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        raise SystemExit(1)
    print("Output verification passed.")


if __name__ == "__main__":
    main()
