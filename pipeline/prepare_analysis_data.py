"""Assemble the analytic panel, run MICE, and create baseline descriptives."""

from __future__ import annotations

import pandas as pd
from merge_w7_dem_longi import (
    ROOT_DIR,
    assemble_final_dataset,
    build_childhood_scores,
    build_imputed_baseline_table,
    ensure_directories,
    load_label_features,
    load_new_w7_variables,
    load_person_period_data,
    load_w6_covariates,
    load_wave7_household_data,
    prepare_childhood_dataframe,
    prepare_model_dataset,
    run_mice_imputation,
)

OUTPUT_DIR = ROOT_DIR / "outputs"

BASELINE_FEATURES = [
    "cognition",
    "iadl_total",
    "age_w6",
    "ragender",
    "country_t0",
    "phase_t0",
    "phactiv_w6",
    "inactif_social_w6",
    "hypertension_w6",
    "hypercholesterolemie",
    "diabete_w6",
    "bonne_audition_w6",
    "depression_w6",
    "obese_w6",
    "drinking_w6",
    "tabagisme_w6",
    "annees_educ_ge9",
    "score_logement_enf",
    "score_sante_enf",
    "score_finance_enf",
    "score_violences_enf",
    "books_ord_c",
    "parental_discrimination_any",
    "gl738dno",
    "gl740dno",
]


def build_final_dataset() -> pd.DataFrame:
    household = load_wave7_household_data()
    person_period = load_person_period_data()
    wave6 = load_w6_covariates()
    wave7 = load_new_w7_variables()
    return assemble_final_dataset(household, person_period, wave6, wave7)


def main() -> None:
    ensure_directories()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    final_df = build_final_dataset()
    imputations, _ = run_mice_imputation(final_df, reuse_if_exists=True)
    if not imputations:
        raise RuntimeError("MICE did not return any retained imputation")

    model_data = prepare_model_dataset(final_df)
    childhood = prepare_childhood_dataframe(final_df)
    raw_scores = build_childhood_scores(
        childhood,
        final_df,
        source_df=childhood,
    )
    label_features, label_names = load_label_features()

    for filename, sex_value, sex_label in [
        ("baseline_entry_descriptives.csv", None, None),
        ("baseline_entry_descriptives_women.csv", 0, "Women"),
        ("baseline_entry_descriptives_men.csv", 1, "Men"),
    ]:
        build_imputed_baseline_table(
            final_df,
            model_data,
            output_path=OUTPUT_DIR / filename,
            scores_df=raw_scores,
            features_keep=BASELINE_FEATURES,
            label_features=label_features,
            label_var_names=label_names,
            use_imputed=False,
            sex_value=sex_value,
            sex_label=sex_label,
        )

    summary = pd.DataFrame(
        [
            {
                "n_intervals": len(final_df),
                "n_participants": final_df["mergeid"].nunique(),
                "n_events": int(
                    pd.to_numeric(final_df["event_01"], errors="coerce").fillna(0).sum()
                ),
                "retained_imputations": len(imputations),
            }
        ]
    )
    summary.to_csv(OUTPUT_DIR / "analysis_preparation_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
