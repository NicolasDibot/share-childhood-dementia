"""
Full-model sensitivity analysis for childhood cultural context coding.

The primary full model uses the ordinal books-at-home variable, direction-coded
so higher values indicate fewer books. This script compares that specification
with two binary alternatives:

- 0-10 books versus >10 books;
- 0-25 books versus >25 books.

All models keep the full covariate structure of Model 7: age, sex, country,
adult risk factors, low education, parental discrimination, and the four PCA
childhood adversity scores. The cultural-context HRs are reported on the natural
scale: per one category toward fewer books for the ordinal model, and exposed
versus non-exposed for binary models.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from merge_w7_dem_longi import (  # noqa: E402
    ROOT_DIR,
    _add_parental_discrimination_any,
    _apply_direction_inversions,
    _ensure_finance_scores_present,
    assemble_final_dataset,
    build_childhood_scores_from_imputed,
    drop_event_separation_columns,
    ensure_directories,
    load_new_w7_variables,
    load_person_period_data,
    load_w6_covariates,
    load_wave7_household_data,
    pool_glm_results,
    remove_zero_variance_columns,
)
from weighted_paf_livingston import load_cached_mice_imputations  # noqa: E402

OUT_DIR = ROOT_DIR / "outputs"
SUMMARY_PATH = OUT_DIR / "deprived_cultural_context_full_model_binary_comparison.csv"
ALL_COEFS_PATH = (
    OUT_DIR / "deprived_cultural_context_full_model_binary_all_coefficients.csv"
)

VARS_COMORB = [
    "phactiv_w6",
    "hypertension_w6",
    "diabete_w6",
    "bonne_audition_w6",
    "hypercholesterolemie",
    "inactif_social_w6",
    "depression_w6",
    "obese_w6",
    "drinking_w6",
]

SCORE_COLS = [
    "score_logement_enf_z",
    "score_sante_enf_z",
    "score_finance_enf_z",
    "score_violences_enf_z",
]

CHILD_ITEMS_DROP = {
    "surpeuplement",
    "sl_cs007d1",
    "sl_cs007d2",
    "sl_cs007d3",
    "sl_cs007d4",
    "sl_cs007d5",
    "sl_cs002_",
    "sl_cs003_",
    "sl_hs004_",
    "sl_hs005_",
    "sl_hs006_",
    "sl_hc002_",
    "sl_hc015_",
    "cc721_1",
    "cc721_2",
    "cc722_1",
    "cc722_2",
    "cc725_1",
    "cc725_2",
    "cc727_",
    "cc729_",
    "cc730_",
    "cc733_",
    "books_ord",
    "books_ord_inv",
}


@dataclass(frozen=True)
class CulturalSpec:
    label: str
    variable: str
    interpretation: str


SPECS = [
    CulturalSpec(
        label="Ordinal cultural deprivation",
        variable="cultural_deprivation_ord",
        interpretation="Per one category toward fewer books",
    ),
    CulturalSpec(
        label="Very few books binary",
        variable="books_0_10_vs_more",
        interpretation="0-10 books vs >10 books",
    ),
    CulturalSpec(
        label="Few books binary",
        variable="books_0_25_vs_more",
        interpretation="0-25 books vs >25 books",
    ),
]


def _prepare_frame(
    df_imp: pd.DataFrame,
    scores: pd.DataFrame,
    ref_age_mean: float | None,
) -> tuple[pd.DataFrame, float]:
    df = df_imp.copy()
    available_scores = [col for col in SCORE_COLS if col in scores.columns]
    if available_scores:
        df = df.join(scores[available_scores])
    df = _ensure_finance_scores_present(df)

    age = pd.to_numeric(df["age_w6"], errors="coerce")
    age_mean = float(age.mean()) if ref_age_mean is None else ref_age_mean
    df["age_w6_c"] = age - age_mean

    if "annees_educ" in df.columns:
        educ = pd.to_numeric(df["annees_educ"], errors="coerce")
        educ_bin = pd.Series(pd.NA, index=df.index, dtype="Int64")
        mask_educ = educ.notna()
        educ_bin.loc[mask_educ] = (educ.loc[mask_educ] >= 9).astype("Int64")
        df["annees_educ_ge9"] = educ_bin

    books = pd.to_numeric(df["books_ord"], errors="coerce").round().clip(1, 5)
    df["books_ord_clean"] = books
    df["books_ord_c"] = books - 3

    df = _apply_direction_inversions(df)
    df = _add_parental_discrimination_any(df)

    df["cultural_deprivation_ord"] = 3 - books.astype(float)
    df["books_0_10_vs_more"] = np.where(
        books.notna(), books.eq(1).astype(float), np.nan
    )
    df["books_0_25_vs_more"] = np.where(
        books.notna(), books.le(2).astype(float), np.nan
    )
    return df, age_mean


def _fit_one_spec(
    imputed_frames: list[pd.DataFrame],
    imputed_scores: list[pd.DataFrame],
    spec: CulturalSpec,
) -> tuple[object, float, int, int, int, pd.DataFrame]:
    pooled_results = []
    c_indices: list[float] = []
    ref_cols: list[str] | None = None
    ref_index: pd.Index | None = None
    X_ref: pd.DataFrame | None = None
    y_ref: pd.Series | None = None
    offset_ref: pd.Series | None = None
    meta_ref: pd.DataFrame | None = None
    ref_age_mean: float | None = None
    all_first_design: pd.DataFrame | None = None

    covariates = [
        "age_w6_c",
        "annees_educ_ge9",
        "parental_discrimination_any",
        spec.variable,
        *VARS_COMORB,
    ]
    dummy_prefixes = ("country_t0_", "ragender_", "tabagisme_w6_")

    for idx, (df_imp, scores) in enumerate(
        zip(imputed_frames, imputed_scores, strict=True)
    ):
        df, ref_age_mean = _prepare_frame(df_imp, scores, ref_age_mean)
        meta = df[["mergeid", "country_t0", "event_01", "duration_months"]].copy()

        potential_dummies = [
            col
            for col in ["country_t0", "ragender", "tabagisme_w6"]
            if col in df.columns
        ]
        df = pd.get_dummies(df, columns=potential_dummies, drop_first=True)

        y = pd.to_numeric(df["event_01"], errors="coerce").astype(float)
        offset = np.log(
            pd.to_numeric(df["duration_months"], errors="coerce").clip(lower=1e-6)
        )

        drop_cols = {
            col for col in df.columns if col.startswith(("cc734_", "cc735_", "cc736_"))
        }
        drop_cols |= CHILD_ITEMS_DROP
        dummy_cols = [col for col in df.columns if col.startswith(dummy_prefixes)]
        X_cols = [
            col
            for col in [*covariates, *dummy_cols, *SCORE_COLS]
            if col in df.columns and col not in drop_cols
        ]
        X_raw = df[X_cols].apply(pd.to_numeric, errors="coerce")
        X_raw = X_raw.drop(
            columns=[col for col in X_raw.columns if X_raw[col].isna().all()],
            errors="ignore",
        )

        if idx == 0:
            X = sm.add_constant(X_raw, has_constant="add").astype(float)
            mask = (
                np.isfinite(y)
                & np.isfinite(offset)
                & np.all(np.isfinite(X.values), axis=1)
            )
            X = X.loc[mask]
            y = y.loc[mask].astype(int)
            offset = offset.loc[mask]
            meta = meta.loc[X.index]

            X, dropped_zero = remove_zero_variance_columns(X)
            X, dropped_sep = drop_event_separation_columns(X, y)
            dropped = [*dropped_zero, *dropped_sep]
            if dropped:
                X = X.drop(columns=dropped, errors="ignore")

            ref_cols = X.columns.tolist()
            ref_index = X.index
            X_ref = X.copy()
            y_ref = y.copy()
            offset_ref = offset.copy()
            meta_ref = meta.copy()
            all_first_design = X.copy()
        else:
            if ref_cols is None or ref_index is None:
                raise RuntimeError("Reference design matrix missing.")
            X = sm.add_constant(X_raw, has_constant="add").astype(float)
            X = X.reindex(columns=ref_cols, fill_value=0).loc[ref_index]
            y = y.loc[ref_index].astype(int)
            offset = offset.loc[ref_index]
            meta = meta.loc[ref_index]

        res, _, _, _ = _fit_cluster(X, y, offset, meta["mergeid"])
        pooled_results.append(res)
        try:
            c_indices.append(float(roc_auc_score(y, res.predict(X, offset=offset))))
        except Exception:
            c_indices.append(math.nan)

    if (
        X_ref is None
        or y_ref is None
        or offset_ref is None
        or meta_ref is None
        or all_first_design is None
    ):
        raise RuntimeError(f"No fitted model for {spec.label}")
    pooled = pool_glm_results(pooled_results)
    return (
        pooled,
        float(np.nanmean(c_indices)),
        int(y_ref.shape[0]),
        int(meta_ref["mergeid"].nunique()),
        int(y_ref.sum()),
        all_first_design,
    )


def _fit_cluster(X: pd.DataFrame, y: pd.Series, offset: pd.Series, groups: pd.Series):
    model = sm.GLM(
        y,
        X,
        family=sm.families.Binomial(link=sm.families.links.cloglog()),
        offset=offset,
    )
    try:
        return (
            model.fit(cov_type="cluster", cov_kwds={"groups": groups}),
            "cluster",
            None,
            groups.nunique(),
        )
    except Exception:
        return model.fit(), "nonrobust", None, groups.nunique()


def _coefficient_rows(
    spec: CulturalSpec,
    pooled,
    c_index: float,
    n_intervals: int,
    n_people: int,
    n_events: int,
) -> pd.DataFrame:
    rows = []
    for variable in pooled.params.index:
        beta = float(pooled.params.loc[variable])
        se = float(pooled.bse.loc[variable])
        p_value = (
            float(2 * norm.sf(abs(beta / se)))
            if np.isfinite(se) and se > 0
            else math.nan
        )
        rows.append(
            {
                "model": spec.label,
                "variable": variable,
                "beta": beta,
                "HR": float(np.exp(beta)),
                "CI_low": float(np.exp(beta - 1.96 * se)),
                "CI_high": float(np.exp(beta + 1.96 * se)),
                "p_value": p_value,
                "c_index": c_index,
                "n_intervals": n_intervals,
                "n_individuals": n_people,
                "n_events": n_events,
            }
        )
    return pd.DataFrame(rows)


def _summary_row(
    spec: CulturalSpec,
    pooled,
    c_index: float,
    n_intervals: int,
    n_people: int,
    n_events: int,
) -> dict[str, object]:
    beta = float(pooled.params.loc[spec.variable])
    se = float(pooled.bse.loc[spec.variable])
    p_value = float(2 * norm.sf(abs(beta / se))) if se > 0 else math.nan
    return {
        "Model": spec.label,
        "Cultural variable coding": spec.interpretation,
        "HR": float(np.exp(beta)),
        "CI_low": float(np.exp(beta - 1.96 * se)),
        "CI_high": float(np.exp(beta + 1.96 * se)),
        "p_value": p_value,
        "C_index": c_index,
        "n_intervals": n_intervals,
        "n_individuals": n_people,
        "n_events": n_events,
    }


def main() -> None:
    ensure_directories()
    household = load_wave7_household_data()
    longi = load_person_period_data()
    cov_w6 = load_w6_covariates()
    w7_new = load_new_w7_variables()
    final_df = assemble_final_dataset(household, longi, cov_w6, w7_new)
    imputed_frames = load_cached_mice_imputations(final_df)
    imputed_scores = [
        build_childhood_scores_from_imputed(df_imp) for df_imp in imputed_frames
    ]

    summary_rows = []
    coefficient_tables = []
    for spec in SPECS:
        print(f"Fitting {spec.label}", flush=True)
        pooled, c_index, n_intervals, n_people, n_events, _ = _fit_one_spec(
            imputed_frames, imputed_scores, spec
        )
        summary_rows.append(
            _summary_row(spec, pooled, c_index, n_intervals, n_people, n_events)
        )
        coefficient_tables.append(
            _coefficient_rows(spec, pooled, c_index, n_intervals, n_people, n_events)
        )

    summary = pd.DataFrame(summary_rows)
    all_coefs = pd.concat(coefficient_tables, ignore_index=True)
    summary.to_csv(SUMMARY_PATH, index=False)
    all_coefs.to_csv(ALL_COEFS_PATH, index=False)

    print("\nSummary")
    print(summary.to_string(index=False))
    print(f"\nWrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
