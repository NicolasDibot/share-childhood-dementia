"""Complete article analyses omitted from the clean4 + wave-phase package.

This script estimates:
- Model 1: demographics + childhood factors, MICE pooled;
- Model 1b: the same model on the full-model complete-case sample;
- Model 2b: the fully adjusted complete-case model;
- Model 3b: the fully adjusted MICE model on attained-age time;
- Model 4b: the fully adjusted complete-case model on attained-age time.

Every model uses the clean four-item childhood financial-strain score,
0-10 books as the deprived-cultural-context indicator, and wave-phase fixed
effects. Coefficients retain their natural units: age per year, binary
exposures as exposed versus unexposed, and PCA scores per SD.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import article_clean4_lancet_outputs as article_outputs  # noqa: E402
import books_ord_binarized_full_model as books_model  # noqa: E402
import finance_clean_sensitivity as finance_clean  # noqa: E402
from attained_age import add_age_band_dummies, split_followup_on_age_bands  # noqa: E402
from merge_w7_dem_longi import (  # noqa: E402
    ROOT_DIR,
    _ensure_books_ord,
    build_childhood_scores,
    build_childhood_scores_from_imputed,
    build_mice_input_frame_person,
    drop_event_separation_columns,
    pool_glm_results,
    prepare_childhood_dataframe,
    recode_wave7_variables,
    remove_zero_variance_columns,
)
from weighted_paf_livingston import load_cached_mice_imputations  # noqa: E402

OUT_DIR = ROOT_DIR / "outputs" / "article_clean4_lancet"
MODEL1_PATH = OUT_DIR / "model1_clean4_phase_coefficients.csv"
SENSITIVITY_PATH = OUT_DIR / "sensitivity_clean4_phase_coefficients.csv"
SENSITIVITY_STATS_PATH = OUT_DIR / "sensitivity_clean4_phase_stats.csv"
PRIMARY_SPEC = finance_clean.FINANCE_SPECS[0]

CHILDHOOD_TERMS = [
    "annees_educ_ge9",
    "score_logement_enf_z",
    "score_sante_enf_z",
    "score_finance_enf_z",
    "score_violences_enf_z",
    "books_0_10_vs_more",
    "parental_discrimination_any",
]

ARTICLE_TERMS = [
    "age_w6_c",
    "ragender_1",
    "phactiv_w6",
    "inactif_social_w6",
    "hypertension_w6",
    "hypercholesterolemie",
    "diabete_w6",
    "bonne_audition_w6",
    "depression_w6",
    "obese_w6",
    "drinking_w6",
    "tabagisme_w6_1",
    *CHILDHOOD_TERMS,
]


def _clean_imputed_scores(imputed_frames: Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
    scores = []
    for frame in imputed_frames:
        current = build_childhood_scores_from_imputed(frame)
        scores.append(
            finance_clean._replace_finance_score(current, frame, PRIMARY_SPEC)
        )
    return scores


def _clean_complete_case_scores(
    final_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build raw complete-case scores and replace finance by the clean score."""
    raw_frame = recode_wave7_variables(final_df.copy())
    raw_frame = _ensure_books_ord(raw_frame)
    childhood = prepare_childhood_dataframe(final_df)
    scores = build_childhood_scores(childhood, final_df, source_df=childhood)

    person = build_mice_input_frame_person(final_df)
    clean_finance = finance_clean._compute_clean_finance_scores(person, PRIMARY_SPEC)
    finance_by_id = pd.DataFrame(
        {
            "mergeid": person["mergeid"].astype(str),
            "score_finance_enf": clean_finance["score_finance_enf"],
            "score_finance_enf_z": clean_finance["score_finance_enf_z"],
        }
    ).drop_duplicates("mergeid")
    raw_lookup = finance_by_id.set_index("mergeid")
    score_ids = scores["mergeid"].astype(str)
    for column in ["score_finance_enf", "score_finance_enf_z"]:
        scores[column] = score_ids.map(raw_lookup[column])
    scores.index = raw_frame.index
    return raw_frame, scores


def _prepare_design(
    frame: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    include_adults: bool,
    attained_age_time: bool,
    reference_age_mean: float | None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, float]:
    prepared, age_mean = finance_clean._prepare_main_frame(
        frame, scores, reference_age_mean
    )
    if attained_age_time:
        prepared = split_followup_on_age_bands(prepared)
        prepared = add_age_band_dummies(prepared)

    meta = prepared[
        [
            column
            for column in [
                "mergeid",
                "country_t0",
                "phase_t0",
                "event_01",
                "duration_months",
                "age_w6",
                "attained_age_band",
            ]
            if column in prepared.columns
        ]
    ].copy()

    dummy_sources = ["country_t0", "phase_t0", "ragender"]
    if include_adults:
        dummy_sources.append("tabagisme_w6")
    prepared = pd.get_dummies(
        prepared,
        columns=[column for column in dummy_sources if column in prepared.columns],
        drop_first=True,
        dtype=float,
    )

    covariates = [
        "annees_educ_ge9",
        "parental_discrimination_any",
        "books_0_10_vs_more",
    ]
    if not attained_age_time:
        covariates.insert(0, "age_w6_c")
    if include_adults:
        covariates.extend(books_model.VARS_COMORB)

    dummy_prefixes = ["country_t0_", "phase_t0_", "ragender_"]
    if include_adults:
        dummy_prefixes.append("tabagisme_w6_")
    dummy_columns = [
        column
        for column in prepared.columns
        if column.startswith(tuple(dummy_prefixes))
    ]
    if attained_age_time:
        dummy_columns.extend(
            sorted(
                column
                for column in prepared.columns
                if column.startswith("attained_age_band_")
            )
        )

    x_columns = [
        column
        for column in [
            *covariates,
            *dummy_columns,
            *books_model.SCORE_COLS,
        ]
        if column in prepared.columns
    ]
    x_columns = list(dict.fromkeys(x_columns))
    x_raw = prepared[x_columns].apply(pd.to_numeric, errors="coerce").astype(float)
    x_raw = x_raw.drop(
        columns=[column for column in x_raw.columns if x_raw[column].isna().all()],
        errors="ignore",
    )
    y = pd.to_numeric(prepared["event_01"], errors="coerce").astype(float)
    offset = np.log(
        pd.to_numeric(prepared["duration_months"], errors="coerce").clip(lower=1e-6)
    )
    return x_raw, y, offset, meta, age_mean


def _fit_cluster(
    x: pd.DataFrame,
    y: pd.Series,
    offset: pd.Series,
    groups: pd.Series,
    *,
    poisson: bool,
):
    family = (
        sm.families.Poisson()
        if poisson
        else sm.families.Binomial(link=sm.families.links.cloglog())
    )
    model = sm.GLM(y, x, family=family, offset=offset)
    try:
        return model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    except Exception:
        return model.fit()


def _drop_unobserved_dummy_references(
    x: pd.DataFrame,
    prefixes: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Restore an observed reference when filtering removes the original one."""
    dropped = []
    for prefix in prefixes:
        columns = sorted(column for column in x.columns if column.startswith(prefix))
        if columns and np.allclose(x[columns].sum(axis=1).to_numpy(), 1.0):
            dropped.append(columns[0])
    return x.drop(columns=dropped, errors="ignore"), dropped


def _fit_model(
    frames: Sequence[pd.DataFrame],
    score_frames: Sequence[pd.DataFrame],
    *,
    label: str,
    include_adults: bool,
    attained_age_time: bool = False,
    source_index: pd.Index | None = None,
) -> tuple[pd.DataFrame, dict[str, object], pd.Index]:
    results = []
    c_indices = []
    reference_columns: list[str] | None = None
    reference_index: pd.Index | None = None
    reference_age_mean = None
    reference_y: pd.Series | None = None
    reference_meta: pd.DataFrame | None = None

    for position, (frame, scores) in enumerate(zip(frames, score_frames, strict=True)):
        working_frame = frame
        working_scores = scores
        if source_index is not None and not attained_age_time:
            working_frame = frame.loc[source_index].copy()
            working_scores = scores.loc[source_index].copy()
        elif source_index is not None:
            working_frame = frame.loc[source_index].copy()
            working_scores = scores.loc[source_index].copy()

        x_raw, y, offset, meta, reference_age_mean = _prepare_design(
            working_frame,
            working_scores,
            include_adults=include_adults,
            attained_age_time=attained_age_time,
            reference_age_mean=reference_age_mean,
        )

        if position == 0:
            x = sm.add_constant(x_raw, has_constant="add").astype(float)
            finite = (
                np.isfinite(y.to_numpy())
                & np.isfinite(offset.to_numpy())
                & np.all(np.isfinite(x.to_numpy()), axis=1)
            )
            x = x.loc[finite]
            y = y.loc[finite].astype(int)
            offset = offset.loc[finite]
            meta = meta.loc[x.index]
            x_raw = x_raw.loc[x.index]

            x, dropped_zero = remove_zero_variance_columns(x)
            if dropped_zero:
                x_raw = x_raw.drop(columns=dropped_zero, errors="ignore")

            x, dropped_reference = _drop_unobserved_dummy_references(
                x,
                ["country_t0_", "phase_t0_", "ragender_", "tabagisme_w6_"],
            )
            if dropped_reference:
                x_raw = x_raw.drop(columns=dropped_reference, errors="ignore")

            x, dropped_separation = drop_event_separation_columns(
                x,
                y,
                reference=x_raw,
            )
            if dropped_zero or dropped_separation:
                x_raw = x_raw.drop(
                    columns=[*dropped_zero, *dropped_separation],
                    errors="ignore",
                )

            reference_columns = x.columns.tolist()
            reference_index = x.index
            reference_y = y.copy()
            reference_meta = meta.copy()
        else:
            if reference_columns is None or reference_index is None:
                raise RuntimeError(f"{label}: missing reference design")
            feature_columns = [
                column for column in reference_columns if column != "const"
            ]
            x_raw = x_raw.reindex(columns=feature_columns, fill_value=0).loc[
                reference_index
            ]
            y = y.loc[reference_index].astype(int)
            offset = offset.loc[reference_index]
            meta = meta.loc[reference_index]
            x = sm.add_constant(x_raw, has_constant="add").astype(float)
            x = x.reindex(columns=reference_columns, fill_value=0)

        result = _fit_cluster(
            x,
            y,
            offset,
            meta["mergeid"],
            poisson=attained_age_time,
        )
        results.append(result)
        try:
            c_indices.append(float(roc_auc_score(y, result.predict(x, offset=offset))))
        except Exception:
            c_indices.append(math.nan)

    if reference_y is None or reference_meta is None or reference_index is None:
        raise RuntimeError(f"{label}: no fitted model")

    pooled = pool_glm_results(results)
    rows = []
    for variable in pooled.params.index:
        beta = float(pooled.params.loc[variable])
        standard_error = float(pooled.bse.loc[variable])
        p_value = (
            float(2 * norm.sf(abs(beta / standard_error)))
            if np.isfinite(standard_error) and standard_error > 0
            else math.nan
        )
        rows.append(
            {
                "model": label,
                "variable": variable,
                "beta": beta,
                "hr": float(np.exp(beta)),
                "ci_low": float(np.exp(beta - 1.96 * standard_error)),
                "ci_high": float(np.exp(beta + 1.96 * standard_error)),
                "p_value": p_value,
            }
        )

    stats = {
        "model": label,
        "m": len(results) if len(results) > 1 else 0,
        "n_intervals": int(reference_y.shape[0]),
        "n_individuals": int(reference_meta["mergeid"].nunique()),
        "n_events": int(reference_y.sum()),
        "c_index": float(np.nanmean(c_indices)),
        "attained_age_time": attained_age_time,
        "includes_wave_phase": True,
        "finance_score": "clean4",
    }
    return pd.DataFrame(rows), stats, reference_index


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final_df = article_outputs.load_final_dataset()
    imputed_frames = load_cached_mice_imputations(final_df)
    imputed_scores = _clean_imputed_scores(imputed_frames)

    model1, model1_stats, _ = _fit_model(
        imputed_frames,
        imputed_scores,
        label="Model 1",
        include_adults=False,
    )
    model1.to_csv(MODEL1_PATH, index=False)

    raw_frame, raw_scores = _clean_complete_case_scores(final_df)
    model2b, model2b_stats, complete_case_index = _fit_model(
        [raw_frame],
        [raw_scores],
        label="Model 2b",
        include_adults=True,
    )
    model1b, model1b_stats, _ = _fit_model(
        [raw_frame],
        [raw_scores],
        label="Model 1b",
        include_adults=False,
        source_index=complete_case_index,
    )
    model3b, model3b_stats, _ = _fit_model(
        imputed_frames,
        imputed_scores,
        label="Model 3b",
        include_adults=True,
        attained_age_time=True,
    )
    model4b, model4b_stats, _ = _fit_model(
        [raw_frame],
        [raw_scores],
        label="Model 4b",
        include_adults=True,
        attained_age_time=True,
        source_index=complete_case_index,
    )

    sensitivity = pd.concat(
        [model1b, model2b, model3b, model4b],
        ignore_index=True,
    )
    sensitivity.to_csv(SENSITIVITY_PATH, index=False)
    stats = pd.DataFrame(
        [
            model1_stats,
            model1b_stats,
            model2b_stats,
            model3b_stats,
            model4b_stats,
        ]
    )
    stats.to_csv(SENSITIVITY_STATS_PATH, index=False)

    print(f"Wrote {MODEL1_PATH}")
    print(f"Wrote {SENSITIVITY_PATH}")
    print(f"Wrote {SENSITIVITY_STATS_PATH}")
    print("\nModel statistics")
    print(stats.to_string(index=False))
    print("\nArticle coefficients")
    display = pd.concat([model1, sensitivity], ignore_index=True)
    display = display.loc[display["variable"].isin(ARTICLE_TERMS)]
    print(
        display[["model", "variable", "hr", "ci_low", "ci_high", "p_value"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
