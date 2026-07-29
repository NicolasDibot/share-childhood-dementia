"""Primary clean financial-strain analysis and 3-item sensitivity analysis.

The primary score uses four substantive items. Missing, refusal, don't-know,
and non-substantive father-status categories are treated as missing. The
secondary specification removes the father-employment item.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import books_ord_binarized_full_model as books_model  # noqa: E402
from merge_w7_dem_longi import (  # noqa: E402
    ROOT_DIR,
    _add_parental_discrimination_any,
    _apply_direction_inversions,
    assemble_final_dataset,
    compute_scores,
    drop_event_separation_columns,
    pool_glm_results,
    remove_zero_variance_columns,
)
from paf_share_rr_w7_target import (  # noqa: E402
    _format_factor_table,
    _observed_share_map,
    apply_frozen_childhood_score_models,
    build_w7_target_raw_frame,
    derive_frozen_childhood_score_models,
)
from weighted_paf_livingston import (  # noqa: E402
    FACTOR_LABELS,
    GROUP_MAP,
    W7_WEIGHT_COL,
    _select_entry_row_per_person,
    _weighted_mean,
    build_person_level_binary_frames,
    compute_fixed_thresholds,
    compute_internal_standardized_rrs,
    fit_binary_livingston_model,
    load_cached_mice_imputations,
    prepare_livingston_base_frame,
    run_tetrachoric_communality,
)

OUT_DIR = ROOT_DIR / "outputs" / "finance_clean_sensitivity"
SIGNIFICANT_EXPOSURES = [
    "phactiv_w6",
    "inactif_social_w6",
    "diabete_w6",
    "bonne_audition_w6",
    "depression_w6",
    "obese_w6",
    "tabagisme_w6",
    "annees_educ_ge9",
    "score_logement_enf_wq",
    "score_sante_enf_wq",
    "score_finance_enf_wq",
    "score_violences_enf_wq",
    "books_ord_c_wq",
]


@dataclass(frozen=True)
class FinanceSpec:
    name: str
    label: str
    include_cc736_yes: bool


FINANCE_SPECS = [
    FinanceSpec(
        name="clean4",
        label="Clean financial strain, 4 items incl father had no job yes/no",
        include_cc736_yes=True,
    ),
    FinanceSpec(
        name="clean3",
        label="Clean financial strain, 3 direct financial items only",
        include_cc736_yes=False,
    ),
]


def _ensure_childhood_score_inputs(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if (
        "sl_cs003_" in out.columns
        and "sl_cs002_" in out.columns
        and "surpeuplement" not in out.columns
    ):
        num = pd.to_numeric(out["sl_cs003_"], errors="coerce")
        den = pd.to_numeric(out["sl_cs002_"], errors="coerce")
        out["surpeuplement"] = (num / den).replace([np.inf, -np.inf], np.nan)
    return out


def _add_clean_finance_inputs(
    df: pd.DataFrame, include_cc736_yes: bool
) -> pd.DataFrame:
    out = df.copy()

    def _clean_yes_no(prefix: str) -> pd.Series:
        if prefix in out.columns:
            return pd.to_numeric(out[prefix], errors="coerce")
        yes = pd.to_numeric(
            out.get(f"{prefix}_Yes", pd.Series(np.nan, index=out.index)),
            errors="coerce",
        )
        no = pd.to_numeric(
            out.get(f"{prefix}_No", pd.Series(np.nan, index=out.index)),
            errors="coerce",
        )
        clean = pd.Series(np.nan, index=out.index, dtype=float)
        clean.loc[no == 1] = 0.0
        clean.loc[yes == 1] = 1.0
        missing_cols = [
            col
            for col in out.columns
            if col.startswith(f"{prefix}_")
            and any(marker in col for marker in ("Missing", "Refusal", "Don't know"))
        ]
        if missing_cols:
            missing = (
                out[missing_cols]
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0)
                .sum(axis=1)
                > 0
            )
            clean.loc[missing] = np.nan
        return clean

    if "cc733_" in out.columns:
        out["finance_cc733"] = pd.to_numeric(out["cc733_"], errors="coerce")
    if "cc734_" in out.columns or any(col.startswith("cc734__") for col in out.columns):
        out["finance_cc734_move"] = _clean_yes_no("cc734_")
    if "cc735_" in out.columns or any(col.startswith("cc735__") for col in out.columns):
        out["finance_cc735_support"] = _clean_yes_no("cc735_")
    if include_cc736_yes and (
        "cc736__1" in out.columns
        or any(col.startswith("cc736__") for col in out.columns)
    ):
        yes_source_exists = "cc736__1" in out.columns
        yes = pd.to_numeric(
            out.get(
                "cc736__1", out.get("cc736__Yes", pd.Series(np.nan, index=out.index))
            ),
            errors="coerce",
        )
        no = pd.to_numeric(
            out.get("cc736__No", pd.Series(np.nan, index=out.index)), errors="coerce"
        )
        never = pd.to_numeric(
            out.get(
                "cc736__Never lived with father/father was not alive (SPONTANEOUS ONLY)",
                pd.Series(0, index=out.index),
            ),
            errors="coerce",
        ).fillna(0)
        missing = pd.to_numeric(
            out.get("cc736__Missing", pd.Series(0, index=out.index)), errors="coerce"
        ).fillna(0)
        refusal = pd.to_numeric(
            out.get("cc736__Refusal", pd.Series(0, index=out.index)), errors="coerce"
        ).fillna(0)
        father_never = pd.to_numeric(
            out.get(
                "cc736__Father never worked/always disabled (SPONTANEOUS ONLY)",
                pd.Series(0, index=out.index),
            ),
            errors="coerce",
        ).fillna(0)
        if yes_source_exists:
            clean = yes.astype(float)
        else:
            clean = pd.Series(np.nan, index=out.index, dtype=float)
            clean.loc[no == 1] = 0.0
            clean.loc[yes == 1] = 1.0
        clean.loc[(never == 1) | (missing == 1)] = np.nan
        clean.loc[(refusal == 1) | (father_never == 1)] = np.nan
        out["finance_cc736_father_no_job"] = clean
    return out


def _compute_clean_finance_scores(df: pd.DataFrame, spec: FinanceSpec) -> pd.DataFrame:
    prepared = _add_clean_finance_inputs(df, spec.include_cc736_yes)
    cols = [
        "finance_cc733",
        "finance_cc734_move",
        "finance_cc735_support",
    ]
    if spec.include_cc736_yes:
        cols.append("finance_cc736_father_no_job")
    scores = compute_scores(
        prepared,
        {
            "score_finance_enf": {
                "cols": cols,
                "min_nonmissing": 2,
                "anchor": "finance_cc733",
            }
        },
    )
    return scores[["score_finance_enf", "score_finance_enf_z"]]


def _replace_finance_score(
    scores: pd.DataFrame, df_imp: pd.DataFrame, spec: FinanceSpec
) -> pd.DataFrame:
    out = scores.copy()
    clean = _compute_clean_finance_scores(df_imp, spec)
    for col in clean.columns:
        out[col] = clean[col]
    if "mergeid" in scores.columns and "mergeid" not in out.columns:
        out["mergeid"] = scores["mergeid"]
    return out


def _prepare_main_frame(
    df_imp: pd.DataFrame,
    scores: pd.DataFrame,
    ref_age_mean: float | None,
) -> tuple[pd.DataFrame, float]:
    df = df_imp.copy()
    available_scores = [col for col in books_model.SCORE_COLS if col in scores.columns]
    if available_scores:
        df = df.join(scores[available_scores])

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
    df["books_0_10_vs_more"] = np.where(
        books.notna(), books.eq(1).astype(float), np.nan
    )
    return df, age_mean


def fit_main_model(
    imputed_frames: Sequence[pd.DataFrame],
    score_frames: Sequence[pd.DataFrame],
    *,
    include_phase: bool,
) -> tuple[pd.DataFrame, float, int, int, int]:
    pooled_results = []
    c_indices = []
    ref_cols = None
    ref_index = None
    y_ref = None
    meta_ref = None
    ref_age_mean = None

    covariates = [
        "age_w6_c",
        "annees_educ_ge9",
        "parental_discrimination_any",
        "books_0_10_vs_more",
        *books_model.VARS_COMORB,
    ]
    dummy_vars = ["country_t0", "ragender", "tabagisme_w6"]
    dummy_prefixes = ["country_t0_", "ragender_", "tabagisme_w6_"]
    if include_phase:
        dummy_vars.insert(1, "phase_t0")
        dummy_prefixes.insert(1, "phase_t0_")

    for idx, (df_imp, scores) in enumerate(
        zip(imputed_frames, score_frames, strict=True)
    ):
        df, ref_age_mean = _prepare_main_frame(df_imp, scores, ref_age_mean)
        meta_cols = ["mergeid", "country_t0", "phase_t0", "event_01", "duration_months"]
        meta = df[[col for col in meta_cols if col in df.columns]].copy()
        df = pd.get_dummies(
            df,
            columns=[col for col in dummy_vars if col in df.columns],
            drop_first=True,
        )

        y = pd.to_numeric(df["event_01"], errors="coerce").astype(float)
        offset = np.log(
            pd.to_numeric(df["duration_months"], errors="coerce").clip(lower=1e-6)
        )
        drop_cols = {
            col for col in df.columns if col.startswith(("cc734_", "cc735_", "cc736_"))
        }
        drop_cols |= books_model.CHILD_ITEMS_DROP
        dummy_cols = [
            col for col in df.columns if col.startswith(tuple(dummy_prefixes))
        ]
        x_cols = [
            col
            for col in [*covariates, *dummy_cols, *books_model.SCORE_COLS]
            if col in df.columns and col not in drop_cols
        ]
        x_raw = df[x_cols].apply(pd.to_numeric, errors="coerce")
        x_raw = x_raw.drop(
            columns=[col for col in x_raw.columns if x_raw[col].isna().all()],
            errors="ignore",
        )

        if idx == 0:
            x = sm.add_constant(x_raw, has_constant="add").astype(float)
            mask = (
                np.isfinite(y)
                & np.isfinite(offset)
                & np.all(np.isfinite(x.values), axis=1)
            )
            x = x.loc[mask]
            y = y.loc[mask].astype(int)
            offset = offset.loc[mask]
            meta = meta.loc[x.index]
            x, dropped_zero = remove_zero_variance_columns(x)
            x, dropped_sep = drop_event_separation_columns(x, y)
            dropped = [*dropped_zero, *dropped_sep]
            if dropped:
                x = x.drop(columns=dropped, errors="ignore")
            ref_cols = x.columns.tolist()
            ref_index = x.index
            y_ref = y.copy()
            meta_ref = meta.copy()
        else:
            if ref_cols is None or ref_index is None:
                raise RuntimeError("Reference design matrix missing.")
            x = sm.add_constant(x_raw, has_constant="add").astype(float)
            x = x.reindex(columns=ref_cols, fill_value=0).loc[ref_index]
            y = y.loc[ref_index].astype(int)
            offset = offset.loc[ref_index]
            meta = meta.loc[ref_index]

        res, _, _, _ = books_model._fit_cluster(x, y, offset, meta["mergeid"])
        pooled_results.append(res)
        try:
            c_indices.append(float(roc_auc_score(y, res.predict(x, offset=offset))))
        except Exception:
            c_indices.append(math.nan)

    if y_ref is None or meta_ref is None:
        raise RuntimeError("No fitted main model.")
    pooled = pool_glm_results(pooled_results)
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
                "variable": variable,
                "beta": beta,
                "hr": float(np.exp(beta)),
                "ci_low": float(np.exp(beta - 1.96 * se)),
                "ci_high": float(np.exp(beta + 1.96 * se)),
                "p_value": p_value,
            }
        )
    return (
        pd.DataFrame(rows),
        float(np.nanmean(c_indices)),
        int(y_ref.shape[0]),
        int(meta_ref["mergeid"].nunique()),
        int(y_ref.sum()),
    )


def _derive_score_models(
    reference_frames: list[pd.DataFrame], spec: FinanceSpec
) -> dict[str, dict[str, object]]:
    prepared = []
    for frame in reference_frames:
        prepared.append(_add_clean_finance_inputs(frame, spec.include_cc736_yes))
    models = derive_frozen_childhood_score_models(prepared)
    finance_cols = [
        "finance_cc733",
        "finance_cc734_move",
        "finance_cc735_support",
    ]
    if spec.include_cc736_yes:
        finance_cols.append("finance_cc736_father_no_job")
    stacked = pd.concat(
        [
            frame.reindex(columns=finance_cols).apply(
                lambda s: pd.to_numeric(s, errors="coerce")
            )
            for frame in prepared
        ],
        axis=0,
        ignore_index=True,
    )
    tmp_scores = compute_scores(
        stacked,
        {
            "score_finance_enf": {
                "cols": finance_cols,
                "min_nonmissing": 2,
                "anchor": "finance_cc733",
            }
        },
    )
    # Reconstruct a frozen PCA model by reusing the existing implementation on a
    # frame where only clean finance columns can be selected.
    from sklearn.decomposition import PCA

    means = stacked.mean(axis=0, skipna=True)
    stds = stacked.std(axis=0, ddof=0)
    keep_cols = [
        col for col in finance_cols if pd.notna(stds[col]) and float(stds[col]) > 0
    ]
    x = stacked[keep_cols]
    means = means.loc[keep_cols]
    stds = stds.loc[keep_cols]
    z = ((x - means) / stds).replace([np.inf, -np.inf], np.nan)
    complete = z.dropna()
    loadings = PCA(n_components=1, random_state=0).fit(complete).components_[0]
    raw = pd.Series(z.fillna(0.0).to_numpy() @ loadings, index=z.index, dtype=float)
    valid_counts = x.notna().sum(axis=1)
    raw.loc[valid_counts < 2] = np.nan
    anchor = pd.to_numeric(stacked["finance_cc733"], errors="coerce")
    mask = anchor.notna() & raw.notna()
    if (
        mask.sum() >= 2
        and anchor.loc[mask].nunique() > 1
        and raw.loc[mask].nunique() > 1
    ):
        corr = raw.loc[mask].corr(anchor.loc[mask])
        if pd.notna(corr) and corr < 0:
            loadings = -loadings
            raw = -raw
    models["score_finance_enf"] = {
        "cols": keep_cols,
        "means": means.to_dict(),
        "stds": stds.to_dict(),
        "loadings": loadings.tolist(),
        "min_nonmissing": 2,
    }
    # Keep a quick sanity check available in the model metadata.
    models["score_finance_enf"]["reference_missing"] = int(
        tmp_scores["score_finance_enf"].isna().sum()
    )
    return models


def _weighted_prevalence(frames: list[pd.DataFrame], var: str) -> float:
    values = []
    for frame in frames:
        weights = frame["__weight"] if "__weight" in frame.columns else None
        prev = _weighted_mean(pd.to_numeric(frame[var], errors="coerce"), weights)
        if np.isfinite(prev):
            values.append(float(prev))
    return float(np.mean(values)) if values else math.nan


def _factor_table(
    person_frames: list[pd.DataFrame],
    rr_map: Mapping[str, float],
    observed_share: Mapping[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comm = run_tetrachoric_communality(person_frames)
    comm_mean = (
        comm.groupby("variable")["communality"]
        .mean()
        .reindex(SIGNIFICANT_EXPOSURES)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    rows = []
    for var in SIGNIFICANT_EXPOSURES:
        rr = float(rr_map.get(var, math.nan))
        prevalence = _weighted_prevalence(person_frames, var)
        raw_paf = prevalence * (rr - 1.0) / (1.0 + prevalence * (rr - 1.0))
        communality = float(comm_mean.loc[var])
        adjusted = raw_paf * (1.0 - communality)
        rows.append(
            {
                "variable": var,
                "factor": FACTOR_LABELS[var],
                "group": GROUP_MAP[var],
                "observed_share": float(observed_share.get(var, math.nan)),
                "prevalence": prevalence,
                "estimate_used": rr,
                "mean_communality": communality,
                "raw_paf": raw_paf,
                "weighted_paf": adjusted,
                "signed_weighted_paf_percent": adjusted * 100.0,
            }
        )

    factor_df = pd.DataFrame(rows)
    group_df = (
        factor_df.groupby("group", as_index=False)[["raw_paf", "weighted_paf"]]
        .sum()
        .rename(columns={"weighted_paf": "signed_weighted_paf"})
    )
    group_df["signed_weighted_paf_percent"] = group_df["signed_weighted_paf"] * 100.0
    combined = pd.DataFrame(
        {
            "group": ["Combined life-course attributable total"],
            "raw_paf": [float(factor_df["raw_paf"].sum())],
            "signed_weighted_paf": [float(factor_df["weighted_paf"].sum())],
        }
    )
    combined["signed_weighted_paf_percent"] = combined["signed_weighted_paf"] * 100.0
    group_df = pd.concat([group_df, combined], ignore_index=True)
    return _format_factor_table(factor_df), group_df


def compute_overall_paf(
    imputed_list: Sequence[pd.DataFrame],
    spec: FinanceSpec,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | Mapping[str, float]]]:
    frozen_reference_frames = [
        _ensure_childhood_score_inputs(_select_entry_row_per_person(df_imp))
        for df_imp in imputed_list
    ]
    score_models = _derive_score_models(frozen_reference_frames, spec)

    prepared_imputed_frames = []
    base_frames = []
    ref_age_mean = None
    for df_imp in imputed_list:
        df_raw = _add_clean_finance_inputs(
            _ensure_childhood_score_inputs(df_imp), spec.include_cc736_yes
        )
        frozen_scores = apply_frozen_childhood_score_models(df_raw, score_models)
        for col in frozen_scores.columns:
            if col != "mergeid":
                df_raw[col] = frozen_scores[col]
        base, ref_age_mean = prepare_livingston_base_frame(
            df_raw, frozen_scores, ref_age_mean=ref_age_mean
        )
        prepared_imputed_frames.append(base)
        base_frames.append(_select_entry_row_per_person(base))
    thresholds = compute_fixed_thresholds(base_frames)

    _, _, _, _, fit_payloads = fit_binary_livingston_model(
        prepared_imputed_frames,
        thresholds,
        sex_value=None,
        prepared_frames=prepared_imputed_frames,
    )
    rr_map = compute_internal_standardized_rrs(fit_payloads, SIGNIFICANT_EXPOSURES)

    w7_raw = build_w7_target_raw_frame()
    w7_raw = _add_clean_finance_inputs(
        _ensure_childhood_score_inputs(w7_raw), spec.include_cc736_yes
    )
    target_scores = apply_frozen_childhood_score_models(w7_raw, score_models)
    for col in target_scores.columns:
        if col != "mergeid":
            w7_raw[col] = target_scores[col]
    w7_target, _ = prepare_livingston_base_frame(w7_raw, target_scores)

    person_frames = build_person_level_binary_frames(
        [w7_target],
        thresholds,
        weight_col=W7_WEIGHT_COL,
        drop_incomplete=False,
    )
    person_frames = [
        frame[
            [
                col
                for col in [".imp", "mergeid", "__weight", *SIGNIFICANT_EXPOSURES]
                if col in frame.columns
            ]
        ].copy()
        for frame in person_frames
    ]
    observed_share = _observed_share_map(person_frames[0])
    return (*_factor_table(person_frames, rr_map, observed_share), thresholds)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    household = books_model.load_wave7_household_data()
    longi = books_model.load_person_period_data()
    cov_w6 = books_model.load_w6_covariates()
    w7_new = books_model.load_new_w7_variables()
    final_df = assemble_final_dataset(household, longi, cov_w6, w7_new)
    imputed_list = load_cached_mice_imputations(final_df)
    base_scores = [
        books_model.build_childhood_scores_from_imputed(df_imp)
        for df_imp in imputed_list
    ]

    all_model_tables = []
    summaries = []

    for spec in FINANCE_SPECS:
        clean_scores = [
            _replace_finance_score(scores, df_imp, spec)
            for scores, df_imp in zip(base_scores, imputed_list, strict=True)
        ]

        main_table, c_index, n_intervals, n_people, n_events = fit_main_model(
            imputed_list,
            clean_scores,
            include_phase=True,
        )
        main_table.insert(0, "finance_spec", spec.name)
        main_table.insert(1, "finance_label", spec.label)
        main_table["c_index"] = c_index
        main_table["n_intervals"] = n_intervals
        main_table["n_individuals"] = n_people
        main_table["n_events"] = n_events
        all_model_tables.append(main_table)

        factor_table, group_df, thresholds = compute_overall_paf(imputed_list, spec)
        factor_table.insert(0, "finance_spec", spec.name)
        group_df.insert(0, "finance_spec", spec.name)
        factor_table.to_csv(OUT_DIR / f"paf_overall_{spec.name}.csv", index=False)
        group_df.to_csv(OUT_DIR / f"paf_overall_{spec.name}_groups.csv", index=False)

        finance_row = factor_table.loc[
            factor_table["Factor"].eq("Childhood financial strain (worst quartile)")
        ].iloc[0]
        summaries.append(
            {
                "finance_spec": spec.name,
                "finance_label": spec.label,
                "main_hr_finance": float(
                    main_table.loc[
                        main_table["variable"].eq("score_finance_enf_z"), "hr"
                    ].iloc[0]
                ),
                "main_p_finance": float(
                    main_table.loc[
                        main_table["variable"].eq("score_finance_enf_z"), "p_value"
                    ].iloc[0]
                ),
                "main_hr_books_0_10": float(
                    main_table.loc[
                        main_table["variable"].eq("books_0_10_vs_more"), "hr"
                    ].iloc[0]
                ),
                "c_index": c_index,
                "threshold_raw_quantile": thresholds["score_finance_enf"][
                    "raw_quantile"
                ]
                if isinstance(thresholds["score_finance_enf"], Mapping)
                else thresholds["score_finance_enf"],
                "paf_finance_clean": float(finance_row["Weighted PAF (%)"]),
                "rr_finance_clean": float(finance_row["Longitudinal adjusted RR"]),
                "weighted_prevalence_clean": float(finance_row["Weighted prevalence"]),
                "communality_clean": float(finance_row["Weighted communality"]),
                "early_life_paf_clean": float(
                    group_df.loc[
                        group_df["group"].eq("Early life"),
                        "signed_weighted_paf_percent",
                    ].iloc[0]
                ),
                "total_paf_clean": float(
                    group_df.loc[
                        group_df["group"].eq("Combined life-course attributable total"),
                        "signed_weighted_paf_percent",
                    ].iloc[0]
                ),
            }
        )

    all_models = pd.concat(all_model_tables, ignore_index=True)
    summary = pd.DataFrame(summaries)

    all_models.to_csv(
        OUT_DIR / "main_model_clean_finance_coefficients.csv", index=False
    )
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    print("Financial-strain analysis summary")
    print(summary.to_string(index=False))
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
