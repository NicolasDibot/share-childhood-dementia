"""
Country and country-group weighted PAFs using the analytic sample with W7 weights.

This avoids the incomplete adult-factor coverage of the pure Wave 7 target
population. Exposures are taken from the multiply imputed analytic data, one
entry row per participant is used for prevalence/communality, and W7 calibrated
personal weights are used where available.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from merge_w7_dem_longi import (  # noqa: E402
    SUBSETS,
    _add_parental_discrimination_any,
    _fit_glm_cluster,
    drop_event_separation_columns,
    pool_glm_results,
    remove_zero_variance_columns,
)
from weighted_paf_livingston import (  # noqa: E402
    ROOT_DIR,
    W7_WEIGHT_COL,
    _country_dummies,
    _select_entry_row_per_person,
    _weighted_mean,
    add_livingston_binary_exposures,
    assemble_final_dataset,
    attach_personal_weights,
    build_childhood_scores_from_imputed,
    compute_fixed_thresholds,
    compute_internal_standardized_rrs,
    load_cached_mice_imputations,
    load_new_w7_variables,
    load_person_period_data,
    load_w6_covariates,
    load_w7_personal_weights,
    load_wave7_household_data,
    prepare_livingston_base_frame,
    run_tetrachoric_communality,
)

ANALYTIC_COUNTRIES = [
    "Austria",
    "Belgium",
    "Croatia",
    "Czech Republic",
    "Denmark",
    "Estonia",
    "France",
    "Germany",
    "Greece",
    "Israel",
    "Italy",
    "Luxembourg",
    "Poland",
    "Portugal",
    "Slovenia",
    "Spain",
    "Sweden",
    "Switzerland",
]

COUNTRY_GROUP_LABELS = {
    "subset_France": "France",
    "subset_Nord": "Nord",
    "subset_Est": "Est",
    "subset_Ouest": "Ouest",
    "subset_Sud": "Sud",
}

ADULT_INTEREST = [
    "phactiv_w6",
    "inactif_social_w6",
    "hypertension_w6",
    "hypercholesterolemie",
    "diabete_w6",
    "bonne_audition_w6",
    "depression_w6",
    "obese_w6",
    "tabagisme_w6",
]

EARLY_INTEREST = [
    "annees_educ_ge9",
    "score_logement_enf_wq",
    "score_sante_enf_wq",
    "score_finance_enf_wq",
    "score_violences_enf_wq",
    "books_ord_c_wq",
    "parental_discrimination_any",
]

ALL_INTEREST = ADULT_INTEREST + EARLY_INTEREST

SIGNIFICANT_ONLY = [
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

FACTOR_LABELS = {
    "phactiv_w6": "Physical inactivity",
    "inactif_social_w6": "Social inactivity",
    "hypertension_w6": "Hypertension",
    "hypercholesterolemie": "Hypercholesterolemia",
    "diabete_w6": "Diabetes",
    "bonne_audition_w6": "Poor hearing",
    "depression_w6": "Depression",
    "obese_w6": "Obesity",
    "tabagisme_w6": "Current smoking",
    "annees_educ_ge9": "Low education",
    "score_logement_enf_wq": "Childhood housing adversity (worst quartile)",
    "score_sante_enf_wq": "Childhood health adversity (worst quartile)",
    "score_finance_enf_wq": "Childhood financial strain (worst quartile)",
    "score_violences_enf_wq": "Childhood violence (worst quartile)",
    "books_ord_c_wq": "Childhood deprived cultural context",
    "parental_discrimination_any": "Parents discriminated as a child",
}

GROUP_MAP = {var: "Adulthood" for var in ADULT_INTEREST}
GROUP_MAP.update({var: "Early life" for var in EARLY_INTEREST})

FACTOR_ORDER = {var: idx for idx, var in enumerate(ALL_INTEREST)}
SUMMARY_ORDER = {"Adulthood": 0, "Early life": 1, "Total": 2}


def _load_weighted_prepared_frames() -> tuple[
    list[pd.DataFrame], list[pd.DataFrame], dict[str, object]
]:
    household = load_wave7_household_data()
    longi = load_person_period_data()
    cov_w6 = load_w6_covariates()
    w7_new = load_new_w7_variables()
    final_df = assemble_final_dataset(household, longi, cov_w6, w7_new)

    imputed_list = load_cached_mice_imputations(final_df)
    weights = load_w7_personal_weights()
    imputed_list = attach_personal_weights(
        imputed_list, weights, weight_col=W7_WEIGHT_COL
    )

    prepared_frames: list[pd.DataFrame] = []
    entry_frames: list[pd.DataFrame] = []
    ref_age_mean = None
    for df_imp in imputed_list:
        scores = build_childhood_scores_from_imputed(df_imp)
        base, ref_age_mean = prepare_livingston_base_frame(
            df_imp, scores, ref_age_mean=ref_age_mean
        )
        base = _add_parental_discrimination_any(base)
        base = base.loc[base["country_t0"].isin(ANALYTIC_COUNTRIES)].copy()
        prepared_frames.append(base)
        entry_frames.append(_select_entry_row_per_person(base))

    thresholds = compute_fixed_thresholds(entry_frames)
    return prepared_frames, entry_frames, thresholds


def _fit_custom_binary_model(
    prepared_frames: Sequence[pd.DataFrame],
    thresholds: dict[str, object],
    exposure_vars: Sequence[str],
):
    pooled_results = []
    fit_payloads: list[dict[str, object]] = []
    ref_cols: list[str] | None = None
    ref_index: pd.Index | None = None
    cov_note = ""
    country_categories = ANALYTIC_COUNTRIES

    for imp_idx, base in enumerate(prepared_frames, start=1):
        df_comp = add_livingston_binary_exposures(base.copy(), thresholds)
        df_comp = df_comp.loc[df_comp["country_t0"].isin(ANALYTIC_COUNTRIES)].copy()

        country_dummies = _country_dummies(
            df_comp["country_t0"].astype("string"), country_categories
        )
        covariates = ["age_w6_c", "ragender"]
        X_raw = pd.concat(
            [
                df_comp[[*covariates, *exposure_vars]].copy(),
                country_dummies,
            ],
            axis=1,
        ).apply(lambda s: pd.to_numeric(s, errors="coerce"))

        y = pd.to_numeric(df_comp["event_01"], errors="coerce").astype(float)
        offset = np.log(
            pd.to_numeric(df_comp["duration_months"], errors="coerce")
            .fillna(1e-6)
            .clip(lower=1e-6)
        )
        groups = df_comp["mergeid"].astype("string")
        weights = (
            pd.to_numeric(df_comp.get(W7_WEIGHT_COL), errors="coerce")
            if W7_WEIGHT_COL in df_comp.columns
            else None
        )

        if imp_idx == 1:
            X = sm.add_constant(X_raw, has_constant="add").astype(float)
            mask = (
                np.isfinite(y)
                & np.isfinite(offset)
                & np.all(np.isfinite(X.values), axis=1)
            )
            X = X.loc[mask]
            y = y.loc[mask].astype(int)
            offset = offset.loc[mask]
            groups = groups.loc[mask]
            X_raw = X_raw.loc[mask]
            if weights is not None:
                weights = weights.loc[mask]

            X, dropped_zero = remove_zero_variance_columns(X)
            X, dropped_sep = drop_event_separation_columns(X, y, reference=X_raw)
            if dropped_zero or dropped_sep:
                X_raw = X_raw.drop(
                    columns=[*dropped_zero, *dropped_sep], errors="ignore"
                )
            ref_cols = X.columns.tolist()
            ref_index = X.index
        else:
            if ref_cols is None or ref_index is None:
                raise RuntimeError("Reference model design missing.")
            feature_cols = [col for col in ref_cols if col != "const"]
            X_raw = X_raw.reindex(columns=feature_cols, fill_value=0)
            X_raw = X_raw.loc[ref_index]
            y = y.loc[ref_index].astype(int)
            offset = offset.loc[ref_index]
            groups = groups.loc[ref_index]
            if weights is not None:
                weights = weights.loc[ref_index]
            X = (
                sm.add_constant(X_raw, has_constant="add")
                .astype(float)
                .reindex(columns=ref_cols, fill_value=0)
            )

        res, cov_note, _, _ = _fit_glm_cluster(X, y, offset, groups)
        pooled_results.append(res)
        fit_payloads.append(
            {
                "result": res,
                "x_raw": X_raw.copy(),
                "offset": offset.copy(),
                "groups": groups.copy(),
                "weights": None if weights is None else weights.copy(),
            }
        )

    if not pooled_results:
        raise RuntimeError("No model results to pool.")
    pooled = pool_glm_results(pooled_results)
    pooled.cov_note = f"{cov_note} | MICE pooled (m={len(pooled_results)})"
    return pooled, fit_payloads


def _binary_entry_frames(
    entry_frames: Sequence[pd.DataFrame],
    thresholds: dict[str, object],
    exposure_vars: Sequence[str],
    countries: Iterable[str],
) -> list[pd.DataFrame]:
    countries = set(countries)
    out = []
    for imp_idx, frame in enumerate(entry_frames, start=1):
        binary = add_livingston_binary_exposures(frame.copy(), thresholds)
        binary = binary.loc[binary["country_t0"].isin(countries)].copy()
        keep = [".imp", "mergeid", "country_t0", W7_WEIGHT_COL, *exposure_vars]
        keep = [col for col in keep if col in binary.columns]
        binary = binary[keep].copy()
        binary.insert(0, ".imp", imp_idx)
        binary = binary.rename(columns={W7_WEIGHT_COL: "__weight"})
        exposure_only = binary[[col for col in exposure_vars if col in binary.columns]]
        complete = np.all(
            np.isfinite(
                exposure_only.apply(pd.to_numeric, errors="coerce").to_numpy(
                    dtype=float
                )
            ),
            axis=1,
        )
        out.append(binary.loc[complete].copy())
    return out


def _safe_communality(
    frames: Sequence[pd.DataFrame], exposure_vars: Sequence[str]
) -> pd.Series:
    available = [var for var in exposure_vars if var in frames[0].columns]
    informative = []
    for var in available:
        values = pd.concat(
            [pd.to_numeric(frame[var], errors="coerce") for frame in frames],
            ignore_index=True,
        ).dropna()
        if values.nunique() >= 2:
            informative.append(var)

    comm = pd.Series(0.0, index=available, dtype=float)
    if len(informative) < 2:
        return comm.reindex(exposure_vars).fillna(0.0)

    comm_frames = []
    for frame in frames:
        keep = [".imp"]
        if "__weight" in frame.columns:
            keep.append("__weight")
        keep.extend(informative)
        comm_frames.append(frame[keep].copy())
    try:
        comm_long = run_tetrachoric_communality(comm_frames)
        inferred = comm_long.groupby("variable")["communality"].mean().clip(0.0, 1.0)
        common = inferred.index.intersection(comm.index)
        comm.loc[common] = inferred.loc[common]
    except Exception as exc:
        print(f"Communality fallback to zero for one stratum: {exc}")
    return comm.reindex(exposure_vars).fillna(0.0)


def _weighted_prevalence(frames: Sequence[pd.DataFrame], var: str) -> float:
    estimates = []
    for frame in frames:
        weights = frame["__weight"] if "__weight" in frame.columns else None
        prev = _weighted_mean(pd.to_numeric(frame[var], errors="coerce"), weights)
        if np.isfinite(prev):
            estimates.append(float(prev))
    return float(np.mean(estimates)) if estimates else math.nan


def _weight_coverage(frames: Sequence[pd.DataFrame]) -> float:
    estimates = []
    for frame in frames:
        if "__weight" not in frame.columns:
            continue
        weights = pd.to_numeric(frame["__weight"], errors="coerce")
        estimates.append(
            float((weights.notna() & np.isfinite(weights) & (weights > 0)).mean())
        )
    return float(np.mean(estimates)) if estimates else math.nan


def _make_factor_table(
    frames: Sequence[pd.DataFrame],
    exposure_vars: Sequence[str],
    rr_map: dict[str, float],
    stratum_type: str,
    stratum: str,
    countries: Sequence[str],
) -> pd.DataFrame:
    comm = _safe_communality(frames, exposure_vars)
    n_unweighted = int(round(float(np.mean([len(frame) for frame in frames]))))
    weighted_n = float(
        np.mean(
            [
                pd.to_numeric(frame.get("__weight"), errors="coerce").sum()
                for frame in frames
            ]
        )
    )
    weight_coverage = _weight_coverage(frames)

    rows = []
    for var in exposure_vars:
        if var not in frames[0].columns:
            continue
        rr = float(rr_map.get(var, math.nan))
        prevalence = _weighted_prevalence(frames, var)
        raw_paf = (
            prevalence * (rr - 1.0) / (1.0 + prevalence * (rr - 1.0))
            if np.isfinite(prevalence) and np.isfinite(rr)
            else math.nan
        )
        communality = float(comm.loc[var])
        adjusted_paf = (
            raw_paf * (1.0 - communality) if np.isfinite(raw_paf) else math.nan
        )
        observed_share = float(
            np.mean(
                [
                    pd.to_numeric(frame[var], errors="coerce").notna().mean()
                    for frame in frames
                ]
            )
        )
        rows.append(
            {
                "Stratum type": stratum_type,
                "Stratum": stratum,
                "Countries": ", ".join(countries),
                "N unweighted": n_unweighted,
                "Weighted N": weighted_n,
                "Weight coverage": weight_coverage,
                "Variable": var,
                "Factor": FACTOR_LABELS[var],
                "Group": GROUP_MAP[var],
                "Observed share": observed_share,
                "Weighted prevalence": prevalence,
                "Standardized RR": rr,
                "Weighted communality": communality,
                "Raw PAF (%)": raw_paf * 100.0 if np.isfinite(raw_paf) else math.nan,
                "Adjusted weighted PAF (%)": adjusted_paf * 100.0
                if np.isfinite(adjusted_paf)
                else math.nan,
            }
        )
    out = pd.DataFrame(rows)
    out["_order"] = out["Variable"].map(FACTOR_ORDER).fillna(999).astype(int)
    return (
        out.sort_values(["Stratum", "_order"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )


def _make_summary_table(factor_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (stratum_type, stratum, countries), block in factor_df.groupby(
        ["Stratum type", "Stratum", "Countries"],
        sort=False,
    ):
        for group_name, group_df in block.groupby("Group", sort=False):
            rows.append(
                {
                    "Stratum type": stratum_type,
                    "Stratum": stratum,
                    "Countries": countries,
                    "PAF group": group_name,
                    "Raw PAF (%)": float(group_df["Raw PAF (%)"].sum()),
                    "Adjusted weighted PAF (%)": float(
                        group_df["Adjusted weighted PAF (%)"].sum()
                    ),
                }
            )
        rows.append(
            {
                "Stratum type": stratum_type,
                "Stratum": stratum,
                "Countries": countries,
                "PAF group": "Total",
                "Raw PAF (%)": float(block["Raw PAF (%)"].sum()),
                "Adjusted weighted PAF (%)": float(
                    block["Adjusted weighted PAF (%)"].sum()
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["_order"] = out["PAF group"].map(SUMMARY_ORDER).fillna(99).astype(int)
    return (
        out.sort_values(["Stratum type", "Stratum", "_order"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )


def _round_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include="number").columns:
        if col == "N unweighted":
            continue
        out[col] = out[col].round(6)
    return out


def _write_tables(
    entry_frames: Sequence[pd.DataFrame],
    thresholds: dict[str, object],
    exposure_vars: Sequence[str],
    rr_map: dict[str, float],
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outputs_dir = ROOT_DIR / "outputs"
    country_tables = []
    for country in ANALYTIC_COUNTRIES:
        frames = _binary_entry_frames(
            entry_frames, thresholds, exposure_vars, [country]
        )
        if frames and len(frames[0]):
            country_tables.append(
                _make_factor_table(
                    frames, exposure_vars, rr_map, "Country", country, [country]
                )
            )
    country_factors = pd.concat(country_tables, ignore_index=True)
    country_summary = _make_summary_table(country_factors)

    group_tables = []
    for subset_name, countries in SUBSETS.items():
        countries = [country for country in countries if country in ANALYTIC_COUNTRIES]
        if not countries:
            continue
        label = COUNTRY_GROUP_LABELS.get(subset_name, subset_name)
        frames = _binary_entry_frames(
            entry_frames, thresholds, exposure_vars, countries
        )
        if frames and len(frames[0]):
            group_tables.append(
                _make_factor_table(
                    frames, exposure_vars, rr_map, "Country group", label, countries
                )
            )
    group_factors = pd.concat(group_tables, ignore_index=True)
    group_summary = _make_summary_table(group_factors)

    paths = {
        "country_factors": outputs_dir / f"{prefix}_country_factors.csv",
        "country_summary": outputs_dir / f"{prefix}_country_summary.csv",
        "country_group_factors": outputs_dir / f"{prefix}_country_group_factors.csv",
        "country_group_summary": outputs_dir / f"{prefix}_country_group_summary.csv",
    }
    for key, path in paths.items():
        table = {
            "country_factors": country_factors,
            "country_summary": country_summary,
            "country_group_factors": group_factors,
            "country_group_summary": group_summary,
        }[key]
        _round_numeric(table).to_csv(path, index=False)
        print(f"Wrote {path}")
    return country_summary, group_summary


def main() -> None:
    prepared_frames, entry_frames, thresholds = _load_weighted_prepared_frames()

    all_model, all_payloads = _fit_custom_binary_model(
        prepared_frames, thresholds, ALL_INTEREST
    )
    all_rr = compute_internal_standardized_rrs(all_payloads, ALL_INTEREST)
    sig_rr = {var: all_rr[var] for var in SIGNIFICANT_ONLY}

    all_country_summary, all_group_summary = _write_tables(
        entry_frames,
        thresholds,
        ALL_INTEREST,
        all_rr,
        "paf_w7wt_all_interest",
    )
    sig_country_summary, sig_group_summary = _write_tables(
        entry_frames,
        thresholds,
        SIGNIFICANT_ONLY,
        sig_rr,
        "paf_w7wt_significant_only",
    )

    print("\nAll-interest country groups adjusted PAF (%):")
    print(
        _round_numeric(all_group_summary)
        .pivot(index="Stratum", columns="PAF group", values="Adjusted weighted PAF (%)")
        .to_string()
    )
    print("\nSignificant-only country groups adjusted PAF (%):")
    print(
        _round_numeric(sig_group_summary)
        .pivot(index="Stratum", columns="PAF group", values="Adjusted weighted PAF (%)")
        .to_string()
    )
    print("\nSignificant-only countries adjusted PAF (%):")
    print(
        _round_numeric(sig_country_summary)
        .pivot(index="Stratum", columns="PAF group", values="Adjusted weighted PAF (%)")
        .to_string()
    )


if __name__ == "__main__":
    main()
