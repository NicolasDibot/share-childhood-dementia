"""
SHARE-only weighted PAFs using longitudinal adjusted RRs and a W7 weighted target population.

This script keeps the adjusted standardized RRs derived from the longitudinal
auxiliary cloglog model, but re-estimates prevalence and communality on a true
Wave 7 weighted target population. The target population is built from Wave 7
raw SHARE files plus Wave 7 rows from `share_merged.csv` for demographics and
selected derived variables.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from merge_w7_dem_longi import (  # noqa: E402
    CHILDHOOD_HEALTH_VARS,
    CHILDHOOD_HOUSING_VARS,
    CHILDHOOD_VIOLENCE_VARS,
    ROOT_DIR,
    prepare_childhood_dataframe,
)
from weighted_paf_livingston import (  # noqa: E402
    ADULTHOOD_VARS,
    CONTINUOUS_CHILDHOOD_SPECS,
    EARLY_BINARY_VARS,
    W7_WEIGHT_COL,
    _select_entry_row_per_person,
    assemble_final_dataset,
    build_person_level_binary_frames,
    compute_fixed_thresholds,
    compute_internal_standardized_rrs,
    compute_weighted_paf_table,
    fit_binary_livingston_model,
    load_cached_mice_imputations,
    load_new_w7_variables,
    load_person_period_data,
    load_w6_covariates,
    load_w7_personal_weights,
    load_wave7_household_data,
    prepare_livingston_base_frame,
    run_tetrachoric_communality,
)

CLOGLOG_FACTOR_ORDER = [
    "Physical inactivity",
    "Social inactivity",
    "Hypertension",
    "Hypercholesterolemia",
    "Diabetes",
    "Poor hearing",
    "Depression",
    "Obesity",
    "Excessive alcohol",
    "Current smoking",
    "Low education",
    "Childhood housing adversity",
    "Childhood health adversity",
    "Childhood financial strain",
    "Childhood violence",
    "Childhood deprived cultural context",
    "Mother discriminated as a child",
    "Father discriminated as a child",
]


def _order_key(label: str) -> int:
    for idx, prefix in enumerate(CLOGLOG_FACTOR_ORDER):
        if str(label).startswith(prefix):
            return idx
    return 999


FROZEN_SCORE_CONFIG = {
    "score_logement_enf": {
        "min_nonmissing": 2,
        "anchor": "surpeuplement",
    },
    "score_sante_enf": {
        "min_nonmissing": 2,
        "anchor": "sl_hs004_",
    },
    "score_finance_enf": {
        "min_nonmissing": 2,
        "anchor": "cc733_",
    },
    "score_violences_enf": {
        "min_nonmissing": 2,
        "anchor": "cc725_1",
    },
}


def _format_factor_table(factor_df: pd.DataFrame) -> pd.DataFrame:
    out = factor_df[
        [
            "factor",
            "group",
            "observed_share",
            "prevalence",
            "estimate_used",
            "mean_communality",
            "signed_weighted_paf_percent",
        ]
    ].copy()
    out = out.rename(
        columns={
            "factor": "Factor",
            "group": "Group",
            "observed_share": "Observed W7 share",
            "prevalence": "Weighted prevalence",
            "estimate_used": "Longitudinal adjusted RR",
            "mean_communality": "Weighted communality",
            "signed_weighted_paf_percent": "Weighted PAF (%)",
        }
    )
    out["_order"] = out["Factor"].map(_order_key)
    out = out.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return out


def _ensure_childhood_score_inputs(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if (
        "sl_cs003_" in out.columns
        and "sl_cs002_" in out.columns
        and "surpeuplement" not in out.columns
    ):
        num = pd.to_numeric(out["sl_cs003_"], errors="coerce")
        den = pd.to_numeric(out["sl_cs002_"], errors="coerce")
        surpeu = (num / den).replace([np.inf, -np.inf], np.nan)
        out["surpeuplement"] = surpeu
    return out


def _block_columns_for_score(frame: pd.DataFrame, score_name: str) -> list[str]:
    if score_name == "score_logement_enf":
        return [col for col in CHILDHOOD_HOUSING_VARS if col in frame.columns]
    if score_name == "score_sante_enf":
        return [col for col in CHILDHOOD_HEALTH_VARS if col in frame.columns]
    if score_name == "score_violences_enf":
        return [col for col in CHILDHOOD_VIOLENCE_VARS if col in frame.columns]
    if score_name == "score_finance_enf":
        cols = [
            col
            for col in frame.columns
            if col.startswith(("cc734_", "cc735_", "cc736_"))
        ]
        cols = sorted(cols)
        if "cc733_" in frame.columns:
            cols = ["cc733_", *cols]
        return cols
    return []


def derive_frozen_childhood_score_models(
    reference_frames: list[pd.DataFrame],
) -> dict[str, dict[str, object]]:
    models: dict[str, dict[str, object]] = {}
    for score_name, params in FROZEN_SCORE_CONFIG.items():
        ref_cols: list[str] = []
        for frame in reference_frames:
            for col in _block_columns_for_score(frame, score_name):
                if col not in ref_cols:
                    ref_cols.append(col)
        if len(ref_cols) < 2:
            raise RuntimeError(
                f"Not enough reference columns to derive frozen score model for {score_name}."
            )

        stacked = pd.concat(
            [
                frame.reindex(columns=ref_cols).apply(
                    lambda s: pd.to_numeric(s, errors="coerce")
                )
                for frame in reference_frames
            ],
            axis=0,
            ignore_index=True,
        )
        means = stacked.mean(axis=0, skipna=True)
        stds = stacked.std(axis=0, ddof=0)
        keep_cols = [
            col for col in ref_cols if pd.notna(stds[col]) and float(stds[col]) > 0
        ]
        if len(keep_cols) < 2:
            raise RuntimeError(
                f"Not enough non-degenerate columns to derive frozen score model for {score_name}."
            )

        X = stacked[keep_cols].copy()
        means = means.loc[keep_cols]
        stds = stds.loc[keep_cols]
        Z = ((X - means) / stds).replace([np.inf, -np.inf], np.nan)
        complete = Z.dropna()
        if complete.shape[0] < 10:
            raise RuntimeError(
                f"Not enough complete rows to derive frozen score model for {score_name}."
            )

        loadings = PCA(n_components=1, random_state=0).fit(complete).components_[0]
        loadings = np.asarray(loadings, dtype=float)

        raw_ref = pd.Series(
            Z.fillna(0.0).to_numpy() @ loadings, index=Z.index, dtype=float
        )
        valid_counts = X.notna().sum(axis=1)
        raw_ref.loc[valid_counts < int(params["min_nonmissing"])] = np.nan

        anchor_col = str(params["anchor"])
        if anchor_col in stacked.columns:
            anchor = pd.to_numeric(stacked[anchor_col], errors="coerce")
            mask = anchor.notna() & raw_ref.notna()
            if (
                mask.sum() >= 2
                and anchor.loc[mask].nunique() > 1
                and raw_ref.loc[mask].nunique() > 1
            ):
                corr = raw_ref.loc[mask].corr(anchor.loc[mask])
                if pd.notna(corr) and corr < 0:
                    loadings = -loadings
                    raw_ref = -raw_ref

        models[score_name] = {
            "cols": keep_cols,
            "means": means.to_dict(),
            "stds": stds.to_dict(),
            "loadings": loadings.tolist(),
            "min_nonmissing": int(params["min_nonmissing"]),
        }
    return models


def apply_frozen_childhood_score_models(
    frame: pd.DataFrame,
    score_models: dict[str, dict[str, object]],
) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    if "mergeid" in frame.columns:
        out["mergeid"] = frame["mergeid"]

    for score_name, model in score_models.items():
        cols = list(model["cols"])
        X = frame.reindex(columns=cols).apply(
            lambda s: pd.to_numeric(s, errors="coerce")
        )
        means = pd.Series(model["means"], dtype=float).reindex(cols)
        stds = pd.Series(model["stds"], dtype=float).reindex(cols)
        loadings = np.asarray(model["loadings"], dtype=float)
        Z = ((X - means) / stds).replace([np.inf, -np.inf], np.nan)
        score = pd.Series(
            Z.fillna(0.0).to_numpy() @ loadings, index=frame.index, dtype=float
        )
        valid_counts = X.notna().sum(axis=1)
        score.loc[valid_counts < int(model["min_nonmissing"])] = np.nan
        out[score_name] = score

    return out


def _binary_from_zero_one(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").replace(
        {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
    )
    out = pd.Series(pd.NA, index=series.index, dtype="Int64")
    mask = s.notna()
    out.loc[mask] = s.loc[mask].map({0: 0, 1: 1}).astype("Int64")
    return out


def _binary_from_one_five(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").replace(
        {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
    )
    out = pd.Series(pd.NA, index=series.index, dtype="Int64")
    mask = s.notna()
    out.loc[mask] = s.loc[mask].map({1: 1, 5: 0}).astype("Int64")
    return out


def _load_phase7_share_merged() -> pd.DataFrame:
    df = pd.read_csv(
        ROOT_DIR / "data" / "share_merged.csv",
        usecols=[
            "mergeid",
            "phase",
            "country_name",
            "ragender",
            "agey",
            "raedyrs",
            "bmi",
            "eurod",
            "smokev",
            "smoken",
        ],
        dtype={"mergeid": str},
    )
    df = df.loc[df["phase"] == 7].drop_duplicates("mergeid").copy()
    df["ragender"] = (
        pd.to_numeric(df["ragender"], errors="coerce").replace({2: 0}).astype("Int64")
    )
    df = df.rename(
        columns={
            "country_name": "country_t0",
            "agey": "age_w6",
            "raedyrs": "annees_educ",
        }
    )

    bmi = pd.to_numeric(df["bmi"], errors="coerce")
    df["obese_w6"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[bmi.notna(), "obese_w6"] = bmi.loc[bmi.notna()].ge(30).astype("Int64")

    eurod = pd.to_numeric(df["eurod"], errors="coerce")
    df["depression_w6"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[eurod.notna(), "depression_w6"] = (
        eurod.loc[eurod.notna()].ge(4).astype("Int64")
    )

    smokev = pd.to_numeric(df["smokev"], errors="coerce")
    smoken = pd.to_numeric(df["smoken"], errors="coerce")
    current = pd.Series(pd.NA, index=df.index, dtype="Int64")
    current.loc[smokev.eq(0)] = 0
    current.loc[smoken.notna()] = smoken.loc[smoken.notna()].astype("Int64")
    df["tabagisme_w6"] = current

    return df[
        [
            "mergeid",
            "country_t0",
            "ragender",
            "age_w6",
            "annees_educ",
            "obese_w6",
            "depression_w6",
            "tabagisme_w6",
        ]
    ].copy()


def _load_wave7_target_adult_covariates() -> pd.DataFrame:
    ph = pd.read_stata(
        ROOT_DIR
        / "data"
        / "share_raw"
        / "sharew7_rel9-0-0_ALL_datasets_stata"
        / "sharew7_rel9-0-0_ph.dta",
        columns=["mergeid", "ph006d2", "ph006d3", "ph006d5", "ph046_"],
        convert_categoricals=False,
    )
    ph["mergeid"] = ph["mergeid"].astype(str)
    ph["hypertension_w6"] = _binary_from_zero_one(ph["ph006d2"])
    ph["hypercholesterolemie"] = _binary_from_zero_one(ph["ph006d3"])
    ph["diabete_w6"] = _binary_from_zero_one(ph["ph006d5"])

    hearing = pd.to_numeric(ph["ph046_"], errors="coerce").replace(
        {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
    )
    ph["bonne_audition_w6"] = pd.Series(pd.NA, index=ph.index, dtype="Int64")
    mask_hear = hearing.notna()
    ph.loc[mask_hear, "bonne_audition_w6"] = (
        hearing.loc[mask_hear].map({1: 1, 2: 1, 3: 1, 4: 0, 5: 0}).astype("Int64")
    )
    ph = ph[
        [
            "mergeid",
            "hypertension_w6",
            "hypercholesterolemie",
            "diabete_w6",
            "bonne_audition_w6",
        ]
    ]

    br = pd.read_stata(
        ROOT_DIR
        / "data"
        / "share_raw"
        / "sharew7_rel9-0-0_ALL_datasets_stata"
        / "sharew7_rel9-0-0_br.dta",
        columns=["mergeid", "br015_", "br016_", "br039_", "br040_"],
        convert_categoricals=False,
    )
    br["mergeid"] = br["mergeid"].astype(str)

    vigorous = pd.to_numeric(br["br015_"], errors="coerce").replace(
        {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
    )
    moderate = pd.to_numeric(br["br016_"], errors="coerce").replace(
        {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
    )
    inactivity = pd.Series(pd.NA, index=br.index, dtype="Int64")
    any_activity = (vigorous.notna() & vigorous.lt(4)) | (
        moderate.notna() & moderate.lt(4)
    )
    inactivity.loc[any_activity] = 0
    inactivity.loc[vigorous.eq(4) & moderate.eq(4)] = 1
    br["phactiv_w6"] = inactivity

    drank_last_week = _binary_from_one_five(br["br039_"])
    units = pd.to_numeric(br["br040_"], errors="coerce").replace(
        {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
    )
    heavy_drinking = pd.Series(pd.NA, index=br.index, dtype="Int64")
    heavy_drinking.loc[drank_last_week.eq(0)] = 0
    heavy_drinking.loc[drank_last_week.eq(1) & units.notna() & units.lt(21)] = 0
    heavy_drinking.loc[drank_last_week.eq(1) & units.notna() & units.ge(21)] = 1
    br["drinking_w6"] = heavy_drinking
    br = br[["mergeid", "phactiv_w6", "drinking_w6"]]

    ac = pd.read_stata(
        ROOT_DIR
        / "data"
        / "share_raw"
        / "sharew7_rel9-0-0_ALL_datasets_stata"
        / "sharew7_rel9-0-0_ac.dta",
        columns=["mergeid", "ac035dno"],
        convert_categoricals=False,
    )
    ac["mergeid"] = ac["mergeid"].astype(str)
    ac["inactif_social_w6"] = _binary_from_zero_one(ac["ac035dno"])
    ac = ac[["mergeid", "inactif_social_w6"]]

    out = ph.merge(br, on="mergeid", how="outer").merge(ac, on="mergeid", how="outer")
    return out


def build_w7_target_raw_frame() -> pd.DataFrame:
    household = load_wave7_household_data()
    w7_new = load_new_w7_variables()
    weights = load_w7_personal_weights()
    phase7 = _load_phase7_share_merged()
    adult_cov = _load_wave7_target_adult_covariates()

    overlap = (
        (set(household.columns) & set(w7_new.columns)) - {"mergeid"} - {"books_ord"}
    )
    df = household.merge(
        w7_new.drop(columns=sorted(overlap)), on="mergeid", how="inner"
    )
    df = df.merge(phase7, on="mergeid", how="left", suffixes=("", "__phase7"))
    df = df.merge(adult_cov, on="mergeid", how="left", suffixes=("", "__adult"))
    df = df.merge(weights, on="mergeid", how="left")

    for plain, alt in [
        ("annees_educ", "annees_educ__phase7"),
        ("hypercholesterolemie", "hypercholesterolemie__adult"),
    ]:
        if plain in df.columns or alt in df.columns:
            preferred = (
                pd.to_numeric(df.get(alt), errors="coerce")
                if alt in df.columns
                else pd.Series(np.nan, index=df.index)
            )
            fallback = (
                pd.to_numeric(df.get(plain), errors="coerce")
                if plain in df.columns
                else pd.Series(np.nan, index=df.index)
            )
            df[plain] = preferred.where(preferred.notna(), fallback)
            df = df.drop(columns=[alt], errors="ignore")

    for col in ["gl738dno", "gl740dno"]:
        if col in df.columns:
            series = df[col].replace(
                {"Selected": 1, "Not selected": 0, "Yes": 1, "No": 0}
            )
            series = pd.to_numeric(series, errors="coerce").replace(
                {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
            )
            out = pd.Series(pd.NA, index=df.index, dtype="Int64")
            out.loc[series.notna()] = (
                series.loc[series.notna()].map({0: 0, 1: 1}).astype("Int64")
            )
            df[col] = out

    if (
        "books_ord" not in df.columns
        or pd.to_numeric(df["books_ord"], errors="coerce").notna().sum() == 0
    ):
        books_map = {
            "None or very few (0-10 books)": 1,
            "Enough to fill one shelf (11-25 books)": 2,
            "Enough to fill one bookcase (26-100 books)": 3,
            "Enough to fill two bookcases (101-200 books)": 4,
            "Enough to fill two or more bookcases (more than 200 books)": 5,
        }
        df["books_ord"] = pd.Series(df.get("sl_cs008_")).replace(books_map)

    return prepare_childhood_dataframe(df)


def build_w7_target_base_frame(
    score_models: dict[str, dict[str, object]],
) -> pd.DataFrame:
    df_raw = build_w7_target_raw_frame()
    scores = apply_frozen_childhood_score_models(
        _ensure_childhood_score_inputs(df_raw), score_models
    )
    for col in scores.columns:
        if col != "mergeid":
            df_raw[col] = scores[col]
    base_frame, _ = prepare_livingston_base_frame(df_raw, scores)
    return base_frame


def _observed_share_map(person_frame: pd.DataFrame) -> dict[str, float]:
    exposure_cols = [
        col
        for col in person_frame.columns
        if col not in {".imp", "mergeid", "__weight"}
    ]
    obs: dict[str, float] = {}
    for col in exposure_cols:
        obs[col] = float(
            pd.to_numeric(person_frame[col], errors="coerce").notna().mean()
        )
    return obs


def _run_one(
    prepared_imputed_frames: list[pd.DataFrame],
    thresholds: dict[str, float | Mapping[str, float]],
    w7_target: pd.DataFrame,
    sex_value: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model, _, _, _, fit_payloads = fit_binary_livingston_model(
        prepared_imputed_frames,
        thresholds,
        sex_value=sex_value,
        prepared_frames=prepared_imputed_frames,
    )

    target = w7_target.copy()
    if sex_value is not None:
        sex_series = pd.to_numeric(target.get("ragender"), errors="coerce")
        target = target.loc[sex_series == sex_value].copy()

    person_level_binary_frames = build_person_level_binary_frames(
        [target],
        thresholds,
        weight_col=W7_WEIGHT_COL,
        drop_incomplete=False,
    )
    communality_long = run_tetrachoric_communality(person_level_binary_frames)

    exposure_vars = (
        ADULTHOOD_VARS
        + EARLY_BINARY_VARS
        + [spec["binary_col"] for spec in CONTINUOUS_CHILDHOOD_SPECS]
    )
    internal_rr_map = compute_internal_standardized_rrs(fit_payloads, exposure_vars)
    factor_df, group_df, _ = compute_weighted_paf_table(
        model,
        person_level_binary_frames,
        communality_long,
        thresholds,
        internal_rr_map,
        use_external_adult_rr=False,
    )
    observed_share = _observed_share_map(person_level_binary_frames[0])
    factor_df["observed_share"] = factor_df["variable"].map(observed_share)
    return _format_factor_table(factor_df), group_df


def main() -> None:
    outputs_dir = ROOT_DIR / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    household = load_wave7_household_data()
    longi = load_person_period_data()
    cov_w6 = load_w6_covariates()
    w7_new = load_new_w7_variables()
    final_df = assemble_final_dataset(household, longi, cov_w6, w7_new)
    imputed_list = load_cached_mice_imputations(final_df)

    frozen_reference_frames = []
    prepared_imputed_frames = []
    ref_age_mean = None
    for df_imp in imputed_list:
        frozen_reference_frames.append(
            _ensure_childhood_score_inputs(_select_entry_row_per_person(df_imp))
        )
    score_models = derive_frozen_childhood_score_models(frozen_reference_frames)

    base_frames = []
    for df_imp in imputed_list:
        df_raw = _ensure_childhood_score_inputs(df_imp)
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

    w7_target = build_w7_target_base_frame(score_models)

    specs = [
        ("overall", None),
        ("women", 0),
        ("men", 1),
    ]

    for label, sex_value in specs:
        factor_table, group_df = _run_one(
            prepared_imputed_frames, thresholds, w7_target, sex_value
        )
        factor_table.to_csv(
            outputs_dir / f"weighted_paf_share_rr_w7target_{label}.csv", index=False
        )
        group_df.to_csv(
            outputs_dir / f"weighted_paf_share_rr_w7target_{label}_groups.csv",
            index=False,
        )
        print(f"[{label}]")
        print(factor_table.to_string(index=False))
        print(group_df.to_string(index=False))


if __name__ == "__main__":
    main()
