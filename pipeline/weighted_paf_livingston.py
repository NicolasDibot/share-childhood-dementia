"""
Hybrid Livingston-style weighted PAF decomposition for the dementia manuscript.

This script complements the main continuous-score cloglog model. It rebuilds the
same cached MICE analysis datasets, derives binary high-adversity exposures
(worst quartile for continuous childhood scores), fits a dedicated binary
cloglog model for decomposition-only internal effect estimates, converts the
childhood effects to standardized risk ratios, combines those internal
childhood standardized RRs with adult RR values from Lancet 2024 Table 1, and
computes signed hybrid weighted PAFs.

Methodological conventions implemented here:
- the primary etiologic model remains the continuous-score Model 7;
- adult risk estimates come from the external Lancet 2024 CRA table;
- childhood estimates come from standardized RRs derived from the internal
  SHARE binary decomposition model;
- prevalence and communality are computed on a person-level SHARE entry sample;
- signed weighted PAFs are retained.
"""

from __future__ import annotations

import hashlib
import logging
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from merge_w7_dem_longi import (  # noqa: E402
    MICE_EXCLUDE_IMPUTATIONS,
    MICE_INTERVIEW_META_PATH,
    MICE_INTERVIEW_OUTPUT_PATH,
    MICE_INTERVIEW_VARS,
    MICE_PERSON_META_PATH,
    MICE_PERSON_OUTPUT_PATH,
    ROOT_DIR,
    VARIABLE_DESCRIPTION_OVERRIDES,
    ModelResult,
    _append_model_table,
    _apply_direction_inversions,
    _cast_imputed_columns,
    _collect_model_rows,
    _compute_vif_map,
    _fit_glm_cluster,
    _infer_pooled_m,
    _order_model_rows,
    _title_with_counts,
    assemble_final_dataset,
    build_childhood_scores_from_imputed,
    build_mice_input_frame_interview,
    build_mice_input_frame_person,
    compute_scores,
    drop_event_separation_columns,
    load_new_w7_variables,
    load_person_period_data,
    load_w6_covariates,
    load_wave7_household_data,
    pool_glm_results,
    remove_zero_variance_columns,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("weighted_paf_livingston")

COMMUNALITY_SCRIPT = ROOT_DIR / "scripts" / "livingston_communality.R"
LANCET_2024_TABLE_URL = "https://www.thelancet.com/action/showFullTableHTML?isHtml=true&tableId=tbl1&pii=S0140-6736%2824%2901296-0"
W7_WEIGHT_PATH = (
    ROOT_DIR
    / "data"
    / "share_raw"
    / "sharew7_rel9-0-0_ALL_datasets_stata"
    / "sharew7_rel9-0-0_gv_weights.dta"
)
W7_WEIGHT_COL = "cciw_w7"

ADULTHOOD_VARS = [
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
]

EARLY_BINARY_VARS = [
    "annees_educ_ge9",
    "gl738dno",
    "gl740dno",
]

CONTINUOUS_CHILDHOOD_SPECS = [
    {
        "raw_col": "score_logement_enf",
        "binary_col": "score_logement_enf_wq",
        "group": "Early life",
        "label": "Childhood housing adversity (worst quartile)",
    },
    {
        "raw_col": "score_sante_enf",
        "binary_col": "score_sante_enf_wq",
        "group": "Early life",
        "label": "Childhood health adversity (worst quartile)",
    },
    {
        "raw_col": "score_finance_enf",
        "binary_col": "score_finance_enf_wq",
        "group": "Early life",
        "label": "Childhood financial strain (worst quartile)",
    },
    {
        "raw_col": "score_violences_enf",
        "binary_col": "score_violences_enf_wq",
        "group": "Early life",
        "label": "Childhood violence (worst quartile)",
    },
    {
        "raw_col": "books_ord_c",
        "binary_col": "books_ord_c_wq",
        "group": "Early life",
        "label": "Childhood deprived cultural context",
    },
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
    "drinking_w6": "Excessive alcohol",
    "tabagisme_w6": "Current smoking",
    "annees_educ_ge9": "Low education",
    "gl738dno": "Mother discriminated as a child",
    "gl740dno": "Father discriminated as a child",
}
FACTOR_LABELS.update(
    {spec["binary_col"]: spec["label"] for spec in CONTINUOUS_CHILDHOOD_SPECS}
)

ADULT_EXTERNAL_RR = {
    "phactiv_w6": {
        "reference_factor": "Physical inactivity",
        "rr": 1.2,
        "ci_low": 1.2,
        "ci_high": 1.3,
        "proxy_note": "",
    },
    "inactif_social_w6": {
        "reference_factor": "Social isolation",
        "rr": 1.6,
        "ci_low": 1.3,
        "ci_high": 1.8,
        "proxy_note": "Study proxy for Lancet 2024 social isolation / infrequent social contact.",
    },
    "hypertension_w6": {
        "reference_factor": "Hypertension",
        "rr": 1.2,
        "ci_low": 1.1,
        "ci_high": 1.4,
        "proxy_note": "",
    },
    "hypercholesterolemie": {
        "reference_factor": "High LDL cholesterol",
        "rr": 1.3,
        "ci_low": 1.3,
        "ci_high": 1.4,
        "proxy_note": "Study proxy for Lancet 2024 high LDL cholesterol.",
    },
    "diabete_w6": {
        "reference_factor": "Diabetes",
        "rr": 1.7,
        "ci_low": 1.6,
        "ci_high": 1.8,
        "proxy_note": "",
    },
    "bonne_audition_w6": {
        "reference_factor": "Hearing loss",
        "rr": 1.4,
        "ci_low": 1.0,
        "ci_high": 1.9,
        "proxy_note": "Study proxy for Lancet 2024 hearing loss.",
    },
    "depression_w6": {
        "reference_factor": "Depression",
        "rr": 2.2,
        "ci_low": 1.7,
        "ci_high": 3.0,
        "proxy_note": "",
    },
    "obese_w6": {
        "reference_factor": "Obesity",
        "rr": 1.3,
        "ci_low": 1.0,
        "ci_high": 1.7,
        "proxy_note": "",
    },
    "drinking_w6": {
        "reference_factor": "Excessive alcohol consumption",
        "rr": 1.2,
        "ci_low": 1.0,
        "ci_high": 1.5,
        "proxy_note": "",
    },
    "tabagisme_w6": {
        "reference_factor": "Smoking",
        "rr": 1.3,
        "ci_low": 1.2,
        "ci_high": 1.4,
        "proxy_note": "",
    },
}

GROUP_MAP = {var: "Adulthood" for var in ADULTHOOD_VARS}
GROUP_MAP.update({var: "Early life" for var in EARLY_BINARY_VARS})
GROUP_MAP.update(
    {spec["binary_col"]: spec["group"] for spec in CONTINUOUS_CHILDHOOD_SPECS}
)

DESCRIPTION_OVERRIDES = dict(VARIABLE_DESCRIPTION_OVERRIDES)
DESCRIPTION_OVERRIDES.update(
    {
        "ragender": "Gender (0= woman, 1= man)",
        "tabagisme_w6": "Current smoking (0=no, 1=yes)",
        "score_logement_enf_wq": "Childhood housing adversity (worst quartile vs other quartiles)",
        "score_sante_enf_wq": "Childhood health adversity (worst quartile vs other quartiles)",
        "score_finance_enf_wq": "Childhood financial strain (worst quartile vs other quartiles)",
        "score_violences_enf_wq": "Childhood violence (worst quartile vs other quartiles)",
        "books_ord_c_wq": "Childhood deprived cultural context (0-10 books vs >10 books)",
    }
)

LIVINGSTON_ORDER = [
    ("const",),
    ("age_w6_c",),
    ("ragender", "ragender_1", "ragender_1.0"),
    ("phactiv_w6",),
    ("inactif_social_w6",),
    ("hypertension_w6",),
    ("hypercholesterolemie",),
    ("diabete_w6",),
    ("bonne_audition_w6",),
    ("depression_w6",),
    ("obese_w6",),
    ("drinking_w6",),
    ("tabagisme_w6", "tabagisme_w6_1", "tabagisme_w6_1.0"),
    ("annees_educ_ge9",),
    ("score_logement_enf_wq",),
    ("score_sante_enf_wq",),
    ("score_finance_enf_wq",),
    ("score_violences_enf_wq",),
    ("books_ord_c_wq",),
    ("gl738dno",),
    ("gl740dno",),
]


def _mean_person_level_cumulative_risk(
    interval_probs: pd.Series | np.ndarray,
    groups: pd.Series,
    weights: Optional[pd.Series | np.ndarray] = None,
) -> float:
    """Collapse interval-level predictions to person-level cumulative risk."""
    pred_series = pd.Series(np.asarray(interval_probs, dtype=float), index=groups.index)
    one_minus = (1.0 - pred_series).clip(lower=0.0, upper=1.0)
    risk = 1.0 - one_minus.groupby(groups).prod()
    if weights is None:
        return float(risk.mean())

    weight_series = pd.Series(np.asarray(weights, dtype=float), index=groups.index)
    person_weights = weight_series.groupby(groups).first().reindex(risk.index)
    mask = (
        risk.notna()
        & person_weights.notna()
        & np.isfinite(person_weights)
        & (person_weights > 0)
    )
    if not mask.any():
        return float(risk.mean())
    return float(np.average(risk.loc[mask], weights=person_weights.loc[mask]))


def _standardized_rr_for_binary_exposure(
    res,
    x_raw: pd.DataFrame,
    offset: pd.Series,
    groups: pd.Series,
    exposure: str,
    weights: Optional[pd.Series | np.ndarray] = None,
) -> float:
    """Compute a marginal standardized RR from the fitted cloglog model."""
    if exposure not in x_raw.columns:
        raise KeyError(f"Exposure {exposure} not found in design matrix.")

    def _predict_under(value: int) -> float:
        scenario = x_raw.copy()
        scenario[exposure] = float(value)
        x_scenario = sm.add_constant(scenario, has_constant="add").astype(float)
        x_scenario = x_scenario.reindex(columns=res.params.index, fill_value=0.0)
        preds = res.predict(x_scenario, offset=offset)
        preds = pd.Series(np.asarray(preds, dtype=float), index=scenario.index).clip(
            lower=0.0, upper=1.0
        )
        return _mean_person_level_cumulative_risk(preds, groups, weights=weights)

    risk_exposed = _predict_under(1)
    risk_unexposed = _predict_under(0)
    if (
        not np.isfinite(risk_exposed)
        or not np.isfinite(risk_unexposed)
        or risk_unexposed <= 0
    ):
        return math.nan
    return float(risk_exposed / risk_unexposed)


def _factorized_mergeid_map(df: pd.DataFrame) -> dict[int, str]:
    mergeid_series = df["mergeid"].astype("string")
    _, uniques = pd.factorize(mergeid_series, sort=True)
    return {idx: str(val) for idx, val in enumerate(uniques, start=1)}


def load_w7_personal_weights(
    weight_path: Path = W7_WEIGHT_PATH,
    weight_col: str = W7_WEIGHT_COL,
) -> pd.DataFrame:
    if not weight_path.exists():
        raise FileNotFoundError(f"Missing W7 weights file: {weight_path}")
    weights = pd.read_stata(weight_path, convert_categoricals=False)[
        ["mergeid", weight_col]
    ].copy()
    weights["mergeid"] = weights["mergeid"].astype(str)
    weights[weight_col] = pd.to_numeric(weights[weight_col], errors="coerce")
    weights.loc[
        ~np.isfinite(weights[weight_col]) | (weights[weight_col] <= 0), weight_col
    ] = np.nan
    weights = weights.drop_duplicates("mergeid", keep="first")
    return weights


def attach_personal_weights(
    frames: Sequence[pd.DataFrame],
    weights_df: pd.DataFrame,
    weight_col: str = W7_WEIGHT_COL,
) -> list[pd.DataFrame]:
    out: list[pd.DataFrame] = []
    for frame in frames:
        merged = frame.copy()
        merged["mergeid"] = merged["mergeid"].astype(str)
        merged = merged.merge(weights_df, on="mergeid", how="left")
        out.append(merged)
    return out


def _weighted_mean(values: pd.Series, weights: Optional[pd.Series]) -> float:
    val = pd.to_numeric(values, errors="coerce")
    if weights is None:
        return float(val.mean())
    wt = pd.to_numeric(weights, errors="coerce")
    mask = val.notna() & wt.notna() & np.isfinite(wt) & (wt > 0)
    if not mask.any():
        return float(val.mean())
    return float(np.average(val.loc[mask], weights=wt.loc[mask]))


def _select_entry_row_per_person(df: pd.DataFrame) -> pd.DataFrame:
    """Return one entry row per participant using the earliest eligible interval."""
    out = df.copy()
    out["__date_t0_parsed"] = pd.to_datetime(out.get("date_t0"), errors="coerce")
    out["__phase_t0_ord"] = pd.to_numeric(out.get("phase_t0"), errors="coerce")
    out["__phase_t0_ord"] = out["__phase_t0_ord"].fillna(float("inf"))
    out["__date_missing"] = out["__date_t0_parsed"].isna().astype(int)
    out = out.sort_values(
        ["mergeid", "__date_missing", "__date_t0_parsed", "__phase_t0_ord"],
        ascending=[True, True, True, True],
    )
    out = out.drop_duplicates("mergeid", keep="first").copy()
    out = out.drop(
        columns=["__date_t0_parsed", "__phase_t0_ord", "__date_missing"],
        errors="ignore",
    )
    return out


def _load_cached_imputation_dataset(
    output_path: Path,
    meta_path: Path,
    mergeid_map: Optional[dict[int, str]] = None,
) -> dict[int, pd.DataFrame]:
    if not output_path.exists():
        raise FileNotFoundError(f"Missing cached MICE output: {output_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing cached MICE metadata: {meta_path}")

    meta = pd.read_csv(meta_path)
    imputed_long = pd.read_csv(output_path)
    if ".imp" not in imputed_long.columns:
        raise RuntimeError(f"Cached MICE output missing .imp column: {output_path}")

    imp_vals = pd.to_numeric(imputed_long[".imp"], errors="coerce").astype("Int64")
    imputed_long[".imp"] = imp_vals
    if MICE_EXCLUDE_IMPUTATIONS:
        imputed_long = imputed_long.loc[
            ~imp_vals.isin(sorted(MICE_EXCLUDE_IMPUTATIONS))
        ].copy()

    imputed_dict: dict[int, pd.DataFrame] = {}
    for imp_id in sorted(imputed_long[".imp"].dropna().astype(int).unique()):
        df_imp = imputed_long.loc[imputed_long[".imp"] == imp_id].copy()
        if ".id" in df_imp.columns:
            df_imp = df_imp.set_index(".id")
            df_imp.index = df_imp.index.astype(int)
            df_imp.index.name = None
        df_imp = df_imp.drop(columns=[".imp", ".id"], errors="ignore")
        df_imp = _cast_imputed_columns(df_imp, meta)
        if "mergeid" in df_imp.columns:
            if mergeid_map:
                codes = (
                    pd.to_numeric(df_imp["mergeid"], errors="coerce")
                    .round()
                    .astype("Int64")
                )
                df_imp["mergeid"] = codes.map(mergeid_map).astype("string")
            else:
                df_imp["mergeid"] = df_imp["mergeid"].astype("string")
        for col in ["phase_t0", "ragender"]:
            if col in df_imp.columns:
                df_imp[col] = pd.to_numeric(df_imp[col], errors="coerce")
        imputed_dict[int(imp_id)] = df_imp

    if not imputed_dict:
        raise RuntimeError(f"No imputations available in {output_path}")
    return imputed_dict


def load_cached_mice_imputations(final_df: pd.DataFrame) -> list[pd.DataFrame]:
    interview_df = build_mice_input_frame_interview(final_df)
    person_df = build_mice_input_frame_person(final_df)

    interview_cols = [col for col in MICE_INTERVIEW_VARS if col in interview_df.columns]
    person_cols = [
        col
        for col in person_df.columns
        if col not in {"mergeid", "country_t0", "ragender", "event_01"}
    ]

    interview_map = _factorized_mergeid_map(interview_df)
    person_map = _factorized_mergeid_map(person_df)

    interview_imps = _load_cached_imputation_dataset(
        MICE_INTERVIEW_OUTPUT_PATH,
        MICE_INTERVIEW_META_PATH,
        mergeid_map=interview_map,
    )
    person_imps = _load_cached_imputation_dataset(
        MICE_PERSON_OUTPUT_PATH,
        MICE_PERSON_META_PATH,
        mergeid_map=person_map,
    )

    common_imps = sorted(set(interview_imps) & set(person_imps))
    if not common_imps:
        raise RuntimeError(
            "No common cached imputations between interview-level and person-level MICE outputs."
        )

    imputed_list: list[pd.DataFrame] = []
    for imp_id in common_imps:
        df_imp = final_df.copy()

        inter = interview_imps[imp_id].copy()
        inter_cols = ["mergeid", "phase_t0"] + interview_cols
        inter_cols = [col for col in inter_cols if col in inter.columns]
        df_imp = df_imp.merge(
            inter[inter_cols],
            on=["mergeid", "phase_t0"],
            how="left",
            suffixes=("", "__imp"),
        )
        for col in interview_cols:
            imp_col = f"{col}__imp"
            if imp_col in df_imp.columns:
                df_imp[col] = df_imp[imp_col]
        df_imp = df_imp.drop(
            columns=[col for col in df_imp.columns if col.endswith("__imp")],
            errors="ignore",
        )

        pers = person_imps[imp_id].copy()
        pers_cols = ["mergeid"] + person_cols
        pers_cols = [col for col in pers_cols if col in pers.columns]
        df_imp = df_imp.merge(
            pers[pers_cols], on="mergeid", how="left", suffixes=("", "__pimp")
        )
        for col in person_cols:
            imp_col = f"{col}__pimp"
            if imp_col in df_imp.columns:
                df_imp[col] = df_imp[imp_col]
        df_imp = df_imp.drop(
            columns=[col for col in df_imp.columns if col.endswith("__pimp")],
            errors="ignore",
        )

        imputed_list.append(df_imp)

    logger.info("Loaded %d cached MICE imputations.", len(imputed_list))
    return imputed_list


def prepare_livingston_base_frame(
    df_imp: pd.DataFrame,
    scores: pd.DataFrame,
    ref_age_mean: Optional[float] = None,
) -> tuple[pd.DataFrame, float]:
    df = df_imp.copy()
    if not scores.empty:
        use_cols = [col for col in scores.columns if col not in df.columns]
        join_frame = scores[use_cols] if use_cols else pd.DataFrame(index=scores.index)
        if not join_frame.empty:
            df = df.join(join_frame)

    # The generic score builder can miss the finance PCA when a raw nominal
    # `cc736_` string column coexists with its dummy-coded variants. Recompute
    # the finance score locally from the numeric finance indicators only.
    if (
        "score_finance_enf" not in df.columns
        or pd.to_numeric(df.get("score_finance_enf"), errors="coerce").isna().all()
    ):
        finance_cols = [
            col
            for col in df.columns
            if col == "cc733_"
            or col.startswith("cc734_")
            or col.startswith("cc735_")
            or col.startswith("cc736__")
        ]
        finance_scores = compute_scores(
            df,
            {
                "score_finance_enf": {
                    "cols": finance_cols,
                    "min_nonmissing": 2,
                    "anchor": "cc733_",
                }
            },
        )
        for col in finance_scores.columns:
            if col == "mergeid":
                continue
            if (
                col not in df.columns
                or pd.to_numeric(df.get(col), errors="coerce").isna().all()
            ):
                df[col] = finance_scores[col]

    if "books_ord" not in df.columns or df["books_ord"].notna().sum() == 0:
        if "sl_cs008_" in df.columns:
            books_map = {
                "None or very few (0-10 books)": 1,
                "Enough to fill one shelf (11-25 books)": 2,
                "Enough to fill one bookcase (26-100 books)": 3,
                "Enough to fill two bookcases (101-200 books)": 4,
                "Enough to fill two or more bookcases (more than 200 books)": 5,
            }
            df["books_ord"] = df["sl_cs008_"].replace(books_map)
    if "books_ord" in df.columns:
        df["books_ord"] = pd.to_numeric(df["books_ord"], errors="coerce").clip(1, 5)
        df["books_ord_c"] = df["books_ord"] - 3

    if "age_w6" in df.columns:
        age = pd.to_numeric(df["age_w6"], errors="coerce")
        age_mean = float(age.mean()) if ref_age_mean is None else ref_age_mean
        df["age_w6_c"] = age - age_mean
    else:
        age_mean = ref_age_mean if ref_age_mean is not None else math.nan

    if "annees_educ" in df.columns:
        educ = pd.to_numeric(df["annees_educ"], errors="coerce")
        educ_bin = pd.Series(pd.NA, index=df.index, dtype="Int64")
        mask = educ.notna()
        educ_bin.loc[mask] = (educ.loc[mask] >= 9).astype("Int64")
        df["annees_educ_ge9"] = educ_bin

    df = _apply_direction_inversions(df)
    return df, age_mean


def compute_fixed_thresholds(
    base_frames: Sequence[pd.DataFrame],
) -> dict[str, float | dict[str, float]]:
    thresholds: dict[str, float | dict[str, float]] = {}
    for spec in CONTINUOUS_CHILDHOOD_SPECS:
        col = spec["raw_col"]
        if col == "books_ord_c":
            # books_ord_c is direction-coded so that 2 corresponds to 0-10 books at home.
            # This matches the binary cultural-context specification used in the updated
            # main model rather than a data-driven worst-quartile threshold.
            thresholds[col] = 2.0
            continue
        pooled_frames: list[pd.DataFrame] = []
        for df in base_frames:
            if col not in df.columns:
                continue
            tmp = pd.DataFrame(
                {
                    "mergeid": df.get("mergeid"),
                    "__score": pd.to_numeric(df[col], errors="coerce"),
                }
            )
            pooled_frames.append(tmp)
        if not pooled_frames:
            raise RuntimeError(
                f"No non-missing values available to derive threshold for {col}."
            )
        pooled_df = pd.concat(pooled_frames, axis=0, ignore_index=True)
        pooled_df = pooled_df.loc[pooled_df["__score"].notna()].copy()
        if pooled_df.empty:
            raise RuntimeError(
                f"No non-missing values available to derive threshold for {col}."
            )
        raw_quantile = float(pooled_df["__score"].quantile(0.75))
        epsilon = _tie_safe_epsilon(pooled_df["__score"])
        score_star = _apply_tie_safe_jitter(
            pooled_df["__score"],
            pooled_df.get("mergeid"),
            epsilon,
        )
        thresholds[col] = {
            "raw_quantile": raw_quantile,
            "tie_safe_cut": float(score_star.quantile(0.75)),
            "epsilon": epsilon,
        }
    return thresholds


def _stable_tie_break(values: Sequence[object]) -> np.ndarray:
    scale = float(16**16)
    out = np.empty(len(values), dtype=float)
    for idx, value in enumerate(values):
        text = "" if value is None or pd.isna(value) else str(value)
        digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:16]
        out[idx] = int(digest, 16) / scale
    return out


def _tie_safe_epsilon(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if values.size <= 1:
        return 1e-9
    unique = np.unique(values)
    if unique.size <= 1:
        return 1e-9
    diffs = np.diff(unique)
    positive = diffs[diffs > 0]
    if positive.size == 0:
        return 1e-9
    min_gap = float(np.min(positive))
    return max(min_gap / 1000.0, 1e-12)


def _apply_tie_safe_jitter(
    scores: pd.Series,
    keys: Optional[pd.Series],
    epsilon: float,
) -> pd.Series:
    scores_num = pd.Series(
        pd.to_numeric(scores, errors="coerce"), index=scores.index, dtype=float
    )
    if epsilon <= 0 or scores_num.notna().sum() == 0:
        return scores_num
    fallback_keys = pd.Series(
        scores_num.index.astype(str), index=scores.index, dtype="string"
    )
    if keys is None:
        key_values = fallback_keys
    else:
        key_values = pd.Series(keys, index=scores.index)
        if key_values.isna().all():
            key_values = fallback_keys
    key_values = (
        pd.Series(key_values, index=scores.index).astype("string").fillna(fallback_keys)
    )
    jitter = pd.Series(
        _stable_tie_break(key_values.tolist()), index=scores.index, dtype=float
    )
    out = scores_num.copy()
    mask = scores_num.notna()
    out.loc[mask] = scores_num.loc[mask] + epsilon * jitter.loc[mask]
    return out


def _threshold_rule_value(rule: float | Mapping[str, float]) -> float:
    if isinstance(rule, Mapping):
        return float(rule.get("raw_quantile", rule.get("tie_safe_cut", math.nan)))
    return float(rule)


def add_livingston_binary_exposures(
    df: pd.DataFrame,
    thresholds: dict[str, float | Mapping[str, float]],
) -> pd.DataFrame:
    out = df.copy()
    if "mergeid" in out.columns:
        threshold_keys = out["mergeid"]
    else:
        threshold_keys = pd.Series(out.index.astype(str), index=out.index)
    for spec in CONTINUOUS_CHILDHOOD_SPECS:
        raw_col = spec["raw_col"]
        binary_col = spec["binary_col"]
        values = pd.to_numeric(out[raw_col], errors="coerce")
        binary = pd.Series(pd.NA, index=out.index, dtype="Int64")
        mask = values.notna()
        rule = thresholds[raw_col]
        if isinstance(rule, Mapping):
            score_star = _apply_tie_safe_jitter(
                values,
                threshold_keys,
                float(rule.get("epsilon", 0.0)),
            )
            cutoff = float(rule.get("tie_safe_cut", rule.get("raw_quantile", math.nan)))
            binary.loc[mask] = (score_star.loc[mask] >= cutoff).astype("Int64")
        else:
            binary.loc[mask] = (values.loc[mask] >= float(rule)).astype("Int64")
        out[binary_col] = binary
    return out


def build_person_level_binary_frames(
    base_frames: Sequence[pd.DataFrame],
    thresholds: dict[str, float | Mapping[str, float]],
    weight_col: Optional[str] = None,
    drop_incomplete: bool = True,
) -> list[pd.DataFrame]:
    exposure_cols = (
        ADULTHOOD_VARS
        + EARLY_BINARY_VARS
        + [spec["binary_col"] for spec in CONTINUOUS_CHILDHOOD_SPECS]
    )
    person_frames: list[pd.DataFrame] = []
    for imp_idx, base in enumerate(base_frames, start=1):
        binary = add_livingston_binary_exposures(base, thresholds)
        keep = ["mergeid"] + [col for col in exposure_cols if col in binary.columns]
        if weight_col and weight_col in binary.columns:
            keep.append(weight_col)
        frame = binary[keep].copy()
        for col in keep:
            if col != "mergeid":
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if drop_incomplete:
            exposure_only = frame.drop(
                columns=["mergeid", weight_col]
                if weight_col and weight_col in frame.columns
                else ["mergeid"],
                errors="ignore",
            )
            numeric_matrix = exposure_only.to_numpy(dtype=float)
            complete_mask = np.all(np.isfinite(numeric_matrix), axis=1)
            frame = frame.loc[complete_mask].copy()
        else:
            informative_mask = (
                frame.drop(
                    columns=["mergeid", weight_col]
                    if weight_col and weight_col in frame.columns
                    else ["mergeid"],
                    errors="ignore",
                )
                .notna()
                .any(axis=1)
            )
            frame = frame.loc[informative_mask].copy()
        if weight_col and weight_col in frame.columns:
            frame = frame.rename(columns={weight_col: "__weight"})
        frame.insert(0, ".imp", imp_idx)
        person_frames.append(frame)
    return person_frames


def _country_dummies(series: pd.Series, categories: Sequence[str]) -> pd.DataFrame:
    cat = pd.Categorical(series, categories=categories)
    dummies = pd.get_dummies(cat, prefix="country_t0", drop_first=True)
    dummies.index = series.index
    return dummies.astype("Int64")


def fit_binary_livingston_model(
    imputed_sets: Sequence[pd.DataFrame],
    thresholds: dict[str, float | Mapping[str, float]],
    sex_value: Optional[int] = None,
    weight_col: str = W7_WEIGHT_COL,
    prepared_frames: Optional[Sequence[pd.DataFrame]] = None,
) -> tuple[
    ModelResult,
    list[pd.DataFrame],
    dict[str, float | Mapping[str, float]],
    int,
    list[dict[str, object]],
]:
    pooled_results = []
    c_indices: list[float] = []
    analysis_binary_frames: list[pd.DataFrame] = []
    fit_payloads: list[dict[str, object]] = []

    ref_cols: Optional[list[str]] = None
    ref_index: Optional[pd.Index] = None
    X_ref: Optional[pd.DataFrame] = None
    y_ref: Optional[pd.Series] = None
    offset_ref: Optional[pd.Series] = None
    raw_features_ref: Optional[pd.DataFrame] = None
    ref_age_mean: Optional[float] = None
    country_categories: Optional[list[str]] = None
    cov_note = ""
    cluster_stats = (0.0, 0.0, 0.0, 0, 0)
    n_clusters = 0

    continuous_binary_cols = [spec["binary_col"] for spec in CONTINUOUS_CHILDHOOD_SPECS]
    exposure_cols = ADULTHOOD_VARS + EARLY_BINARY_VARS + continuous_binary_cols
    covariate_cols = ["age_w6_c"] + ([] if sex_value is not None else ["ragender"])

    if prepared_frames is not None and len(prepared_frames) != len(imputed_sets):
        raise ValueError("prepared_frames must have the same length as imputed_sets.")

    for imp_idx, df_imp in enumerate(imputed_sets, start=1):
        if prepared_frames is not None:
            df_comp = prepared_frames[imp_idx - 1].copy()
        else:
            scores = build_childhood_scores_from_imputed(df_imp)
            df_comp, ref_age_mean = prepare_livingston_base_frame(
                df_imp, scores, ref_age_mean=ref_age_mean
            )
        df_comp = add_livingston_binary_exposures(df_comp, thresholds)
        if sex_value is not None:
            sex_series = pd.to_numeric(df_comp.get("ragender"), errors="coerce")
            df_comp = df_comp.loc[sex_series == sex_value].copy()
            if df_comp.empty:
                raise RuntimeError(f"No rows available for sex stratum {sex_value}.")

        if country_categories is None:
            country_categories = sorted(
                pd.Series(df_comp["country_t0"]).dropna().astype(str).unique().tolist()
            )
        country_dummies = _country_dummies(
            df_comp["country_t0"].astype("string"), country_categories
        )

        X_raw = pd.concat(
            [
                df_comp[covariate_cols + exposure_cols].copy(),
                country_dummies,
            ],
            axis=1,
        )
        X_raw = X_raw.apply(lambda s: pd.to_numeric(s, errors="coerce"))
        y = pd.to_numeric(df_comp["event_01"], errors="coerce").astype(float)
        offset = np.log(
            pd.to_numeric(df_comp["duration_months"], errors="coerce")
            .fillna(1e-6)
            .clip(lower=1e-6)
        )
        groups = df_comp["mergeid"].astype("string")
        weights = (
            pd.to_numeric(df_comp.get(weight_col), errors="coerce")
            if weight_col in df_comp.columns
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
            X_ref = X.copy()
            y_ref = y.copy()
            offset_ref = offset.copy()
            raw_features_ref = X_raw.copy()
        else:
            if ref_cols is None or ref_index is None:
                raise RuntimeError(
                    "Reference design matrix missing for Livingston binary model."
                )
            feature_cols_ref = [col for col in ref_cols if col != "const"]
            X_raw = X_raw.reindex(columns=feature_cols_ref, fill_value=0)
            X_raw = X_raw.loc[ref_index]
            y = y.loc[ref_index].astype(int)
            offset = offset.loc[ref_index]
            groups = groups.loc[ref_index]
            if weights is not None:
                weights = weights.loc[ref_index]
            X = sm.add_constant(X_raw, has_constant="add").astype(float)
            X = X.reindex(columns=ref_cols, fill_value=0)

        res, cov_note, cluster_stats, n_clusters = _fit_glm_cluster(
            X, y, offset, groups
        )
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

        try:
            preds = res.predict(X, offset=offset)
            c_indices.append(roc_auc_score(y, preds))
        except Exception:
            c_indices.append(math.nan)

        analysis_binary_frames.append(
            pd.DataFrame(
                {
                    ".imp": imp_idx,
                    **{
                        col: X_raw[col].astype(float)
                        for col in exposure_cols
                        if col in X_raw.columns
                    },
                },
                index=X_raw.index,
            )
        )

    if (
        not pooled_results
        or X_ref is None
        or y_ref is None
        or offset_ref is None
        or raw_features_ref is None
    ):
        raise RuntimeError("Livingston binary model produced no pooled result.")

    pooled = pool_glm_results(pooled_results)
    c_index = float(np.nanmean(c_indices)) if c_indices else math.nan
    model_result = ModelResult(
        result=pooled,
        X=X_ref,
        y=y_ref,
        offset=offset_ref.values,
        dropped_columns=[],
        dropped_event_cols=[],
        cov_note=f"{cov_note} | MICE pooled (m={len(pooled_results)})",
        n_clusters=n_clusters,
        cluster_stats=cluster_stats,
        raw_features=raw_features_ref,
        c_index=c_index,
    )
    return (
        model_result,
        analysis_binary_frames,
        thresholds,
        len(pooled_results),
        fit_payloads,
    )


def compute_internal_standardized_rrs(
    fit_payloads: Sequence[dict[str, object]],
    exposures: Sequence[str],
) -> dict[str, float]:
    """Average standardized RRs across imputations for internal childhood factors."""
    rr_map: dict[str, float] = {}
    for exposure in exposures:
        rr_values: list[float] = []
        for payload in fit_payloads:
            try:
                rr = _standardized_rr_for_binary_exposure(
                    payload["result"],
                    payload["x_raw"],
                    payload["offset"],
                    payload["groups"],
                    exposure,
                    weights=payload.get("weights"),
                )
            except Exception:
                rr = math.nan
            if np.isfinite(rr):
                rr_values.append(float(rr))
        rr_map[exposure] = float(np.mean(rr_values)) if rr_values else math.nan
    return rr_map


def run_tetrachoric_communality(
    analysis_binary_frames: Sequence[pd.DataFrame],
) -> pd.DataFrame:
    if not COMMUNALITY_SCRIPT.exists():
        raise FileNotFoundError(f"Missing communality helper: {COMMUNALITY_SCRIPT}")

    stacked = pd.concat(analysis_binary_frames, axis=0, ignore_index=True)
    weight_cols = [col for col in ["__weight"] if col in stacked.columns]
    exposure_cols = [
        col for col in stacked.columns if col not in {".imp", "mergeid", *weight_cols}
    ]
    stacked = stacked[[".imp"] + weight_cols + exposure_cols].copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        input_path = tmpdir_path / "livingston_binary_long.csv"
        output_path = tmpdir_path / "livingston_communality.csv"
        stacked.to_csv(input_path, index=False)
        cmd = ["Rscript", str(COMMUNALITY_SCRIPT), str(input_path), str(output_path)]
        logger.info("Running tetrachoric communality helper: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        comm = pd.read_csv(output_path)

    if comm.empty:
        raise RuntimeError("Communality helper returned an empty result.")
    return comm


def compute_weighted_paf_table(
    model_result: ModelResult,
    analysis_binary_frames: Sequence[pd.DataFrame],
    communality_long: pd.DataFrame,
    thresholds: dict[str, float | Mapping[str, float]],
    internal_rr_map: dict[str, float],
    use_external_adult_rr: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pooled_m = _infer_pooled_m(model_result.cov_note, len(analysis_binary_frames))
    logger.info("Computing weighted PAFs with pooled m=%d", pooled_m)

    exposures = [
        col
        for col in ADULTHOOD_VARS
        + EARLY_BINARY_VARS
        + [spec["binary_col"] for spec in CONTINUOUS_CHILDHOOD_SPECS]
        if col in model_result.result.params.index
    ]

    prevalence_map: dict[str, float] = {}
    for var in exposures:
        per_imp_prev = []
        for df in analysis_binary_frames:
            if var not in df.columns:
                continue
            weights = df["__weight"] if "__weight" in df.columns else None
            prev = _weighted_mean(pd.to_numeric(df[var], errors="coerce"), weights)
            if np.isfinite(prev):
                per_imp_prev.append(prev)
        prevalence_map[var] = float(np.mean(per_imp_prev)) if per_imp_prev else math.nan

    communality_mean = communality_long.groupby("variable", as_index=True)[
        "communality"
    ].mean()
    communality_mean = (
        communality_mean.reindex(exposures).fillna(0.0).clip(lower=0.0, upper=1.0)
    )

    threshold_lookup = {
        spec["binary_col"]: _threshold_rule_value(thresholds[spec["raw_col"]])
        for spec in CONTINUOUS_CHILDHOOD_SPECS
    }

    records = []
    for var in exposures:
        beta = float(model_result.result.params.loc[var])
        internal_hr = float(np.exp(beta))
        prevalence = prevalence_map[var]
        if use_external_adult_rr and var in ADULT_EXTERNAL_RR:
            rr_meta = ADULT_EXTERNAL_RR[var]
            estimate_used = float(rr_meta["rr"])
            estimate_type = "external_rr"
            estimate_source = "Lancet 2024 Table 1"
            reference_factor = str(rr_meta["reference_factor"])
            estimate_ci_used = (
                f"[{float(rr_meta['ci_low']):.1f}; {float(rr_meta['ci_high']):.1f}]"
            )
            proxy_note = str(rr_meta["proxy_note"])
        else:
            estimate_used = float(internal_rr_map.get(var, math.nan))
            estimate_type = "internal_standardized_rr"
            estimate_source = (
                "SHARE standardized RR derived from the auxiliary binary cloglog model "
                f"({_infer_pooled_m(model_result.cov_note, len(analysis_binary_frames))} imputations)"
            )
            reference_factor = FACTOR_LABELS.get(
                var, DESCRIPTION_OVERRIDES.get(var, var)
            )
            internal_se = (
                float(model_result.result.bse.loc[var])
                if var in model_result.result.bse.index
                else math.nan
            )
            if np.isfinite(internal_se):
                ci_low = float(np.exp(beta - 1.96 * internal_se))
                ci_high = float(np.exp(beta + 1.96 * internal_se))
                estimate_ci_used = f"HR-based CI [{ci_low:.3f}; {ci_high:.3f}]"
            else:
                estimate_ci_used = ""
            proxy_note = ""

        if not np.isfinite(estimate_used):
            logger.warning(
                "Skipping %s because no finite RR estimate was available.", var
            )
            continue

        raw_paf = (
            prevalence
            * (estimate_used - 1.0)
            / (1.0 + prevalence * (estimate_used - 1.0))
        )
        communality = float(communality_mean.loc[var])
        weight = 1.0 - communality
        weighted_paf = raw_paf * weight
        records.append(
            {
                "variable": var,
                "factor": FACTOR_LABELS.get(var, DESCRIPTION_OVERRIDES.get(var, var)),
                "group": GROUP_MAP[var],
                "prevalence": prevalence,
                "pooled_hr": internal_hr,
                "estimate_used": estimate_used,
                "estimate_type": estimate_type,
                "estimate_source": estimate_source,
                "reference_factor": reference_factor,
                "estimate_ci_used": estimate_ci_used,
                "source_url": LANCET_2024_TABLE_URL
                if estimate_type == "external_rr"
                else "",
                "proxy_note": proxy_note,
                "mean_communality": communality,
                "communality_weight": weight,
                "raw_paf": raw_paf,
                "weighted_paf": weighted_paf,
                "signed_weighted_paf_percent": weighted_paf * 100.0,
                "threshold_value": threshold_lookup.get(var, np.nan),
            }
        )

    factor_df = pd.DataFrame(records)
    factor_df = factor_df.sort_values(
        ["group", "signed_weighted_paf_percent"], ascending=[True, False]
    ).reset_index(drop=True)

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
    group_df = pd.concat([group_df, combined], axis=0, ignore_index=True)

    plot_df = factor_df[["factor", "group", "signed_weighted_paf_percent"]].copy()
    plot_df["abs_weighted_paf_percent"] = plot_df["signed_weighted_paf_percent"].abs()
    plot_df["direction"] = np.where(
        plot_df["signed_weighted_paf_percent"] >= 0, "risk-increasing", "protective"
    )
    plot_df = plot_df.sort_values(
        by=["group", "abs_weighted_paf_percent"],
        ascending=[True, False],
        ignore_index=True,
    )
    plot_df["plot_order"] = np.arange(len(plot_df))

    return factor_df, group_df, plot_df


def save_signed_barplot(plot_df: pd.DataFrame, output_path: Path, title: str) -> None:
    plot_df = plot_df.copy()
    plot_df = plot_df.sort_values(
        ["group", "abs_weighted_paf_percent"], ascending=[True, True], ignore_index=True
    )
    colors = (
        plot_df["group"]
        .map({"Early life": "#7AA95C", "Adulthood": "#4C78A8"})
        .fillna("#808080")
    )

    fig_height = max(5.0, 0.45 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    y = np.arange(len(plot_df))
    ax.barh(y, plot_df["signed_weighted_paf_percent"], color=colors, alpha=0.9)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["factor"])
    ax.set_xlabel("Signed weighted PAF (%)")
    ax.set_title(title)

    for idx, value in enumerate(plot_df["signed_weighted_paf_percent"]):
        ha = "left" if value >= 0 else "right"
        x = value + (0.15 if value >= 0 else -0.15)
        ax.text(x, idx, f"{value:.2f}%", va="center", ha=ha, fontsize=8)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#4C78A8", alpha=0.9, label="Adulthood"),
        plt.Rectangle((0, 0), 1, 1, color="#7AA95C", alpha=0.9, label="Early life"),
    ]
    ax.legend(handles=handles, frameon=False, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _iter_block_items(doc: Document):
    body = doc.element.body
    for child in list(body.iterchildren()):
        if child.tag.endswith("}p"):
            yield Paragraph(child, doc)
        elif child.tag.endswith("}tbl"):
            yield Table(child, doc)


def remove_existing_docx_section(doc: Document, title_prefix: str) -> None:
    body = doc.element.body
    children = list(body.iterchildren())
    i = 0
    while i < len(children):
        child = children[i]
        if child.tag.endswith("}p"):
            para = Paragraph(child, doc)
            if para.text.strip().startswith(title_prefix):
                body.remove(child)
                if i + 1 < len(children) and children[i + 1].tag.endswith("}tbl"):
                    body.remove(children[i + 1])
                break
        i += 1


def append_livingston_model_to_docx(
    model_result: ModelResult, output_path: Path
) -> None:
    if output_path.exists():
        doc = Document(output_path)
    else:
        doc = Document()

    old_title_prefix = "Model 10: Livingston-style weighted PAF model"
    title_prefix = "Model 10: Hybrid weighted PAF auxiliary binary model"
    remove_existing_docx_section(doc, old_title_prefix)
    remove_existing_docx_section(doc, title_prefix)

    rows = _collect_model_rows(
        model_result.result,
        model_result.raw_features,
        DESCRIPTION_OVERRIDES,
        _compute_vif_map(model_result.X),
    )
    rows = _order_model_rows(rows, order_spec=LIVINGSTON_ORDER, const_first=True)
    title = _title_with_counts(
        f"{title_prefix} (internal childhood estimates; adult RRs external, m={_infer_pooled_m(model_result.cov_note, 0)})",
        model_result.y,
    )
    if not math.isnan(model_result.c_index):
        title += f" | C-index={model_result.c_index:.4f}"
    _append_model_table(doc, title, rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)


def main() -> None:
    outputs_dir = ROOT_DIR / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Load analytic inputs.")
    household = load_wave7_household_data()
    longi = load_person_period_data()
    cov_w6 = load_w6_covariates()
    w7_new = load_new_w7_variables()
    final_df = assemble_final_dataset(household, longi, cov_w6, w7_new)

    logger.info("Reuse cached MICE datasets.")
    imputed_list = load_cached_mice_imputations(final_df)

    logger.info("Prepare base frames and compute fixed worst-quartile thresholds.")
    base_frames: list[pd.DataFrame] = []
    ref_age_mean: Optional[float] = None
    for df_imp in imputed_list:
        scores = build_childhood_scores_from_imputed(df_imp)
        base, ref_age_mean = prepare_livingston_base_frame(
            df_imp, scores, ref_age_mean=ref_age_mean
        )
        base_frames.append(_select_entry_row_per_person(base))
    thresholds = compute_fixed_thresholds(base_frames)
    logger.info("Fixed thresholds: %s", thresholds)

    logger.info("Fit Livingston binary decomposition model.")
    livingston_model, analysis_binary_frames, thresholds, pooled_m, fit_payloads = (
        fit_binary_livingston_model(
            imputed_list,
            thresholds,
        )
    )
    logger.info(
        "Livingston model ready | n=%d | events=%d | pooled m=%d",
        int(pd.Series(livingston_model.y).dropna().shape[0]),
        int(pd.Series(livingston_model.y).dropna().sum()),
        pooled_m,
    )

    logger.info("Build person-level binary frames for prevalence and communality.")
    person_level_binary_frames = build_person_level_binary_frames(
        base_frames, thresholds
    )

    logger.info("Compute tetrachoric communalities on person-level SHARE entry data.")
    communality_long = run_tetrachoric_communality(person_level_binary_frames)

    internal_rr_exposures = [
        var
        for var in ADULTHOOD_VARS
        + EARLY_BINARY_VARS
        + [spec["binary_col"] for spec in CONTINUOUS_CHILDHOOD_SPECS]
    ]
    logger.info("Compute internal standardized RRs for all study factors.")
    internal_rr_map = compute_internal_standardized_rrs(
        fit_payloads, internal_rr_exposures
    )
    logger.info("Internal standardized RRs: %s", internal_rr_map)

    logger.info("Compute weighted PAF tables.")
    factor_df, group_df, plot_df = compute_weighted_paf_table(
        livingston_model,
        person_level_binary_frames,
        communality_long,
        thresholds,
        internal_rr_map,
        use_external_adult_rr=True,
    )

    logger.info("Compute SHARE-only standardized RR weighted PAF tables.")
    factor_df_share_rr, group_df_share_rr, plot_df_share_rr = (
        compute_weighted_paf_table(
            livingston_model,
            person_level_binary_frames,
            communality_long,
            thresholds,
            internal_rr_map,
            use_external_adult_rr=False,
        )
    )

    factor_path = outputs_dir / "weighted_paf_livingston.csv"
    group_path = outputs_dir / "weighted_paf_livingston_groups.csv"
    plot_path = outputs_dir / "weighted_paf_livingston_plot.csv"
    source_path = outputs_dir / "weighted_paf_livingston_rr_sources.csv"
    fig_path = outputs_dir / "weighted_paf_livingston.png"
    factor_path_share_rr = outputs_dir / "weighted_paf_share_rr.csv"
    group_path_share_rr = outputs_dir / "weighted_paf_share_rr_groups.csv"
    plot_path_share_rr = outputs_dir / "weighted_paf_share_rr_plot.csv"
    source_path_share_rr = outputs_dir / "weighted_paf_share_rr_rr_sources.csv"
    fig_path_share_rr = outputs_dir / "weighted_paf_share_rr.png"

    factor_df.to_csv(factor_path, index=False)
    group_df.to_csv(group_path, index=False)
    plot_df.to_csv(plot_path, index=False)
    factor_df[
        [
            "variable",
            "factor",
            "group",
            "estimate_used",
            "estimate_type",
            "estimate_source",
            "reference_factor",
            "estimate_ci_used",
            "source_url",
            "proxy_note",
        ]
    ].to_csv(source_path, index=False)
    save_signed_barplot(
        plot_df, fig_path, "Adapted Livingston-style hybrid weighted PAF"
    )

    factor_df_share_rr.to_csv(factor_path_share_rr, index=False)
    group_df_share_rr.to_csv(group_path_share_rr, index=False)
    plot_df_share_rr.to_csv(plot_path_share_rr, index=False)
    factor_df_share_rr[
        [
            "variable",
            "factor",
            "group",
            "estimate_used",
            "estimate_type",
            "estimate_source",
            "reference_factor",
            "estimate_ci_used",
            "source_url",
            "proxy_note",
        ]
    ].to_csv(source_path_share_rr, index=False)
    save_signed_barplot(
        plot_df_share_rr, fig_path_share_rr, "SHARE-only standardized RR weighted PAF"
    )

    logger.info("Append decomposition-only binary model to DOCX.")
    append_livingston_model_to_docx(
        livingston_model, outputs_dir / "model_summaries.docx"
    )

    logger.info("Weighted Livingston PAF exports written:")
    logger.info("  %s", factor_path)
    logger.info("  %s", group_path)
    logger.info("  %s", plot_path)
    logger.info("  %s", source_path)
    logger.info("  %s", fig_path)
    logger.info("SHARE-only RR weighted PAF exports written:")
    logger.info("  %s", factor_path_share_rr)
    logger.info("  %s", group_path_share_rr)
    logger.info("  %s", plot_path_share_rr)
    logger.info("  %s", source_path_share_rr)
    logger.info("  %s", fig_path_share_rr)


if __name__ == "__main__":
    main()
