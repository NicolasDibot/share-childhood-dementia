"""
Generate a Lancet-formatted results package for the childhood dementia article.

Rules implemented here:
- clean 4-item childhood financial strain score;
- wave phase included in the primary model and in the auxiliary PAF model;
- middle-dot decimal formatting in Word tables/figure text;
- measure-appropriate precision and Lancet-style p-value formatting;
- JPEG figures at 300 dpi.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.transforms import blended_transform_factory
from scipy.stats import chi2_contingency

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import books_ord_binarized_full_model as books_model  # noqa: E402
import finance_clean_sensitivity as finance_clean  # noqa: E402
from merge_w7_dem_longi import (  # noqa: E402
    _add_parental_discrimination_any,
    _compute_vif_map,
    _fit_glm_cluster,
    assemble_final_dataset,
    build_mice_input_frame_interview,
    build_mice_input_frame_person,
    drop_event_separation_columns,
    pool_glm_results,
    remove_zero_variance_columns,
)
from paf_share_rr_w7_target import (  # noqa: E402
    _observed_share_map,
    apply_frozen_childhood_score_models,
    build_w7_target_raw_frame,
)
from paf_w7wt_country_groups import (  # noqa: E402
    ALL_INTEREST,
    ANALYTIC_COUNTRIES,
    SIGNIFICANT_ONLY,
    _write_tables,
)
from plot_childhood_paf_maps import _draw_map, _load_features  # noqa: E402
from weighted_paf_livingston import (  # noqa: E402
    FACTOR_LABELS,
    GROUP_MAP,
    ROOT_DIR,
    W7_WEIGHT_COL,
    _country_dummies,
    _select_entry_row_per_person,
    add_livingston_binary_exposures,
    attach_personal_weights,
    build_person_level_binary_frames,
    compute_fixed_thresholds,
    compute_internal_standardized_rrs,
    load_cached_mice_imputations,
    load_w7_personal_weights,
    prepare_livingston_base_frame,
)

OUT_DIR = ROOT_DIR / "outputs" / "article_clean4_lancet"
FINANCE_DIR = ROOT_DIR / "outputs" / "finance_clean_sensitivity"
MAIN_MODEL_PATH = FINANCE_DIR / "main_model_clean_finance_coefficients.csv"
SUMMARY_PATH = FINANCE_DIR / "summary.csv"
BASELINE_PATH = ROOT_DIR / "outputs" / "baseline_entry_descriptives.csv"

DOCX_PATH = OUT_DIR / "clean4_phase_lancet_tables_figures.docx"
FOREST_JPEG = OUT_DIR / "figure1_forest_clean4_phase_300dpi.jpg"
MAP_JPEG = OUT_DIR / "figure2_country_paf_clean4_phase_300dpi.jpg"
FLOW_FIGURE_PATH = OUT_DIR / "figure_s1_study_flow_300dpi.jpg"
XGB_IMPORTANCE_FIGURE = OUT_DIR / "figure_s2_xgb_importance_300dpi.jpg"
SHAP_FIGURE = OUT_DIR / "figure_s3_shap_summary_300dpi.jpg"

PAF_PREFIX = "article_clean4_lancet/paf_w7wt_clean4_phase"
OVERALL_PAF_PATH = OUT_DIR / "paf_w7target_clean4_phase_overall.csv"
OVERALL_GROUP_PATH = OUT_DIR / "paf_w7target_clean4_phase_overall_groups.csv"
RR_PATH = OUT_DIR / "paf_clean4_phase_standardized_rr.csv"
THRESHOLD_PATH = OUT_DIR / "clean4_phase_thresholds.csv"
COUNTRY_SUMMARY_PATH = OUT_DIR / "paf_w7wt_clean4_phase_country_summary.csv"
COUNTRY_GROUP_SUMMARY_PATH = OUT_DIR / "paf_w7wt_clean4_phase_country_group_summary.csv"
VIF_PATH = OUT_DIR / "vif_clean4_phase.csv"
COMPLETE_CASE_PATH = OUT_DIR / "complete_case_clean4_phase_coefficients.csv"
MODEL1_PATH = OUT_DIR / "model1_clean4_phase_coefficients.csv"
SENSITIVITY_PATH = OUT_DIR / "sensitivity_clean4_phase_coefficients.csv"
SENSITIVITY_STATS_PATH = OUT_DIR / "sensitivity_clean4_phase_stats.csv"
FIGURE_FONT = "Arial"

PRIMARY_SPEC = finance_clean.FINANCE_SPECS[0]

DISPLAY_ORDER = [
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
    "annees_educ_ge9",
    "score_logement_enf_z",
    "score_sante_enf_z",
    "score_finance_enf_z",
    "score_violences_enf_z",
    "books_0_10_vs_more",
    "parental_discrimination_any",
]

MODEL_LABELS = {
    "age_w6_c": "Age, per year",
    "ragender_1": "Sex (0=woman, 1=man)",
    "phactiv_w6": "Physical inactivity",
    "inactif_social_w6": "Social inactivity",
    "hypertension_w6": "Hypertension",
    "hypercholesterolemie": "Hypercholesterolemia",
    "diabete_w6": "Diabetes",
    "bonne_audition_w6": "Poor hearing",
    "depression_w6": "Depression",
    "obese_w6": "Obesity",
    "drinking_w6": "Excessive alcohol",
    "tabagisme_w6_1": "Current smoking",
    "annees_educ_ge9": "Low education",
    "score_logement_enf_z": "Childhood housing adversity, per SD",
    "score_sante_enf_z": "Childhood health adversity, per SD",
    "score_finance_enf_z": "Childhood financial strain, clean 4-item score, per SD",
    "score_violences_enf_z": "Childhood violence, per SD",
    "books_0_10_vs_more": "Deprived cultural context, 0–10 books",
    "parental_discrimination_any": "Parents discriminated against",
}

PAF_ORDER = [
    "Physical inactivity",
    "Social inactivity",
    "Diabetes",
    "Poor hearing",
    "Depression",
    "Obesity",
    "Current smoking",
    "Low education",
    "Childhood housing adversity (worst quartile)",
    "Childhood health adversity (worst quartile)",
    "Childhood financial strain (worst quartile)",
    "Childhood violence (worst quartile)",
    "Childhood deprived cultural context",
]


def set_figure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FIGURE_FONT, "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def _middle_dot(text: object) -> str:
    return str(text).replace(".", "·")


def _middle_dot_two_decimals(text: object) -> str:
    value = _middle_dot(text)

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0).replace("·", ".")
        return f"{float(raw):.2f}".replace(".", "·")

    return re.sub(r"(?<!<)(?<!\d)-?\d+[·.]\d+(?!\d)", _replace, value)


def fmt_num(value: object, digits: int = 2) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(val):
        return ""
    return f"{val:.{digits}f}".replace(".", "·")


def fmt_int(value: object) -> str:
    try:
        return f"{int(round(float(value))):,}".replace(",", " ")
    except (TypeError, ValueError):
        return ""


def fmt_p(value: object) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(val):
        return ""
    if val < 0.0001:
        return "<0·0001"
    if val == 0:
        return "0"
    exponent = math.floor(math.log10(abs(val)))
    decimals = min(4, max(0, 1 - exponent))
    return fmt_num(val, decimals)


def fmt_ci(hr: object, low: object, high: object) -> str:
    return f"{fmt_num(hr)} ({fmt_num(low)}-{fmt_num(high)})"


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_cell_text(cell, text: object, *, bold: bool = False, size: int = 8) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run("" if text is None else str(text))
    run.bold = bold
    run.font.size = Pt(size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(
    doc: Document,
    df: pd.DataFrame,
    title: str,
    note: str | None = None,
    *,
    max_rows: int | None = None,
) -> None:
    doc.add_paragraph(title, style="Heading 2")
    show = df.copy()
    if max_rows is not None:
        show = show.head(max_rows)
    table = doc.add_table(rows=1, cols=len(show.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for idx, col in enumerate(show.columns):
        _set_cell_text(table.rows[0].cells[idx], col, bold=True, size=7)
        _set_cell_shading(table.rows[0].cells[idx], "D9EAF7")
    for _, row in show.iterrows():
        cells = table.add_row().cells
        for idx, col in enumerate(show.columns):
            _set_cell_text(cells[idx], row[col], size=7)
    if note:
        p = doc.add_paragraph(note)
        p.style = doc.styles["Normal"]
        for run in p.runs:
            run.font.size = Pt(8)


def load_final_dataset() -> pd.DataFrame:
    household = books_model.load_wave7_household_data()
    longi = books_model.load_person_period_data()
    cov_w6 = books_model.load_w6_covariates()
    w7_new = books_model.load_new_w7_variables()
    return assemble_final_dataset(household, longi, cov_w6, w7_new)


def _phase_dummies(series: pd.Series, categories: Sequence[str]) -> pd.DataFrame:
    phase_text = pd.to_numeric(series, errors="coerce").astype("Int64").astype("string")
    cat = pd.Categorical(phase_text, categories=list(categories))
    dummies = pd.get_dummies(cat, prefix="phase_t0", drop_first=True, dtype=float)
    dummies.index = series.index
    return dummies


def fit_binary_paf_model_with_phase(
    prepared_frames: Sequence[pd.DataFrame],
    thresholds: dict[str, object],
    exposure_vars: Sequence[str],
) -> tuple[object, list[dict[str, object]]]:
    pooled_results = []
    fit_payloads: list[dict[str, object]] = []
    ref_cols: list[str] | None = None
    ref_index: pd.Index | None = None
    cov_note = ""
    country_categories = ANALYTIC_COUNTRIES
    phase_categories = sorted(
        {
            str(int(v))
            for frame in prepared_frames
            for v in pd.to_numeric(frame.get("phase_t0"), errors="coerce")
            .dropna()
            .unique()
        },
        key=lambda x: int(x),
    )

    for imp_idx, base in enumerate(prepared_frames, start=1):
        df_comp = add_livingston_binary_exposures(base.copy(), thresholds)
        df_comp = df_comp.loc[df_comp["country_t0"].isin(ANALYTIC_COUNTRIES)].copy()

        country_dummies = _country_dummies(
            df_comp["country_t0"].astype("string"), country_categories
        )
        phase_dummies = _phase_dummies(df_comp["phase_t0"], phase_categories)
        covariates = ["age_w6_c", "ragender"]
        x_raw = pd.concat(
            [
                df_comp[[*covariates, *exposure_vars]].copy(),
                country_dummies,
                phase_dummies,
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
            x = sm.add_constant(x_raw, has_constant="add").astype(float)
            mask = (
                np.isfinite(y)
                & np.isfinite(offset)
                & np.all(np.isfinite(x.values), axis=1)
            )
            x = x.loc[mask]
            y = y.loc[mask].astype(int)
            offset = offset.loc[mask]
            groups = groups.loc[mask]
            x_raw = x_raw.loc[mask]
            if weights is not None:
                weights = weights.loc[mask]

            x, dropped_zero = remove_zero_variance_columns(x)
            x, dropped_sep = drop_event_separation_columns(x, y, reference=x_raw)
            if dropped_zero or dropped_sep:
                x_raw = x_raw.drop(
                    columns=[*dropped_zero, *dropped_sep], errors="ignore"
                )
            ref_cols = x.columns.tolist()
            ref_index = x.index
        else:
            if ref_cols is None or ref_index is None:
                raise RuntimeError("Reference model design missing.")
            feature_cols = [col for col in ref_cols if col != "const"]
            x_raw = x_raw.reindex(columns=feature_cols, fill_value=0).loc[ref_index]
            y = y.loc[ref_index].astype(int)
            offset = offset.loc[ref_index]
            groups = groups.loc[ref_index]
            if weights is not None:
                weights = weights.loc[ref_index]
            x = (
                sm.add_constant(x_raw, has_constant="add")
                .astype(float)
                .reindex(columns=ref_cols, fill_value=0)
            )

        result, cov_note, _, _ = _fit_glm_cluster(x, y, offset, groups)
        pooled_results.append(result)
        fit_payloads.append(
            {
                "result": result,
                "x_raw": x_raw.copy(),
                "offset": offset.copy(),
                "groups": groups.copy(),
                "weights": None if weights is None else weights.copy(),
            }
        )

    pooled = pool_glm_results(pooled_results)
    pooled.cov_note = f"{cov_note} | MICE pooled (m={len(pooled_results)}) | adjusted for country and wave phase"
    return pooled, fit_payloads


def _threshold_rows(thresholds: Mapping[str, object]) -> pd.DataFrame:
    rows = []
    for key, value in thresholds.items():
        if isinstance(value, Mapping):
            rows.append(
                {
                    "score": key,
                    "raw_quantile": value.get("raw_quantile"),
                    "tie_safe_cut": value.get("tie_safe_cut"),
                    "epsilon": value.get("epsilon"),
                }
            )
        else:
            rows.append(
                {
                    "score": key,
                    "raw_quantile": value,
                    "tie_safe_cut": value,
                    "epsilon": math.nan,
                }
            )
    return pd.DataFrame(rows)


def build_clean_phase_paf_outputs(
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expected = [
        OVERALL_PAF_PATH,
        OVERALL_GROUP_PATH,
        COUNTRY_SUMMARY_PATH,
        COUNTRY_GROUP_SUMMARY_PATH,
        RR_PATH,
    ]
    if not force and all(path.exists() for path in expected):
        return (
            pd.read_csv(OVERALL_PAF_PATH),
            pd.read_csv(OVERALL_GROUP_PATH),
            pd.read_csv(COUNTRY_SUMMARY_PATH),
            pd.read_csv(COUNTRY_GROUP_SUMMARY_PATH),
        )

    final_df = load_final_dataset()
    imputed_list = load_cached_mice_imputations(final_df)
    weights = load_w7_personal_weights()
    imputed_list = attach_personal_weights(
        imputed_list, weights, weight_col=W7_WEIGHT_COL
    )

    frozen_reference_frames = [
        finance_clean._ensure_childhood_score_inputs(
            _select_entry_row_per_person(df_imp)
        )
        for df_imp in imputed_list
    ]
    score_models = finance_clean._derive_score_models(
        frozen_reference_frames, PRIMARY_SPEC
    )

    prepared_frames: list[pd.DataFrame] = []
    entry_frames: list[pd.DataFrame] = []
    ref_age_mean = None
    for df_imp in imputed_list:
        df_raw = finance_clean._add_clean_finance_inputs(
            finance_clean._ensure_childhood_score_inputs(df_imp),
            PRIMARY_SPEC.include_cc736_yes,
        )
        frozen_scores = apply_frozen_childhood_score_models(df_raw, score_models)
        for col in frozen_scores.columns:
            if col != "mergeid":
                df_raw[col] = frozen_scores[col]
        base, ref_age_mean = prepare_livingston_base_frame(
            df_raw, frozen_scores, ref_age_mean=ref_age_mean
        )
        base = _add_parental_discrimination_any(base)
        base = base.loc[base["country_t0"].isin(ANALYTIC_COUNTRIES)].copy()
        prepared_frames.append(base)
        entry_frames.append(_select_entry_row_per_person(base))

    thresholds = compute_fixed_thresholds(entry_frames)
    _threshold_rows(thresholds).to_csv(THRESHOLD_PATH, index=False)

    _, all_payloads = fit_binary_paf_model_with_phase(
        prepared_frames, thresholds, ALL_INTEREST
    )
    all_rr = compute_internal_standardized_rrs(all_payloads, ALL_INTEREST)
    sig_rr = {var: all_rr[var] for var in SIGNIFICANT_ONLY}
    pd.DataFrame(
        [
            {
                "variable": var,
                "factor": FACTOR_LABELS.get(var, var),
                "group": GROUP_MAP.get(var, ""),
                "standardized_rr": sig_rr.get(var),
            }
            for var in SIGNIFICANT_ONLY
        ]
    ).to_csv(RR_PATH, index=False)

    w7_raw = build_w7_target_raw_frame()
    w7_raw = finance_clean._add_clean_finance_inputs(
        finance_clean._ensure_childhood_score_inputs(w7_raw),
        PRIMARY_SPEC.include_cc736_yes,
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
                for col in [".imp", "mergeid", "__weight", *SIGNIFICANT_ONLY]
                if col in frame.columns
            ]
        ].copy()
        for frame in person_frames
    ]
    observed_share = _observed_share_map(person_frames[0])
    overall, overall_groups = finance_clean._factor_table(
        person_frames, sig_rr, observed_share
    )
    overall.to_csv(OVERALL_PAF_PATH, index=False)
    overall_groups.to_csv(OVERALL_GROUP_PATH, index=False)

    country_summary, country_group_summary = _write_tables(
        entry_frames,
        thresholds,
        SIGNIFICANT_ONLY,
        sig_rr,
        PAF_PREFIX,
    )
    return overall, overall_groups, country_summary, country_group_summary


def make_forest_plot(model_df: pd.DataFrame) -> None:
    set_figure_style()
    plot_df = model_df.loc[model_df["variable"].isin(DISPLAY_ORDER)].copy()
    plot_df = plot_df.sort_values(
        ["hr", "variable"], ascending=[False, True]
    ).reset_index(drop=True)
    labels = [MODEL_LABELS.get(var, var) for var in plot_df["variable"]]
    y = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(8.9, 7.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for yi, row in zip(y, plot_df.itertuples(index=False), strict=True):
        significant = (
            bool(float(row.p_value) < 0.05)
            if np.isfinite(float(row.p_value))
            else False
        )
        ax.errorbar(
            row.hr,
            yi,
            xerr=[[row.hr - row.ci_low], [row.ci_high - row.hr]],
            fmt="s",
            color="black",
            ecolor="black",
            markerfacecolor="black" if significant else "white",
            markeredgecolor="black",
            markeredgewidth=0.9,
            elinewidth=1.0,
            markersize=5.2,
            capsize=0,
            zorder=3,
        )
    ax.axvline(1.0, color="black", linewidth=0.9, linestyle="--", zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.55, 4.15)
    ticks = [0.6, 1.0, 2.0, 3.0]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _pos: fmt_num(
                value, 0 if abs(value - round(value)) < 1e-6 else 2
            )
        )
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Hazard ratio (95% CI)", fontsize=9)
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors="black", length=3.0, width=0.7)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("black")
    ax.spines["bottom"].set_linewidth(0.8)

    text_transform = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(
        1.02,
        -0.64,
        "HR (95% CI)",
        transform=text_transform,
        fontsize=8,
        weight="bold",
        ha="left",
    )
    ax.text(
        1.52, -0.64, "p", transform=text_transform, fontsize=8, weight="bold", ha="left"
    )
    for yi, row in zip(y, plot_df.itertuples(index=False), strict=True):
        ax.text(
            1.02,
            yi,
            fmt_ci(row.hr, row.ci_low, row.ci_high),
            transform=text_transform,
            fontsize=8,
            va="center",
            ha="left",
        )
        ax.text(
            1.52,
            yi,
            fmt_p(row.p_value),
            transform=text_transform,
            fontsize=8,
            va="center",
            ha="left",
        )
    ax.set_title("")
    fig.text(
        0.5,
        0.958,
        "Full model with clean 4-item financial strain (MICE pooled m=19)",
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        color="black",
    )
    fig.text(
        0.5,
        0.928,
        f"Complementary log-log model; country and wave-phase fixed effects included but not shown | C-index={fmt_num(plot_df['c_index'].iloc[0], 2)}",
        ha="center",
        va="center",
        fontsize=8.5,
        color="black",
    )
    fig.subplots_adjust(left=0.37, right=0.62, top=0.88, bottom=0.08)
    fig.savefig(FOREST_JPEG, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)


def _replace_axis_decimal_labels(fig: plt.Figure) -> None:
    def _tick_fmt(value: float, _pos: int) -> str:
        if not np.isfinite(value):
            return ""
        digits = 0 if abs(value - round(value)) < 1e-6 else 2
        return fmt_num(value, digits)

    for ax in fig.axes:
        ax.xaxis.set_major_formatter(FuncFormatter(_tick_fmt))
        ax.yaxis.set_major_formatter(FuncFormatter(_tick_fmt))
        for collection in ax.collections:
            colorbar = getattr(collection, "colorbar", None)
            if colorbar is not None:
                colorbar.formatter = FuncFormatter(_tick_fmt)
                colorbar.update_ticks()
    fig.canvas.draw()


def make_country_map(country_summary: pd.DataFrame) -> None:
    set_figure_style()
    pivot = country_summary.pivot_table(
        index="Stratum",
        columns="PAF group",
        values="Adjusted weighted PAF (%)",
        aggfunc="first",
    ).reset_index()
    pivot = pivot.rename(columns={"Stratum": "Country"})
    pivot["Childhood share of total PAF (%)"] = (
        pivot["Early life"] / pivot["Total"] * 100.0
    )

    value_sets = [
        dict(zip(pivot["Country"], pivot["Early life"])),
        dict(zip(pivot["Country"], pivot["Adulthood"])),
        dict(zip(pivot["Country"], pivot["Total"])),
    ]
    features = _load_features()
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 6.2))
    fig.patch.set_facecolor("white")
    panels = [
        (
            "Childhood adjusted PAF",
            "Significant childhood factors only",
            "Adjusted childhood PAF (%)",
            "Reds",
        ),
        (
            "Adulthood adjusted PAF",
            "Significant adulthood factors only",
            "Adjusted adulthood PAF (%)",
            "Blues",
        ),
        (
            "Total adjusted PAF",
            "All significant risk factors",
            "Adjusted total PAF (%)",
            "Purples",
        ),
    ]
    map_collections = []
    for ax, values, (title, subtitle, cbar, cmap_name) in zip(
        axes, value_sets, panels, strict=True
    ):
        map_collections.append(
            _draw_map(
                ax,
                features,
                values,
                Normalize(vmin=min(values.values()), vmax=max(values.values())),
                plt.get_cmap(cmap_name),
                title,
                subtitle,
                cbar,
                show_israel_inset=True,
                show_israel_value=False,
            )
        )
    fig.suptitle(
        "Country-specific population attributable fractions", fontsize=13, weight="bold"
    )
    fig.text(
        0.02,
        0.018,
        "Values use W7 personal weights and adjusted PAFs with communality correction; "
        "RR estimates were adjusted for age, sex, country, and wave phase. "
        "Geometry: Natural Earth 1:50m.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )
    _replace_axis_decimal_labels(fig)
    for collection in map_collections:
        colorbar = collection.colorbar
        ticks = colorbar.get_ticks()
        colorbar.set_ticks(ticks)
        colorbar.set_ticklabels(
            [
                fmt_num(value, 0 if abs(value - round(value)) < 1e-6 else 2)
                for value in ticks
            ]
        )
    fig.savefig(MAP_JPEG, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)


def make_country_bar_fallback(country_summary: pd.DataFrame) -> None:
    set_figure_style()
    pivot = country_summary.pivot_table(
        index="Stratum",
        columns="PAF group",
        values="Adjusted weighted PAF (%)",
        aggfunc="first",
    ).reset_index()
    pivot = pivot.sort_values("Total", ascending=True)
    y = np.arange(len(pivot))
    fig, ax = plt.subplots(figsize=(8.0, 8.2))
    ax.barh(y, pivot["Adulthood"], color="#7aa6c2", label="Adulthood")
    ax.barh(
        y,
        pivot["Early life"],
        left=pivot["Adulthood"],
        color="#c95f5f",
        label="Early life",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(pivot["Stratum"], fontsize=8)
    ax.set_xlabel("Adjusted PAF (%)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.5)
    ax.set_xticklabels([_middle_dot(t.get_text()) for t in ax.get_xticklabels()])
    fig.savefig(MAP_JPEG, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)


def _format_baseline_text(counts: Mapping[str, int], denominator: int) -> str:
    parts = []
    for key in ["0", "1", "NA"]:
        count = counts.get(key, 0)
        pct = (count / denominator * 100.0) if denominator else math.nan
        parts.append(f"{key}: {fmt_int(count)} ({fmt_num(pct)}%)")
    return "; ".join(parts)


def clean_finance_baseline_row(threshold: float) -> dict[str, str]:
    final_df = load_final_dataset()
    person = build_mice_input_frame_person(final_df)
    scores = finance_clean._compute_clean_finance_scores(person, PRIMARY_SPEC)
    clean_score = pd.to_numeric(scores["score_finance_enf"], errors="coerce")
    worst = pd.Series(pd.NA, index=person.index, dtype="Float64")
    worst.loc[clean_score.notna()] = (
        clean_score.loc[clean_score.notna()] >= threshold
    ).astype(float)

    event_any = (
        pd.to_numeric(final_df["event_01"], errors="coerce")
        .groupby(final_df["mergeid"].astype(str))
        .max()
    )
    person = person.copy()
    person["__event_any"] = (
        person["mergeid"].astype(str).map(event_any).fillna(0).astype(int)
    )
    person["__finance_worst"] = worst

    def counts_for(mask: pd.Series) -> dict[str, int]:
        values = person.loc[mask, "__finance_worst"]
        return {
            "0": int((values == 0).sum()),
            "1": int((values == 1).sum()),
            "NA": int(values.isna().sum()),
        }

    total_mask = pd.Series(True, index=person.index)
    dem_mask = person["__event_any"].eq(1)
    non_mask = person["__event_any"].eq(0)
    table_counts = pd.crosstab(
        person.loc[person["__finance_worst"].notna(), "__event_any"],
        person.loc[person["__finance_worst"].notna(), "__finance_worst"],
    )
    p_value = math.nan
    if table_counts.shape == (2, 2):
        p_value = float(chi2_contingency(table_counts)[1])

    missing = int(person["__finance_worst"].isna().sum())
    return {
        "Description": "Childhood financial strain (clean 4-item score, worst quartile)",
        "Missing (n)": fmt_int(missing),
        "Missing (%)": f"{fmt_num(missing / len(person) * 100.0)}%",
        "Total (n=46338)": _format_baseline_text(counts_for(total_mask), len(person)),
        "Incident dementia (n=2702)": _format_baseline_text(
            counts_for(dem_mask), int(dem_mask.sum())
        ),
        "Non-dementia (n=43636)": _format_baseline_text(
            counts_for(non_mask), int(non_mask.sum())
        ),
        "p_value": fmt_p(p_value),
    }


def make_table1() -> pd.DataFrame:
    baseline = pd.read_csv(BASELINE_PATH)
    if THRESHOLD_PATH.exists():
        thresholds = pd.read_csv(THRESHOLD_PATH)
        finance_threshold = float(
            thresholds.loc[
                thresholds["score"].eq("score_finance_enf"), "raw_quantile"
            ].iloc[0]
        )
    else:
        finance_threshold = float(
            pd.read_csv(SUMMARY_PATH).loc[0, "threshold_raw_quantile"]
        )
    replacement = clean_finance_baseline_row(finance_threshold)
    mask = baseline["Description"].eq("Childhood financial strain (PCA)")
    if mask.any():
        for col, value in replacement.items():
            baseline.loc[mask, col] = value
    else:
        baseline = pd.concat([baseline, pd.DataFrame([replacement])], ignore_index=True)
    for col in baseline.columns:
        baseline[col] = baseline[col].map(_middle_dot_two_decimals)
    return baseline


def make_main_model_table(model_df: pd.DataFrame) -> pd.DataFrame:
    display = model_df.loc[model_df["variable"].isin(DISPLAY_ORDER)].copy()
    display["_order"] = display["variable"].map(
        {var: idx for idx, var in enumerate(DISPLAY_ORDER)}
    )
    display = display.sort_values("_order")
    return pd.DataFrame(
        {
            "Factor": [MODEL_LABELS.get(var, var) for var in display["variable"]],
            "HR (95% CI)": [
                fmt_ci(row.hr, row.ci_low, row.ci_high)
                for row in display.itertuples(index=False)
            ],
            "p value": [fmt_p(value) for value in display["p_value"]],
        }
    )


def make_phase_effect_table(model_df: pd.DataFrame) -> pd.DataFrame:
    phase = model_df.loc[model_df["variable"].str.startswith("phase_t0_")].copy()
    phase["_phase"] = phase["variable"].str.replace("phase_t0_", "Wave ", regex=False)
    return pd.DataFrame(
        {
            "Phase effect": phase["_phase"],
            "HR (95% CI)": [
                fmt_ci(row.hr, row.ci_low, row.ci_high)
                for row in phase.itertuples(index=False)
            ],
            "p value": [fmt_p(value) for value in phase["p_value"]],
        }
    )


def make_paf_table(overall: pd.DataFrame) -> pd.DataFrame:
    paf = overall.copy()
    paf["_order"] = (
        paf["Factor"].map({name: idx for idx, name in enumerate(PAF_ORDER)}).fillna(99)
    )
    paf = paf.sort_values("_order")
    return pd.DataFrame(
        {
            "Factor": paf["Factor"],
            "Group": paf["Group"],
            "Weighted prevalence": [fmt_num(x) for x in paf["Weighted prevalence"]],
            "Adjusted RR": [fmt_num(x) for x in paf["Longitudinal adjusted RR"]],
            "Communality": [fmt_num(x) for x in paf["Weighted communality"]],
            "Adjusted PAF (%)": [fmt_num(x) for x in paf["Weighted PAF (%)"]],
        }
    )


def make_group_table(overall_groups: pd.DataFrame) -> pd.DataFrame:
    group = overall_groups.copy()
    label_map = {"Combined life-course attributable total": "Total"}
    group["group"] = group["group"].replace(label_map)
    order = {"Adulthood": 0, "Early life": 1, "Total": 2}
    group["_order"] = group["group"].map(order)
    group = group.sort_values("_order")
    return pd.DataFrame(
        {
            "PAF group": group["group"],
            "Raw PAF (%)": [fmt_num(x * 100.0) for x in group["raw_paf"]],
            "Adjusted PAF (%)": [
                fmt_num(x) for x in group["signed_weighted_paf_percent"]
            ],
        }
    )


def make_country_summary_table(country_summary: pd.DataFrame) -> pd.DataFrame:
    pivot = country_summary.pivot_table(
        index="Stratum",
        columns="PAF group",
        values="Adjusted weighted PAF (%)",
        aggfunc="first",
    ).reset_index()
    pivot["Childhood share (%)"] = pivot["Early life"] / pivot["Total"] * 100.0
    pivot = pivot.sort_values("Total", ascending=False)
    return pd.DataFrame(
        {
            "Country": pivot["Stratum"],
            "Childhood PAF (%)": [fmt_num(x) for x in pivot["Early life"]],
            "Adulthood PAF (%)": [fmt_num(x) for x in pivot["Adulthood"]],
            "Total PAF (%)": [fmt_num(x) for x in pivot["Total"]],
            "Childhood share (%)": [fmt_num(x) for x in pivot["Childhood share (%)"]],
        }
    )


def make_country_group_table(country_group_summary: pd.DataFrame) -> pd.DataFrame:
    pivot = country_group_summary.pivot_table(
        index=["Stratum", "Countries"],
        columns="PAF group",
        values="Adjusted weighted PAF (%)",
        aggfunc="first",
    ).reset_index()
    pivot["Childhood share (%)"] = pivot["Early life"] / pivot["Total"] * 100.0
    group_labels = {
        "Est": "East",
        "Nord": "North",
        "Ouest": "West",
        "Sud": "South",
    }
    return pd.DataFrame(
        {
            "Country group": pivot["Stratum"].replace(group_labels),
            "Countries": pivot["Countries"].map(lambda x: str(x).replace(", ", "; ")),
            "Childhood PAF (%)": [fmt_num(x) for x in pivot["Early life"]],
            "Adulthood PAF (%)": [fmt_num(x) for x in pivot["Adulthood"]],
            "Total PAF (%)": [fmt_num(x) for x in pivot["Total"]],
            "Childhood share (%)": [fmt_num(x) for x in pivot["Childhood share (%)"]],
        }
    )


def make_finance_sensitivity_table() -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY_PATH)
    return pd.DataFrame(
        {
            "Score specification": [
                "Clean 4-item financial strain",
                "Clean 3-item direct financial strain",
            ],
            "Main model HR for financial strain": [
                fmt_num(x) for x in summary["main_hr_finance"]
            ],
            "p value": [fmt_p(x) for x in summary["main_p_finance"]],
            "HR for 0-10 books": [fmt_num(x) for x in summary["main_hr_books_0_10"]],
            "C-index": [fmt_num(x) for x in summary["c_index"]],
        }
    )


def make_finance_definition_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Item": "Family financially poor or average vs well-off",
                "Coding": "well-off=0; average=1; poor=2",
                "Missing handling": "missing, refusal and don't know treated as missing",
            },
            {
                "Item": "Moved due to financial difficulties",
                "Coding": "no=0; yes=1",
                "Missing handling": "missing, refusal and don't know treated as missing",
            },
            {
                "Item": "Received help from relatives due to financial difficulties",
                "Coding": "no=0; yes=1",
                "Missing handling": "missing, refusal and don't know treated as missing",
            },
            {
                "Item": "Father had no job",
                "Coding": "no=0; yes=1",
                "Missing handling": "never lived with father/father not alive, father never worked/disabled, missing and refusal treated as missing",
            },
        ]
    )


def figure_label(feature: str) -> str:
    labels = {
        "batha": "Bathing",
        "shopa": "Shopping",
        "housewka": "Household chores",
        "mealsa": "Preparing meals",
        "beda": "Getting in or out of bed",
        "moneya": "Managing money",
        "dressa": "Dressing",
        "toilta": "Toileting",
        "medsa": "Taking medication",
        "mapa": "Finding one's way",
        "eata": "Eating",
        "pusha": "Pushing or pulling large objects",
        "phonea": "Using telephone",
        "clim1a": "Climb one flight of stairs",
        "walk100a": "Walk 100 m",
        "tr20": "Serial subtraction",
        "chaira": "Sitting or standing from chair",
        "climsa": "Climb several flights of stairs",
        "armsa": "Raise arms",
        "dlrc": "Delayed word recall",
        "imrc": "Immediate word recall",
        "verbf": "Verbal fluency",
        "numer_s": "Numeracy",
        "slfmem": "Self-rated memory",
        "cogimp": "Self-reported cognitive impairment",
        "cogothp": "Third-party reported cognitive issues",
        "mo": "Orientation: month",
        "dy": "Orientation: day",
        "yr": "Orientation: year",
        "dw": "Orientation: weekday",
        "agey": "Age",
        "ragender": "Sex",
        "laundrya": "Doing laundry",
        "leavhsa": "Leaving home alone",
        "sita": "Sitting for 2 hours",
        "stoopa": "Bending or kneeling",
    }
    return labels.get(feature, feature)


def make_flow_figure() -> Path:
    set_figure_style()
    fig, ax = plt.subplots(figsize=(6.9, 8.4))
    fig.patch.set_facecolor("white")
    ax.set_axis_off()

    boxes = [
        (
            0.08,
            0.78,
            "Identification of dementia cases: longitudinal clustering (Gharbi-Meliani, 2023)",
            [
                "15,278 participants over 50 from SHARE wave 1 (2004-2005)",
                "At least two consecutive assessments",
                "Cognitive and functional measures",
                "Outcomes: dementia or no dementia status at each wave",
            ],
        ),
        (
            0.08,
            0.54,
            "Inference of dementia status in larger sample: XGBoost",
            [
                "70,178 participants from SHARE (waves 1-7)",
                "At least two consecutive assessments",
                "Cognitive, functional measures, and dementia status from Step 1",
                "Outcomes: dementia or no dementia status at each wave",
            ],
        ),
        (
            0.08,
            0.30,
            "Selection of participants with available childhood factors",
            [
                "46,338 participants from SHARE (waves 1-7)",
                "2702 transitions from no dementia to dementia status",
                "Retrospective data about childhood factors from SHARELIFE wave 7",
            ],
        ),
        (
            0.08,
            0.06,
            "Complementary log-log regression model",
            [
                "Demography: age, sex, baseline country and wave phase",
                "Childhood factors: health, clean 4-item financial strain, education, books,\n"
                "  housing, violence, parents' discrimination",
                "Adulthood factors: hypertension, hypercholesterolemia, diabetes, depression,\n"
                "  obesity, social inactivity, physical inactivity, excessive alcohol, hearing status",
                "Outcome: risk of transition to dementia status",
            ],
        ),
    ]

    for idx, (x, y, title, bullets) in enumerate(boxes):
        rect = FancyBboxPatch(
            (x, y),
            0.84,
            0.17,
            boxstyle="round,pad=0.006,rounding_size=0.003",
            linewidth=0.8,
            edgecolor="black",
            facecolor="white",
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(
            x + 0.02,
            y + 0.14,
            title,
            transform=ax.transAxes,
            fontsize=8.4,
            weight="bold",
            va="top",
        )
        bullet_text = "\n".join([f"- {line}" for line in bullets])
        ax.text(
            x + 0.04,
            y + 0.105,
            bullet_text,
            transform=ax.transAxes,
            fontsize=7.7,
            va="top",
            linespacing=1.22,
        )
        if idx < len(boxes) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (0.50, y - 0.01),
                    (0.50, boxes[idx + 1][1] + 0.18),
                    transform=ax.transAxes,
                    arrowstyle="-|>",
                    mutation_scale=16,
                    linewidth=0.9,
                    color="black",
                )
            )
    fig.savefig(
        FLOW_FIGURE_PATH, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95}
    )
    plt.close(fig)
    return FLOW_FIGURE_PATH


def make_xgb_importance_figure() -> Path:
    set_figure_style()
    importance = (
        pd.read_csv(ROOT_DIR / "outputs" / "predict_share_xgb_importance.csv")
        .head(20)
        .copy()
    )
    importance["label"] = importance["feature"].map(figure_label)
    importance = importance.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(6.9, 5.1))
    fig.patch.set_facecolor("white")
    ax.barh(importance["label"], importance["importance"], color="black", height=0.68)
    ax.set_xlabel("Native XGBoost feature importance")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _pos: fmt_num(
                value, 0 if abs(value - round(value)) < 1e-6 else 2
            )
        )
    )
    fig.tight_layout(pad=0.25)
    fig.savefig(
        XGB_IMPORTANCE_FIGURE, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95}
    )
    plt.close(fig)
    return XGB_IMPORTANCE_FIGURE


def make_shap_summary_figure() -> Path:
    set_figure_style()
    shap_values = pd.read_csv(
        ROOT_DIR / "outputs" / "predict_share_shap_values_sample.csv"
    )
    importance = pd.read_csv(ROOT_DIR / "outputs" / "predict_share_shap_importance.csv")
    features = [
        f for f in importance["feature"].head(20).tolist() if f in shap_values.columns
    ]
    plot_features = list(reversed(features))
    from predict_share import build_training_matrix

    classifier_frame = pd.read_csv(
        ROOT_DIR / "data" / "share_merged.csv",
        dtype={"mergeid": "string"},
    )
    x_matrix, _, _ = build_training_matrix(classifier_frame)
    sample_index = pd.to_numeric(shap_values["index_in_X"], errors="coerce").astype(
        "Int64"
    )
    x_sample = x_matrix.iloc[sample_index.dropna().astype(int).to_numpy()].reset_index(
        drop=True
    )
    shap_plot = shap_values.loc[sample_index.notna()].reset_index(drop=True)

    rng = np.random.default_rng(20260708)
    fig, ax = plt.subplots(figsize=(6.9, 5.4))
    fig.patch.set_facecolor("white")
    for y_pos, feature in enumerate(plot_features):
        values = pd.to_numeric(shap_plot[feature], errors="coerce")
        feature_values = (
            pd.to_numeric(x_sample[feature], errors="coerce")
            if feature in x_sample.columns
            else pd.Series(np.nan, index=values.index)
        )
        valid = values.notna()
        values = values.loc[valid].to_numpy(dtype=float)
        feature_values = feature_values.loc[valid].to_numpy(dtype=float)
        finite_feature = feature_values[np.isfinite(feature_values)]
        if finite_feature.size and np.nanmax(finite_feature) > np.nanmin(
            finite_feature
        ):
            lo, hi = np.nanpercentile(finite_feature, [1, 99])
            if hi <= lo:
                lo, hi = (
                    float(np.nanmin(finite_feature)),
                    float(np.nanmax(finite_feature)),
                )
            color_values = np.clip((feature_values - lo) / (hi - lo), 0.0, 1.0)
        else:
            color_values = np.full(values.shape, 0.5)
        jitter = rng.normal(0.0, 0.055, size=values.size)
        ax.scatter(
            values,
            y_pos + jitter,
            s=11,
            c=color_values,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            alpha=0.78,
            linewidths=0,
        )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(np.arange(len(plot_features)))
    ax.set_yticklabels([figure_label(feature) for feature in plot_features])
    ax.set_xlabel("SHAP value (impact on model output)")
    ax.set_ylabel("")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, linestyle=(0, (1, 4)))
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    smap = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=0, vmax=1))
    smap.set_array([])
    cbar = fig.colorbar(smap, ax=ax, fraction=0.030, pad=0.02)
    cbar.set_label("Feature value", fontsize=8)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=8, length=0)
    fig.tight_layout(pad=0.25)
    fig.savefig(SHAP_FIGURE, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    return SHAP_FIGURE


def make_xgb_cv_table() -> pd.DataFrame:
    scores = pd.read_csv(ROOT_DIR / "outputs" / "predict_share_cv_scores.csv")
    summary = pd.read_csv(ROOT_DIR / "outputs" / "predict_share_cv_summary.csv")
    mean = summary.loc[summary["metric"].eq("f1_macro_mean"), "value"].iloc[0]
    standard_deviation = summary.loc[
        summary["metric"].eq("f1_macro_std"),
        "value",
    ].iloc[0]
    return pd.DataFrame(
        {
            "Fold/statistic": [
                *[f"Fold {int(fold)}" for fold in scores["fold"]],
                "Mean",
                "Standard deviation",
            ],
            "Macro F1": [
                *[fmt_num(value) for value in scores["f1_macro"]],
                fmt_num(mean),
                fmt_num(standard_deviation),
            ],
        }
    )


def make_xgb_importance_table() -> pd.DataFrame:
    frame = pd.read_csv(ROOT_DIR / "outputs" / "predict_share_xgb_importance.csv")
    frame.insert(
        1,
        "Description",
        frame["feature"].map(figure_label),
    )
    frame["importance"] = frame["importance"].map(fmt_num)
    return frame.rename(
        columns={
            "feature": "Variable code",
            "importance": "Importance",
        }
    )


def make_shap_importance_table() -> pd.DataFrame:
    frame = pd.read_csv(ROOT_DIR / "outputs" / "predict_share_shap_importance.csv")
    frame.insert(
        1,
        "Description",
        frame["feature"].map(figure_label),
    )
    for column in ["mean_abs_shap", "mean_shap", "std_shap"]:
        frame[column] = frame[column].map(fmt_num)
    return frame.rename(
        columns={
            "feature": "Variable code",
            "mean_abs_shap": "Mean absolute SHAP",
            "mean_shap": "Mean SHAP",
            "std_shap": "SD SHAP",
        }
    )


def extract_flow_figure() -> Path | None:
    return make_flow_figure()


def make_clean_pca_diagnostics_table() -> pd.DataFrame:
    rows = [
        {
            "Domain": "Housing adversity",
            "Items, n": "8",
            "Minimum non-missing items": "2",
            "Cronbach alpha": fmt_num(0.688),
            "Ordinal alpha": fmt_num(0.637),
            "PC1 variance explained (%)": fmt_num(44.1),
            "Interpretation": "Higher score = more crowding and fewer amenities",
        },
        {
            "Domain": "Childhood health adversity",
            "Items, n": "5",
            "Minimum non-missing items": "2",
            "Cronbach alpha": fmt_num(0.508),
            "Ordinal alpha": fmt_num(0.868),
            "PC1 variance explained (%)": fmt_num(43.0),
            "Interpretation": "Higher score = poorer health and less preventive care",
        },
        {
            "Domain": "Childhood financial strain",
            "Items, n": "4",
            "Minimum non-missing items": "2",
            "Cronbach alpha": fmt_num(0.3376950517163751),
            "Ordinal alpha": "not estimated",
            "PC1 variance explained (%)": fmt_num(37.52664645268053),
            "Interpretation": "Higher score = poorer family finances; missing, refusal, don't know and non-substantive father-status categories treated as missing",
        },
        {
            "Domain": "Childhood violence",
            "Items, n": "3",
            "Minimum non-missing items": "2",
            "Cronbach alpha": fmt_num(0.558),
            "Ordinal alpha": fmt_num(0.616),
            "PC1 variance explained (%)": fmt_num(53.3),
            "Interpretation": "Higher score = more frequent physical violence",
        },
    ]
    return pd.DataFrame(rows)


def label_model_variable(variable: str) -> str:
    if variable in MODEL_LABELS:
        return MODEL_LABELS[variable]
    if variable.startswith("country_t0_"):
        return "Country: " + variable.replace("country_t0_", "")
    if variable.startswith("phase_t0_"):
        return "Wave phase: " + variable.replace("phase_t0_", "")
    if variable.startswith("tabagisme_w6_"):
        return "Current smoking"
    return variable


def make_full_model_supp_table(model_df: pd.DataFrame) -> pd.DataFrame:
    rows = model_df.loc[~model_df["variable"].eq("const")].copy()
    order = {var: idx for idx, var in enumerate(DISPLAY_ORDER)}
    rows["_group_order"] = np.select(
        [
            rows["variable"].isin(DISPLAY_ORDER),
            rows["variable"].str.startswith("phase_t0_"),
            rows["variable"].str.startswith("country_t0_"),
        ],
        [0, 1, 2],
        default=3,
    )
    rows["_order"] = rows["variable"].map(order).fillna(999)
    rows = rows.sort_values(["_group_order", "_order", "variable"])
    return pd.DataFrame(
        {
            "Variable": [label_model_variable(var) for var in rows["variable"]],
            "Model term": rows["variable"],
            "HR": [fmt_num(x) for x in rows["hr"]],
            "95% CI": [
                f"{fmt_num(lo)}-{fmt_num(hi)}"
                for lo, hi in zip(rows["ci_low"], rows["ci_high"], strict=True)
            ],
            "p value": [fmt_p(x) for x in rows["p_value"]],
        }
    )


def make_two_model_supp_table(model_df: pd.DataFrame) -> pd.DataFrame:
    model1 = pd.read_csv(MODEL1_PATH).set_index("variable")
    model2 = model_df.set_index("variable")
    rows = []
    for variable in DISPLAY_ORDER:
        row = {"Variable": MODEL_LABELS.get(variable, variable)}
        for label, model in [("Model 1", model1), ("Model 2", model2)]:
            if variable not in model.index:
                row[f"{label} HR (95% CI)"] = "-"
                row[f"{label} p value"] = "-"
                continue
            estimate = model.loc[variable]
            row[f"{label} HR (95% CI)"] = fmt_ci(
                estimate["hr"],
                estimate["ci_low"],
                estimate["ci_high"],
            )
            row[f"{label} p value"] = fmt_p(estimate["p_value"])
        rows.append(row)
    return pd.DataFrame(rows)


def make_country_effect_table(model_df: pd.DataFrame) -> pd.DataFrame:
    country = model_df.loc[model_df["variable"].str.startswith("country_t0_")].copy()
    country["Country"] = country["variable"].str.replace("country_t0_", "", regex=False)
    ref = pd.DataFrame(
        [
            {
                "Country": "Austria (reference)",
                "HR": "1·00",
                "95% CI": "reference",
                "p value": "reference",
            }
        ]
    )
    out = pd.DataFrame(
        {
            "Country": country["Country"],
            "HR": [fmt_num(x) for x in country["hr"]],
            "95% CI": [
                f"{fmt_num(lo)}-{fmt_num(hi)}"
                for lo, hi in zip(country["ci_low"], country["ci_high"], strict=True)
            ],
            "p value": [fmt_p(x) for x in country["p_value"]],
        }
    )
    return pd.concat([ref, out], ignore_index=True)


def build_clean_scores_for_frame(final_df: pd.DataFrame) -> pd.DataFrame:
    scores = books_model.build_childhood_scores_from_imputed(final_df)
    person = build_mice_input_frame_person(final_df)
    clean_person = finance_clean._compute_clean_finance_scores(person, PRIMARY_SPEC)
    clean_person = clean_person.copy()
    clean_person.insert(0, "mergeid", person["mergeid"].astype(str).values)
    return scores.drop(
        columns=["score_finance_enf", "score_finance_enf_z"], errors="ignore"
    ).merge(
        clean_person,
        on="mergeid",
        how="left",
    )


def make_vif_table(force: bool = False) -> pd.DataFrame:
    if VIF_PATH.exists() and not force:
        vif = pd.read_csv(VIF_PATH)
    else:
        final_df = load_final_dataset()
        imputed_list = load_cached_mice_imputations(final_df)
        current_scores = books_model.build_childhood_scores_from_imputed(
            imputed_list[0]
        )
        clean_scores = finance_clean._replace_finance_score(
            current_scores, imputed_list[0], PRIMARY_SPEC
        )
        df, _ = finance_clean._prepare_main_frame(imputed_list[0], clean_scores, None)
        dummy_vars = ["country_t0", "phase_t0", "ragender", "tabagisme_w6"]
        dummy_prefixes = ["country_t0_", "phase_t0_", "ragender_", "tabagisme_w6_"]
        df = pd.get_dummies(
            df,
            columns=[col for col in dummy_vars if col in df.columns],
            drop_first=True,
        )
        covariates = [
            "age_w6_c",
            "annees_educ_ge9",
            "parental_discrimination_any",
            "books_0_10_vs_more",
            *books_model.VARS_COMORB,
        ]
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
        y = pd.to_numeric(df["event_01"], errors="coerce").astype(float)
        offset = np.log(
            pd.to_numeric(df["duration_months"], errors="coerce").clip(lower=1e-6)
        )
        x = sm.add_constant(x_raw, has_constant="add").astype(float)
        mask = (
            np.isfinite(y) & np.isfinite(offset) & np.all(np.isfinite(x.values), axis=1)
        )
        x = x.loc[mask]
        y = y.loc[mask].astype(int)
        x, dropped_zero = remove_zero_variance_columns(x)
        x, dropped_sep = drop_event_separation_columns(x, y)
        if dropped_zero or dropped_sep:
            x = x.drop(columns=[*dropped_zero, *dropped_sep], errors="ignore")
        vif_map = _compute_vif_map(x.drop(columns=["const"], errors="ignore"))
        vif = pd.DataFrame(
            [
                {"Variable": label_model_variable(var), "Model term": var, "VIF": value}
                for var, value in vif_map.items()
            ]
        )
        vif.to_csv(VIF_PATH, index=False)
    vif = vif.loc[~vif["Model term"].eq("const")].copy()
    vif["VIF"] = [fmt_num(x) for x in vif["VIF"]]
    return vif


def make_missingness_by_country_table() -> pd.DataFrame:
    final_df = load_final_dataset()
    interview = build_mice_input_frame_interview(final_df)
    person = build_mice_input_frame_person(final_df)
    baseline = (
        interview.sort_values(["mergeid", "phase_t0"])
        .drop_duplicates("mergeid", keep="first")
        .copy()
    )

    def unavailable(columns: Sequence[str], minimum: int = 2) -> pd.Series:
        available = [column for column in columns if column in person.columns]
        if not available:
            return pd.Series(True, index=person.index)
        return person[available].notna().sum(axis=1) < minimum

    person_missing = pd.DataFrame(
        {
            "mergeid": person["mergeid"],
            "country_t0": person["country_t0"],
            "Low education": person["annees_educ"].isna(),
            "Childhood deprived cultural context": person["books_ord"].isna(),
            "Childhood housing adversity": unavailable(
                [
                    "surpeuplement",
                    "sl_cs002_",
                    "sl_cs003_",
                    "sl_cs007d1",
                    "sl_cs007d2",
                    "sl_cs007d3",
                    "sl_cs007d4",
                    "sl_cs007d5",
                ]
            ),
            "Childhood health adversity": unavailable(
                [
                    "sl_hs004_",
                    "sl_hs005_",
                    "sl_hs006_",
                    "sl_hc002_",
                    "sl_hc015_",
                ]
            ),
            "Childhood violence": unavailable(["cc725_1", "cc725_2", "cc727_"]),
        }
    )
    clean_scores = finance_clean._compute_clean_finance_scores(person, PRIMARY_SPEC)
    person_missing["Childhood financial strain"] = pd.to_numeric(
        clean_scores["score_finance_enf"],
        errors="coerce",
    ).isna()

    interview_missing = pd.DataFrame(
        {
            "mergeid": baseline["mergeid"],
            "Social inactivity": baseline["inactif_social_w6"].isna(),
            "Current smoking": baseline["tabagisme_w6"].isna(),
        }
    )
    missing = person_missing.merge(
        interview_missing,
        on="mergeid",
        how="left",
    )

    variables = [
        "Social inactivity",
        "Current smoking",
        "Low education",
        "Childhood housing adversity",
        "Childhood health adversity",
        "Childhood financial strain",
        "Childhood violence",
        "Childhood deprived cultural context",
    ]
    rows = []
    for country, group in missing.groupby("country_t0", dropna=False):
        row: dict[str, object] = {
            "Country": str(country),
            "N": fmt_int(len(group)),
        }
        for variable in variables:
            row[f"{variable} missing (%)"] = fmt_num(100.0 * group[variable].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Country").reset_index(drop=True)


def make_complete_case_table(force: bool = False) -> pd.DataFrame:
    if not COMPLETE_CASE_PATH.exists() or force:
        final_df = load_final_dataset()
        clean_scores = build_clean_scores_for_frame(final_df)
        table, c_index, n_intervals, n_people, n_events = finance_clean.fit_main_model(
            [final_df],
            [clean_scores],
            include_phase=True,
        )
        table.insert(0, "analysis", "complete_case_clean4_phase")
        table["c_index"] = c_index
        table["n_intervals"] = n_intervals
        table["n_individuals"] = n_people
        table["n_events"] = n_events
        table.to_csv(COMPLETE_CASE_PATH, index=False)
    cc = pd.read_csv(COMPLETE_CASE_PATH)
    cc = cc.loc[cc["variable"].isin(DISPLAY_ORDER)].copy()
    cc["_order"] = cc["variable"].map(
        {var: idx for idx, var in enumerate(DISPLAY_ORDER)}
    )
    cc = cc.sort_values("_order")
    out = pd.DataFrame(
        {
            "Variable": [MODEL_LABELS.get(var, var) for var in cc["variable"]],
            "Model term": cc["variable"],
            "HR": [fmt_num(x) for x in cc["hr"]],
            "95% CI": [
                f"{fmt_num(lo)}-{fmt_num(hi)}"
                for lo, hi in zip(cc["ci_low"], cc["ci_high"], strict=True)
            ],
            "p value": [fmt_p(x) for x in cc["p_value"]],
        }
    )
    n = int(cc["n_individuals"].dropna().iloc[0]) if "n_individuals" in cc else math.nan
    events = int(cc["n_events"].dropna().iloc[0]) if "n_events" in cc else math.nan
    c_index = float(cc["c_index"].dropna().iloc[0]) if "c_index" in cc else math.nan
    out.attrs["note"] = (
        f"Complete-case model using clean 4-item financial strain and wave phase: "
        f"{fmt_int(n)} participants, {fmt_int(events)} events, C-index {fmt_num(c_index)}."
    )
    return out


def make_clean3_sensitivity_table() -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY_PATH)
    coefficients = pd.read_csv(MAIN_MODEL_PATH)
    rows = []
    for _, row in summary.iterrows():
        current = coefficients.loc[
            coefficients["finance_spec"].eq(row["finance_spec"])
        ].set_index("variable")
        finance = current.loc["score_finance_enf_z"]
        books = current.loc["books_0_10_vs_more"]
        rows.append(
            {
                "Specification": "Clean 4-item score"
                if row["finance_spec"] == "clean4"
                else "Clean 3-item score",
                "Financial strain HR (95% CI)": fmt_ci(
                    finance["hr"],
                    finance["ci_low"],
                    finance["ci_high"],
                ),
                "Financial strain p value": fmt_p(row["main_p_finance"]),
                "Books 0-10 HR (95% CI)": fmt_ci(
                    books["hr"],
                    books["ci_low"],
                    books["ci_high"],
                ),
                "Books 0-10 p value": fmt_p(books["p_value"]),
                "C-index": fmt_num(row["c_index"]),
            }
        )
    return pd.DataFrame(rows)


def make_sensitivity_stats_table() -> pd.DataFrame:
    stats = pd.read_csv(SENSITIVITY_STATS_PATH)
    stats = stats.loc[
        stats["model"].isin(["Model 1b", "Model 2b", "Model 3b", "Model 4b"])
    ].copy()
    method = {
        "Model 1b": "Complete case; childhood factors",
        "Model 2b": "Complete case; fully adjusted",
        "Model 3b": "MICE; attained age time scale",
        "Model 4b": "Complete case; attained age time scale",
    }
    return pd.DataFrame(
        {
            "Model": stats["model"],
            "Analysis": stats["model"].map(method),
            "Intervals": [fmt_int(value) for value in stats["n_intervals"]],
            "Participants": [fmt_int(value) for value in stats["n_individuals"]],
            "Events": [fmt_int(value) for value in stats["n_events"]],
            "C-index": [fmt_num(value) for value in stats["c_index"]],
        }
    )


def make_sensitivity_pair_table(model_labels: Sequence[str]) -> pd.DataFrame:
    sensitivity = pd.read_csv(SENSITIVITY_PATH)
    models = {
        label: sensitivity.loc[sensitivity["model"].eq(label)].set_index("variable")
        for label in model_labels
    }
    rows = []
    for variable in DISPLAY_ORDER:
        row = {"Variable": MODEL_LABELS.get(variable, variable)}
        for label, model in models.items():
            if variable not in model.index:
                row[f"{label} HR (95% CI)"] = "-"
                row[f"{label} p value"] = "-"
                continue
            estimate = model.loc[variable]
            row[f"{label} HR (95% CI)"] = fmt_ci(
                estimate["hr"],
                estimate["ci_low"],
                estimate["ci_high"],
            )
            row[f"{label} p value"] = fmt_p(estimate["p_value"])
        rows.append(row)
    return pd.DataFrame(rows)


def add_supplementary_figures(doc: Document) -> None:
    doc.add_paragraph("Supplementary Figures", style="Heading 1")
    flow = make_flow_figure()
    xgb = make_xgb_importance_figure()
    shap = SHAP_FIGURE if SHAP_FIGURE.exists() else make_shap_summary_figure()
    if flow and flow.exists():
        doc.add_paragraph("Figure S1. Study flow diagram.", style="Heading 2")
        doc.add_picture(str(flow), width=Inches(5.7))
    if xgb.exists():
        doc.add_paragraph(
            "Figure S2. Top 20 variables by native XGBoost feature importance.",
            style="Heading 2",
        )
        doc.add_picture(str(xgb), width=Inches(6.7))
    if shap.exists():
        doc.add_paragraph(
            "Figure S3. SHAP summary plot for the XGBoost dementia classifier.",
            style="Heading 2",
        )
        doc.add_picture(str(shap), width=Inches(6.7))


def build_docx(
    model_df: pd.DataFrame,
    table1: pd.DataFrame,
    overall: pd.DataFrame,
    overall_groups: pd.DataFrame,
    country_summary: pd.DataFrame,
    country_group_summary: pd.DataFrame,
) -> None:
    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(9)

    title = doc.add_heading(
        "Clean 4-item financial strain and wave-phase adjusted results", level=1
    )
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph(
        "Separate results package. The primary model uses the clean 4-item childhood financial strain score and includes country and wave-phase indicators. Displayed estimates use middle-dot decimals and two displayed decimal places."
    )
    n = model_df["n_individuals"].dropna().iloc[0]
    events = model_df["n_events"].dropna().iloc[0]
    c_index = model_df["c_index"].dropna().iloc[0]
    doc.add_paragraph(
        f"Analytic sample: {fmt_int(n)} participants; {fmt_int(events)} incident dementia events; model C-index {fmt_num(c_index)}."
    )

    doc.add_paragraph("Figure 1. Main multivariable model", style="Heading 2")
    doc.add_picture(str(FOREST_JPEG), width=Inches(6.7))
    doc.add_paragraph(
        "Hazard ratios are from the complementary log-log model adjusted for age, sex, adult factors, childhood factors, country, wave phase and log person-time offset."
    )

    add_table(
        doc,
        table1,
        "Table 1. Baseline characteristics with clean financial-strain row",
        "The financial-strain row replaces the previous raw PCA row with the clean 4-item score dichotomised at the imputed-sample worst-quartile threshold.",
    )

    add_table(
        doc,
        make_main_model_table(model_df),
        "Table 2. Main multivariable model",
        "HR=hazard ratio. CI=confidence interval. Country and wave-phase coefficients are not displayed in this main table.",
    )

    add_table(
        doc,
        make_paf_table(overall),
        "Table 3. Population attributable fractions",
        "PAF estimates use W7 target prevalence and communality correction; RR estimates come from the auxiliary binary model adjusted for age, sex, country and wave phase.",
    )
    add_table(doc, make_group_table(overall_groups), "Table 4. PAF group totals")

    doc.add_paragraph("Figure 2. Country-specific PAFs", style="Heading 2")
    doc.add_picture(str(MAP_JPEG), width=Inches(6.8))
    doc.add_paragraph(
        "Country estimates use W7 personal weights and the same clean financial-strain and wave-phase adjusted RR model."
    )

    doc.add_paragraph("Supplementary Tables", style="Heading 1")
    add_table(
        doc,
        make_xgb_cv_table(),
        "Supplementary Table S1. Cross-validation performance of the XGBoost model for probable dementia classification",
        "Unchanged by the financial-strain score revision and wave-phase adjustment.",
    )
    add_table(
        doc,
        make_xgb_importance_table(),
        "Supplementary Table S2. Native XGBoost feature importance for probable dementia classification",
        "Unchanged by the financial-strain score revision and wave-phase adjustment.",
    )
    add_table(
        doc,
        make_shap_importance_table(),
        "Supplementary Table S3. SHAP-based global importance for probable dementia classification",
        "Unchanged by the financial-strain score revision and wave-phase adjustment.",
    )
    add_table(
        doc,
        make_clean_pca_diagnostics_table(),
        "Supplementary Table S4. Diagnostics for childhood PCA-derived adversity scores",
        "The financial-strain row has been replaced by the clean 4-item score definition.",
    )
    add_table(
        doc,
        make_vif_table(),
        "Supplementary Table S5. Variance inflation factors in the fully adjusted clean 4-item model",
        "VIFs were computed on the first imputed design matrix, including country and wave-phase indicators.",
    )
    add_table(
        doc,
        make_two_model_supp_table(model_df),
        "Supplementary Table S6. Childhood-only and fully adjusted model coefficients",
        "Model 1 includes age, sex, childhood factors, country and wave phase. Model 2 additionally includes adulthood factors. Both use the clean 4-item financial strain score.",
    )
    add_table(
        doc,
        make_country_effect_table(model_df),
        "Supplementary Table S7. Country fixed effects from the fully adjusted model",
        "Austria is the reference country.",
    )
    add_table(
        doc,
        make_phase_effect_table(model_df),
        "Supplementary Table S8. Wave-phase fixed effects",
    )
    add_table(
        doc,
        make_missingness_by_country_table(),
        "Supplementary Table S9. Missingness by country",
        "The financial-strain missingness column uses the clean 4-item score rule: fewer than two substantive financial items available.",
    )
    add_table(
        doc,
        make_sensitivity_stats_table(),
        "Supplementary Table S10. Sensitivity analyses: analytic samples",
        "All four sensitivity models include country and wave phase. Models 3b and 4b use attained age as the underlying time scale.",
    )
    add_table(
        doc,
        make_sensitivity_pair_table(["Model 1b", "Model 2b"]),
        "Supplementary Table S10, continued. Complete-case models",
        "Models 1b and 2b use the same complete-case sample.",
    )
    add_table(
        doc,
        make_sensitivity_pair_table(["Model 3b", "Model 4b"]),
        "Supplementary Table S10, continued. Attained-age time-scale models",
        "Model 3b pools 19 retained MICE datasets; Model 4b is the complete-case counterpart.",
    )
    add_table(
        doc,
        make_clean3_sensitivity_table(),
        "Supplementary Table S11. Financial-strain score sensitivity",
        "The 3-item specification excludes the father-employment item.",
    )
    add_table(
        doc,
        make_country_summary_table(country_summary),
        "Supplementary Table S12. Country-specific PAF summary",
    )
    add_table(
        doc,
        make_country_group_table(country_group_summary),
        "Supplementary Table S13. Country-group PAF summary",
    )
    add_table(
        doc,
        make_finance_definition_table(),
        "Supplementary Table S14. Clean financial-strain score definition",
    )

    add_supplementary_figures(doc)

    doc.add_paragraph("Output files", style="Heading 2")
    for path in [
        DOCX_PATH,
        FOREST_JPEG,
        MAP_JPEG,
        FLOW_FIGURE_PATH,
        XGB_IMPORTANCE_FIGURE,
        SHAP_FIGURE,
        OVERALL_PAF_PATH,
        OVERALL_GROUP_PATH,
        COUNTRY_SUMMARY_PATH,
        COUNTRY_GROUP_SUMMARY_PATH,
    ]:
        doc.add_paragraph(str(path.relative_to(ROOT_DIR)), style="List Bullet")

    doc.save(DOCX_PATH)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not MAIN_MODEL_PATH.exists():
        finance_clean.main()

    overall, overall_groups, country_summary, country_group_summary = (
        build_clean_phase_paf_outputs(force=False)
    )
    model = pd.read_csv(MAIN_MODEL_PATH)
    model = model.loc[model["finance_spec"].eq("clean4")].copy()
    make_forest_plot(model)
    try:
        make_country_map(country_summary)
    except Exception as exc:
        print(f"Map rendering failed, using bar-chart fallback: {exc}")
        make_country_bar_fallback(country_summary)
    table1 = make_table1()
    build_docx(
        model, table1, overall, overall_groups, country_summary, country_group_summary
    )
    print(f"Wrote {DOCX_PATH}")
    print(f"Wrote {FOREST_JPEG}")
    print(f"Wrote {MAP_JPEG}")


if __name__ == "__main__":
    main()
