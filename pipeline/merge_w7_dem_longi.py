"""Core data preparation, imputation, scoring, and model utilities.

This module contains only functions used by the public article workflow.
"""

from __future__ import annotations

import logging
import math
import re
import subprocess
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.base.model import Results
from statsmodels.stats.outliers_influence import variance_inflation_factor

matplotlib.use("Agg")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("share_w7_longi")
warnings.filterwarnings("ignore")
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "data").exists():
    ROOT_DIR = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "data").exists():
    ROOT_DIR = SCRIPT_DIR.parent
else:
    ROOT_DIR = SCRIPT_DIR.parent
DATA_DIR = ROOT_DIR / "data"
SCRIPTS_DIR = ROOT_DIR / "scripts"
WAVE7_DIR = DATA_DIR / "share_raw" / "sharew7_rel9-0-0_ALL_datasets_stata"
WAVE6_DIR = DATA_DIR / "share_raw" / "sharew6_rel9-0-0_ALL_datasets_stata"
WAVE5_DIR = DATA_DIR / "share_raw" / "sharew5_rel9-0-0_ALL_datasets_stata"
WAVE4_DIR = DATA_DIR / "share_raw" / "sharew4_rel9-0-0_ALL_datasets_stata"
LONGI_PATH = DATA_DIR / "predictions_share_longi.csv"
W6_COV_PATH = DATA_DIR / "df_w6_cov.csv"
W7_NEW_PATH = DATA_DIR / "df_w7_newvariables.csv"
MICE_R_SCRIPT = SCRIPTS_DIR / "mice_impute.R"
MICE_INTERVIEW_INPUT_PATH = ROOT_DIR / "outputs" / "mice_input_interview.csv"
MICE_INTERVIEW_META_PATH = ROOT_DIR / "outputs" / "mice_metadata_interview.csv"
MICE_INTERVIEW_OUTPUT_PATH = ROOT_DIR / "outputs" / "mice_imputed_long_interview.csv"
MICE_PERSON_INPUT_PATH = ROOT_DIR / "outputs" / "mice_input_person.csv"
MICE_PERSON_META_PATH = ROOT_DIR / "outputs" / "mice_metadata_person.csv"
MICE_PERSON_OUTPUT_PATH = ROOT_DIR / "outputs" / "mice_imputed_long_person.csv"
MICE_LOG_INTERVIEW_PATH = ROOT_DIR / "outputs" / "mice_log_interview.txt"
MICE_LOG_PERSON_PATH = ROOT_DIR / "outputs" / "mice_log_person.txt"
MICE_CHECKPOINT_PATH = ROOT_DIR / "outputs" / "mice_checkpoint.log"
MICE_M = 20
MICE_MAXIT = 10
MICE_SEED = 123
MICE_EXCLUDE_IMPUTATIONS = {4}
AUDIT_DIR = ROOT_DIR / "outputs" / "country_audits"
DERIVED_DIR = DATA_DIR / "derived"
WAVE7_FILES = [
    "sharew7_rel9-0-0_cc.dta",
    "sharew7_rel9-0-0_rh.dta",
    "sharew7_rel9-0-0_hs.dta",
    "sharew7_rel9-0-0_dn.dta",
    "sharew7_rel9-0-0_ho.dta",
    "sharew7_rel9-0-0_ph.dta",
    "sharew7_rel9-0-0_br.dta",
    "sharew7_rel9-0-0_mh.dta",
    "sharew7_rel9-0-0_ac.dta",
]
W7_ORDINAL_VARS = [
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
]
W7_NOMINAL_VARS = ["cc734_", "cc735_", "cc736_"]
W7_BINARY_SELECTED = [
    "cc004d1",
    "cc004d2",
    "cc004d3",
    "cc004d4",
    "gl740dno",
    "gl738dno",
    "hs009d3",
    "hs009dno",
    "hs008d9",
]
CHILDHOOD_HOUSING_VARS = [
    "surpeuplement",
    "sl_cs002_",
    "sl_cs003_",
    "sl_cs007d1",
    "sl_cs007d2",
    "sl_cs007d3",
    "sl_cs007d4",
    "sl_cs007d5",
]
CHILDHOOD_HEALTH_VARS = [
    "sl_hs004_",
    "sl_hs005_",
    "sl_hs006_",
    "sl_hc002_",
    "sl_hc015_",
]
CHILDHOOD_FINANCE_VARS = ["cc733_"]
CHILDHOOD_VIOLENCE_VARS = ["cc725_1", "cc725_2", "cc727_"]
AUTONOMY_VARS = [
    "batha",
    "dressa",
    "toilta",
    "beda",
    "eata",
    "chaira",
    "phonea",
    "medsa",
    "moneya",
    "shopa",
    "mealsa",
    "mapa",
    "housewka",
    "laundrya",
    "leavhsa",
    "walk100a",
    "climsa",
    "clim1a",
    "stoopa",
    "pusha",
    "armsa",
    "sita",
]
MICE_COUNT_VARS = {
    "sl_cs002_",
    "sl_cs003_",
    "surpeuplement",
}
MICE_CONTINUOUS_METHOD = "2l.norm"
MICE_ORDINAL_VARS = set(
    CHILDHOOD_VIOLENCE_VARS + CHILDHOOD_FINANCE_VARS + ["books_ord"]
)
MICE_BINARY_VARS = {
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
    "gl740dno",
    "gl738dno",
    "sl_cs007d1",
    "sl_cs007d2",
    "sl_cs007d3",
    "sl_cs007d4",
    "sl_cs007d5",
    "sl_hs004_",
    "sl_hs005_",
    "sl_hs006_",
    "sl_hc002_",
    "sl_hc015_",
}
MICE_PREDICTOR_ONLY = {
    "mergeid",
    "event_01",
    "duration_months",
    "country_t0",
    "phase_t0",
    "ragender",
}
MICE_INTERVIEW_VARS = [
    "age_w6",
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
MICE_PERSON_VARS = [
    "annees_educ",
    "books_ord",
    "gl740dno",
    "gl738dno",
    *CHILDHOOD_HOUSING_VARS,
    *CHILDHOOD_HEALTH_VARS,
    *CHILDHOOD_FINANCE_VARS,
    *CHILDHOOD_VIOLENCE_VARS,
]
COGNITIVE_EXTRA_VARS = [
    "slfmem",
    "verbf",
    "numer_s",
    "tr20",
    "cogimp",
    "cogothp",
    "mo",
    "dy",
    "yr",
    "dw",
]
INITIAL_LABEL_VARS = [
    "agey",
    "ragender",
    "imrc",
    "dlrc",
    "mo",
    "dy",
    "yr",
    "dw",
    "verbf",
    "numer_s",
    "tr20",
    "slfmem",
    "cogimp",
    "cogothp",
    "batha",
    "dressa",
    "toilta",
    "beda",
    "eata",
    "chaira",
    "phonea",
    "medsa",
    "moneya",
    "shopa",
    "mealsa",
    "mapa",
    "housewka",
    "laundrya",
    "leavhsa",
    "walk100a",
    "climsa",
    "clim1a",
    "stoopa",
    "pusha",
    "armsa",
    "sita",
]
BASELINE_LABEL_SUBGROUPS: list[tuple[str, list[str]]] = [
    (
        "Cognitive variables",
        [
            "cognition",
        ],
    ),
    (
        "Sociodemographic variables",
        [
            "ragender",
            "raedyrs",
        ],
    ),
    (
        "Autonomy",
        [
            "iadl_total",
        ],
    ),
]
BASELINE_MODEL_SUBGROUPS: list[tuple[str, list[str]]] = [
    (
        "Demographic variables",
        [
            "age_w6_c",
            "annees_educ_ge9",
            "country_t0",
            "phase_t0",
        ],
    ),
    (
        "Comorbidities",
        [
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
        ],
    ),
    (
        "Composite scores",
        [
            "score_logement_enf",
            "score_sante_enf",
            "score_finance_enf",
            "score_violences_enf",
        ],
    ),
    (
        "Childhood variables",
        [
            "books_ord_c",
            "gl738dno",
            "gl740dno",
        ],
    ),
]
BASELINE_CATEGORY_LABEL = "Label variables"
BASELINE_CATEGORY_MODEL = "Model variables"
BASELINE_CATEGORY_ORDER = {
    BASELINE_CATEGORY_LABEL: 0,
    BASELINE_CATEGORY_MODEL: 1,
}
BASELINE_SUBCATEGORY_ORDER: dict[str, int] = {}
_sub_idx = 0
for _subgroups in (BASELINE_LABEL_SUBGROUPS, BASELINE_MODEL_SUBGROUPS):
    for sub_name, _vars in _subgroups:
        if sub_name not in BASELINE_SUBCATEGORY_ORDER:
            BASELINE_SUBCATEGORY_ORDER[sub_name] = _sub_idx
            _sub_idx += 1
BASELINE_CUSTOM_ORDER = [
    "cognition",
    "iadl_total",
    "age_w6_c",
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
    "gl738dno",
    "gl740dno",
]
BASELINE_SORT_ORDER: dict[str, int] = {}
_order_counter = 0
for var in BASELINE_CUSTOM_ORDER:
    if var not in BASELINE_SORT_ORDER:
        BASELINE_SORT_ORDER[var] = _order_counter
        _order_counter += 1
for _, variables in BASELINE_LABEL_SUBGROUPS:
    for var in variables:
        if var not in BASELINE_SORT_ORDER:
            BASELINE_SORT_ORDER[var] = _order_counter
            _order_counter += 1
for _, variables in BASELINE_MODEL_SUBGROUPS:
    for var in variables:
        if var not in BASELINE_SORT_ORDER:
            BASELINE_SORT_ORDER[var] = _order_counter
            _order_counter += 1


def classify_baseline_variable(var: str) -> tuple[str, str]:
    for sub_name, variables in BASELINE_LABEL_SUBGROUPS:
        if var in variables:
            return BASELINE_CATEGORY_LABEL, sub_name
    for sub_name, variables in BASELINE_MODEL_SUBGROUPS:
        if var in variables:
            return BASELINE_CATEGORY_MODEL, sub_name
    if var.startswith("score_"):
        return BASELINE_CATEGORY_MODEL, "Composite scores"
    return BASELINE_CATEGORY_MODEL, "Other"


VARIABLE_DESCRIPTION_OVERRIDES: dict[str, str] = {
    "const": "const",
    "age_w6_c": "Age (normalized)",
    "phactiv_w6": "Physical activity (0=at least some, 1=never)",
    "hypertension_w6": "Hypertension (0=no, 1=yes)",
    "diabete_w6": "Diabetes (0=no, 1=yes)",
    "bonne_audition_w6": "Poor hearing (0=no, 1=yes)",
    "hypercholesterolemie": "Hypercholesterolemia (0=no, 1=yes)",
    "inactif_social_w6": "Social activity (0≥1 activity, 1=none)",
    "age_w6": "Age",
    "annees_educ": "Years of education",
    "annees_educ_ge9": "Low education (0= ≥9 years, 1= <9 years)",
    "depression_w6": "Depression (EURO-D score ≥4) (0=no, 1=yes)",
    "obese_w6": "Obesity (BMI ≥30) (0=no, 1=yes)",
    "drinking_w6": "Excessive alcohol (≥21 drinks/week) (0=no, 1=yes)",
    "parental_discrimination_any": "Any parental discrimination in childhood (1=discrimination)",
    "gl740dno": "Father discriminated as a child (1=discrimination)",
    "gl738dno": "Mother discriminated as a child (1=discrimination)",
    "books_ord_c": "Childhood deprived cultural context",
    "score_logement_enf": "Childhood housing adversity (PCA)",
    "score_logement_enf_z": "Childhood housing adversity (PCA)",
    "score_sante_enf": "Childhood health adversity (PCA)",
    "score_sante_enf_z": "Childhood health adversity (PCA)",
    "score_finance_enf": "Childhood financial strain (PCA)",
    "score_finance_enf_z": "Childhood financial strain (PCA)",
    "score_violences_enf": "Childhood violence (PCA)",
    "score_violences_enf_z": "Childhood violence (PCA)",
    "country_t0": "Country",
    "phase_t0": "Phase",
    "tabagisme_w6": "Current smoking (0=no, 1=yes)",
    "tabagisme_source_w6": "Wave providing smoking status (w6 or fallback)",
    "ragender": "Gender (0= woman, 1= man)",
    "ragender_1": "Gender (0= woman, 1= man)",
    "ragender_1.0": "Gender (0= woman, 1= man)",
    "age_gender_interaction": "Age × gender interaction (normalized age × man)",
    "tabagisme_w6_1": "Current smoking (0=no, 1=yes)",
    "tabagisme_w6_1.0": "Current smoking (0=no, 1=yes)",
    "agey": "Age (years, labeling source)",
    "raeducl": "Education level (raeducl code)",
    "raedyrs": "Years of education (raedyrs)",
    "raedisced": "Highest diploma (raedisced code)",
    "imrc": "Immediate recall (imrc)",
    "dlrc": "Delayed recall (dlrc)",
    "cognition": "Cognition (immediate + delayed recall)",
    "mo": "Orientation — current month",
    "dy": "Orientation — day of month",
    "yr": "Orientation — current year",
    "dw": "Orientation — weekday",
    "verbf": "Verbal fluency (verbf)",
    "numer_s": "Mental calculation (numer_s)",
    "tr20": "Serial subtraction (tr20)",
    "slfmem": "Self-rated memory (slfmem)",
    "cogimp": "Self-reported cognitive impairment",
    "cogothp": "Third-party reported cognitive issues",
    "batha": "ADL: bathing (1=limitation)",
    "dressa": "ADL: dressing (1=limitation)",
    "toilta": "ADL: toileting (1=limitation)",
    "beda": "ADL: getting in/out of bed (1=limitation)",
    "eata": "ADL: eating (1=limitation)",
    "chaira": "ADL: sitting/standing from chair (1=limitation)",
    "phonea": "IADL: using telephone (1=limitation)",
    "medsa": "IADL: taking medication (1=limitation)",
    "moneya": "IADL: managing money (1=limitation)",
    "shopa": "IADL: shopping (1=limitation)",
    "mealsa": "IADL: preparing meals (1=limitation)",
    "mapa": "IADL: finding one's way (1=limitation)",
    "housewka": "IADL: household chores (1=limitation)",
    "laundrya": "IADL: doing laundry (1=limitation)",
    "leavhsa": "IADL: leaving home alone (1=limitation)",
    "walk100a": "Function: walk 100 m (1=difficulty)",
    "climsa": "Function: climb several flights (1=difficulty)",
    "clim1a": "Function: climb one flight (1=difficulty)",
    "stoopa": "Function: bend/kneel (1=difficulty)",
    "pusha": "Function: push/pull objects (1=difficulty)",
    "armsa": "Function: raise arms (1=difficulty)",
    "sita": "Function: sit for 2 hours (1=difficulty)",
    "iadl_total": "Total Instrumental activities of daily living (IADL) score (sum of autonomy items)",
    "country_t0_Belgium": "Country = Belgium (1 if yes)",
    "country_t0_Croatia": "Country = Croatia (1 if yes)",
    "country_t0_Czech Republic": "Country = Czech Republic (1 if yes)",
    "country_t0_Denmark": "Country = Denmark (1 if yes)",
    "country_t0_Estonia": "Country = Estonia (1 if yes)",
    "country_t0_France": "Country = France (1 if yes)",
    "country_t0_Germany": "Country = Germany (1 if yes)",
    "country_t0_Greece": "Country = Greece (1 if yes)",
    "country_t0_Israel": "Country = Israel (1 if yes)",
    "country_t0_Italy": "Country = Italy (1 if yes)",
    "country_t0_Luxembourg": "Country = Luxembourg (1 if yes)",
    "country_t0_Poland": "Country = Poland (1 if yes)",
    "country_t0_Portugal": "Country = Portugal (1 if yes)",
    "country_t0_Slovenia": "Country = Slovenia (1 if yes)",
    "country_t0_Spain": "Country = Spain (1 if yes)",
    "country_t0_Sweden": "Country = Sweden (1 if yes)",
    "country_t0_Switzerland": "Country = Switzerland (1 if yes)",
    "score_discrim_parents": "Any parental discrimination score (higher=discrimination)",
    "score_discrim_parents_z": "Any parental discrimination score (higher=discrimination)",
    "score_discrim_parents_min": "Both-parent discrimination score (higher=discrimination)",
    "score_discrim_parents_min_z": "Both-parent discrimination score (higher=discrimination)",
    "surpeupl_c": "Household crowding (centered)",
    "sl_cs007d1": "Bathtub (0=yes, 1=no)",
    "sl_cs007d2": "Cold water (0=yes, 1=no)",
    "sl_cs007d3": "Hot water (0=yes, 1=no)",
    "sl_cs007d4": "Indoor toilet (0=yes, 1=no)",
    "sl_cs007d5": "Central heating (0=yes, 1=no)",
    "sl_cs002_": "Number of rooms",
    "sl_hs004_": "Missed school ≥1 month (0=no, 1=yes)",
    "sl_hs005_": "Confined ≥1 month (0=no, 1=yes)",
    "sl_hs006_": "Hospitalized ≥1 month (0=no, 1=yes)",
    "sl_hc002_": "Vaccinated (0=yes, 1=no)",
    "sl_hc015_": "Regular dentist (0=yes, 1=no)",
    "cc721_1": "Understanding mother (0=a lot, 3=not at all)",
    "cc721_2": "Understanding father (0=a lot, 3=not at all)",
    "cc722_1": "Relationship with mother (0=excellent, 4=poor)",
    "cc722_2": "Relationship with father (0=excellent, 4=poor)",
    "cc725_1": "Physical violence mother (0=never, 3=often)",
    "cc725_2": "Physical violence father (0=never, 3=often)",
    "cc727_": "Physical violence others (0=never, 3=often)",
    "cc729_": "Often without friends (0=never, 3=often)",
    "cc730_": "Group of friends (0=never, 3=often)",
    "cc733_": "Financial situation (0=well-off, 1=average, 2=poor)",
    "cc734_": "Financial relocation (dummies)",
    "cc735_": "External financial support (dummies)",
    "cc736__1": "cc736__1",
    "cc736__Missing": "cc736__Missing",
    "cc736__Never lived with father/father was not alive (SPONTANEOUS ONLY)": "cc736__Never lived with father/father was not alive (SPONTANEOUS ONLY)",
    "cc004d1": "Biological mother at age 10 (0=yes, 1=no)",
    "cc004d2": "Biological father at age 10 (0=yes, 1=no)",
    "cc004d3": "Adoptive mother (0=no, 1=yes)",
    "cc004d4": "Adoptive father (0=no, 1=yes)",
    "gl740dno_miss": "gl740dno_miss",
    "gl738dno_miss": "gl738dno_miss",
    "hs009d3": "Psychiatric problems (0=no, 1=yes)",
    "hs009d3_miss": "hs009d3_miss",
    "hs009dno": "No illness reported (0=no, 1=yes)",
    "hs008d9": "Dyslexia (0=no, 1=yes)",
    "hs008d9_miss": "hs008d9_miss",
    "cc734__miss": "cc734__miss",
    "cc735__miss": "cc735__miss",
    "cc004d1_miss": "cc004d1_miss",
}


def _safe_name_for_file(text: str, maxlen: int = 120) -> str:
    text = re.sub(r"[^\w.\-]+", "_", str(text), flags=re.ASCII).strip("._ ")
    if len(text) <= maxlen:
        return text or "var"
    digest = re.sub(r"^.*?([0-9a-f]{8})$", r"\1", text)
    if len(digest) != 8:
        digest = re.sub(r"[^\da-fA-F]", "", text)[-8:] or "deadbeef"
    return f"{text[: maxlen - 9]}_{digest.lower()}"


def ensure_directories() -> None:
    for folder in (AUDIT_DIR, DERIVED_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def describe_block(
    cols: Sequence[str],
    title: str,
    df: Optional[pd.DataFrame] = None,
    save: bool = True,
    save_plots: bool = True,
) -> dict:
    """Quick diagnostics for a block of numeric variables."""

    if df is None:
        raise ValueError("describe_block requires df=... explicitly.")

    present = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if not present:
        logger.info("[DIAG %s] no variables available → skip", title)
        return {"title": title, "k": 0}

    X_raw = df[present].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    n, k = X_raw.shape
    logger.info("[DIAG %s] n=%d | k=%d | missing=%d", title, n, k, len(missing))
    miss_rates = X_raw.isna().mean().sort_values(ascending=False)
    top_missing = miss_rates.head(10).to_dict()
    if top_missing:
        logger.info("  top missing rates: %s", top_missing)

    slug = _safe_name_for_file(f"block_{title}")
    if k > 0:
        X_imputed = impute_with_missmda(X_raw)
    else:
        X_imputed = X_raw.copy()

    if save:
        (DERIVED_DIR / f"{slug}__missing.csv").write_text(
            miss_rates.rename("missing_rate").to_csv(index=True)
        )
        X_imputed.corr().to_csv(DERIVED_DIR / f"{slug}__corr.csv", index=True)

    Z = (X_imputed - X_imputed.mean()) / X_imputed.std(ddof=0)
    Z.replace([np.inf, -np.inf], np.nan, inplace=True)
    alpha = _cronbach_alpha(Z)
    alpha_ord = _ordinal_alpha(X_imputed)
    if np.isfinite(alpha):
        logger.info("  Cronbach alpha (z-items) = %.3f", alpha)
    if np.isfinite(alpha_ord):
        logger.info("  Ordinal alpha (ranks) = %.3f", alpha_ord)

    Z_complete = Z.dropna()
    if k >= 2 and len(Z_complete) >= 5:
        pca = PCA(n_components=min(3, k), random_state=0)
        pca.fit(Z_complete.values)
        if save:
            loadings = pd.DataFrame(
                pca.components_.T,
                index=Z.columns,
                columns=[f"PC{i + 1}" for i in range(pca.n_components_)],
            )
            loadings.to_csv(DERIVED_DIR / f"{slug}__pca_loadings.csv")
            if save_plots:
                try:
                    import matplotlib.pyplot as plt

                    fig, ax = plt.subplots(figsize=(6.5, 4.5))
                    ax.plot(
                        range(1, len(pca.explained_variance_ratio_) + 1),
                        pca.explained_variance_ratio_,
                        marker="o",
                    )
                    ax.set_title(f"Scree plot — {title}")
                    ax.set_xlabel("Composante")
                    ax.set_ylabel("Share of explained variance")
                    fig.tight_layout(pad=1.2)
                    fig.savefig(
                        DERIVED_DIR / f"{slug}__pca_scree.png",
                        dpi=120,
                        bbox_inches="tight",
                        pad_inches=0.15,
                    )
                    plt.close(fig)
                except Exception as exc:  # pragma: no cover - matplotlib optional
                    logger.warning("  unable to draw scree plot (%s)", exc)
        var_explained = float(pca.explained_variance_ratio_[0])
        logger.info(
            "  variance explained by PC1 = %.1f%% (n=%d)",
            100 * var_explained,
            len(Z_complete),
        )
    else:
        logger.info("  PCA not computed (k<2 or too many NA)")

    return {
        "title": title,
        "k": k,
        "n": n,
        "alpha_z": alpha,
        "alpha_ordinal": alpha_ord,
        "present": present,
        "missing": missing,
    }


def _align_discrete_values(
    series_before: pd.Series, series_after: pd.Series
) -> pd.Series:
    valid = series_before.dropna()
    if valid.empty:
        return series_after

    if pd.api.types.is_numeric_dtype(valid):
        valid_numeric = pd.to_numeric(valid, errors="coerce")
    else:
        valid_numeric = pd.to_numeric(valid, errors="coerce")

    valid_numeric = valid_numeric.dropna()
    if valid_numeric.empty:
        return series_after

    levels = np.array(sorted(pd.unique(valid_numeric.astype(float))))
    if levels.size == 0 or not np.all(np.isfinite(levels)):
        return series_after

    def _project(value: object) -> object:
        if pd.isna(value):
            return np.nan
        try:
            value_float = float(value)
        except (TypeError, ValueError):
            return value
        idx = int(np.argmin(np.abs(levels - value_float)))
        return levels[idx]

    aligned = series_after.map(_project)
    if np.all(np.mod(levels, 1) == 0):
        try:
            aligned = aligned.round().astype("Int64")
        except Exception:
            aligned = aligned.round()
    return aligned


def _cronbach_alpha(matrix: pd.DataFrame) -> float:
    """Standard Cronbach alpha on an aligned numeric matrix."""
    if matrix.empty or matrix.shape[1] < 2:
        return math.nan
    clean = matrix.dropna()
    if clean.shape[0] < 5:
        return math.nan
    variances = clean.var(axis=0, ddof=0)
    total_score = clean.sum(axis=1)
    total_var = total_score.var(ddof=0)
    if not np.isfinite(total_var) or total_var == 0:
        return math.nan
    k = clean.shape[1]
    return float(k / (k - 1.0) * (1.0 - variances.sum() / total_var))


def _ordinal_alpha(matrix: pd.DataFrame) -> float:
    """Approximate ordinal alpha based on item ranks."""
    if matrix.empty or matrix.shape[1] < 2:
        return math.nan
    numeric = matrix.apply(pd.to_numeric, errors="coerce")
    ranked = numeric.apply(lambda col: col.rank(method="average"))
    return _cronbach_alpha(ranked)


def impute_with_missmda(
    df: pd.DataFrame,
    n_components: Optional[int] = None,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Iterative PCA imputation inspired by missMDA::imputePCA.

    Args:
        df: Numeric variables to impute (index preserved as-is).
        n_components: Maximum number of principal components used during reconstruction.
            If ``None``, fallback to ``min(5, k_max)`` as missMDA does.
        max_iter: Maximum number of successive PCA iterations before forcing a stop.
        tol: Relative convergence threshold between two iterations for the imputed cells.

    Returns:
        DataFrame with the same index/columns as ``df``, fully numeric and without NA.
    """

    if df.empty:
        return df

    X = df.astype(float).to_numpy(copy=True)
    missing_mask = ~np.isfinite(X)
    if not missing_mask.any():
        return df.astype(float)

    # Initialize missing values with column means (same starting point as missMDA)
    col_means = np.nanmean(np.where(missing_mask, np.nan, X), axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    idx_missing = np.where(missing_mask)
    X[idx_missing] = col_means[idx_missing[1]]

    prev_missing_values = X[idx_missing].copy()
    n_samples, n_features = X.shape

    for _ in range(max_iter):
        # Standardize each column (z-score)
        mu = X.mean(axis=0)
        sigma = X.std(axis=0, ddof=0)
        sigma[sigma == 0] = 1.0
        X_centered = (X - mu) / sigma

        k_max = min(n_features - 1, n_samples - 1)
        if k_max < 1:
            break
        if n_components is None:
            k = min(5, k_max)
        else:
            k = min(n_components, k_max)
        if k < 1:
            k = 1

        try:
            # SVD decomposition → truncated PCA reconstruction (k components)
            U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
        except np.linalg.LinAlgError:
            break

        U_k = U[:, :k]
        s_k = s[:k]
        Vt_k = Vt[:k, :]
        X_reconstructed_centered = (U_k * s_k) @ Vt_k
        X_hat = X_reconstructed_centered * sigma + mu

        updated_values = X_hat[idx_missing]
        diff = updated_values - prev_missing_values
        denom = np.linalg.norm(prev_missing_values) or 1.0
        # Stopping criterion: relative variation of imputed values
        if np.linalg.norm(diff) / denom < tol:
            X[idx_missing] = updated_values
            break

        X[idx_missing] = updated_values
        prev_missing_values = updated_values

    return pd.DataFrame(X, columns=df.columns, index=df.index)


def impute_with_mice(
    df: pd.DataFrame,
    max_iter: int = 10,
    random_state: int = 42,
    sample_posterior: bool = False,
) -> pd.DataFrame:
    """IterativeImputer (MICE-style) imputation for numeric matrices."""
    if df.empty:
        return df

    numeric = df.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    cols_all_na = [col for col in numeric.columns if numeric[col].isna().all()]
    if cols_all_na:
        numeric = numeric.drop(columns=cols_all_na)
    if numeric.empty:
        return numeric

    imputer = IterativeImputer(
        max_iter=max_iter,
        random_state=random_state,
        sample_posterior=sample_posterior,
    )
    imputed = imputer.fit_transform(numeric)
    return pd.DataFrame(imputed, columns=numeric.columns, index=numeric.index)


@dataclass
class PooledGLMResult:
    params: pd.Series
    bse: pd.Series
    pvalues: pd.Series
    cov_params: pd.DataFrame
    llf: float = math.nan


def _is_binary_series(series: pd.Series) -> bool:
    values = pd.to_numeric(series, errors="coerce").dropna().unique()
    if values.size == 0:
        return False
    return set(values.tolist()).issubset({0, 1})


def _ensure_books_ord(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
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
    return df


def _apply_direction_inversions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Invert selected variable directions so higher values indicate more adversity/risk.
    """
    df = df.copy()

    for col in ["gl740dno", "gl738dno", "annees_educ_ge9", "bonne_audition_w6"]:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        mask = series.isin([0, 1])
        flipped = series.copy()
        flipped.loc[mask] = 1 - series.loc[mask]
        df[col] = flipped.round().astype("Int64")

    if "books_ord_c" in df.columns:
        df["books_ord_c"] = -pd.to_numeric(df["books_ord_c"], errors="coerce")

    return df


def _add_parental_discrimination_any(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a single binary indicator for any parental discrimination in childhood.

    This helper assumes `gl738dno` and `gl740dno` have already been direction-
    aligned so that 1 indicates discrimination and 0 indicates no discrimination.
    The merged indicator is coded as:
    - 1 if either parent is reported as discriminated against,
    - 0 if both observed parents are coded as non-discriminated,
    - missing if both parental items are missing.
    """
    df = df.copy()
    discrim_cols = [col for col in ["gl738dno", "gl740dno"] if col in df.columns]
    if not discrim_cols:
        return df

    block = df[discrim_cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    valid_counts = block.notna().sum(axis=1)
    merged = block.max(axis=1, skipna=True)
    merged.loc[valid_counts == 0] = np.nan
    df["parental_discrimination_any"] = (
        pd.Series(merged, index=df.index).round().astype("Int64")
    )
    return df


def _first_non_missing(series: pd.Series) -> object:
    non_missing = series.dropna()
    if non_missing.empty:
        return pd.NA
    return non_missing.iloc[0]


def _fill_age_from_interview_date(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "date_t0" not in df.columns or "yrbirth_do_w6" not in df.columns:
        return df
    dt = pd.to_datetime(df["date_t0"], errors="coerce")
    birth_year = pd.to_numeric(df["yrbirth_do_w6"], errors="coerce")
    year = dt.dt.year.astype("Float64")
    month = dt.dt.month.astype("Float64")
    day = dt.dt.day.astype("Float64")
    frac = (month - 1) / 12.0 + (day - 1) / 365.25
    age_calc = year + frac - birth_year
    age_calc = age_calc.where(age_calc.between(0, 120))
    if "age_w6" in df.columns:
        base = pd.to_numeric(df["age_w6"], errors="coerce")
        df["age_w6"] = age_calc.where(age_calc.notna(), base)
    else:
        df["age_w6"] = age_calc
    return df


def build_mice_input_frame_interview(final_df: pd.DataFrame) -> pd.DataFrame:
    df = final_df.copy()
    if "mergeid" in df.columns and "phase_t0" in df.columns:
        df = df.drop_duplicates(subset=["mergeid", "phase_t0"], keep="first")
    df = _fill_age_from_interview_date(df)
    if "event_01" in df.columns:
        df["event_01"] = pd.to_numeric(df["event_01"], errors="coerce")
    for col in MICE_INTERVIEW_VARS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    cols = [
        col
        for col in [
            "mergeid",
            "phase_t0",
            "country_t0",
            "ragender",
            "event_01",
            *MICE_INTERVIEW_VARS,
        ]
        if col in df.columns
    ]
    return df[cols].copy()


def build_mice_input_frame_person(final_df: pd.DataFrame) -> pd.DataFrame:
    df = recode_wave7_variables(final_df.copy())
    df = _ensure_books_ord(df)
    event_any = None
    if "event_01" in df.columns and "mergeid" in df.columns:
        event_any = (
            pd.to_numeric(df["event_01"], errors="coerce").groupby(df["mergeid"]).max()
        )
    finance_nominals = [
        col
        for col in df.columns
        if col.startswith(("cc734_", "cc735_", "cc736_")) and not col.endswith("_miss")
    ]
    base_cols = [
        col
        for col in [
            "mergeid",
            "country_t0",
            "ragender",
            *MICE_PERSON_VARS,
        ]
        if col in df.columns
    ]
    cols = list(dict.fromkeys(base_cols + finance_nominals))
    df = df[cols].copy()
    if "mergeid" in df.columns:
        df = df.groupby("mergeid", as_index=False).agg(_first_non_missing)
    if event_any is not None and "mergeid" in df.columns:
        # event_01 excluded from person-level imputation by design
        pass
    for col in [
        "annees_educ",
        "books_ord",
        *MICE_COUNT_VARS,
        *MICE_ORDINAL_VARS,
        *MICE_BINARY_VARS,
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.copy()


def build_mice_metadata(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for col in df.columns:
        method = ""
        ordered = False
        if col in MICE_PREDICTOR_ONLY:
            method = ""
        elif col in MICE_ORDINAL_VARS:
            method = "polr"
            ordered = True
        elif col in MICE_COUNT_VARS:
            method = MICE_CONTINUOUS_METHOD
        elif col in MICE_BINARY_VARS or _is_binary_series(df[col]):
            method = "2l.bin"
        else:
            if df[col].dtype == object and col not in MICE_PREDICTOR_ONLY:
                method = "polyreg"
            else:
                method = MICE_CONTINUOUS_METHOD

        rows.append(
            {
                "name": col,
                "method": method,
                "ordered": bool(ordered),
            }
        )
    return pd.DataFrame(rows)


def _cast_imputed_columns(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    meta_map = meta.set_index("name")["method"].to_dict()
    for col, method in meta_map.items():
        if col not in df.columns:
            continue
        if method in {"pmm", "pois", "logreg", "polr", "2l.pmm", "2l.norm", "2l.bin"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if method in {"logreg", "2l.bin"}:
            rounded = df[col].round()
            df[col] = rounded.clip(lower=0, upper=1).astype("Int64")
        if method == "polr":
            rounded = df[col].round()
            df[col] = rounded.astype("Int64")
    return df


def _format_duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _parse_mice_progress(
    log_path: Path, m: int, maxit: int
) -> tuple[Optional[float], str]:
    if not log_path.exists():
        return None, "no_mice_log"
    lines = log_path.read_text(errors="ignore").splitlines()
    last_line = ""
    iter_val = None
    imp_val = None
    for line in reversed(lines):
        match = re.match(r"^\\s*(\\d+)\\s+(\\d+)\\b", line)
        if match:
            iter_val = int(match.group(1))
            imp_val = int(match.group(2))
            last_line = line.strip()
            break
        if not last_line and line.strip():
            last_line = line.strip()
    if iter_val is None or imp_val is None or m <= 0 or maxit <= 0:
        return None, last_line or "no_progress"
    progress = ((iter_val - 1) * m + imp_val) / (m * maxit)
    progress = max(0.0, min(1.0, progress))
    return progress, last_line or "no_progress"


def _append_mice_checkpoint(
    label: str,
    start_time: float,
    log_path: Path,
    m: int,
    maxit: int,
    done: bool = False,
) -> None:
    progress, last_line = _parse_mice_progress(log_path, m, maxit)
    elapsed = time.time() - start_time
    if progress and progress > 0:
        eta = elapsed * (1 / progress - 1)
        progress_str = f"{progress * 100:.1f}%"
        eta_str = _format_duration(eta)
    else:
        progress_str = "NA"
        eta_str = "NA"
    status = "done" if done else "running"
    line = (
        f"{datetime.now():%Y-%m-%d %H:%M:%S} | {label} | {status} | "
        f"elapsed={_format_duration(elapsed)} | progress={progress_str} | eta={eta_str} | {last_line}"
    )
    MICE_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MICE_CHECKPOINT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _run_mice_with_checkpoints(
    cmd: list[str],
    log_path: Path,
    label: str,
    m: int,
    maxit: int,
) -> None:
    start = time.time()
    proc = subprocess.Popen(cmd)
    while True:
        ret = proc.poll()
        if ret is not None:
            break
        _append_mice_checkpoint(label, start, log_path, m, maxit, done=False)
        # Keep checkpoint polling responsive enough that the main pipeline
        # resumes shortly after an imputation subprocess finishes.
        time.sleep(10)
    _append_mice_checkpoint(label, start, log_path, m, maxit, done=True)
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def _run_mice_imputation_dataset(
    df: pd.DataFrame,
    input_path: Path,
    meta_path: Path,
    output_path: Path,
    log_path: Path,
    m: int,
    maxit: int,
    seed: int,
    two_level: bool,
    reuse_if_exists: bool = True,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    ensure_directories()
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    mice_df = df.copy()
    mergeid_map: Optional[dict[int, str]] = None
    if "mergeid" in mice_df.columns:
        mergeid_series = mice_df["mergeid"].astype("string")
        codes, uniques = pd.factorize(mergeid_series, sort=True)
        codes = pd.Series(codes, index=mice_df.index)
        codes = codes.where(codes >= 0, pd.NA)
        codes = codes + 1
        mice_df = mice_df.copy()
        mice_df["mergeid"] = codes.astype("Int64")
        mergeid_map = {idx: str(val) for idx, val in enumerate(uniques, start=1)}

    meta = build_mice_metadata(mice_df)

    input_path.parent.mkdir(parents=True, exist_ok=True)
    mice_df.to_csv(input_path, index=False)
    meta.to_csv(meta_path, index=False)

    if not reuse_if_exists:
        if output_path.exists():
            output_path.unlink()
        if log_path.exists():
            log_path.unlink()

    can_reuse = False
    if reuse_if_exists and output_path.exists():
        output_mtime = output_path.stat().st_mtime
        dependency_paths = [input_path, meta_path]
        if MICE_R_SCRIPT.exists():
            dependency_paths.append(MICE_R_SCRIPT)
        newest_dependency = max(
            path.stat().st_mtime for path in dependency_paths if path.exists()
        )
        can_reuse = output_mtime >= newest_dependency
        if can_reuse:
            logger.info("MICE output found, reusing: %s", output_path)
        else:
            logger.info("MICE output outdated, recomputing: %s", output_path)

    if not can_reuse:
        if not MICE_R_SCRIPT.exists():
            raise FileNotFoundError(f"Missing R script: {MICE_R_SCRIPT}")
        cmd = [
            "Rscript",
            str(MICE_R_SCRIPT),
            str(input_path),
            str(meta_path),
            str(output_path),
            str(m),
            str(maxit),
            str(seed),
            str(log_path),
            "1" if two_level else "0",
        ]
        logger.info("MICE log: %s", log_path)
        logger.info("Running MICE in R: %s", " ".join(cmd))
        _run_mice_with_checkpoints(cmd, log_path, label=log_path.stem, m=m, maxit=maxit)

    imputed_long = pd.read_csv(output_path)
    if ".imp" not in imputed_long.columns:
        raise RuntimeError("MICE output missing .imp column.")
    if MICE_EXCLUDE_IMPUTATIONS:
        imp_vals = pd.to_numeric(imputed_long[".imp"], errors="coerce").astype("Int64")
        imputed_long[".imp"] = imp_vals
        to_drop = sorted(set(int(x) for x in MICE_EXCLUDE_IMPUTATIONS))
        present = sorted(set(imp_vals.dropna().astype(int).unique()) & set(to_drop))
        if present:
            logger.warning("Dropping imputations: %s", present)
            imputed_long = imputed_long.loc[~imp_vals.isin(present)].copy()

    imputed_dict: dict[int, pd.DataFrame] = {}
    for imp_id in sorted(imputed_long[".imp"].unique()):
        df_imp = imputed_long.loc[imputed_long[".imp"] == imp_id].copy()
        if ".id" in df_imp.columns:
            df_imp = df_imp.set_index(".id")
            df_imp.index = df_imp.index.astype(int)
            df_imp.index.name = None
        df_imp = df_imp.drop(columns=[".imp", ".id"], errors="ignore")
        df_imp = _cast_imputed_columns(df_imp, meta)
        if "mergeid" in df_imp.columns:
            if mergeid_map:
                mergeid_codes = (
                    pd.to_numeric(df_imp["mergeid"], errors="coerce")
                    .round()
                    .astype("Int64")
                )
                df_imp["mergeid"] = mergeid_codes.map(mergeid_map).astype("string")
            else:
                df_imp["mergeid"] = df_imp["mergeid"].astype(str)
        for col in ["phase_t0", "ragender"]:
            if col in df_imp.columns:
                df_imp[col] = pd.to_numeric(df_imp[col], errors="coerce")
        imputed_dict[int(imp_id)] = df_imp

    if not imputed_dict:
        raise RuntimeError("MICE output produced no imputations.")
    return imputed_dict, meta


def run_mice_imputation(
    final_df: pd.DataFrame,
    m: int = MICE_M,
    maxit: int = MICE_MAXIT,
    seed: int = MICE_SEED,
    reuse_if_exists: bool = True,
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    if not reuse_if_exists and MICE_CHECKPOINT_PATH.exists():
        MICE_CHECKPOINT_PATH.unlink()
    interview_df = build_mice_input_frame_interview(final_df)
    person_df = build_mice_input_frame_person(final_df)

    interview_impute_cols = [
        col for col in MICE_INTERVIEW_VARS if col in interview_df.columns
    ]
    person_impute_cols = [
        col
        for col in person_df.columns
        if col not in {"mergeid", "country_t0", "ragender", "event_01"}
    ]

    if "mergeid" not in interview_df.columns or "phase_t0" not in interview_df.columns:
        raise RuntimeError("Interview-level MICE requires mergeid and phase_t0.")
    if "mergeid" not in person_df.columns:
        raise RuntimeError("Person-level MICE requires mergeid.")

    interview_imps, meta_interview = _run_mice_imputation_dataset(
        interview_df,
        MICE_INTERVIEW_INPUT_PATH,
        MICE_INTERVIEW_META_PATH,
        MICE_INTERVIEW_OUTPUT_PATH,
        MICE_LOG_INTERVIEW_PATH,
        m=m,
        maxit=maxit,
        seed=seed,
        two_level=True,
        reuse_if_exists=reuse_if_exists,
    )
    person_imps, _ = _run_mice_imputation_dataset(
        person_df,
        MICE_PERSON_INPUT_PATH,
        MICE_PERSON_META_PATH,
        MICE_PERSON_OUTPUT_PATH,
        MICE_LOG_PERSON_PATH,
        m=m,
        maxit=maxit,
        seed=seed,
        two_level=False,
        reuse_if_exists=reuse_if_exists,
    )

    common_imps = sorted(set(interview_imps) & set(person_imps))
    if not common_imps:
        raise RuntimeError(
            "No common imputations between interview-level and person-level MICE."
        )

    imputed_list: list[pd.DataFrame] = []
    for imp_id in common_imps:
        df_imp = final_df.copy()

        inter = interview_imps[imp_id].copy()
        inter_cols = ["mergeid", "phase_t0"] + interview_impute_cols
        inter_cols = [col for col in inter_cols if col in inter.columns]
        df_imp = df_imp.merge(
            inter[inter_cols],
            on=["mergeid", "phase_t0"],
            how="left",
            suffixes=("", "__imp"),
        )
        for col in interview_impute_cols:
            col_imp = f"{col}__imp"
            if col_imp in df_imp.columns:
                df_imp[col] = df_imp[col_imp]
        df_imp = df_imp.drop(
            columns=[col for col in df_imp.columns if col.endswith("__imp")],
            errors="ignore",
        )

        pers = person_imps[imp_id].copy()
        pers_cols = ["mergeid"] + person_impute_cols
        pers_cols = [col for col in pers_cols if col in pers.columns]
        df_imp = df_imp.merge(
            pers[pers_cols], on="mergeid", how="left", suffixes=("", "__pimp")
        )
        for col in person_impute_cols:
            col_imp = f"{col}__pimp"
            if col_imp in df_imp.columns:
                df_imp[col] = df_imp[col_imp]
        df_imp = df_imp.drop(
            columns=[col for col in df_imp.columns if col.endswith("__pimp")],
            errors="ignore",
        )

        for base in W7_NOMINAL_VARS:
            if base in df_imp.columns and any(
                col.startswith(f"{base}_") and col != base for col in df_imp.columns
            ):
                df_imp = df_imp.drop(columns=[base], errors="ignore")

        imputed_list.append(df_imp)

    return imputed_list, meta_interview


def build_childhood_scores_from_imputed(df_source: pd.DataFrame) -> pd.DataFrame:
    df_source = df_source.copy()
    if (
        "sl_cs003_" in df_source.columns
        and "sl_cs002_" in df_source.columns
        and "surpeuplement" not in df_source.columns
    ):
        num = pd.to_numeric(df_source["sl_cs003_"], errors="coerce")
        den = pd.to_numeric(df_source["sl_cs002_"], errors="coerce")
        surpeu = num / den
        surpeu = surpeu.replace([np.inf, -np.inf], np.nan)
        df_source["surpeuplement"] = surpeu
    housing_block = [col for col in CHILDHOOD_HOUSING_VARS if col in df_source.columns]
    health_block = [col for col in CHILDHOOD_HEALTH_VARS if col in df_source.columns]
    finance_block = ["cc733_"] + [
        col
        for col in df_source.columns
        if col.startswith(("cc734_", "cc735_", "cc736_"))
    ]
    violence_block = [
        col for col in CHILDHOOD_VIOLENCE_VARS if col in df_source.columns
    ]
    discrim_block = [
        col for col in ["gl740dno", "gl738dno"] if col in df_source.columns
    ]
    for col in discrim_block:
        series = pd.to_numeric(df_source[col], errors="coerce")
        mask = series.isin([0, 1])
        aligned = series.copy()
        aligned.loc[mask] = 1 - series.loc[mask]
        df_source[col] = aligned

    score_config = {
        "score_logement_enf": {
            "cols": housing_block,
            "min_nonmissing": 2,
            "anchor": "surpeuplement",
            "rank_min_nonmissing": 2,
        },
        "score_sante_enf": {
            "cols": health_block,
            "min_nonmissing": 2,
            "anchor": "sl_hs004_",
        },
        "score_finance_enf": {
            "cols": finance_block,
            "min_nonmissing": 2,
            "anchor": "cc733_",
        },
        "score_violences_enf": {
            "cols": violence_block,
            "min_nonmissing": 2,
            "anchor": "cc725_1",
        },
        "score_discrim_parents": {
            "cols": discrim_block,
            "min_nonmissing": 1,
            "strategy": "max",
        },
        "score_discrim_parents_min": {
            "cols": discrim_block,
            "min_nonmissing": 1,
            "strategy": "min",
        },
    }

    scores = compute_scores(df_source, score_config)
    base = pd.DataFrame(index=df_source.index)
    if "mergeid" in df_source.columns:
        base["mergeid"] = df_source["mergeid"]
    df_scores = base.merge(scores, left_index=True, right_index=True, how="left")
    return df_scores


def _ensure_finance_scores_present(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute childhood finance scores when the generic score builder left them missing."""
    needs_finance = False
    for col in ("score_finance_enf", "score_finance_enf_z"):
        if (
            col not in df.columns
            or pd.to_numeric(df.get(col), errors="coerce").isna().all()
        ):
            needs_finance = True
            break
    if not needs_finance:
        return df

    finance_cols = [
        col
        for col in df.columns
        if col == "cc733_"
        or col.startswith("cc734_")
        or col.startswith("cc735_")
        or col.startswith("cc736__")
    ]
    if not finance_cols:
        return df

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
    return df


def _fit_glm_cluster(
    X: pd.DataFrame, y: pd.Series, offset: pd.Series, groups: pd.Series
) -> Tuple[Results, str, Tuple[float, float, float, int, int], int]:
    family = sm.families.Binomial(link=sm.families.links.cloglog())
    model = sm.GLM(y, X, family=family, offset=offset)
    try:
        res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        cov_note = "Cluster-robust (mergeid)"
    except Exception:
        res = model.fit()
        cov_note = "Non-robust (fallback)"

    sizes = groups.value_counts()
    cluster_stats = (
        float(sizes.quantile(0.05)),
        float(sizes.median()),
        float(sizes.quantile(0.95)),
        int(sizes.min()),
        int(sizes.max()),
    )
    n_clusters = sizes.shape[0]
    return res, cov_note, cluster_stats, n_clusters


def pool_glm_results(results: Sequence[Results]) -> PooledGLMResult:
    params_list = [pd.Series(res.params) for res in results]
    cov_list = [pd.DataFrame(res.cov_params()) for res in results]
    params_df = pd.concat(params_list, axis=1)
    q_bar = params_df.mean(axis=1)

    u_bar = sum(cov_list) / len(cov_list)
    diffs = [p - q_bar for p in params_list]
    if len(diffs) > 1:
        b = pd.DataFrame(0.0, index=q_bar.index, columns=q_bar.index)
        for d in diffs:
            b += pd.DataFrame(np.outer(d, d), index=q_bar.index, columns=q_bar.index)
        b = b / (len(diffs) - 1)
    else:
        b = pd.DataFrame(0.0, index=q_bar.index, columns=q_bar.index)
    t_mat = u_bar + (1 + 1 / len(diffs)) * b

    se = pd.Series(np.sqrt(np.diag(t_mat)), index=q_bar.index)
    z = q_bar / se
    pvals = pd.Series(2 * norm.sf(np.abs(z)), index=q_bar.index)

    llf = float(np.mean([getattr(res, "llf", np.nan) for res in results]))
    return PooledGLMResult(
        params=q_bar,
        bse=se,
        pvalues=pvals,
        cov_params=pd.DataFrame(t_mat, index=q_bar.index, columns=q_bar.index),
        llf=llf,
    )


def remove_zero_variance_columns(X: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    zero_var = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
    X = X.drop(columns=[col for col in zero_var if col != "const"], errors="ignore")
    return X, [col for col in zero_var if col != "const"]


def drop_event_separation_columns(
    X: pd.DataFrame,
    y: pd.Series,
    reference: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    if X.empty:
        return X, []

    y_aligned = y.reindex(X.index)
    event_mask = y_aligned.fillna(0).astype(bool)
    event_count = int(event_mask.sum())
    if event_count == 0:
        return X, []

    if reference is not None:
        ref_cols = [col for col in X.columns if col in reference.columns]
        ref = reference.loc[X.index, ref_cols]
    else:
        ref = X

    binary_cols: List[str] = []
    for col in X.columns:
        if col == "const" or col not in ref.columns:
            continue
        series = pd.to_numeric(ref[col], errors="coerce")
        unique_vals = pd.unique(series.dropna())
        if len(unique_vals) == 0:
            continue
        if set(unique_vals).issubset({0.0, 1.0}):
            binary_cols.append(col)

    to_drop: List[str] = []
    for col in binary_cols:
        series = pd.to_numeric(ref[col], errors="coerce")
        event_values = series[event_mask].dropna()
        if event_values.empty:
            continue
        ones = event_values.sum()
        count = event_values.count()
        if ones == 0 or ones == count:
            to_drop.append(col)

    if to_drop:
        X = X.drop(columns=to_drop, errors="ignore")
    return X, to_drop


def load_wave7_household_data() -> pd.DataFrame:
    logger.info("Loading W7 .dta files (%d)", len(WAVE7_FILES))
    datasets = []
    for filename in WAVE7_FILES:
        path = WAVE7_DIR / filename
        datasets.append(pd.read_stata(path))
    merged = datasets[0]
    for df in datasets[1:]:
        overlap = set(merged.columns).intersection(df.columns) - {"mergeid"}
        merged = merged.merge(df.drop(columns=overlap), on="mergeid", how="inner")
    merged["mergeid"] = merged["mergeid"].astype(str)
    transform_wave7_household(merged)
    return merged


def transform_wave7_household(df: pd.DataFrame) -> None:
    rename_map = {
        "cc002_": "sl_cs002_",
        "cc003_": "sl_cs003_",
        "cc007d1": "sl_cs007d1",
        "cc007d2": "sl_cs007d2",
        "cc007d3": "sl_cs007d3",
        "cc007d4": "sl_cs007d4",
        "cc007d5": "sl_cs007d5",
        "cc008_": "sl_cs008_",
        "rh002_": "sl_hc002_",
        "rh015_": "sl_hc015_",
        "hs004_": "sl_hs004_",
        "hs005_": "sl_hs005_",
        "hs006_": "sl_hs006_",
    }
    df.rename(columns=rename_map, inplace=True)
    vars_to_clean = [
        "sl_cs002_",
        "sl_cs003_",
        *[f"sl_cs007d{i}" for i in range(1, 6)],
        "sl_cs008_",
        "sl_hs004_",
        "sl_hs005_",
        "sl_hs006_",
        "sl_hc002_",
        "sl_hc015_",
    ]
    for var in vars_to_clean:
        if var in df.columns:
            df[var] = df[var].replace({"Refusal": np.nan, "Don't know": np.nan})

    for var in ("sl_cs002_", "sl_cs003_"):
        if var in df.columns:
            df[var] = pd.to_numeric(df[var], errors="coerce")

    df["surpeuplement"] = df["sl_cs003_"] / df["sl_cs002_"]
    df.loc[~np.isfinite(df["surpeuplement"]), "surpeuplement"] = np.nan

    for i in range(1, 6):
        var = f"sl_cs007d{i}"
        if var in df.columns:
            df[var] = df[var].map({"Selected": 0, "Not selected": 1})

    books_map = {
        "None or very few (0-10 books)": 1,
        "Enough to fill one shelf (11-25 books)": 2,
        "Enough to fill one bookcase (26-100 books)": 3,
        "Enough to fill two bookcases (101-200 books)": 4,
        "Enough to fill two or more bookcases (more than 200 books)": 5,
    }
    if "sl_cs008_" in df.columns:
        if df["sl_cs008_"].dtype == object:
            df["books_ord"] = df["sl_cs008_"].replace(books_map)
        else:
            df["books_ord"] = pd.to_numeric(df["sl_cs008_"], errors="coerce")
        df["books_ord"] = df["books_ord"].clip(1, 5).astype("Int64")
    else:
        df["books_ord"] = pd.Series(dtype="Int64")

    for var in ("sl_hs004_", "sl_hs005_", "sl_hs006_"):
        if var in df.columns:
            df[var] = df[var].map({"Yes": 1, "No": 0})
    for var in ("sl_hc002_", "sl_hc015_"):
        if var in df.columns:
            df[var] = df[var].map({"Yes": 0, "No": 1})

    if "dn041_" in df.columns:
        df["dn041_"] = pd.to_numeric(df["dn041_"], errors="coerce")
        df["dn041_"] = df["dn041_"].replace(
            {-1: np.nan, -2: np.nan, -3: np.nan, 9997: np.nan, 9999: np.nan}
        )
        df.loc[~df["dn041_"].between(0, 80), "dn041_"] = np.nan
        df["annees_educ"] = df["dn041_"]

    if "ph006d3" in df.columns:
        series = df["ph006d3"].replace(
            {"Selected": 1, "Not selected": 0, "Yes": 1, "No": 0}
        )
        series = pd.to_numeric(series, errors="coerce").replace(
            {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
        )
        df["hypercholesterolemie"] = series.where(series.isin([0, 1]), np.nan)

    if "ho037_" in df.columns:
        pollution_map = {
            "A big city": 1,
            "The suburbs or outskirts of a big city": 2,
            "A large town": 3,
            "A small town": 4,
            "A rural area or village": 5,
        }
        series = df["ho037_"].replace(pollution_map)
        series = pd.to_numeric(series, errors="coerce")
        series = series.replace({-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan})
        series = series.where(series.between(1, 5))
        df["ho037_"] = series
        df["pollution"] = np.where(
            series == 5, 0, np.where(series.between(1, 4), 1, np.nan)
        )

    # Vision (proche/loin) : coder Refusal/Don't know/98/99 en NA puis prendre la pire modalité
    vision_vars = ["ph043_", "ph044_"]
    available_vision = [v for v in vision_vars if v in df.columns]
    if available_vision:
        vision_map = {
            "Excellent": 1,
            "Very good": 2,
            "Good": 3,
            "Fair": 4,
            "Poor": 5,
            1: 1,
            2: 2,
            3: 3,
            4: 4,
            5: 5,
        }
        vision_df = df[available_vision].apply(lambda s: s.replace(vision_map))
        vision_df = vision_df.apply(pd.to_numeric, errors="coerce")
        vision_df = vision_df.replace({98: np.nan, 99: np.nan, -1: np.nan, -2: np.nan})
        vision_df = vision_df.where((vision_df >= 1) & (vision_df <= 5))
        df["mauvaise_vision"] = vision_df.max(axis=1, skipna=True)
        df.loc[~df["mauvaise_vision"].between(1, 5), "mauvaise_vision"] = np.nan


def load_person_period_data() -> pd.DataFrame:
    df = pd.read_csv(LONGI_PATH, dtype={"mergeid": str})
    return df


def load_w6_covariates() -> pd.DataFrame:
    df = pd.read_csv(W6_COV_PATH, dtype={"mergeid": str})
    if not df["mergeid"].is_unique:
        df = df.drop_duplicates("mergeid", keep="first")

    # --- Optional fallback variables from W6 raw files (vision, education, cholesterol, pollution) ---
    try:
        ph_cols = ["mergeid", "ph043_", "ph044_", "ph006d3"]
        ph6 = pd.read_stata(
            WAVE6_DIR / "sharew6_rel9-0-0_ph.dta",
            columns=ph_cols,
            convert_categoricals=False,
        )
        ph6["mergeid"] = ph6["mergeid"].astype(str)
        vision_map = {
            "Excellent": 1,
            "Very good": 2,
            "Good": 3,
            "Fair": 4,
            "Poor": 5,
            1: 1,
            2: 2,
            3: 3,
            4: 4,
            5: 5,
        }
        vision_df = ph6[["ph043_", "ph044_"]].apply(lambda s: s.replace(vision_map))
        vision_df = vision_df.apply(pd.to_numeric, errors="coerce").replace(
            {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
        )
        vision_df = vision_df.where((vision_df >= 1) & (vision_df <= 5))
        ph6["mauvaise_vision_w6"] = vision_df.max(axis=1, skipna=True)

        chol = ph6["ph006d3"].replace(
            {"Selected": 1, "Not selected": 0, "Yes": 1, "No": 0}
        )
        chol = pd.to_numeric(chol, errors="coerce").replace(
            {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
        )
        ph6["hypercholesterolemie_w6"] = chol.where(chol.isin([0, 1]), np.nan)
        ph6 = ph6[["mergeid", "mauvaise_vision_w6", "hypercholesterolemie_w6"]]
    except Exception as exc:  # pragma: no cover - best effort fallback
        logger.warning("Could not load W6 PH extras: %s", exc)
        ph6 = pd.DataFrame(
            columns=["mergeid", "mauvaise_vision_w6", "hypercholesterolemie_w6"]
        )

    try:
        dn_cols = ["mergeid", "dn041_"]
        dn6 = pd.read_stata(
            WAVE6_DIR / "sharew6_rel9-0-0_dn.dta",
            columns=dn_cols,
            convert_categoricals=False,
        )
        dn6["mergeid"] = dn6["mergeid"].astype(str)
        dn6["dn041_"] = pd.to_numeric(dn6["dn041_"], errors="coerce")
        dn6["dn041_"] = dn6["dn041_"].replace(
            {-1: np.nan, -2: np.nan, -3: np.nan, 9997: np.nan, 9999: np.nan}
        )
        dn6.loc[~dn6["dn041_"].between(0, 80), "dn041_"] = np.nan
        dn6.rename(columns={"dn041_": "annees_educ_w6"}, inplace=True)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not load W6 DN extras: %s", exc)
        dn6 = pd.DataFrame(columns=["mergeid", "annees_educ_w6"])

    try:
        dn_cols = ["mergeid", "dn041_"]
        dn5 = pd.read_stata(
            WAVE5_DIR / "sharew5_rel9-0-0_dn.dta",
            columns=dn_cols,
            convert_categoricals=False,
        )
        dn5["mergeid"] = dn5["mergeid"].astype(str)
        dn5["dn041_"] = pd.to_numeric(dn5["dn041_"], errors="coerce")
        dn5["dn041_"] = dn5["dn041_"].replace(
            {-1: np.nan, -2: np.nan, -3: np.nan, 9997: np.nan, 9999: np.nan}
        )
        dn5.loc[~dn5["dn041_"].between(0, 80), "dn041_"] = np.nan
        dn5.rename(columns={"dn041_": "annees_educ_w5"}, inplace=True)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not load W5 DN extras: %s", exc)
        dn5 = pd.DataFrame(columns=["mergeid", "annees_educ_w5"])

    try:
        dn_cols = ["mergeid", "dn041_"]
        dn4 = pd.read_stata(
            WAVE4_DIR / "sharew4_rel9-0-0_dn.dta",
            columns=dn_cols,
            convert_categoricals=False,
        )
        dn4["mergeid"] = dn4["mergeid"].astype(str)
        dn4["dn041_"] = pd.to_numeric(dn4["dn041_"], errors="coerce")
        dn4["dn041_"] = dn4["dn041_"].replace(
            {-1: np.nan, -2: np.nan, -3: np.nan, 9997: np.nan, 9999: np.nan}
        )
        dn4.loc[~dn4["dn041_"].between(0, 80), "dn041_"] = np.nan
        dn4.rename(columns={"dn041_": "annees_educ_w4"}, inplace=True)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not load W4 DN extras: %s", exc)
        dn4 = pd.DataFrame(columns=["mergeid", "annees_educ_w4"])

    try:
        ho_cols = ["mergeid", "ho037_"]
        ho6 = pd.read_stata(
            WAVE6_DIR / "sharew6_rel9-0-0_ho.dta",
            columns=ho_cols,
            convert_categoricals=False,
        )
        ho6["mergeid"] = ho6["mergeid"].astype(str)
        pollution_map = {
            "A big city": 1,
            "The suburbs or outskirts of a big city": 2,
            "A large town": 3,
            "A small town": 4,
            "A rural area or village": 5,
        }
        pol = ho6["ho037_"].replace(pollution_map)
        pol = pd.to_numeric(pol, errors="coerce").replace(
            {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
        )
        pol = pol.where(pol.between(1, 5))
        ho6["pollution_w6"] = np.where(
            pol == 5, 0, np.where(pol.between(1, 4), 1, np.nan)
        )
        ho6 = ho6[["mergeid", "pollution_w6"]]
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not load W6 HO extras: %s", exc)
        ho6 = pd.DataFrame(columns=["mergeid", "pollution_w6"])

    for extra in (ph6, dn6, dn5, dn4, ho6):
        if not extra.empty:
            df = df.merge(extra, on="mergeid", how="left")

    return df


def _to_bin_int64(series: pd.Series) -> pd.Series:
    """Map common SHARE binary encodings to Int64 0/1 with missing preserved."""
    if series is None:
        return pd.Series(pd.NA, dtype="Int64")
    mapping = {
        "Yes": 1,
        "No": 0,
        "Selected": 1,
        "Not selected": 0,
        1: 1,
        5: 0,
        0: 0,
        "1": 1,
        "5": 0,
        "0": 0,
    }
    s = series.astype(object).replace(
        {
            "Don't know": np.nan,
            "Refusal": np.nan,
            -1: np.nan,
            -2: np.nan,
            98: np.nan,
            99: np.nan,
            "98": np.nan,
            "99": np.nan,
        }
    )
    s = s.map(mapping)
    return s.astype("Int64")


def _load_wave_comorbidities(wave: int) -> pd.DataFrame:
    """Load comorbidity covariates for a given wave (raw SHARE files)."""
    wave_dir = DATA_DIR / "share_raw" / f"sharew{wave}_rel9-0-0_ALL_datasets_stata"
    if not wave_dir.exists():
        return pd.DataFrame(columns=["mergeid"])

    def _read_csv(name: str, usecols: list[str]) -> pd.DataFrame:
        path_csv = wave_dir / f"sharew{wave}_rel9-0-0_{name}.csv"
        path_dta = wave_dir / f"sharew{wave}_rel9-0-0_{name}.dta"

        def _ensure_usecols(df_in: pd.DataFrame) -> pd.DataFrame:
            df_out = df_in.copy()
            for col in usecols:
                if col not in df_out.columns:
                    df_out[col] = pd.NA
            return df_out[usecols]

        if path_csv.exists():
            cols = [c for c in usecols if c in pd.read_csv(path_csv, nrows=0).columns]
            df_raw = (
                pd.read_csv(path_csv, usecols=cols) if cols else pd.read_csv(path_csv)
            )
            return _ensure_usecols(df_raw)
        if path_dta.exists():
            try:
                df_raw = pd.read_stata(
                    path_dta, columns=usecols, convert_categoricals=False
                )
            except Exception:
                df_raw = pd.read_stata(path_dta, convert_categoricals=False)
            return _ensure_usecols(df_raw)
        return pd.DataFrame(columns=["mergeid"])

    # gv_health: phactiv, bmi, eurod
    gv_cols = ["mergeid", "phactiv", "bmi", "eurod"]
    gv = _read_csv("gv_health", gv_cols)
    if not gv.empty:
        gv["mergeid"] = gv["mergeid"].astype(str)
        phactiv_num = pd.to_numeric(gv["phactiv"], errors="coerce").replace(
            {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
        )
        if phactiv_num.notna().any():
            gv["phactiv"] = phactiv_num.where(phactiv_num.isin([0, 1]), np.nan).astype(
                "Int64"
            )
        else:
            gv["phactiv"] = (
                gv["phactiv"]
                .replace({"Don't know": np.nan, "Refusal": np.nan})
                .map({"Never vigorous nor moderate physical activity": 1})
                .fillna(0)
                .astype("Int64")
            )
        gv["obese"] = pd.to_numeric(gv["bmi"], errors="coerce").ge(30).astype("Int64")
        gv["depression"] = (
            pd.to_numeric(gv["eurod"], errors="coerce").ge(4).astype("Int64")
        )
    else:
        gv = pd.DataFrame(columns=["mergeid", "phactiv", "obese", "depression"])

    # ph: hypertension, diabete, hypercholesterolemie, vision, audition
    ph_cols = ["mergeid", "ph006d2", "ph006d5", "ph006d3", "ph043_", "ph044_", "ph046_"]
    ph = _read_csv("ph", ph_cols)
    if not ph.empty:
        ph["mergeid"] = ph["mergeid"].astype(str)
        ph["hypertension"] = _to_bin_int64(ph.get("ph006d2"))
        ph["diabete"] = _to_bin_int64(ph.get("ph006d5"))
        chol = ph.get("ph006d3")
        chol = pd.to_numeric(chol, errors="coerce").replace(
            {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
        )
        ph["hypercholesterolemie"] = chol.where(chol.isin([0, 1]), np.nan).astype(
            "Float64"
        )
        vision_map = {
            "Excellent": 1,
            "Very good": 2,
            "Good": 3,
            "Fair": 4,
            "Poor": 5,
            1: 1,
            2: 2,
            3: 3,
            4: 4,
            5: 5,
        }
        vision_df = (
            ph[["ph043_", "ph044_"]].apply(lambda s: s.replace(vision_map))
            if {"ph043_", "ph044_"}.issubset(ph.columns)
            else pd.DataFrame()
        )
        if not vision_df.empty:
            vision_df = vision_df.apply(pd.to_numeric, errors="coerce").replace(
                {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
            )
            vision_df = vision_df.where((vision_df >= 1) & (vision_df <= 5))
            ph["mauvaise_vision"] = vision_df.max(axis=1, skipna=True).astype("Float64")
        if "ph046_" in ph.columns:
            hearing_raw = ph["ph046_"].replace(
                {"Don't know": np.nan, "Refusal": np.nan}
            )
            hearing_num = pd.to_numeric(hearing_raw, errors="coerce").replace(
                {-1: np.nan, -2: np.nan, 98: np.nan, 99: np.nan}
            )
            if hearing_num.notna().any():
                ph["bonne_audition"] = hearing_num.map(
                    {1: 1, 2: 1, 3: 1, 4: 0, 5: 0}
                ).astype("Int64")
            else:
                ph["bonne_audition"] = hearing_raw.map(
                    {"Excellent": 1, "Very good": 1, "Good": 1, "Fair": 0, "Poor": 0}
                ).astype("Int64")
    else:
        ph = pd.DataFrame(
            columns=[
                "mergeid",
                "hypertension",
                "diabete",
                "hypercholesterolemie",
                "mauvaise_vision",
                "bonne_audition",
            ]
        )

    # br: tabagisme, alcool
    br_cols = ["mergeid", "br002_", "br039_", "br040_"]
    br = _read_csv("br", br_cols)
    if not br.empty:
        br["mergeid"] = br["mergeid"].astype(str)
        br["tabagisme"] = _to_bin_int64(br.get("br002_"))
        if "br039_" in br.columns:
            br039_yes = _to_bin_int64(br["br039_"]).fillna(0)
        else:
            br039_yes = pd.Series(0, index=br.index, dtype="Int64")
        if "br040_" in br.columns:
            br040 = pd.to_numeric(br["br040_"], errors="coerce")
            br040_ge_21 = br040.ge(21)
        else:
            br040_ge_21 = pd.Series(False, index=br.index)
        br["drinking"] = (br039_yes.astype(float) * br040_ge_21.fillna(False)).astype(
            "Int64"
        )
    else:
        br = pd.DataFrame(columns=["mergeid", "tabagisme", "drinking"])

    # ac: inactif_social
    ac_cols = ["mergeid", "ac035dno"]
    ac = _read_csv("ac", ac_cols)
    if not ac.empty:
        ac["mergeid"] = ac["mergeid"].astype(str)
        ac["inactif_social"] = _to_bin_int64(ac.get("ac035dno"))
    else:
        ac = pd.DataFrame(columns=["mergeid", "inactif_social"])

    # Combine
    dfs = [
        gv[["mergeid", "phactiv", "obese", "depression"]]
        if "phactiv" in gv.columns
        else gv
    ]
    for extra in (
        ph[
            [
                "mergeid",
                "hypertension",
                "diabete",
                "hypercholesterolemie",
                "mauvaise_vision",
                "bonne_audition",
            ]
        ]
        if not ph.empty
        else ph,
        br[["mergeid", "tabagisme", "drinking"]] if not br.empty else br,
        ac[["mergeid", "inactif_social"]] if not ac.empty else ac,
    ):
        if not extra.empty:
            dfs.append(extra)
    if not dfs:
        return pd.DataFrame(columns=["mergeid"])
    cov = dfs[0]
    for extra in dfs[1:]:
        cov = cov.merge(extra, on="mergeid", how="outer")
    cov["phase"] = wave
    return cov


def load_comorbidity_long(longi: pd.DataFrame) -> pd.DataFrame:
    """Load comorbidity covariates for all phases present in longi (wave-specific)."""
    phases = sorted(
        pd.unique(
            pd.to_numeric(longi.get("phase_t0"), errors="coerce").dropna().astype(int)
        )
    )
    cov_all = []
    for w in phases:
        cov = _load_wave_comorbidities(w)
        if not cov.empty:
            cov_all.append(cov)
    if not cov_all:
        return pd.DataFrame(columns=["mergeid", "phase"])
    cov_long = pd.concat(cov_all, ignore_index=True)
    cov_long = cov_long.drop_duplicates(subset=["mergeid", "phase"])
    return cov_long


def load_new_w7_variables() -> pd.DataFrame:
    df = pd.read_csv(W7_NEW_PATH, dtype={"mergeid": str})
    if not df["mergeid"].is_unique:
        df = df.drop_duplicates("mergeid", keep="first")
    return df


def load_label_features() -> tuple[pd.DataFrame, list[str]]:
    path = DATA_DIR / "share_merged.csv"
    if not path.exists():
        logger.warning("File %s missing → label variables not loaded.", path)
        return pd.DataFrame(columns=["mergeid"]), []

    df = pd.read_csv(path, dtype={"mergeid": str})
    available = [col for col in INITIAL_LABEL_VARS if col in df.columns]
    if not available:
        logger.warning("Label variables missing in %s", path)
        return df[["mergeid"]].drop_duplicates(), []

    sort_cols = ["mergeid"]
    if "phase" in df.columns:
        sort_cols.append("phase")
    df = df.sort_values(sort_cols).drop_duplicates("mergeid", keep="first")
    label_df = df[["mergeid", *available]].copy()
    return label_df, available


def assemble_final_dataset(
    household: pd.DataFrame,
    longi: pd.DataFrame,
    cov_w6: pd.DataFrame,
    w7_new: pd.DataFrame,
) -> pd.DataFrame:
    cov_long = load_comorbidity_long(longi)

    longi = longi[longi["mergeid"].isin(household["mergeid"])].copy()
    overlap = (set(longi.columns) & set(household.columns)) - {"mergeid"}
    longi = longi.drop(columns=sorted(overlap))
    merged = longi.merge(household, on="mergeid", how="inner")

    overlap_w6 = (set(merged.columns) & set(cov_w6.columns)) - {"mergeid"}
    merged = merged.merge(
        cov_w6.drop(columns=sorted(overlap_w6)), on="mergeid", how="inner"
    )

    overlap_w7 = (set(merged.columns) & set(w7_new.columns)) - {"mergeid"}
    protected_overlap = {"books_ord"}
    if protected_overlap:
        overlap_w7 -= protected_overlap
    merged = merged.drop(columns=sorted(overlap_w7))
    merged = merged.merge(
        w7_new.drop(
            columns=[col for col in protected_overlap if col in w7_new.columns]
        ),
        on="mergeid",
        how="inner",
    )

    # Merge wave-specific comorbidities aligned on phase_t0; fallback to previous waves
    comorb_cols = [
        "phactiv",
        "inactif_social",
        "hypertension",
        "diabete",
        "bonne_audition",
        "mauvaise_vision",
        "hypercholesterolemie",
        "depression",
        "obese",
        "drinking",
        "tabagisme",
    ]
    if not cov_long.empty and "phase_t0" in merged.columns:
        merged = merged.merge(
            cov_long,
            left_on=["mergeid", "phase_t0"],
            right_on=["mergeid", "phase"],
            how="left",
            suffixes=("", "_cov"),
        )
        prev_phase = (
            pd.to_numeric(merged["phase_t0"], errors="coerce").astype("Int64") - 1
        )
        prev_phase2 = prev_phase - 1
        prev_phase3 = prev_phase2 - 1
        next_phase = (
            pd.to_numeric(merged["phase_t0"], errors="coerce").astype("Int64") + 1
        )
        next_phase2 = next_phase + 1
        for col in comorb_cols:
            if col not in merged.columns:
                merged[col] = pd.NA
            fallback_map = None
            if col in cov_long.columns:
                fallback_map = cov_long.set_index(["mergeid", "phase"])[col]
            if fallback_map is not None:
                idx_prev = pd.MultiIndex.from_arrays(
                    [merged["mergeid"], prev_phase.to_numpy()]
                )
                fallback_vals = fallback_map.reindex(idx_prev).to_numpy()
                merged[col] = merged[col].where(merged[col].notna(), fallback_vals)
                if col == "tabagisme":
                    for phase_series in (
                        prev_phase2,
                        prev_phase3,
                        next_phase,
                        next_phase2,
                    ):
                        idx_fb = pd.MultiIndex.from_arrays(
                            [merged["mergeid"], phase_series.to_numpy()]
                        )
                        fb_vals = fallback_map.reindex(idx_fb).to_numpy()
                        merged[col] = merged[col].where(merged[col].notna(), fb_vals)
                elif col == "mauvaise_vision":
                    idx_prev2 = pd.MultiIndex.from_arrays(
                        [merged["mergeid"], prev_phase2.to_numpy()]
                    )
                    fallback_vals2 = fallback_map.reindex(idx_prev2).to_numpy()
                    merged[col] = merged[col].where(merged[col].notna(), fallback_vals2)
            merged[f"{col}_w6"] = merged[col]
        merged = merged.drop(columns=["phase"], errors="ignore")

        # Log missingness before imputation for these covariates
        for col in comorb_cols:
            na_count = merged[col].isna().sum()
            na_pct = 100.0 * na_count / len(merged) if len(merged) else 0.0
            logger.info("[NA pre-imputation] %s: %d (%.1f%%)", col, na_count, na_pct)

    vars_keep = [
        "phactiv_w6",
        "hypertension_w6",
        "diabete_w6",
        "bonne_audition_w6",
        "tabagisme_w6",
        "tabagisme_source_w6",
        "inactif_social_w6",
        "yrbirth_do_w6",
        "depression_w6",
        "obese_w6",
        "drinking_w6",
        "annees_educ",
        "annees_educ_ge9",
        "hypercholesterolemie",
        "pollution",
        "age_w6",
        "sl_cs002_",
        "sl_cs003_",
        "sl_cs007d1",
        "sl_cs007d2",
        "sl_cs007d3",
        "sl_cs007d4",
        "sl_cs007d5",
        "sl_cs008_",
        "books_ord",
        "sl_hs004_",
        "sl_hs005_",
        "sl_hs006_",
        "sl_hc002_",
        "sl_hc015_",
        "surpeuplement",
        "mauvaise_vision",
        "mergeid",
        "country_t0",
        "phase_t0",
        "phase_t1",
        "date_t0",
        "date_t1",
        "state_t0",
        "state_t1",
        "duration_days",
        "duration_months",
        "event_01",
        "stay_00",
        "ragender",
    ]
    vars_keep += [
        var
        for var in W7_ORDINAL_VARS + W7_NOMINAL_VARS + W7_BINARY_SELECTED
        if var in merged.columns
    ]
    missing = [var for var in vars_keep if var not in merged.columns]
    if missing:
        logger.warning("Missing variables in merged dataset: %s", missing)

    # --- Fill W7 values with W6 backups when available ---
    # Use W6 versions exclusively for these covariates
    if "mauvaise_vision_w6" in merged.columns:
        merged["mauvaise_vision"] = merged["mauvaise_vision_w6"]
    if "annees_educ_w6" in merged.columns:
        merged["annees_educ"] = merged["annees_educ_w6"]
    if "annees_educ_w5" in merged.columns:
        merged["annees_educ"] = merged.get("annees_educ").combine_first(
            merged["annees_educ_w5"]
        )
    if "annees_educ_w4" in merged.columns:
        merged["annees_educ"] = merged.get("annees_educ").combine_first(
            merged["annees_educ_w4"]
        )
    if "hypercholesterolemie_w6" in merged.columns:
        merged["hypercholesterolemie"] = merged["hypercholesterolemie_w6"]
    if "pollution_w6" in merged.columns:
        merged["pollution"] = merged["pollution_w6"]

    # drop backup columns if present
    merged = merged.drop(
        columns=[
            c
            for c in [
                "mauvaise_vision_w6",
                "annees_educ_w6",
                "annees_educ_w5",
                "annees_educ_w4",
                "hypercholesterolemie_w6",
                "pollution_w6",
            ]
            if c in merged.columns
        ]
    )

    final_df = merged[[var for var in vars_keep if var in merged.columns]].copy()

    if "ragender" in final_df.columns:
        gender = final_df["ragender"]
        if not pd.api.types.is_numeric_dtype(gender):
            gender = gender.replace(
                {"male": 1, "Male": 1, "M": 1, "female": 0, "Female": 0, "F": 0}
            )
        gender = pd.to_numeric(gender, errors="coerce").replace({2: 0})
        final_df["ragender"] = gender.astype("Int64")

    if "annees_educ" in final_df.columns and "annees_educ_ge9" not in final_df.columns:
        educ = pd.to_numeric(final_df["annees_educ"], errors="coerce")
        educ_bin = pd.Series(pd.NA, index=final_df.index, dtype="Int64")
        mask_educ = educ.notna()
        educ_bin.loc[mask_educ] = (educ.loc[mask_educ] >= 9).astype("Int64")
        final_df["annees_educ_ge9"] = educ_bin

    return final_df


@dataclass
class ModelData:
    df: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    offset: np.ndarray
    dropped_zero_var: List[str]
    dropped_event_sep: List[str]
    X_raw: pd.DataFrame
    X_imputed: pd.DataFrame


def prepare_model_dataset(final_df: pd.DataFrame) -> ModelData:
    dfm = final_df.copy()
    dfm = dfm.drop(columns=["yrbirth_do_w6"], errors="ignore")

    if "sl_cs008_" in dfm.columns:
        books_map = {
            "None or very few (0-10 books)": 1,
            "Enough to fill one shelf (11-25 books)": 2,
            "Enough to fill one bookcase (26-100 books)": 3,
            "Enough to fill two bookcases (101-200 books)": 4,
            "Enough to fill two or more bookcases (more than 200 books)": 5,
        }
    if "books_ord" not in dfm.columns and "sl_cs008_" in dfm.columns:
        books = dfm["sl_cs008_"].replace(books_map)
        dfm["books_ord"] = pd.to_numeric(books, errors="coerce").clip(1, 5)
    elif (
        "books_ord" in dfm.columns
        and dfm["books_ord"].notna().sum() == 0
        and "sl_cs008_" in dfm.columns
    ):
        books = dfm["sl_cs008_"].replace(books_map)
        dfm["books_ord"] = pd.to_numeric(books, errors="coerce").clip(1, 5)
    dfm["books_ord"] = pd.to_numeric(dfm.get("books_ord"), errors="coerce").astype(
        "Float64"
    )
    dfm["books_ord_c"] = dfm["books_ord"] - 3

    if "age_w6" in dfm.columns:
        dfm["age_w6"] = pd.to_numeric(dfm["age_w6"], errors="coerce")
        dfm["age_w6_c"] = dfm["age_w6"] - dfm["age_w6"].mean()

    if "annees_educ" in dfm.columns:
        dfm["annees_educ"] = pd.to_numeric(dfm["annees_educ"], errors="coerce")
        dfm["annees_educ_ge9"] = pd.Series(pd.NA, index=dfm.index, dtype="Int64")
        mask_educ = dfm["annees_educ"].notna()
        dfm.loc[mask_educ, "annees_educ_ge9"] = (
            dfm.loc[mask_educ, "annees_educ"] >= 9
        ).astype("Int64")

    if "surpeuplement" in dfm.columns:
        lo, hi = dfm["surpeuplement"].quantile([0.001, 0.999])
        dfm["surpeuplement"] = dfm["surpeuplement"].clip(lo, hi)
        dfm["surpeupl_c"] = dfm["surpeuplement"] - dfm["surpeuplement"].mean()

    dfm = recode_wave7_variables(dfm)
    dfm = _apply_direction_inversions(dfm)
    dfm = _add_parental_discrimination_any(dfm)

    full_na_cols = [
        col for col in dfm.columns if col != "mergeid" and dfm[col].isna().all()
    ]
    if full_na_cols:
        logger.warning(
            "Columns dropped because 100%% NA before model prep: %s", full_na_cols
        )
        dfm = dfm.drop(columns=full_na_cols)

    y = dfm["event_01"].astype(float)
    eps = 1e-6
    offset = np.log(dfm["duration_months"].astype(float).fillna(eps).clip(lower=eps))

    base_features = [
        "surpeupl_c",
        "sl_cs007d1",
        "sl_cs007d2",
        "sl_cs007d3",
        "sl_cs007d4",
        "sl_cs007d5",
        "sl_cs002_",
        "sl_hs004_",
        "sl_hs005_",
        "sl_hs006_",
        "sl_hc002_",
        "sl_hc015_",
        "phactiv_w6",
        "hypertension_w6",
        "diabete_w6",
        "bonne_audition_w6",
        "hypercholesterolemie",
        "inactif_social_w6",
        "age_w6_c",
        "annees_educ_ge9",
        "depression_w6",
        "obese_w6",
        "drinking_w6",
        "books_ord_c",
    ]
    dummy_cols = [
        col
        for col in dfm.columns
        if col.startswith(("tabagisme_w6_", "country_t0_", "phase_t0_", "ragender_"))
    ]
    ordinal_cols = [var for var in W7_ORDINAL_VARS if var in dfm.columns]
    bin_cols = [
        col
        for col in dfm.columns
        if any(
            col == var or col.startswith(f"{var}_")
            for var in W7_NOMINAL_VARS + W7_BINARY_SELECTED
        )
    ]

    X_cols = (
        [col for col in base_features if col in dfm.columns]
        + dummy_cols
        + ordinal_cols
        + bin_cols
    )
    X_raw = dfm[X_cols].copy()

    cols_all_na = [col for col in X_raw.columns if X_raw[col].isna().all()]
    if cols_all_na:
        logger.warning("Columns with all NA removed: %s", cols_all_na)
        X_raw = X_raw.drop(columns=cols_all_na)
    duplicate_mask = X_raw.T.duplicated(keep="first")
    duplicate_cols = X_raw.columns[duplicate_mask].tolist()
    if duplicate_cols:
        logger.warning("Duplicate columns removed: %s", duplicate_cols)
        X_raw = X_raw.loc[:, ~duplicate_mask]

    X_imputed = impute_with_mice(X_raw)
    X_imputed, dropped_event_sep = drop_event_separation_columns(X_imputed, y)
    if dropped_event_sep:
        X_raw = X_raw.drop(columns=dropped_event_sep, errors="ignore")

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_imputed),
        columns=X_imputed.columns,
        index=X_imputed.index,
    )

    X = sm.add_constant(X_scaled, has_constant="add").astype(float)

    mask = np.isfinite(y) & np.isfinite(offset) & np.all(np.isfinite(X.values), axis=1)
    X = X.loc[mask]
    y = y.loc[mask].astype(int)
    offset = offset.loc[mask]
    X_raw_masked = X_raw.loc[mask]
    X_imputed_masked = X_imputed.loc[mask]

    if X.empty:
        raise RuntimeError(
            "No valid observation after filtering columns/missing values for the main model."
        )

    X, dropped_zero_var = remove_zero_variance_columns(X)
    if duplicate_cols:
        dropped_zero_var = duplicate_cols + dropped_zero_var

    return ModelData(
        df=dfm.loc[mask],
        X=X,
        y=y,
        offset=offset.values,
        dropped_zero_var=dropped_zero_var,
        dropped_event_sep=dropped_event_sep,
        X_raw=X_raw_masked,
        X_imputed=X_imputed_masked,
    )


def recode_wave7_variables(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    nan_map = {
        "Refusal": np.nan,
        "Don't know": np.nan,
        "It varied (SPONTANEOUS ONLY)": np.nan,
        "Did not live with family (SPONTANEOUS ONLY)": np.nan,
        "Father never worked/always disabled (SPONTANEOUS ONLY)": np.nan,
    }
    for var in W7_ORDINAL_VARS + W7_NOMINAL_VARS:
        if var in df.columns:
            df[var] = df[var].replace(nan_map)

    ordinal_maps = {
        "cc721_1": {"Not at all": 3, "A little": 2, "Some": 1, "A lot": 0},
        "cc721_2": {"Not at all": 3, "A little": 2, "Some": 1, "A lot": 0},
        "cc722_1": {"Poor": 4, "Fair": 3, "Good": 2, "Very good": 1, "Excellent": 0},
        "cc722_2": {"Poor": 4, "Fair": 3, "Good": 2, "Very good": 1, "Excellent": 0},
        "cc725_1": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc725_2": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc727_": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc729_": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc730_": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc733_": {"Poor": 2, "About average": 1, "Pretty well off financially": 0},
    }
    for var, mapping in ordinal_maps.items():
        if var in df.columns:
            df[var] = pd.to_numeric(
                df[var].replace(nan_map).replace(mapping), errors="coerce"
            ).astype("Float64")

    for var in W7_BINARY_SELECTED:
        if var in df.columns:
            series = df[var]
            numeric = pd.to_numeric(series, errors="coerce")
            # Preserve already recoded 0/1 binaries; only remap legacy text labels.
            if numeric.notna().any():
                keep_numeric = numeric.where(numeric.isin([0, 1]), np.nan)
                df[var] = keep_numeric.astype("Float64")
            else:
                df[var] = series.map({"Selected": 1, "Not selected": 0})

    recoded_bin: List[str] = []
    for var in W7_NOMINAL_VARS + W7_BINARY_SELECTED:
        if var not in df.columns:
            continue
        series = (
            df[var]
            .astype(object)
            .replace({"Yes": 1, "No": 0, "Selected": 1, "Not selected": 0})
        )
        series = series.replace({"Refusal": np.nan, "Don't know": np.nan})
        non_na = pd.Series(series.dropna().unique())
        if set(non_na.tolist()) <= {0, 1, "0", "1"}:
            df[var + "_miss"] = series.isna().astype(int)
            df[var] = pd.to_numeric(series, errors="coerce").astype("Float64")
            recoded_bin.append(var)
        else:
            df[var] = series

    residual_nominals = []
    for var in W7_NOMINAL_VARS:
        if var not in df.columns or var in recoded_bin:
            continue
        series = df[var].astype(object).where(~df[var].isna(), "Missing")
        unique = sorted([val for val in series.dropna().unique()], key=str)
        nonmiss = [val for val in unique if val != "Missing"]
        if len(set(nonmiss)) > 2:
            base = None
            for candidate in ("0", 0, "No", "Not selected", "None", "Never"):
                if candidate in nonmiss:
                    base = candidate
                    break
            base = base or nonmiss[0]
            categories = [base] + [val for val in nonmiss if val != base] + ["Missing"]
            df[var] = pd.Categorical(series, categories=categories, ordered=False)
            residual_nominals.append(var)

    if residual_nominals:
        df = pd.get_dummies(
            df, columns=residual_nominals, drop_first=True, dummy_na=False
        )

    return df


@dataclass
class ModelResult:
    result: sm.GLMResults
    X: pd.DataFrame
    y: pd.Series
    offset: np.ndarray
    dropped_columns: List[str]
    dropped_event_cols: List[str]
    cov_note: str
    n_clusters: int
    cluster_stats: Tuple[float, float, float, int, int]
    raw_features: pd.DataFrame
    c_index: float = math.nan


def _pvalue_to_significance(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.1:
        return "·"
    return ""


def _format_or_value(or_value: float) -> str:
    if not np.isfinite(or_value):
        return ""
    return f"{or_value:.6f}"


def _format_p_value(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    stars = _pvalue_to_significance(p_value)
    if p_value < 1e-300:
        return f"<1e-300{stars}"
    return f"{p_value:.2e}{stars}"


def _format_level(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "NA"
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))
        return f"{float(value):.2f}"
    if isinstance(value, str):
        return value
    return str(value)


CONTINUOUS_DESC_VARS = {
    "age_w6",
    "age_w6_c",
    "cognition",
    "iadl_total",
    "score_logement_enf",
    "score_sante_enf",
    "score_finance_enf",
    "score_violences_enf",
    "score_logement_enf_z",
    "score_sante_enf_z",
    "score_finance_enf_z",
    "score_violences_enf_z",
    "books_ord_c",
}


def _format_distribution(series: pd.Series) -> str:
    if series.empty:
        return "--"
    total = len(series)
    na_mask = series.isna()
    non_na = series[~na_mask]
    is_numeric = pd.api.types.is_numeric_dtype(non_na) or pd.api.types.is_numeric_dtype(
        series
    )
    unique_non_na = int(non_na.nunique(dropna=True))
    force_continuous = series.name in CONTINUOUS_DESC_VARS
    treat_as_discrete = (not force_continuous) and (
        (not is_numeric) or unique_non_na <= 10
    )

    if treat_as_discrete:
        counts: dict[object, int] = {}
        for value in series:
            key = None if pd.isna(value) else value
            counts[key] = counts.get(key, 0) + 1

        def sort_key(item: tuple[object, int]) -> tuple[int, object]:
            key, _ = item
            if key is None:
                return (2, "")
            if isinstance(key, (int, np.integer, float, np.floating)):
                return (0, float(key))
            return (1, str(key))

        parts = []
        for key, count in sorted(counts.items(), key=sort_key):
            pct = 100.0 * count / total if total else 0.0
            parts.append(f"{_format_level(key)}: {count} ({pct:.1f}%)")
        return "; ".join(parts)

    na_count = int(na_mask.sum())
    na_pct = 100.0 * na_count / total if total else 0.0
    if non_na.empty:
        return f"NA: {na_count} ({na_pct:.1f}%)" if na_count else "--"
    quantiles = non_na.quantile([0.0, 0.25, 0.5, 0.75, 1.0])

    def _fmt(x: float) -> str:
        return f"{x:.2f}" if np.isfinite(x) else "NA"

    stats = ", ".join(
        [
            f"min={_fmt(quantiles.loc[0.0])}",
            f"q1={_fmt(quantiles.loc[0.25])}",
            f"median={_fmt(quantiles.loc[0.5])}",
            f"q3={_fmt(quantiles.loc[0.75])}",
            f"max={_fmt(quantiles.loc[1.0])}",
        ]
    )
    components: List[str] = []
    if na_count:
        components.append(f"NA: {na_count} ({na_pct:.1f}%)")
    components.append(stats)
    return "; ".join(components)


def _chi_square_test(series: pd.Series, mask: pd.Series) -> tuple[str, float]:
    contingency = pd.crosstab(series, mask)
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return ("Chi-square", math.nan)
    try:
        _, p_value, _, _ = stats.chi2_contingency(contingency)
    except Exception:
        return ("Chi-square", math.nan)
    return ("Chi-square", float(p_value))


def _choose_group_comparison(
    series: pd.Series, dementia_mask: pd.Series
) -> tuple[str, float]:
    aligned_mask = dementia_mask.loc[series.index]
    series_clean = series.dropna()
    if series_clean.empty:
        return ("NA", math.nan)
    mask_clean = aligned_mask.loc[series_clean.index].astype(bool)
    group_yes = series_clean[mask_clean]
    group_no = series_clean[~mask_clean]
    if group_yes.empty or group_no.empty:
        return ("NA", math.nan)

    if pd.api.types.is_numeric_dtype(series_clean):
        unique_values = pd.unique(series_clean)
        unique_len = len(unique_values)
        if unique_len <= 2:
            return _chi_square_test(series_clean.astype(str), mask_clean)
        if unique_len <= 10:
            try:
                _, p_value = stats.mannwhitneyu(
                    group_yes, group_no, alternative="two-sided"
                )
                return ("Mann-Whitney U", float(p_value))
            except Exception:
                return ("Mann-Whitney U", math.nan)
        try:
            _, p_value = stats.ttest_ind(
                group_yes, group_no, equal_var=False, nan_policy="omit"
            )
            return ("Welch t-test", float(p_value))
        except Exception:
            return ("Welch t-test", math.nan)

    return _chi_square_test(series_clean.astype(str), mask_clean)


def _collect_model_rows(
    result: Results,
    raw_features: pd.DataFrame,
    description_map: dict[str, str],
    vif_map: Optional[dict[str, float]] = None,
) -> list[dict[str, object]]:
    params = result.params
    if hasattr(result, "bse"):
        se = result.bse.replace(0, np.nan)
    else:
        se = None
    rows: list[dict[str, object]] = []
    for name, coef in params.items():
        or_value = float(np.exp(coef)) if np.isfinite(coef) else math.nan
        ci_or_text = ""
        if se is not None:
            se_val = float(se.loc[name]) if name in se.index else math.nan
            if not np.isfinite(se_val):
                p_value = math.nan
            else:
                z = coef / se_val if se_val else math.nan
                p_value = float(2 * norm.sf(abs(z))) if np.isfinite(z) else math.nan
                ci_low = coef - 1.96 * se_val
                ci_high = coef + 1.96 * se_val
                ci_low_or = float(np.exp(ci_low))
                ci_high_or = float(np.exp(ci_high))
                if np.isfinite(ci_low_or) and np.isfinite(ci_high_or):
                    ci_or_text = f"[{ci_low_or:.3f}; {ci_high_or:.3f}]"
        else:
            p_value = math.nan
        significance = _pvalue_to_significance(p_value)
        description = (
            description_map.get(name)
            or VARIABLE_DESCRIPTION_OVERRIDES.get(name)
            or name
        )
        if name in raw_features.columns:
            distribution = _format_distribution(raw_features[name])
        else:
            distribution = "--"
        vif_val = None
        if vif_map is not None:
            vif_val = vif_map.get(name)
        rows.append(
            {
                "Variable": name,
                "Description": description,
                "OR": _format_or_value(or_value),
                "95% CI (Wald)": ci_or_text,
                "p_value": _format_p_value(p_value),
                "Signif.": significance,
                "VIF": f"{vif_val:.2f}"
                if vif_val is not None and np.isfinite(vif_val)
                else "",
                "Distribution": distribution,
                "_p_numeric": p_value,
                "_or_numeric": or_value,
            }
        )
    return rows


MODEL_ROW_ORDER = [
    ("const",),
    ("age_w6_c",),
    ("ragender_1.0", "ragender_1", "ragender"),
    ("age_gender_interaction",),
    ("phactiv_w6",),
    ("inactif_social_w6",),
    ("hypertension_w6",),
    ("hypercholesterolemie",),
    ("diabete_w6",),
    ("bonne_audition_w6",),
    ("depression_w6",),
    ("obese_w6",),
    ("drinking_w6",),
    ("tabagisme_w6_1.0", "tabagisme_w6_1", "tabagisme_w6"),
    ("annees_educ_ge9", "annees_educ"),
    ("score_logement_enf_z", "score_logement_enf"),
    ("score_sante_enf_z", "score_sante_enf"),
    ("score_finance_enf_z", "score_finance_enf"),
    ("score_violences_enf_z", "score_violences_enf"),
    ("books_ord_c", "books_ord"),
    ("parental_discrimination_any",),
]


def _build_order_map(order_spec: Sequence[tuple[str, ...]]) -> dict[str, int]:
    order_map: dict[str, int] = {}
    for idx, names in enumerate(order_spec):
        for name in names:
            order_map[name] = idx
    return order_map


def _order_model_rows(
    rows: list[dict[str, object]],
    order_spec: Optional[Sequence[tuple[str, ...]]] = None,
    const_first: bool = False,
    country_order: Optional[Sequence[str]] = None,
) -> list[dict[str, object]]:
    order_spec = order_spec or MODEL_ROW_ORDER
    order_map = _build_order_map(order_spec)
    country_map = {name: idx for idx, name in enumerate(country_order or [])}

    gender_index = order_map.get("ragender_1.0", 1)
    smoking_index = order_map.get(
        "tabagisme_w6_1", order_map.get("tabagisme_w6_1.0", 11)
    )

    const_group = 0 if const_first else 4

    def _sort_key(row: dict[str, object]) -> tuple[int, int, str]:
        var = str(row.get("Variable", ""))
        if var == "const":
            return (const_group, 0, var)
        if var.startswith("country_t0_"):
            idx = country_map.get(var, 9999) if country_map else 9999
            return (2, idx, var)
        if var.startswith("ragender_"):
            return (1, gender_index, var)
        if var.startswith("tabagisme_w6_"):
            return (1, smoking_index, var)
        if var in order_map:
            return (1, order_map[var], var)
        return (3, 0, var)

    return sorted(rows, key=_sort_key)


def _shade_row(cells, color_hex: str) -> None:
    from docx.oxml import OxmlElement  # type: ignore
    from docx.oxml.ns import qn  # type: ignore

    for cell in cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        # Remove existing shading if present
        for child in list(tc_pr):
            if child.tag == qn("w:shd"):
                tc_pr.remove(child)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), color_hex)
        shd.set(qn("w:val"), "clear")
        tc_pr.append(shd)


def _append_model_table(
    doc, title: str, rows: list[dict[str, object]], title_color: Optional[str] = None
) -> None:
    try:
        from docx.shared import Pt, RGBColor  # type: ignore
    except ImportError:
        Pt = None  # pragma: no cover - fallback
        RGBColor = None  # type: ignore

    title_par = doc.add_paragraph()
    title_run = title_par.add_run(title)
    if title_color and RGBColor is not None:
        try:
            title_run.font.color.rgb = RGBColor.from_string(title_color)
        except Exception:
            pass
    headers = [
        "Variable",
        "Description",
        "OR",
        "95% CI (Wald)",
        "p_value",
        "Signif.",
        "VIF",
        "Distribution",
    ]
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"

    for col, header in enumerate(headers):
        cell = table.cell(0, col)
        cell.text = header
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            if Pt is not None:
                run.font.size = Pt(9)

    for i, data in enumerate(rows, start=1):
        for col, header in enumerate(headers):
            value = data.get(header, "")
            cell = table.cell(i, col)
            cell.text = value if isinstance(value, str) else str(value)
            if Pt is not None:
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(9)

        p_numeric = data.get("_p_numeric")
        if isinstance(p_numeric, float) and np.isfinite(p_numeric) and p_numeric < 0.05:
            _shade_row(table.rows[i].cells, "DDEBFF")


def _format_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _title_with_counts(base: str, y: Sequence) -> str:
    series = pd.Series(y)
    valid = series.dropna()
    n = int(valid.shape[0])
    events = int(valid.sum())
    return f"{base} — n={_format_int(n)}, events={_format_int(events)}"


def _compute_vif_map(X: pd.DataFrame) -> dict[str, float]:
    cols = [c for c in X.columns if c != "const"]
    if len(cols) < 2:
        return {}
    Xv = X[cols]
    arr = np.asarray(Xv, dtype=float)
    mask = np.all(np.isfinite(arr), axis=1)
    arr = arr[mask]
    vif_map: dict[str, float] = {}
    for i, col in enumerate(cols):
        try:
            vif_map[col] = float(variance_inflation_factor(arr, i))
        except Exception:
            vif_map[col] = math.nan
    return vif_map


def _infer_pooled_m(cov_note: str, default: int) -> int:
    """Extract the effective number of retained imputations from cov_note."""
    match = re.search(r"MICE pooled \(m=(\d+)\)", cov_note or "")
    if match:
        return int(match.group(1))
    return default


def build_imputed_baseline_table(
    final_df: pd.DataFrame,
    model_data: ModelData,
    output_path: Path,
    scores_df: Optional[pd.DataFrame] = None,
    features_keep: Optional[Sequence[str]] = None,
    label_features: Optional[pd.DataFrame] = None,
    label_var_names: Optional[Sequence[str]] = None,
    use_imputed: bool = True,
    sex_value: Optional[int] = None,
    sex_label: Optional[str] = None,
) -> pd.DataFrame:
    if (
        model_data.df.empty
        or (use_imputed and model_data.X_imputed.empty)
        or (not use_imputed and model_data.X_raw.empty)
    ):
        logger.warning("Baseline descriptive table: model data empty → skip.")
        return pd.DataFrame(columns=["Description", "Dementia", "Non-dementia"])

    df_model = model_data.df.copy()
    df_model["__date_t0_parsed"] = pd.to_datetime(
        df_model.get("date_t0"), errors="coerce"
    )
    df_model["__phase_t0_ord"] = pd.to_numeric(
        df_model.get("phase_t0"), errors="coerce"
    )
    df_model["__phase_t0_ord"] = df_model["__phase_t0_ord"].fillna(float("inf"))
    df_model["__date_missing"] = df_model["__date_t0_parsed"].isna().astype(int)
    df_model = df_model.sort_values(
        ["mergeid", "__date_missing", "__date_t0_parsed", "__phase_t0_ord"],
        ascending=[True, True, True, True],
    )
    baseline_model = df_model.drop_duplicates("mergeid", keep="first")

    if sex_value is not None and "ragender" in baseline_model.columns:
        sex_series = pd.to_numeric(baseline_model["ragender"], errors="coerce")
        baseline_model = baseline_model.loc[sex_series == sex_value].copy()

    if baseline_model.empty:
        logger.warning("Baseline descriptive table: no baseline row after selection.")
        return pd.DataFrame(columns=["Description", "Dementia", "Non-dementia"])

    baseline_index = baseline_model.index
    eventual = final_df.groupby("mergeid")["event_01"].max().fillna(0).astype(int)
    baseline_model["eventual_dementia"] = baseline_model["mergeid"].map(eventual) > 0

    df_original = final_df.copy()
    df_original["__date_t0_parsed"] = pd.to_datetime(
        df_original.get("date_t0"), errors="coerce"
    )
    df_original["__phase_t0_ord"] = pd.to_numeric(
        df_original.get("phase_t0"), errors="coerce"
    )
    df_original["__phase_t0_ord"] = df_original["__phase_t0_ord"].fillna(float("inf"))
    df_original["__date_missing"] = df_original["__date_t0_parsed"].isna().astype(int)
    df_original = df_original.sort_values(
        ["mergeid", "__date_missing", "__date_t0_parsed", "__phase_t0_ord"],
        ascending=[True, True, True, True],
    )
    baseline_original = df_original.drop_duplicates("mergeid", keep="first").set_index(
        "mergeid"
    )

    imputed_features = (
        model_data.X_imputed if use_imputed else model_data.X_raw
    ).copy()
    if "mergeid" not in baseline_model.columns:
        logger.warning("Baseline descriptive table: mergeid missing → skip.")
        return pd.DataFrame(columns=["Description", "Dementia", "Non-dementia"])

    imputed_features = imputed_features.loc[
        imputed_features.index.intersection(baseline_index)
    ].copy()
    baseline_idx = imputed_features.index.copy()
    imputed_features["mergeid"] = baseline_model.loc[imputed_features.index, "mergeid"]
    imputed_features["eventual_dementia"] = baseline_model.loc[
        imputed_features.index, "eventual_dementia"
    ].astype(bool)

    if scores_df is not None and "mergeid" in scores_df.columns:
        score_cols = [col for col in scores_df.columns if col.startswith("score_")]
        if score_cols:
            scores_unique = scores_df.drop_duplicates("mergeid")[
                ["mergeid", *score_cols]
            ]
            imputed_features = imputed_features.merge(
                scores_unique, on="mergeid", how="left"
            )
            imputed_features.index = baseline_idx

    if "ragender" in baseline_model.columns:
        imputed_features["ragender"] = baseline_model.loc[
            imputed_features.index, "ragender"
        ]

    def _invert_binary_series(series: Optional[pd.Series]) -> Optional[pd.Series]:
        if series is None:
            return None
        out = pd.to_numeric(series, errors="coerce").copy()
        mask = out.isin([0, 1])
        out.loc[mask] = 1 - out.loc[mask]
        return out

    extra_cats = {
        "age_w6": baseline_original.get("age_w6"),
        "country_t0": baseline_original.get("country_t0"),
        "phase_t0": baseline_original.get("phase_t0"),
        "phactiv_w6": baseline_original.get("phactiv_w6"),
        "inactif_social_w6": baseline_original.get("inactif_social_w6"),
        "hypertension_w6": baseline_original.get("hypertension_w6"),
        "diabete_w6": baseline_original.get("diabete_w6"),
        "tabagisme_w6": baseline_original.get("tabagisme_w6"),
        "tabagisme_source_w6": baseline_original.get("tabagisme_source_w6"),
        "bonne_audition_w6": _invert_binary_series(
            baseline_original.get("bonne_audition_w6")
        ),
        "hypercholesterolemie": baseline_original.get("hypercholesterolemie"),
        "depression_w6": baseline_original.get("depression_w6"),
        "obese_w6": baseline_original.get("obese_w6"),
        "drinking_w6": baseline_original.get("drinking_w6"),
        "annees_educ_ge9": _invert_binary_series(
            baseline_original.get("annees_educ_ge9")
        ),
    }
    for col, series in extra_cats.items():
        if series is not None:
            mapped = imputed_features["mergeid"].map(series)
            if col in imputed_features.columns:
                imputed_features[col] = imputed_features[col].where(
                    imputed_features[col].notna(), mapped
                )
            else:
                imputed_features[col] = mapped

    label_cols: List[str] = []
    if label_features is not None and not label_features.empty:
        mergeable = label_features.copy()
        mergeable = mergeable[mergeable["mergeid"].isin(imputed_features["mergeid"])]
        new_label_cols = [
            col
            for col in mergeable.columns
            if col != "mergeid" and col not in imputed_features.columns
        ]
        if new_label_cols:
            imputed_features = imputed_features.merge(
                mergeable[["mergeid", *new_label_cols]],
                on="mergeid",
                how="left",
            )
            imputed_features.index = baseline_idx
            label_cols.extend(new_label_cols)

    if label_var_names:
        for col in label_var_names:
            if (
                col in imputed_features.columns
                and col not in label_cols
                and col not in {"mergeid", "eventual_dementia"}
            ):
                label_cols.append(col)

    # Custom transformations for the descriptive table
    imputed_features = imputed_features.copy()

    # Derived childhood summary indicator used in the main model.
    if "parental_discrimination_any" not in imputed_features.columns:
        discrim_cols = [
            col for col in ["gl738dno", "gl740dno"] if col in imputed_features.columns
        ]
        if discrim_cols:
            block = imputed_features[discrim_cols].apply(
                lambda s: pd.to_numeric(s, errors="coerce")
            )
            valid_counts = block.notna().sum(axis=1)
            merged = block.max(axis=1, skipna=True)
            merged.loc[valid_counts == 0] = np.nan
            imputed_features["parental_discrimination_any"] = (
                pd.Series(merged, index=imputed_features.index).round().astype("Int64")
            )

    # Demographics: keep the requested descriptive variables and discard legacy SHARE education fields.
    demo_drop = {
        col
        for col in imputed_features.columns
        if col in {"agey", "raeducl", "raedisced"}
    }
    imputed_features.drop(columns=list(demo_drop), inplace=True, errors="ignore")
    label_cols = [col for col in label_cols if col in imputed_features.columns]
    if sex_value is not None:
        imputed_features.drop(columns=["ragender"], inplace=True, errors="ignore")
        label_cols = [col for col in label_cols if col != "ragender"]

    # Cognition: build aggregated score cognition = imrc + dlrc
    if {"imrc", "dlrc"}.issubset(imputed_features.columns):
        imrc = pd.to_numeric(imputed_features["imrc"], errors="coerce")
        dlrc = pd.to_numeric(imputed_features["dlrc"], errors="coerce")
        imputed_features["cognition"] = imrc + dlrc
    drop_cog = [col for col in ("imrc", "dlrc") if col in imputed_features.columns]
    drop_cog.extend(
        col for col in COGNITIVE_EXTRA_VARS if col in imputed_features.columns
    )
    if drop_cog:
        imputed_features.drop(columns=drop_cog, inplace=True, errors="ignore")
        label_cols = [col for col in label_cols if col not in drop_cog]
    if "cognition" not in label_cols and "cognition" in imputed_features.columns:
        label_cols.append("cognition")

    # Autonomy: compute total IADL score
    autonomy_present = [col for col in AUTONOMY_VARS if col in imputed_features.columns]
    if autonomy_present:
        autonomy_numeric = imputed_features[autonomy_present].apply(
            pd.to_numeric, errors="coerce"
        )
        # Keep the summed IADL score missing when all autonomy items are missing;
        # otherwise an all-NA profile would be silently turned into zero disability.
        imputed_features["iadl_total"] = autonomy_numeric.sum(
            axis=1, skipna=True, min_count=1
        )
        imputed_features.drop(columns=autonomy_present, inplace=True, errors="ignore")
        if "iadl_total" not in label_cols:
            label_cols.append("iadl_total")

    # Childhood items: keep only composite scores and variables outside those scores
    childhood_prefixes = set(
        CHILDHOOD_HOUSING_VARS
        + CHILDHOOD_HEALTH_VARS
        + CHILDHOOD_VIOLENCE_VARS
        + ["cc733_"]
    )
    childhood_prefixes.update(["cc734_", "cc735_", "cc736_"])
    drop_childhood = [
        col
        for col in imputed_features.columns
        if any(col == prefix or col.startswith(prefix) for prefix in childhood_prefixes)
    ]
    imputed_features.drop(columns=drop_childhood, inplace=True, errors="ignore")

    # Drop standardized composite scores for the descriptive table; keep raw versions
    drop_scores = [
        col
        for col in imputed_features.columns
        if col.startswith("score_") and ("_z" in col or "_z_rank" in col)
    ]
    if drop_scores:
        imputed_features.drop(columns=drop_scores, inplace=True, errors="ignore")

    # Refresh label column list after drops
    label_cols = [col for col in label_cols if col in imputed_features.columns]

    # Ensure new columns follow the requested order
    if features_keep:
        removal_set = (
            set(demo_drop)
            | set(drop_childhood)
            | set(AUTONOMY_VARS)
            | set(COGNITIVE_EXTRA_VARS)
            | {"imrc", "dlrc"}
            | {col for col in features_keep if col.startswith("score_") and "_z" in col}
        )
        features_keep = [col for col in features_keep if col not in removal_set]
        # Append raw composite scores explicitly if available
        for score_raw in [
            "score_logement_enf",
            "score_sante_enf",
            "score_finance_enf",
            "score_violences_enf",
        ]:
            if score_raw in imputed_features.columns and score_raw not in features_keep:
                features_keep.append(score_raw)
        for added in ("cognition", "iadl_total"):
            if added in imputed_features.columns and added not in features_keep:
                features_keep.append(added)

    if features_keep:
        if sex_value is not None:
            features_keep = [col for col in features_keep if col != "ragender"]
        ordered: List[str] = []
        seen: set[str] = set()
        for col in features_keep:
            if col in imputed_features.columns and col not in seen:
                ordered.append(col)
                seen.add(col)
        missing_features = [
            col for col in features_keep if col not in imputed_features.columns
        ]
        if missing_features:
            logger.debug(
                "Imputed descriptive table: missing variables ignored: %s",
                missing_features,
            )
        base_cols = ["mergeid", "eventual_dementia"]
        keep_cols = base_cols + ordered
        existing_cols = [col for col in keep_cols if col in imputed_features.columns]
        imputed_features = imputed_features[existing_cols]

    total_label_prefix = sex_label if sex_label else "Total"
    overall_total_label = f"{total_label_prefix} (n={len(imputed_features)})"

    label_dement = (
        f"Incident dementia (n={int(imputed_features['eventual_dementia'].sum())})"
    )
    label_no_dement = (
        f"Non-dementia (n={int((~imputed_features['eventual_dementia']).sum())})"
    )

    rows: List[dict[str, object]] = []
    description_map = dict(VARIABLE_DESCRIPTION_OVERRIDES)
    dementia_mask = imputed_features["eventual_dementia"]
    reference_data = baseline_model.loc[imputed_features.index]

    for col in imputed_features.columns:
        if col in {"mergeid", "eventual_dementia"}:
            continue
        series = imputed_features[col]
        if col in reference_data.columns:
            try:
                series = _align_discrete_values(reference_data[col], series)
            except Exception:
                pass
        if series.empty:
            continue
        series_dement = series[dementia_mask]
        series_no = series[~dementia_mask]
        series_for_missing = series
        if col == "tabagisme_w6" and "tabagisme_w6" in baseline_original.columns:
            series_for_missing = imputed_features["mergeid"].map(
                baseline_original["tabagisme_w6"]
            )
        missing_n = int(series_for_missing.isna().sum())
        missing_pct = (
            100.0 * missing_n / len(series_for_missing)
            if len(series_for_missing)
            else math.nan
        )
        categorie, sous_categorie = classify_baseline_variable(col)
        test_name, test_p = _choose_group_comparison(series, dementia_mask)
        p_display = _format_p_value(test_p) if pd.notnull(test_p) else ""
        total_non_missing = len(series_dement.dropna()) + len(series_no.dropna())
        rows.append(
            {
                "Category": categorie,
                "Subcategory": sous_categorie,
                "Variable": col,
                "Description": description_map.get(col, col),
                overall_total_label: _format_distribution(series),
                label_dement: _format_distribution(series_dement),
                label_no_dement: _format_distribution(series_no),
                "missing_n": missing_n,
                "missing_pct": missing_pct,
                "n_total": total_non_missing,
                "Test": test_name,
                "p_value": p_display,
                "_p_numeric": test_p,
            }
        )

    table = pd.DataFrame(rows)
    if not table.empty:
        # Formatter p-values pour un rendu publication
        def _pretty_p(p_num, p_str):
            if pd.notnull(p_num):
                if p_num < 0.001:
                    return "<0.001"
                return f"{p_num:.3f}".rstrip("0").rstrip(".")
            # fallback sur la chaîne existante
            if isinstance(p_str, str) and p_str.startswith("<"):
                return p_str.split("*")[0]
            return p_str

        table["p_value_fmt"] = table.apply(
            lambda r: _pretty_p(r.get("_p_numeric"), r.get("p_value")),
            axis=1,
        )
        table["missing_pct_fmt"] = table["missing_pct"].map(
            lambda x: f"{x:.1f}%" if pd.notnull(x) else ""
        )

        table["__cat_order"] = table["Category"].map(BASELINE_CATEGORY_ORDER).fillna(99)
        table["__sub_order"] = (
            table["Subcategory"].map(BASELINE_SUBCATEGORY_ORDER).fillna(99)
        )
        fallback = len(BASELINE_SORT_ORDER)
        table["__var_order"] = (
            table["Variable"]
            .map(BASELINE_SORT_ORDER)
            .fillna(fallback + table.index.to_series())
        )
        table = table.sort_values(
            ["__var_order", "__cat_order", "__sub_order", "Variable"],
            kind="mergesort",
        ).drop(columns=["__cat_order", "__sub_order", "__var_order"])
        ordered_columns = [
            "Description",
            "missing_n",
            "missing_pct_fmt",
            overall_total_label,
            label_dement,
            label_no_dement,
            "p_value_fmt",
        ]
        table = table[ordered_columns].rename(
            columns={
                "missing_n": "Missing (n)",
                "missing_pct_fmt": "Missing (%)",
                "p_value_fmt": "p_value",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    logger.info("Baseline descriptive table exported: %s", output_path)
    return table


def prepare_childhood_dataframe(final_df: pd.DataFrame) -> pd.DataFrame:
    df_enf = final_df.copy()
    yn_map = {"Yes": 1, "No": 0, "Selected": 1, "Not selected": 0}
    for col in [
        "sl_hs004_",
        "sl_hs005_",
        "sl_hs006_",
        "sl_hc002_",
        "sl_hc015_",
        "cc004d1",
        "cc004d2",
        "cc004d3",
        "cc004d4",
        "gl740dno",
        "gl738dno",
        "hs009d3",
        "hs009dno",
        "hs008d9",
    ]:
        if col in df_enf.columns and df_enf[col].dtype == object:
            df_enf[col] = df_enf[col].replace(yn_map)

    ordinal_maps_diag = {
        "cc721_1": {"Not at all": 3, "A little": 2, "Some": 1, "A lot": 0},
        "cc721_2": {"Not at all": 3, "A little": 2, "Some": 1, "A lot": 0},
        "cc722_1": {"Poor": 4, "Fair": 3, "Good": 2, "Very good": 1, "Excellent": 0},
        "cc722_2": {"Poor": 4, "Fair": 3, "Good": 2, "Very good": 1, "Excellent": 0},
        "cc725_1": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc725_2": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc727_": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc729_": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc730_": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
        "cc733_": {"Poor": 2, "About average": 1, "Pretty well off financially": 0},
    }
    to_nan = {
        "Refusal": np.nan,
        "Don't know": np.nan,
        "It varied (SPONTANEOUS ONLY)": np.nan,
        "Did not live with family (SPONTANEOUS ONLY)": np.nan,
        "Father never worked/always disabled (SPONTANEOUS ONLY)": np.nan,
    }
    for col, mapping in ordinal_maps_diag.items():
        if col in df_enf.columns:
            df_enf[col] = pd.to_numeric(
                df_enf[col].replace(to_nan).replace(mapping), errors="coerce"
            )

    for col in ["cc734_", "cc735_", "cc736_"]:
        if col in df_enf.columns:
            df_enf[col] = (
                df_enf[col].astype(object).where(~df_enf[col].isna(), "Missing")
            )
    dummy_cols = [
        col for col in ["cc734_", "cc735_", "cc736_"] if col in df_enf.columns
    ]
    if dummy_cols:
        df_enf = pd.get_dummies(
            df_enf, columns=dummy_cols, drop_first=True, dummy_na=False
        )

    if (
        "books_ord" in df_enf.columns
        and df_enf["books_ord"].notna().sum() == 0
        and "sl_cs008_" in df_enf.columns
    ):
        books_map = {
            "None or very few (0-10 books)": 1,
            "Enough to fill one shelf (11-25 books)": 2,
            "Enough to fill one bookcase (26-100 books)": 3,
            "Enough to fill two bookcases (101-200 books)": 4,
            "Enough to fill two or more bookcases (more than 200 books)": 5,
        }
        df_enf["books_ord"] = df_enf["sl_cs008_"].replace(books_map)

    if "books_ord" in df_enf.columns:
        df_enf["books_ord"] = pd.to_numeric(df_enf["books_ord"], errors="coerce").clip(
            1, 5
        )
        df_enf["books_ord_inv"] = 6 - df_enf["books_ord"]

    return df_enf


def build_childhood_scores(
    df_enf: pd.DataFrame,
    final_df: pd.DataFrame,
    source_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    df_enf = df_enf.copy()

    housing_block = [col for col in CHILDHOOD_HOUSING_VARS if col in df_enf.columns]
    health_block = [col for col in CHILDHOOD_HEALTH_VARS if col in df_enf.columns]
    finance_block = ["cc733_"] + [
        col for col in df_enf.columns if col.startswith(("cc734_", "cc735_", "cc736_"))
    ]
    violence_block = [col for col in CHILDHOOD_VIOLENCE_VARS if col in df_enf.columns]
    discrim_block = [col for col in ["gl740dno", "gl738dno"] if col in df_enf.columns]

    describe_block(housing_block, "Housing", df=df_enf)
    describe_block(health_block, "Childhood health", df=df_enf)
    describe_block(finance_block, "Financial situation", df=df_enf)
    describe_block(violence_block, "Physical violence", df=df_enf)
    describe_block(discrim_block, "Parental discrimination", df=df_enf)

    score_config = {
        "score_logement_enf": {
            "cols": housing_block,
            "min_nonmissing": 2,
            "anchor": "surpeuplement",
            "rank_min_nonmissing": 2,
        },
        "score_sante_enf": {
            "cols": health_block,
            "min_nonmissing": 2,
            "anchor": "sl_hs004_",
        },
        "score_finance_enf": {
            "cols": finance_block,
            "min_nonmissing": 2,
            "anchor": "cc733_",
        },
        "score_violences_enf": {
            "cols": violence_block,
            "min_nonmissing": 2,
            "anchor": "cc725_1",
        },
        "score_discrim_parents": {
            "cols": discrim_block,
            "min_nonmissing": 1,
            "strategy": "max",
        },
        "score_discrim_parents_min": {
            "cols": discrim_block,
            "min_nonmissing": 1,
            "strategy": "min",
        },
    }

    if source_df is None:
        needed_cols: set[str] = set()
        for params in score_config.values():
            needed_cols.update(
                col for col in params.get("cols", []) if col in df_enf.columns
            )
            anchor = params.get("anchor")
            if anchor and anchor in df_enf.columns:
                needed_cols.add(anchor)
        needed_columns = sorted(needed_cols)
        if needed_columns:
            numeric_source = df_enf[needed_columns].apply(
                lambda s: pd.to_numeric(s, errors="coerce")
            )
            df_source = impute_with_missmda(numeric_source)
        else:
            df_source = pd.DataFrame(index=df_enf.index)
        if "mergeid" in df_enf.columns:
            df_source["mergeid"] = df_enf["mergeid"]
    else:
        df_source = source_df.reindex(df_enf.index).copy()
        if "mergeid" not in df_source.columns and "mergeid" in df_enf.columns:
            df_source["mergeid"] = df_enf["mergeid"]

    for col in set(housing_block + health_block + finance_block + violence_block):
        if col in df_source.columns:
            df_source[col] = pd.to_numeric(df_source[col], errors="coerce")
    for col in discrim_block:
        if col in df_source.columns:
            series = pd.to_numeric(df_source[col], errors="coerce")
            mask = series.isin([0, 1])
            aligned = series.copy()
            aligned.loc[mask] = 1 - series.loc[mask]
            df_source[col] = aligned

    scores = compute_scores(df_source, score_config)
    base = pd.DataFrame(index=df_source.index)
    if "mergeid" in df_source.columns:
        base["mergeid"] = df_source["mergeid"]
    elif "mergeid" in df_enf.columns:
        base["mergeid"] = df_enf.loc[df_source.index, "mergeid"]
    elif "mergeid" in final_df.columns:
        base["mergeid"] = final_df.loc[df_source.index, "mergeid"]
    else:
        base["mergeid"] = pd.NA

    df_scores = base.merge(scores, left_index=True, right_index=True, how="left")

    export_cols = ["mergeid"] + [col for col in scores.columns]
    df_scores[export_cols].drop_duplicates("mergeid").to_csv(
        DERIVED_DIR / "enfance_scores_composites.csv", index=False
    )
    scores.select_dtypes(include=[np.number]).corr().to_csv(
        DERIVED_DIR / "enfance_scores_corr.csv"
    )

    return df_scores


def compute_scores(df_source: pd.DataFrame, config: dict) -> pd.DataFrame:
    def build_pca_score(
        block: List[str],
        min_nonmissing: int = 3,
        anchor_col: Optional[str] = None,
    ) -> tuple[pd.Series, pd.Series]:
        cols = [col for col in block if col in df_source.columns]
        if len(cols) < 2:
            empty = pd.Series(np.nan, index=df_source.index)
            return empty, empty
        X = df_source[cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
        Z = (X - X.mean()) / X.std(ddof=0)
        Z = Z.replace([np.inf, -np.inf], np.nan)
        complete = Z.dropna()
        if complete.shape[0] < 10:
            empty = pd.Series(np.nan, index=df_source.index)
            return empty, empty
        pca = PCA(n_components=1, random_state=0)
        pca.fit(complete)
        loadings = pca.components_[0]
        filled = Z.fillna(0.0)
        raw = filled.values @ loadings
        score_raw = pd.Series(raw, index=df_source.index)
        if anchor_col and anchor_col in df_source.columns:
            anchor = pd.to_numeric(df_source[anchor_col], errors="coerce")
            mask = anchor.notna() & score_raw.notna()
            if mask.sum() >= 2:
                anchor_vals = anchor.loc[mask]
                score_vals = score_raw.loc[mask]
                if anchor_vals.nunique() > 1 and score_vals.nunique() > 1:
                    corr = score_vals.corr(anchor_vals)
                    if pd.notna(corr) and corr < 0:
                        score_raw = -score_raw
        valid_counts = Z.notna().sum(axis=1)
        score_raw.loc[valid_counts < min_nonmissing] = np.nan
        score_z = ((score_raw - score_raw.mean()) / score_raw.std(ddof=0)).replace(
            [np.inf, -np.inf], np.nan
        )
        return score_raw, score_z

    def build_single_score(
        col: str, min_nonmissing: int = 1
    ) -> tuple[pd.Series, pd.Series]:
        if col not in df_source.columns:
            empty = pd.Series(np.nan, index=df_source.index)
            return empty, empty
        series = pd.to_numeric(df_source[col], errors="coerce")
        score_raw = series.copy()
        score_raw.loc[series.notna().astype(int) < min_nonmissing] = np.nan
        score_z = ((score_raw - score_raw.mean()) / score_raw.std(ddof=0)).replace(
            [np.inf, -np.inf], np.nan
        )
        return score_raw, score_z

    def build_sum_score(
        block: List[str], min_nonmissing: int = 1
    ) -> tuple[pd.Series, pd.Series]:
        cols = [col for col in block if col in df_source.columns]
        if not cols:
            empty = pd.Series(np.nan, index=df_source.index)
            return empty, empty
        X = df_source[cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
        valid_counts = X.notna().sum(axis=1)
        score_raw = X.sum(axis=1, skipna=True)
        score_raw.loc[valid_counts < min_nonmissing] = np.nan
        score_z = ((score_raw - score_raw.mean()) / score_raw.std(ddof=0)).replace(
            [np.inf, -np.inf], np.nan
        )
        return score_raw, score_z

    def build_max_score(
        block: List[str], min_nonmissing: int = 1
    ) -> tuple[pd.Series, pd.Series]:
        cols = [col for col in block if col in df_source.columns]
        if not cols:
            empty = pd.Series(np.nan, index=df_source.index)
            return empty, empty
        X = df_source[cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
        valid_counts = X.notna().sum(axis=1)
        score_raw = X.max(axis=1, skipna=True)
        score_raw.loc[valid_counts < min_nonmissing] = np.nan
        score_z = ((score_raw - score_raw.mean()) / score_raw.std(ddof=0)).replace(
            [np.inf, -np.inf], np.nan
        )
        return score_raw, score_z

    def build_min_score(
        block: List[str], min_nonmissing: int = 1
    ) -> tuple[pd.Series, pd.Series]:
        cols = [col for col in block if col in df_source.columns]
        if not cols:
            empty = pd.Series(np.nan, index=df_source.index)
            return empty, empty
        X = df_source[cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
        valid_counts = X.notna().sum(axis=1)
        score_raw = X.min(axis=1, skipna=True)
        score_raw.loc[valid_counts < min_nonmissing] = np.nan
        score_z = ((score_raw - score_raw.mean()) / score_raw.std(ddof=0)).replace(
            [np.inf, -np.inf], np.nan
        )
        return score_raw, score_z

    def rank_mean(block: List[str], min_nonmissing: int) -> pd.Series:
        cols = [col for col in block if col in df_source.columns]
        if not cols:
            return pd.Series(np.nan, index=df_source.index)
        X = df_source[cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
        ranks = X.rank(method="average", pct=True)
        score = ranks.mean(axis=1, skipna=True)
        valid_counts = ranks.notna().sum(axis=1)
        score.loc[valid_counts < min_nonmissing] = np.nan
        return ((score - score.mean()) / score.std(ddof=0)).replace(
            [np.inf, -np.inf], np.nan
        )

    def quartiles(series: pd.Series) -> pd.Categorical:
        values = series.dropna()
        if values.empty:
            return pd.Categorical(
                pd.Series(pd.NA, index=series.index, dtype="object"),
                categories=["Q1", "Q2", "Q3", "Q4"],
                ordered=True,
            )
        try:
            q_codes = pd.qcut(values, 4, labels=False, duplicates="drop")
        except Exception:
            return pd.Categorical(
                pd.Series(pd.NA, index=series.index, dtype="object"),
                categories=["Q1", "Q2", "Q3", "Q4"],
                ordered=True,
            )
        n_bins = int(q_codes.max()) + 1 if len(q_codes) else 0
        labels = ["Q1", "Q2", "Q3", "Q4"][:n_bins]
        mapped = q_codes.map(
            lambda code: (
                labels[int(code)]
                if int(code) < len(labels)
                else labels[-1]
                if labels
                else pd.NA
            )
        )
        result = pd.Series(pd.NA, index=series.index, dtype="object")
        result.loc[mapped.index] = mapped
        return pd.Categorical(result, categories=["Q1", "Q2", "Q3", "Q4"], ordered=True)

    score_columns: dict[str, pd.Series] = {}
    rank_columns: dict[str, pd.Series] = {}
    quartile_columns: dict[str, pd.Categorical] = {}

    for name, params in config.items():
        cols = [col for col in params.get("cols", []) if col in df_source.columns]
        if not cols:
            continue

        strategy = params.get("strategy", "pca")
        min_nonmissing = params.get("min_nonmissing", 2)
        rank_min = params.get("rank_min_nonmissing", min_nonmissing)
        anchor = params.get("anchor")

        if strategy == "max":
            score_raw, score_z = build_max_score(
                cols,
                min_nonmissing=min_nonmissing,
            )
        elif strategy == "min":
            score_raw, score_z = build_min_score(
                cols,
                min_nonmissing=min_nonmissing,
            )
        elif strategy == "sum":
            score_raw, score_z = build_sum_score(
                cols,
                min_nonmissing=min_nonmissing,
            )
        elif strategy == "single" or len(cols) < 2:
            score_raw, score_z = build_single_score(
                cols[0],
                min_nonmissing=min_nonmissing if strategy != "single" else 1,
            )
        else:
            score_raw, score_z = build_pca_score(
                cols,
                min_nonmissing=min_nonmissing,
                anchor_col=anchor,
            )

        if score_z.isna().all():
            continue

        score_columns[name] = score_raw
        score_columns[f"{name}_z"] = score_z

        rank_series = rank_mean(cols, rank_min)
        rank_columns[f"{name}_z_rank"] = rank_series
        quartile_columns[f"{name}_q"] = quartiles(score_raw)

    data_frames = [pd.DataFrame(score_columns)]
    if rank_columns:
        data_frames.append(pd.DataFrame(rank_columns))
    if quartile_columns:
        data_frames.append(pd.DataFrame(quartile_columns))
    return (
        pd.concat(data_frames, axis=1)
        if data_frames
        else pd.DataFrame(index=df_source.index)
    )


SUBSETS = {
    "subset_France": ["France"],
    "subset_Nord": ["Denmark", "Sweden"],
    "subset_Est": ["Estonia", "Czech Republic", "Slovenia", "Croatia", "Poland"],
    "subset_Ouest": [
        "Belgium",
        "France",
        "Germany",
        "Austria",
        "Luxembourg",
        "Switzerland",
    ],
    "subset_Sud": ["Spain", "Italy", "Greece", "Portugal"],
}
