"""
Exploratory helper for Wave 6 adult covariates used in the main models.

Manuscript linkage:
- Prepares and quality-checks adult comorbidity/behavior variables that enter
  the complementary log-log models.
- Produces `data/df_w6_cov.csv`, which is consumed by the main pipeline.
- Stores audit tables in `outputs/` to document variable provenance and
  coverage by country.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "data").exists():
    ROOT_DIR = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "data").exists():
    ROOT_DIR = SCRIPT_DIR.parent
elif (SCRIPT_DIR.parent.parent / "data").exists():
    ROOT_DIR = SCRIPT_DIR.parent.parent
else:
    ROOT_DIR = SCRIPT_DIR.parent.parent

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
AUDIT_W6_DIR = OUTPUT_DIR / "audit_w6"
W6_DIR = DATA_DIR / "share_raw" / "sharew6_rel9-0-0_ALL_datasets_stata"


# =========================================================
# Country-level audit helpers (logs + CSV exports)
# =========================================================
def country_report(df, col, tag, outdir=AUDIT_W6_DIR):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    n = len(df)
    ids = df["mergeid"].nunique() if "mergeid" in df.columns else None
    vc = df[col].value_counts(dropna=False)
    pct = (vc / n * 100).round(2)

    print("\n" + "=" * 80)
    print(f"[AUDIT COUNTRY] {tag}  —  column: {col}")
    if ids is None:
        print(f"Rows = {n:,}")
    else:
        print(f"Rows = {n:,}  |  Unique IDs = {ids:,}")
    print("Top countries (n, %):")
    for k in vc.index:  # print all modalities, not only top 10
        label = str(k) if pd.notna(k) else "NaN"
        print(f"  - {label}: {int(vc[k]):,}  ({pct[k]:.2f}%)")
    out = pd.DataFrame({"country": vc.index, "n": vc.values, "pct": pct.values})
    out.to_csv(f"{outdir}/country_dist__{tag}.csv", index=False)


def echo_step(tag, df_):
    print("\n" + "-" * 80)
    print(f"[STEP] {tag}  →  shape = {df_.shape[0]:,} × {df_.shape[1]}")
    print(f"[STEP] Columns (sample): {', '.join(sorted(df_.columns)[:12])} ...")
    print("-" * 80)


# Age distribution audit (summary stats + histogram + by-country table)
def age_report(df, col, tag, outdir=AUDIT_W6_DIR):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    s = pd.to_numeric(df.get(col), errors="coerce")
    s = s.where(s.notna(), np.nan)

    n_tot = len(s)
    n_nonmiss = int(s.notna().sum())
    if n_nonmiss == 0:
        print(f"\n[AGE AUDIT] {tag} — column '{col}': no non-missing values.")
        return

    # Raw descriptive statistics and quantiles
    qs = s.quantile([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    print("\n" + "=" * 80)
    print(f"[AGE AUDIT] {tag}  —  colonne: {col}")
    print(f"non-NA={n_nonmiss:,} / {n_tot:,}")
    print(
        f"min={s.min():.2f}  mean={s.mean():.2f}  sd={s.std(ddof=1):.2f}  max={s.max():.2f}"
    )
    print(
        "q01={:.2f}  q05={:.2f}  q10={:.2f}  q25={:.2f}  q50={:.2f}  q75={:.2f}  q90={:.2f}  q95={:.2f}  q99={:.2f}".format(
            *qs.values
        )
    )

    # Histogram (5-year bins, auto-bounded to observed range)
    lo = np.floor(s.min())
    hi = np.ceil(s.max())
    # At least around ten classes; 5-year step
    edges = np.arange(max(35, lo - (lo % 5)), min(125, hi - (hi % 5) + 5) + 1, 5)
    hist, bins = np.histogram(s.dropna(), bins=edges)
    hdf = pd.DataFrame(
        {
            "bin_left": bins[:-1],
            "bin_right": bins[1:],
            "count": hist,
            "pct": (hist / n_tot * 100).round(4),
        }
    )
    hdf.to_csv(f"{outdir}/age_hist__{tag}.csv", index=False)

    # Exact rounded frequency table
    freq_exact = s.round(1).value_counts(dropna=True).sort_index()
    fdf = freq_exact.rename_axis("age").reset_index(name="n")
    fdf["pct"] = (fdf["n"] / n_tot * 100).round(4)
    fdf.to_csv(f"{outdir}/age_freq__{tag}.csv", index=False)

    # Country-level summary if country variable is available
    if "country" in df.columns:
        byc = (
            df.assign(**{col: s})
            .groupby("country")[col]
            .agg(
                non_na="count",
                mean="mean",
                sd=lambda x: x.std(ddof=1),
                q25=lambda x: x.quantile(0.25),
                q50="median",
                q75=lambda x: x.quantile(0.75),
                min="min",
                max="max",
            )
        )
        byc.to_csv(f"{outdir}/age_by_country__{tag}.csv", float_format="%.3f")
        print(
            f"→ Exports: age_hist__{tag}.csv, age_freq__{tag}.csv, age_by_country__{tag}.csv"
        )
    else:
        print(f"→ Exports: age_hist__{tag}.csv, age_freq__{tag}.csv")


# =========================================================
# Multi-wave smoking fallback helper
# =========================================================


def load_smoking_history_from_prior_waves(waves, data_root=DATA_DIR / "share_raw"):
    """Collect smoking status (br002_) from prior waves for fallback imputation."""
    records = []
    for wave in waves:
        dir_path = data_root / f"sharew{wave}_rel9-0-0_ALL_datasets_stata"
        file_path = dir_path / f"sharew{wave}_rel9-0-0_br.dta"
        if not file_path.exists():
            print(f"[SMOKING HISTORY] Wave {wave} missing ({file_path}) -> skipped.")
            continue
        try:
            df_wave = pd.read_stata(file_path, columns=["mergeid", "br002_"])
        except ValueError:
            df_wave = pd.read_stata(file_path)[["mergeid", "br002_"]]
        df_wave["mergeid"] = df_wave["mergeid"].astype(str)
        s = (
            df_wave["br002_"]
            .replace({"Don't know": np.nan, "Refusal": np.nan})
            .map({"Yes": 1, "No": 0, 1: 1, 0: 0, "1": 1, "0": 0})
        )
        s = pd.to_numeric(s, errors="coerce").astype("Int64")
        non_na = int(s.notna().sum())
        if non_na == 0:
            print(f"[SMOKING HISTORY] Wave {wave}: 0 usable observations -> skipped.")
            continue
        df_wave["tabagisme"] = s
        df_wave["wave"] = wave
        records.append(df_wave.loc[s.notna(), ["mergeid", "tabagisme", "wave"]])
        print(f"[SMOKING HISTORY] Wave {wave}: {non_na:,} non-missing observations.")

    if not records:
        print("[SMOKING HISTORY] No usable observations found in prior waves.")
        return pd.DataFrame(columns=["mergeid", "tabagisme", "wave"]).set_index(
            "mergeid"
        )

    hist = pd.concat(records, ignore_index=True)
    hist = hist.sort_values("wave", ascending=False).drop_duplicates(
        "mergeid", keep="first"
    )
    return hist.set_index("mergeid")


# =========================================================
# 1) Load Wave 6 source files
# =========================================================
file_paths = [
    W6_DIR / "sharew6_rel9-0-0_gv_health.dta",
    W6_DIR / "sharew6_rel9-0-0_ph.dta",
    W6_DIR / "sharew6_rel9-0-0_ac.dta",
    W6_DIR / "sharew6_rel9-0-0_br.dta",
    W6_DIR / "sharew6_rel9-0-0_dn.dta",  # <— DN (W6)
    W6_DIR / "sharew6_rel9-0-0_cv_r.dta",  # <— Coverscreen (int_year/int_month)
    W6_DIR / "sharew6_rel9-0-0_dropoff.dta",  # <— dropoff
]

dfs = []
src_names = []
for p in file_paths:
    df = pd.read_stata(p)
    if "mergeid" in df.columns:
        df["mergeid"] = df["mergeid"].astype(str)
    dfs.append(df)
    base = Path(p).stem.replace("sharew6_rel9-0-0_", "")
    src_names.append(base)
    if "country" in df.columns:
        country_report(df, "country", tag=f"00_raw__{Path(p).stem}")

# Source-name -> DataFrame inventory
src = dict(zip(src_names, dfs))

# === PRE-MERGE DIAGNOSTIC: raw variable presence and modalities ===
vars_raw = ["ph006d2", "ph006d5", "ac035dno"]
print("\n" + "=" * 80)
print("[PRE-MERGE DIAG] Raw values by source (sample) – ph006d2/ph006d5/ac035dno")
print("=" * 80)
for name, d in src.items():
    have = [v for v in vars_raw if v in d.columns]
    if not have:
        continue
    print(f"\nSource: {name}  |  cols: {have}")
    for v in have:
        s = d[v].dropna()
        vc = s.value_counts(dropna=False).head(10)
        print(
            f"  - {v}: {len(s)} non-NA, {s.nunique()} modalities. Top10:\n{vc.to_string()}"
        )


# Check mergeid consistency across modules
sets = [set(df["mergeid"].dropna()) for df in dfs if "mergeid" in df.columns]
if sets:
    common = sets[0]
    if all(s == common for s in sets):
        print("✅ All files share exactly the same mergeid values.")
    else:
        print("⚠️ mergeid mismatch across files:")
        for p, s in zip(file_paths, sets):
            diff = sorted(common.symmetric_difference(s))
            print(f" - {p} : {len(diff)} mergeid différents")

# =========================================================
# 2) Merge modules: inner join on main modules, left join for dropoff
# =========================================================
main_order = [k for k in ["gv_health", "ph", "ac", "br", "dn", "cv_r"] if k in src]

if not main_order:
    raise RuntimeError("No main source found (gv_health/ph/ac/br/dn).")

merged = src[main_order[0]].copy()
for k in main_order[1:]:
    df = src[k]
    overlap = set(merged.columns).intersection(df.columns) - {"mergeid"}
    if overlap:
        df = df.drop(columns=sorted(overlap))
    merged = pd.merge(merged, df, on="mergeid", how="inner")

# Left-merge dropoff (restricted to useful columns)
if "dropoff" in src:
    drop_cols = ["mergeid"]
    if "yrbirth_do" in src["dropoff"].columns:
        drop_cols.append("yrbirth_do")
    df_drop = src["dropoff"][drop_cols].copy()
    merged = pd.merge(merged, df_drop, on="mergeid", how="left")

echo_step("01_merged_w6_all", merged)
if "country" in merged.columns:
    country_report(merged, "country", "01_merged_w6_all")

# =========================================================
# 3) Select variables of interest + provenance audit
# =========================================================
vars_to_check = [
    "mergeid",
    "country",
    "eurod",
    "bmi",
    "phactiv",
    "ph006d2",
    "ph006d5",
    "ph046_",
    "br002_",
    "br039_",
    "br040_",
    "ac035dno",
    "dn003_",  # année de naissance (DN)
    "yrbirth_do",  # fallback (dropoff)
    "int_year",  # <— année d’interview (cv_r)
    "int_month",  # <— mois d’interview (cv_r)
]


# === Provenance audit: source presence and merge-priority winner ===
cols_by_src = {src_names[i]: set(dfs[i].columns) for i in range(len(dfs))}
rows = []
dropoff_key = next((k for k in src_names if "dropoff" in k.lower()), None)

for var in vars_to_check:
    present_in = [s for s, cols in cols_by_src.items() if var in cols]
    in_dropoff = (dropoff_key in present_in) if dropoff_key else False
    only_dropoff = (present_in == [dropoff_key]) if dropoff_key else False
    multiple = len(present_in) > 1
    # "winner" = first source in merge order containing the variable
    winner = None
    for s in src_names:
        if var in cols_by_src.get(s, set()):
            winner = s
            break
    rows.append(
        {
            "variable": var,
            "present_in_sources": ", ".join(present_in) if present_in else "",
            "in_dropoff": bool(in_dropoff),
            "only_in_dropoff": bool(only_dropoff),
            "multiple_sources": bool(multiple),
            "winner_in_merge_order": winner if present_in else None,
        }
    )

prov = pd.DataFrame(rows)
print("\n" + "=" * 80)
print("[PROVENANCE AUDIT] Variables of interest – source presence and winner")
print("=" * 80)
if dropoff_key:
    n_in_drop = prov["in_dropoff"].sum()
    n_only_drop = prov["only_in_dropoff"].sum()
    print(f"- Detected dropoff file: {dropoff_key}")
    print(f"- Variables present in dropoff: {n_in_drop} / {len(prov)}")
    print(f"- Variables present *only* in dropoff: {n_only_drop} / {len(prov)}\n")
else:
    print("- No 'dropoff' file detected in file_paths.\n")
print(prov.to_string(index=False))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
prov_path = OUTPUT_DIR / "w6_var_provenance_audit.csv"
prov.to_csv(prov_path, index=False)
print(f"\n✅ Provenance audit saved -> {prov_path}\n")

# Existing vs. missing columns
existing = [v for v in vars_to_check if v in merged.columns]
missing = [v for v in vars_to_check if v not in merged.columns]
if missing:
    print(f"⚠️ Missing variables ignored: {missing}")

df = merged[existing].copy()
echo_step("02_subset_vars", df)
country_report(df, "country", "02_subset_vars")

# === POST-MERGE DIAGNOSTIC (before recoding) ===
print("\n" + "=" * 80)
print("[POST-MERGE DIAG] Raw values before recoding")
print("=" * 80)
for col in ["ph006d2", "ph006d5", "ac035dno", "br002_", "ph046_", "phactiv"]:
    if col in df.columns:
        s = df[col]
        print(f"\n{col}: {s.notna().sum()} non-NA | {s.nunique(dropna=True)} modalités")
        print(s.value_counts(dropna=False).head(12).to_string())


# =========================================================
# 4) Targeted recoding by variable
# =========================================================
# Useful numeric casts
df["bmi"] = pd.to_numeric(df.get("bmi"), errors="coerce")
df["br040_"] = pd.to_numeric(df.get("br040_"), errors="coerce")
df["eurod"] = pd.to_numeric(df.get("eurod"), errors="coerce")

# 4.1 Depression (eurod >= 4 → 1)
if "eurod" in df.columns:
    df["depression"] = (df["eurod"] >= 4).astype("Int64")

# 4.2 Obese (bmi >= 30 → 1)
if "bmi" in df.columns:
    df["obese"] = (df["bmi"] >= 30).astype("Int64")

# 4.3 Drinking (br039_ == 'Yes' & br040_ >= 21 → 1)
if "br039_" in df.columns:
    br039_yes = df["br039_"].replace({"Don't know": np.nan, "Refusal": np.nan}) == "Yes"
else:
    br039_yes = pd.Series(False, index=df.index)
if "br040_" in df.columns:
    br040_ge_21 = df["br040_"] >= 21
else:
    br040_ge_21 = pd.Series(False, index=df.index)
df["drinking"] = (br039_yes & br040_ge_21).astype("Int64")


# Generic binary recoder:
# Yes/No, Selected/Not selected, and 1/0 encodings -> Int64 {0,1};
# Refusal/Don't know -> NA.
def _to_bin_int64(series):
    if series is None:
        return pd.Series(pd.NA, index=df.index, dtype="Int64")
    s = series.astype(object)
    # normalize text responses
    s = s.replace({"Don't know": np.nan, "Refusal": np.nan})
    # broad mapping across SHARE coding variants
    mapping = {
        # yes/no
        "Yes": 1,
        "No": 0,
        # checkbox-style SHARE items
        "Selected": 1,
        "Not selected": 0,
        # numeric/string variants (also match booleans)
        1: 1,
        0: 0,
        "1": 1,
        "0": 0,
    }
    s = s.map(mapping)
    return s.astype("Int64")


# 4.4 Hypertension (ph006d2)
if "ph006d2" in df.columns:
    df["hypertension"] = _to_bin_int64(df["ph006d2"])

# 4.5 Diabete (ph006d5)
if "ph006d5" in df.columns:
    df["diabete"] = _to_bin_int64(df["ph006d5"])


# 4.6 Bonne audition (ph046_: Good/Very good/Excellent→1 ; Fair/Poor→0)
if "ph046_" in df.columns:
    df["bonne_audition"] = (
        df["ph046_"]
        .replace({"Don't know": np.nan, "Refusal": np.nan})
        .map({"Excellent": 1, "Very good": 1, "Good": 1, "Fair": 0, "Poor": 0})
        .astype("Int64")
    )

# 4.7 Tabagisme (br002_: Yes/No → 1/0)
if "br002_" in df.columns:
    df["tabagisme"] = (
        df["br002_"]
        .replace({"Don't know": np.nan, "Refusal": np.nan})
        .map({"Yes": 1, "No": 0})
        .astype("Int64")
    )
    had_w6_tabac = df["tabagisme"].notna()
    tabac_history = load_smoking_history_from_prior_waves([5, 4, 2, 1])
    if not tabac_history.empty:
        fallback = df["mergeid"].map(tabac_history["tabagisme"])
        df["tabagisme"] = df["tabagisme"].fillna(fallback)
        source_wave = df["mergeid"].map(tabac_history["wave"])
    else:
        source_wave = pd.Series(pd.NA, index=df.index)
    df["tabagisme_source"] = pd.Series(pd.NA, index=df.index, dtype="object")
    df.loc[df["tabagisme"].notna() & had_w6_tabac, "tabagisme_source"] = "w6"
    mask_fallback = df["tabagisme"].notna() & ~had_w6_tabac
    if mask_fallback.any():
        df.loc[mask_fallback, "tabagisme_source"] = source_wave.loc[
            mask_fallback
        ].apply(lambda w: f"w{int(w)}" if pd.notna(w) else "unknown")

# 4.8 Social inactivity (ac035dno: 1=no activity; 0=at least one activity)
# SHARE "...dno" items are often checkbox-like (Selected/Not selected).
if "ac035dno" in df.columns:
    df["inactif_social"] = _to_bin_int64(df["ac035dno"])

# 4.9 Activité physique (phactiv: Never active =1, sinon 0)
if "phactiv" in df.columns:
    df["phactiv"] = (
        df["phactiv"]
        .replace({"Don't know": np.nan, "Refusal": np.nan})
        .map({"Never vigorous nor moderate physical activity": 1})
        .fillna(0)
        .astype("Int64")
    )

# 4.10 Year of birth: priority DN (dn003_), fallback dropoff (yrbirth_do)
dn = pd.to_numeric(df.get("dn003_"), errors="coerce")
do = pd.to_numeric(df.get("yrbirth_do"), errors="coerce")
df["yrbirth_do"] = dn.fillna(do).astype("Int64")  # garde le nom interne yrbirth_do

# Optional debug provenance trace
# df["yrbirth_source"] = np.where(dn.notna(), "DN_dn003_", np.where(do.notna(), "DROP_yrbirth_do", "NA"))


# 4.11 Interview year/month -> age at interview (age_w6)
# - int_year / int_month come from cv_r (Wave 6)
# - Continuous approximation: year + (month-0.5)/12 - birth_year
for c in ["int_year", "int_month"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

if {"int_year", "yrbirth_do"}.issubset(df.columns):
    # Mid-month approximation to avoid systematic bias
    year_frac = pd.to_numeric(df.get("int_year"), errors="coerce")
    month_frac = pd.to_numeric(df.get("int_month"), errors="coerce")
    month_frac = month_frac.where(month_frac.notna(), 6)  # missing month -> June proxy
    # Continuous age in years
    df["age_w6"] = (year_frac + (month_frac - 0.5) / 12) - pd.to_numeric(
        df["yrbirth_do"], errors="coerce"
    )
    # Basic plausibility bounds
    df["age_w6"] = df["age_w6"].where(df["age_w6"].between(40, 120), np.nan)
else:
    df["age_w6"] = np.nan

age_report(df, "age_w6", tag="03_after_targeted_recodes")

echo_step("03_after_targeted_recodes", df)
if "country" in df.columns:
    country_report(df, "country", "03_after_targeted_recodes")

# === POST-RECODE DIAGNOSTIC: key covariate coverage ===
check_cols = [
    "hypertension",
    "diabete",
    "inactif_social",
    "tabagisme",
    "bonne_audition",
    "phactiv",
    "depression",
    "obese",
    "drinking",
    "yrbirth_do",
    "int_year",
    "int_month",
    "age_w6",
]

print("\n" + "=" * 80)
print("[POST-RECODE DIAG] Coverage (non-NA) and distributions")
print("=" * 80)
for c in check_cols:
    if c in df.columns:
        n_nonna = int(df[c].notna().sum())
        n_ones = (
            int((df[c] == 1).sum()) if set(df[c].dropna().unique()) <= {0, 1} else None
        )
        print(
            f"- {c:<15} non-NA={n_nonna:,}"
            + (f" | #1={n_ones:,}" if n_ones is not None else "")
        )
        print(df[c].value_counts(dropna=False).head(8).to_string())

# Missingness by country (useful to detect country-specific data loss)
if "country" in df.columns:
    miss_tbl = (
        df.groupby("country")[check_cols].apply(lambda g: g.notna().mean()).sort_index()
    )
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    miss_tbl.to_csv(OUTPUT_DIR / "w6_cov_coverage_by_country.csv")
    print(
        "\n✔ Country-level coverage exported -> outputs/w6_cov_coverage_by_country.csv"
    )


# =========================================================
# 5) Cleanup and renaming (_w6 suffix convention)
# =========================================================
to_keep = [
    "mergeid",
    "country",
    "depression",
    "obese",
    "drinking",
    "hypertension",
    "diabete",
    "bonne_audition",
    "tabagisme",
    "inactif_social",
    "tabagisme_source",
    "phactiv",
    "yrbirth_do",
    "int_year",
    "int_month",  # <— ajout
    "age_w6",  # <— ajout (déjà suffixé W6 dans le nom)
]

present_keep = [c for c in to_keep if c in df.columns]
df_w6 = df[present_keep].copy()

age_report(df_w6, "age_w6", tag="04_before_save")

# === SANITY CHECK BEFORE EXPORT ===
must_have_not_all_na = ["hypertension", "diabete", "inactif_social"]
for c in must_have_not_all_na:
    if c in df_w6.columns and df_w6[c].notna().sum() == 0:
        print(f"⚠️ Warning: {c} is 100% NA after recoding.")


rename_map = {
    c: (f"{c}_w6" if c not in {"mergeid", "country", "age_w6"} else c)
    for c in df_w6.columns
}
df_w6.rename(columns=rename_map, inplace=True)


echo_step("04_before_save", df_w6)
if "country" in df_w6.columns:
    country_report(df_w6, "country", "04_before_save")

# Final check for key suffixed columns
warn_all_na = [
    c
    for c in ["hypertension_w6", "diabete_w6", "inactif_social_w6"]
    if c in df_w6.columns and df_w6[c].notna().sum() == 0
]
if warn_all_na:
    print("\n⚠️ Columns with 100% NA in df_w6 (to investigate):")
    for c in warn_all_na:
        print("   •", c)


# =========================================================
# 6) Export
# =========================================================
out_csv = DATA_DIR / "df_w6_cov.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)
df_w6.to_csv(out_csv, index=False)
print(f"✅ CSV file saved: {out_csv}")
