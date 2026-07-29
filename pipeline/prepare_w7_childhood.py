"""
Exploratory helper to extract Wave 7 retrospective childhood variables.

Manuscript linkage:
- Supports construction and QA of childhood exposure inputs used later in the
  composite-score and regression stages.
- Produces a compact CSV (`data/df_w7_newvariables.csv`) used by the main
  pipeline.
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
W7_DIR = DATA_DIR / "share_raw" / "sharew7_rel9-0-0_ALL_datasets_stata"

# 1) Source files to merge (Wave 7 modules)
file_paths = [
    W7_DIR / "sharew7_rel9-0-0_cc.dta",  # cc (=cs)
    W7_DIR / "sharew7_rel9-0-0_gl.dta",  # rh (=hc)
    W7_DIR / "sharew7_rel9-0-0_hs.dta",  # hs
]


# 2) Load each .dta into a DataFrame
dfs = [pd.read_stata(path) for path in file_paths]

# 3) Merge modules on participant ID (`mergeid`)
merged = dfs[0]
for df in dfs[1:]:
    merged = merged.merge(df, on="mergeid", how="inner")

# 4) Variables to inspect and export
vars_to_check = [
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
    "cc734_",
    "cc735_",
    "cc736_",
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

# 5) Harmonize SHARE special-response strings to NA
to_nan = [
    "Refusal",
    "Don't know",
    "It varied (SPONTANEOUS ONLY)",
    "Did not live with family (SPONTANEOUS ONLY)",
    "Father never worked/always disabled (SPONTANEOUS ONLY)",
]

for v in vars_to_check:
    if v in merged.columns:
        merged[v] = merged[v].replace(to_nan, np.nan)


# 6) Print concise distribution summary for each variable
for v in vars_to_check:
    if v in merged.columns:
        print(f"\n=== {v} ===")
        print(f"NA : {merged[v].isna().sum()} / {len(merged)}")
        print(merged[v].value_counts(dropna=False).head(10))  # top 10 valeurs
    else:
        print(f"\n⚠️ {v} non trouvé dans les colonnes")

# 7) Export curated childhood-variable table
vars_export = [
    "mergeid",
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
    "cc734_",
    "cc735_",
    "cc736_",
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

# Keep only columns that exist in merged source
vars_export = [v for v in vars_export if v in merged.columns]

df_export = merged[vars_export].copy()
out_path = DATA_DIR / "df_w7_newvariables.csv"
df_export.to_csv(out_path, index=False)

print(
    f"✅ Fichier sauvegardé : {out_path} ({df_export.shape[0]} lignes × {df_export.shape[1]} colonnes)"
)
