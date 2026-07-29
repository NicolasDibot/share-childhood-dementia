# Data contracts

The pipeline has two non-distributed study-team inputs and the standard SHARE
Release 9 modules. Identifiers are read as strings throughout the workflow.

## SHARE interview feature panel

Path: `data/share_interview_features.csv`

Grain: one row per participant and interview wave. The key
`(mergeid, phase)` must be unique.

Required administrative columns:

| Column | Meaning |
|---|---|
| `mergeid` | SHARE participant identifier |
| `phase` | Interview wave number |
| `country_name` | Country label used in longitudinal models |
| `iwy` | Interview year |
| `iwm` | Interview month |

Required classifier columns:

```text
agey ragender imrc dlrc mo dy yr dw verbf numer_s tr20 slfmem
cogimp cogothp batha dressa toilta beda eata chaira phonea medsa
moneya shopa mealsa mapa housewka laundrya leavhsa walk100a climsa
clim1a stoopa pusha armsa sita
```

Additional columns required for the W7 target population and baseline table:

```text
raedyrs bmi eurod smokev smoken
```

The panel must not contain `dem_bin`; labels are supplied separately.

## Dementia reference labels

Path: `data/restricted/dementia_reference_labels.csv`

Required columns:

| Column | Meaning |
|---|---|
| `mergeid` | SHARE participant identifier |
| `phase` | Interview wave number |
| `dem_bin` | Binary reference label, 0 or 1 |

The key `(mergeid, phase)` must be unique. Rows without a private reference
label should be omitted rather than represented as empty records.

## Raw SHARE files

The scripts use the official Release 9 Stata directory names. Required modules
are checked by `scripts/validate_inputs.py`. The principal sources are:

- Waves 4-6: demographic history for age and smoking fallback;
- Wave 6: `gv_health`, `ph`, `ac`, `br`, `dn`, `cv_r`, `dropoff`, and `ho`;
- Wave 7: `cc`, `gl`, `rh`, `hs`, `dn`, `ho`, `ph`, `br`, `mh`, `ac`, and
  `gv_weights`.

Download and extract these files as a registered SHARE user. The source files
must retain their official names.

## Generated intermediates

The workflow creates, among other files:

| Path | Purpose |
|---|---|
| `data/share_merged.csv` | Runtime join of feature panel and private labels |
| `data/predictions_share.csv` | Classifier extension for unlabeled interviews |
| `data/predictions_share_longi.csv` | Person-period event panel |
| `data/df_w6_cov.csv` | Adult Wave 6 covariates |
| `data/df_w7_newvariables.csv` | Retrospective Wave 7 inputs |
| `outputs/mice_imputed_long_interview.csv` | Interview-level MICE draws |
| `outputs/mice_imputed_long_person.csv` | Person-level MICE draws |

All generated intermediates remain ignored by Git.

## Missing-value policy

SHARE refusal and don't-know codes are converted to missing before score
construction. For the four-item financial-strain score, the spontaneous
categories indicating that the father was absent, deceased, never worked, or
always disabled are not treated as financial exposure items. A score requires
at least two substantive observed items.
