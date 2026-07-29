# Methods-to-code map

This document links each reported method to its executable implementation.

| Reported method | Implementation |
|---|---|
| XGBoost extension of reference dementia labels | `pipeline/predict_share.py` |
| Five-fold participant-grouped cross-validation | `build_training_matrix()` and `GroupKFold` in `pipeline/predict_share.py` |
| Native importance and SHAP diagnostics | `fit_and_export()` in `pipeline/predict_share.py` |
| Consecutive person-period intervals | `build_person_period()` in `pipeline/data_mgt_longi.py` |
| Truncation after first 0-to-1 transition | `_keep_until_first_event()` in `pipeline/data_mgt_longi.py` |
| Wave 6 adult risk-factor coding | `pipeline/prepare_w6_covariates.py` |
| Wave 7 retrospective childhood inputs | `pipeline/prepare_w7_childhood.py` |
| Analytic panel assembly | `assemble_final_dataset()` in `pipeline/merge_w7_dem_longi.py` |
| Multilevel MICE | `run_mice_imputation()` and `scripts/mice_impute.R` |
| Four-item clean financial-strain score | `_add_clean_finance_inputs()` in `pipeline/finance_clean_sensitivity.py` |
| PCA childhood scores | `compute_scores()` in `pipeline/merge_w7_dem_longi.py` |
| Complementary log-log primary model | `fit_main_model()` in `pipeline/finance_clean_sensitivity.py` |
| Country and wave-phase fixed effects | `fit_main_model(..., include_phase=True)` |
| Rubin pooling | `pool_glm_results()` in `pipeline/merge_w7_dem_longi.py` |
| Participant-clustered robust covariance | `_fit_glm_cluster()` in `pipeline/merge_w7_dem_longi.py` |
| W7-weighted PAF target population | `pipeline/paf_share_rr_w7_target.py` |
| Tetrachoric communality correction | `scripts/livingston_communality.R` |
| Country and country-group PAFs | `pipeline/paf_w7wt_country_groups.py` |
| Complete-case and attained-age sensitivities | `pipeline/article_clean4_missing_analyses.py` |
| Three-item financial-strain sensitivity | `FINANCE_SPECS` in `pipeline/finance_clean_sensitivity.py` |
| Main and supplementary tables and figures | `pipeline/article_clean4_lancet_outputs.py` |
| Final structural checks | `scripts/verify_outputs.py` |

## Fixed analysis choices

- XGBoost seed: 42.
- MICE seed: 123.
- MICE imputations generated: 20.
- MICE iterations: 10.
- Excluded imputation: 4.
- Retained imputations: 19.
- Minimum observed items per PCA childhood domain: 2.
- Primary financial-strain specification: four substantive items.
- Sensitivity financial-strain specification: three direct financial items.
- Main and auxiliary models: country and wave phase included.
- Effect covariance: participant-clustered robust standard errors.
- Follow-up exposure: log interval duration in months.
