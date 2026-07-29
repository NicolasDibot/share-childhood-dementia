# Childhood risk factors and incident dementia in SHARE

This repository contains the complete analysis code for the manuscript
**"Childhood modifiable risk factors associated with incident dementia in
Europe."**

The public repository contains code only. SHARE microdata and the privately
derived dementia reference labels are not distributed.

## Analysis specification

The executable workflow implements the analysis reported in the manuscript:

- participant-grouped XGBoost extension of dementia reference labels;
- person-period follow-up truncated at the first incident transition;
- 20 MICE imputations, with prespecified exclusion of imputation 4 and pooling
  across the 19 retained datasets;
- complementary log-log models with log person-time offset and participant-
  clustered robust standard errors;
- fixed effects for country and wave phase in primary and auxiliary PAF models;
- childhood financial strain based on four substantive financial items;
- missing, refusal, don't-know, and non-substantive father-status responses
  treated as missing;
- deprived cultural context coded as 0-10 books versus more than 10 books;
- W7 personal weights and tetrachoric communality correction for PAF estimates;
- complete-case, attained-age, and 3-item financial-strain sensitivity analyses.

The final stage generates the main and supplementary tables, the forest plot,
the country PAF map, and supplementary figures as 300 dpi JPEG files.

## Data availability

SHARE data are available free of charge for scientific use after individual
registration with SHARE-ERIC:

- [Become a SHARE user](https://share-eric.eu/data/become-a-user)
- [SHARE conditions of use](https://share-eric.eu/data/data-access/conditions-of-use)
- [SHARE release guides](https://share-eric.eu/data/data-documentation/release-guides)

The previously derived dementia reference labels used to train the classifier
are not public. They must be supplied separately by the study team. The code
never requires them to be committed to Git.

See [data/README.md](data/README.md) and
[docs/data-contracts.md](docs/data-contracts.md) for the exact directory layout
and column contracts.

## Environment

Python 3.11 or later and R 4.3 or later are recommended. The analysis was
executed with Python 3.13 and R 4.5.1.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

Rscript -e "install.packages('renv', repos='https://cloud.r-project.org'); renv::restore()"
```

Validate the environment and all non-distributed inputs:

```bash
python scripts/validate_inputs.py
```

## Reproduce the article

Run the complete workflow from the repository root:

```bash
python scripts/run_pipeline.py
```

The runner stops on the first failed stage and writes
`outputs/run_manifest.json` with the code hash, software versions, Git commit,
and completed stages.

Individual portions can be resumed without rerunning earlier stages:

```bash
python scripts/run_pipeline.py --from-stage primary
python scripts/run_pipeline.py --from-stage outputs --to-stage verify
python scripts/run_pipeline.py --dry-run
```

The available stages are:

1. `classifier`
2. `person-period`
3. `wave6`
4. `wave7`
5. `imputation`
6. `primary`
7. `sensitivities`
8. `outputs`
9. `verify`

## Test without restricted data

A synthetic generator exercises the classifier and person-period stages
without using SHARE records or private labels:

```bash
python scripts/generate_synthetic_inputs.py
python scripts/run_pipeline.py \
  --from-stage classifier \
  --to-stage person-period \
  --skip-validation
pytest
```

Synthetic files are written under `data/` and are ignored by Git.

## Repository map

- `pipeline/`: data preparation, imputation interfaces, models, PAFs, tables,
  and figures.
- `scripts/`: orchestration, validation, reproducibility checks, and R helpers.
- `docs/`: data contracts, methods-to-code map, outputs, and reproducibility
  details.
- `tests/`: deterministic unit, smoke, and repository-safety tests.
- `renv.lock`: exact R package dependency graph used for the analysis.

Generated files are written under `data/derived/` and `outputs/`; neither
directory is versioned.

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff). The article DOI
and journal metadata should be added there when available.

## License

The analysis code is released under the [MIT License](LICENSE). SHARE data
remain governed by the SHARE Conditions of Use and are not covered by this
software license.
