# Reproducibility

## Execution boundary

The repository is fully executable once three licensed or restricted inputs are
provided:

1. official SHARE Release 9 modules;
2. the harmonised SHARE interview feature panel;
3. the private dementia reference labels.

The repository cannot recreate the private labels because they originate from
previous study-team work. It does recreate their supervised extension, the
person-period panel, covariates, imputations, models, PAFs, tables, and figures.

## Determinism

Python and R package versions are pinned. Model and imputation seeds are fixed
in code. The orchestrator sets `PYTHONHASHSEED=0` and records:

- Git commit;
- SHA-256 digest of all analysis scripts;
- operating system and Python version;
- principal Python package versions;
- completed workflow stages.

The resulting manifest is written to `outputs/run_manifest.json`.

## Checkpoints

MICE outputs are cached under `outputs/`. If both the long-format imputation
files and their metadata are present, later stages reuse them. Delete only
these generated files when a complete MICE rerun is intended.

Resume from a named stage:

```bash
python scripts/run_pipeline.py --from-stage primary
```

Inspect the full command sequence without execution:

```bash
python scripts/run_pipeline.py --dry-run
```

## Verification

Run:

```bash
pytest
python scripts/verify_outputs.py
```

The final verifier checks:

- the clean four-item model exists;
- wave-phase coefficients are present;
- the key reported hazard ratios match the validated article analysis;
- participant and event counts match the manuscript;
- all required main and supplementary outputs exist;
- the final Word file contains 20 tables and five embedded figures;
- all submitted raster figures are JPEG files encoded at 300 dpi.

## Public-repository safeguards

`.gitignore` blocks SHARE formats, tabular data, archives, private labels,
generated documents, and figures. The test suite also fails if prohibited data
extensions, local absolute paths, or machine-specific artifacts are present in
the repository.
