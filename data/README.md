# Non-distributed data

No data are stored in this repository. All files below are ignored by Git.

## Required layout

```text
data/
├── share_interview_features.csv
├── restricted/
│   └── dementia_reference_labels.csv
└── share_raw/
    ├── sharew4_rel9-0-0_ALL_datasets_stata/
    ├── sharew5_rel9-0-0_ALL_datasets_stata/
    ├── sharew6_rel9-0-0_ALL_datasets_stata/
    └── sharew7_rel9-0-0_ALL_datasets_stata/
```

Place the unmodified SHARE Release 9 Stata modules in their wave directories.
Do not commit SHARE files, derived CSV files, private labels, archives, or
generated outputs.

`share_interview_features.csv` is the harmonised SHARE interview panel used by
the dementia classifier. `restricted/dementia_reference_labels.csv` contains
the previously derived reference labels. These files are joined at run time on
`mergeid` and `phase`.

Run `python scripts/validate_inputs.py --data-only` after placing the files.
Detailed schemas are in
[docs/data-contracts.md](../docs/data-contracts.md).
