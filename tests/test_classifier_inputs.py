from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from predict_share import XGB_FEATURES, build_training_matrix, load_classifier_data


def _feature_rows() -> pd.DataFrame:
    rows = []
    for participant in range(10):
        row = {
            "mergeid": f"P{participant}",
            "phase": 1,
            "country_name": "France",
            "iwy": 2004,
            "iwm": 6,
        }
        row.update({feature: float(participant % 3) for feature in XGB_FEATURES})
        rows.append(row)
    return pd.DataFrame(rows)


def test_features_and_private_labels_are_joined_at_runtime(
    tmp_path: Path,
) -> None:
    features = _feature_rows()
    labels = features[["mergeid", "phase"]].copy()
    labels["dem_bin"] = [0, 1] * 5
    feature_path = tmp_path / "features.csv"
    label_path = tmp_path / "labels.csv"
    features.to_csv(feature_path, index=False)
    labels.to_csv(label_path, index=False)

    joined = load_classifier_data(feature_path, label_path)
    x, y, groups = build_training_matrix(joined)

    assert "dem_bin" not in features.columns
    assert len(x) == 10
    assert y.nunique() == 2
    assert groups.nunique() == 10


def test_duplicate_label_keys_are_rejected(tmp_path: Path) -> None:
    features = _feature_rows()
    labels = pd.DataFrame(
        {
            "mergeid": ["P0", "P0"],
            "phase": [1, 1],
            "dem_bin": [0, 1],
        }
    )
    feature_path = tmp_path / "features.csv"
    label_path = tmp_path / "labels.csv"
    features.to_csv(feature_path, index=False)
    labels.to_csv(label_path, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        load_classifier_data(feature_path, label_path)
