"""Extend private dementia reference labels to unlabeled SHARE interviews.

The SHARE-derived feature panel and the privately derived reference labels are
kept in separate files. They are joined only at run time and are both excluded
from version control.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold, cross_val_score
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

KEY_COLUMNS = ["mergeid", "phase"]
XGB_FEATURES = [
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


def _require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")


def load_classifier_data(
    feature_path: Path,
    label_path: Path,
) -> pd.DataFrame:
    """Load and join the SHARE feature panel and private reference labels."""

    features = pd.read_csv(feature_path, dtype={"mergeid": "string"})
    labels = pd.read_csv(label_path, dtype={"mergeid": "string"})
    if "dem_bin" in features.columns:
        raise ValueError(
            f"{feature_path} must not contain dem_bin; supply labels separately"
        )
    _require_columns(
        features,
        [*KEY_COLUMNS, "country_name", "iwy", "iwm", *XGB_FEATURES],
        feature_path,
    )
    _require_columns(labels, [*KEY_COLUMNS, "dem_bin"], label_path)

    if features.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{feature_path} contains duplicate mergeid-phase rows")
    if labels.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{label_path} contains duplicate mergeid-phase rows")

    labels = labels[[*KEY_COLUMNS, "dem_bin"]].copy()
    labels["dem_bin"] = pd.to_numeric(labels["dem_bin"], errors="coerce")
    invalid = labels["dem_bin"].notna() & ~labels["dem_bin"].isin([0, 1])
    if invalid.any():
        raise ValueError(
            f"{label_path} contains dem_bin values outside 0, 1, and missing"
        )

    merged = features.merge(labels, on=KEY_COLUMNS, how="left", validate="one_to_one")
    if merged["dem_bin"].notna().sum() == 0:
        raise ValueError("No reference labels matched the SHARE feature panel")
    return merged


def make_model() -> XGBClassifier:
    """Return the classifier specification used in the article."""

    return XGBClassifier(
        eval_metric="logloss",
        random_state=42,
    )


def build_training_matrix(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build the dummy-encoded matrix, target, and participant groups."""

    labeled = frame.loc[frame["dem_bin"].notna()].copy()
    x = pd.get_dummies(labeled[XGB_FEATURES], drop_first=True)
    y = labeled["dem_bin"].astype(int)
    groups = labeled["mergeid"].astype("string")

    if y.nunique() != 2:
        raise ValueError("The reference labels must contain both outcome classes")
    if groups.nunique() < 5:
        raise ValueError(
            "At least five labeled participants are required for GroupKFold"
        )
    return x, y, groups


def fit_and_export(
    frame: pd.DataFrame,
    *,
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Fit the classifier and export predictions and diagnostics."""

    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    x, y, groups = build_training_matrix(frame)
    model = make_model()
    model.fit(x, y)

    folds = GroupKFold(n_splits=5)
    scores = cross_val_score(
        make_model(),
        x,
        y,
        cv=folds.split(x, y, groups),
        scoring="f1_macro",
    )
    pd.DataFrame({"fold": np.arange(1, len(scores) + 1), "f1_macro": scores}).to_csv(
        output_dir / "predict_share_cv_scores.csv", index=False
    )
    pd.DataFrame(
        {
            "metric": ["f1_macro_mean", "f1_macro_std"],
            "value": [float(np.mean(scores)), float(np.std(scores))],
        }
    ).to_csv(output_dir / "predict_share_cv_summary.csv", index=False)

    importance = (
        pd.DataFrame({"feature": x.columns, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(output_dir / "predict_share_xgb_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    importance.head(20).iloc[::-1].plot.barh(
        x="feature",
        y="importance",
        legend=False,
        color="black",
        ax=ax,
    )
    ax.set_xlabel("Native XGBoost feature importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(
        output_dir / "predict_share_xgb_top20_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    x_float = x.astype(float)
    explainer = shap.Explainer(model, x_float)
    shap_values = explainer(x_float)
    shap_array = (
        shap_values.values
        if hasattr(shap_values, "values")
        else np.asarray(shap_values)
    )
    shap_importance = (
        pd.DataFrame(
            {
                "feature": x_float.columns,
                "mean_abs_shap": np.abs(shap_array).mean(axis=0),
                "mean_shap": shap_array.mean(axis=0),
                "std_shap": shap_array.std(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_importance.to_csv(
        output_dir / "predict_share_shap_importance.csv",
        index=False,
    )

    sample_size = min(200, shap_array.shape[0])
    shap_sample = pd.DataFrame(
        shap_array[:sample_size],
        columns=x_float.columns,
    )
    shap_sample.insert(0, "index_in_X", np.arange(sample_size))
    shap_sample.to_csv(
        output_dir / "predict_share_shap_values_sample.csv",
        index=False,
    )

    shap.summary_plot(shap_array, x_float, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 8)
    fig.tight_layout()
    fig.savefig(
        output_dir / "predict_share_shap_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    unlabeled = frame.loc[frame["dem_bin"].isna()].copy()
    x_unlabeled = pd.get_dummies(unlabeled[XGB_FEATURES], drop_first=True)
    x_unlabeled = x_unlabeled.reindex(columns=x.columns, fill_value=0)
    unlabeled["predict_dem_bin"] = model.predict(x_unlabeled)

    frame.to_csv(data_dir / "share_merged.csv", index=False)
    unlabeled.to_csv(data_dir / "predictions_share.csv", index=False)

    print(
        "Classifier complete: "
        f"{len(x):,} labeled interviews, "
        f"{len(unlabeled):,} extended interviews, "
        f"macro-F1={scores.mean():.3f}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=DATA_DIR / "share_interview_features.csv",
        help="SHARE-derived interview feature panel without dementia labels.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DATA_DIR / "restricted" / "dementia_reference_labels.csv",
        help="Private reference labels with mergeid, phase, and dem_bin.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_classifier_data(args.features, args.labels)
    fit_and_export(frame)


if __name__ == "__main__":
    main()
