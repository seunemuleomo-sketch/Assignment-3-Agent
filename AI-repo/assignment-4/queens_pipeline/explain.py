"""SHAP summary for the selected A4 model using development rows only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .experiments import _load_labeled_data, _write_json


def _source_feature(encoded_name: str) -> str:
    if "ZipCode" in encoded_name:
        return "ZipCode"
    if "BldgClass" in encoded_name:
        return "BldgClass"
    return encoded_name.rsplit("__", 1)[-1]


def summarize_shap_values(
    feature_names: list[str], values: np.ndarray
) -> dict[str, Any]:
    encoded = []
    grouped: dict[str, dict[str, float]] = {}
    for index, name in enumerate(feature_names):
        mean_abs = float(np.mean(np.abs(values[:, index])))
        mean_signed = float(np.mean(values[:, index]))
        encoded.append(
            {
                "feature": name,
                "mean_absolute_shap": mean_abs,
                "mean_signed_shap": mean_signed,
            }
        )
        source = _source_feature(name)
        source_summary = grouped.setdefault(
            source, {"mean_absolute_shap": 0.0, "mean_signed_shap": 0.0}
        )
        source_summary["mean_absolute_shap"] += mean_abs
        source_summary["mean_signed_shap"] += mean_signed
    return {
        "top_encoded_features": sorted(
            encoded, key=lambda row: row["mean_absolute_shap"], reverse=True
        )[:20],
        "source_feature_importance": sorted(
            [
                {"feature": feature, **summary}
                for feature, summary in grouped.items()
            ],
            key=lambda row: row["mean_absolute_shap"],
            reverse=True,
        ),
    }


def explain_selected_model(
    data_path: Path,
    model_path: Path,
    output_path: Path,
    background_rows: int = 100,
    explained_rows: int = 500,
) -> dict[str, Any]:
    data, X, _ = _load_labeled_data(data_path)
    development_mask = data["sale_date"].dt.month.between(1, 6)
    X_development = X.loc[development_mask].reset_index(drop=True)
    model = joblib.load(model_path)
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]

    background = X_development.sample(
        n=min(background_rows, len(X_development)), random_state=42
    )
    sample = X_development.sample(
        n=min(explained_rows, len(X_development)), random_state=43
    )
    background_matrix = preprocessor.transform(background)
    sample_matrix = preprocessor.transform(sample)
    if sparse.issparse(background_matrix):
        background_matrix = background_matrix.toarray()
    if sparse.issparse(sample_matrix):
        sample_matrix = sample_matrix.toarray()

    import shap

    if isinstance(estimator, RandomForestClassifier):
        explainer = shap.TreeExplainer(
            estimator,
            data=background_matrix,
            feature_perturbation="interventional",
            model_output="probability",
        )
        method = "TreeExplainer"
    elif isinstance(estimator, LogisticRegression):
        explainer = shap.LinearExplainer(estimator, background_matrix)
        method = "LinearExplainer"
    else:
        raise TypeError(
            f"SHAP explainer is not configured for {type(estimator).__name__}"
        )

    explanation = explainer(sample_matrix)
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[:, :, 1]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}")
    feature_names = list(preprocessor.get_feature_names_out())
    if values.shape[1] != len(feature_names):
        raise ValueError("SHAP output columns do not match transformed feature names")

    result = {
        "method": method,
        "class_explained": 1,
        "rows_explained": int(len(sample)),
        "background_rows": int(len(background)),
        **summarize_shap_values(feature_names, values),
    }
    _write_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute SHAP summaries for the A4-selected model on development rows."
    )
    a4_dir = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--data",
        type=Path,
        default=a4_dir / "data" / "processed" / "queens_2025_labeled.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=a4_dir / "artifacts" / "selected_model.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=a4_dir / "artifacts" / "shap_importance.json",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            explain_selected_model(args.data, args.model, args.output),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
