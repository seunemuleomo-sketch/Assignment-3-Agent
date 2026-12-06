"""Chronological model comparisons and one final holdout evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

from .features import FEATURE_COLUMNS, build_features
from .pipeline import PLUTO_FEATURE_FIELDS


CATEGORICAL_FEATURES = ["ZipCode", "BldgClass"]
NUMERIC_FEATURES = [
    "LotArea",
    "BldgArea",
    "NumFloors",
    "UnitsRes",
    "BuildingAge",
]
RAW_PLUTO_EXAMPLE_FIELDS = PLUTO_FEATURE_FIELDS
RANDOM_STATE = 42


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def load_experiment_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"name", "family", "role", "expectation", "parameters"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"{path.name} is missing config keys: {sorted(missing)}")
    if config["family"] not in {
        "dummy_prior",
        "logistic_regression",
        "random_forest",
    }:
        raise ValueError(f"Unsupported model family in {path.name}")
    if config["role"] not in {"benchmark", "comparison"}:
        raise ValueError(f"Unsupported experiment role in {path.name}")
    return config


def monthly_expanding_splits(
    development: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Train through each prior month, validating on the next month Feb–Jun."""
    months = pd.to_datetime(development["sale_date"]).dt.month.to_numpy()
    splits = []
    for validation_month in range(2, 7):
        train_indices = np.flatnonzero(months < validation_month)
        validation_indices = np.flatnonzero(months == validation_month)
        if len(train_indices) and len(validation_indices):
            splits.append((train_indices, validation_indices, validation_month))
    if not splits:
        raise ValueError("Development data must contain January–June 2025 rows")
    return splits


def _date_grouped_time_splits(
    sale_dates: pd.Series, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    days = pd.to_datetime(sale_dates).dt.normalize().to_numpy()
    unique_days, group_codes = np.unique(days, return_inverse=True)
    if len(unique_days) <= n_splits:
        raise ValueError(
            f"Need more than {n_splits} distinct training dates for inner CV"
        )
    splits = []
    for train_day_indices, validation_day_indices in TimeSeriesSplit(
        n_splits=n_splits
    ).split(unique_days):
        train_indices = np.flatnonzero(np.isin(group_codes, train_day_indices))
        validation_indices = np.flatnonzero(
            np.isin(group_codes, validation_day_indices)
        )
        splits.append((train_indices, validation_indices))
    return splits


def _make_preprocessor(family: str, log1p_lot_area: bool) -> ColumnTransformer:
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = [
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ]
    if family == "logistic_regression":
        lot_area_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if log1p_lot_area:
            lot_area_steps.append(
                (
                    "log1p",
                    FunctionTransformer(
                        np.log1p, feature_names_out="one-to-one"
                    ),
                )
            )
        lot_area_steps.append(("scale", StandardScaler()))
        other_numeric = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.extend(
            [
                ("lot_area", Pipeline(lot_area_steps), ["LotArea"]),
                (
                    "other_numeric",
                    other_numeric,
                    [column for column in NUMERIC_FEATURES if column != "LotArea"],
                ),
            ]
        )
    else:
        transformers.append(
            (
                "numeric",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def _make_estimator(config: dict[str, Any]) -> Any:
    family = config["family"]
    if family == "dummy_prior":
        return DummyClassifier(strategy="prior")
    parameters = dict(config.get("parameters", {}))
    if family == "logistic_regression":
        parameters.setdefault("max_iter", 1000)
        model = LogisticRegression(**parameters)
    else:
        parameters.setdefault("random_state", RANDOM_STATE)
        model = RandomForestClassifier(**parameters)
    preprocessor = _make_preprocessor(
        family, bool(config.get("log1p_lot_area", False))
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def _fit_for_fold(
    config: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_dates: pd.Series,
) -> tuple[Any, dict[str, Any] | None]:
    estimator = _make_estimator(config)
    search_config = config.get("search")
    if not search_config:
        return estimator.fit(X_train, y_train), None
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=search_config["param_distributions"],
        n_iter=search_config["n_iter"],
        scoring="neg_brier_score",
        cv=_date_grouped_time_splits(train_dates, search_config["cv_splits"]),
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, {
        "parameters": search.best_params_,
        "inner_cv_brier_score": float(-search.best_score_),
    }


def _prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURE_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Labeled dataset is missing features: {sorted(missing)}")
    X = data.loc[:, FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].map(
            lambda value: np.nan if pd.isna(value) else str(value).strip()
        )
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    return X


def _load_labeled_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    data = pd.read_csv(path, parse_dates=["sale_date"])
    data["sale_date"] = pd.to_datetime(data["sale_date"], errors="raise")
    if not data["sale_date"].dt.year.eq(2025).all():
        raise ValueError("Experiment input must contain only labeled 2025 events")
    if not data["label"].isin({0, 1}).all():
        raise ValueError("Experiment input must contain binary 0/1 labels")
    data = data.sort_values("sale_date", kind="stable").reset_index(drop=True)
    X = _prepare_features(data)
    y = data["label"].astype(int)
    return data, X, y


def _run_cross_validation(
    config: dict[str, Any],
    development: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    fold_results = []
    for fold_number, (train_indices, validation_indices, validation_month) in enumerate(
        monthly_expanding_splits(development), start=1
    ):
        X_train = X.iloc[train_indices]
        X_validation = X.iloc[validation_indices]
        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]
        train_dates = development.iloc[train_indices]["sale_date"]
        model, tuning = _fit_for_fold(config, X_train, y_train, train_dates)
        probabilities = model.predict_proba(X_validation)[:, 1]
        fold_results.append(
            {
                "fold": fold_number,
                "validation_month": validation_month,
                "training_rows": int(len(train_indices)),
                "validation_rows": int(len(validation_indices)),
                "training_positive_share_pct": round(float(y_train.mean() * 100), 1),
                "validation_positive_share_pct": round(
                    float(y_validation.mean() * 100), 1
                ),
                "brier_score": float(
                    brier_score_loss(y_validation, probabilities)
                ),
                "tuning": tuning,
            }
        )
    scores = [fold["brier_score"] for fold in fold_results]
    return {
        "folds": fold_results,
        "mean_cv_brier_score": float(np.mean(scores)),
        "std_cv_brier_score": float(np.std(scores, ddof=0)),
    }


def _psi(reference: pd.Series, comparison: pd.Series) -> dict[str, Any]:
    reference = pd.to_numeric(reference, errors="coerce")
    comparison = pd.to_numeric(comparison, errors="coerce")
    reference_nonmissing = reference.dropna().to_numpy(dtype=float)
    comparison_nonmissing = comparison.dropna().to_numpy(dtype=float)
    if not len(reference_nonmissing) or not len(comparison_nonmissing):
        return {
            "psi": None,
            "reference_missing_pct": float(reference.isna().mean() * 100),
            "comparison_missing_pct": float(comparison.isna().mean() * 100),
        }
    quantiles = np.unique(np.quantile(reference_nonmissing, np.linspace(0, 1, 11)))
    edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
    reference_counts = np.histogram(reference_nonmissing, bins=edges)[0].astype(float)
    comparison_counts = np.histogram(comparison_nonmissing, bins=edges)[0].astype(float)
    reference_share = (reference_counts + 1e-6) / (
        reference_counts.sum() + 1e-6 * len(reference_counts)
    )
    comparison_share = (comparison_counts + 1e-6) / (
        comparison_counts.sum() + 1e-6 * len(comparison_counts)
    )
    psi = np.sum(
        (comparison_share - reference_share)
        * np.log(comparison_share / reference_share)
    )
    return {
        "psi": float(psi),
        "reference_missing_pct": round(float(reference.isna().mean() * 100), 2),
        "comparison_missing_pct": round(float(comparison.isna().mean() * 100), 2),
    }


def _final_fit(
    config: dict[str, Any],
    development: pd.DataFrame,
    X_development: pd.DataFrame,
    y_development: pd.Series,
) -> tuple[Any, dict[str, Any] | None]:
    return _fit_for_fold(
        config, X_development, y_development, development["sale_date"]
    )


def run_experiments(
    data_path: Path,
    config_dir: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    data, X, y = _load_labeled_data(data_path)
    development_mask = data["sale_date"].dt.month.between(1, 6)
    holdout_mask = data["sale_date"].dt.month.between(7, 12)
    development = data.loc[development_mask].reset_index(drop=True)
    holdout = data.loc[holdout_mask].reset_index(drop=True)
    X_development = X.loc[development_mask].reset_index(drop=True)
    X_holdout = X.loc[holdout_mask].reset_index(drop=True)
    y_development = y.loc[development_mask].reset_index(drop=True)
    y_holdout = y.loc[holdout_mask].reset_index(drop=True)
    if development.empty or holdout.empty:
        raise ValueError("Both January–June development and July–December holdout are required")

    config_paths = sorted(
        path
        for path in config_dir.glob("*.json")
        if not path.name.endswith(".results.json")
    )
    configs = [load_experiment_config(path) for path in config_paths]
    if not configs or configs[0]["role"] != "benchmark":
        raise ValueError("The first experiment config must be the prior baseline")
    benchmark_count = sum(config["role"] == "benchmark" for config in configs)
    if benchmark_count != 1:
        raise ValueError("Exactly one benchmark config is required")
    comparisons = [config for config in configs if config["role"] == "comparison"]
    if not 3 <= len(comparisons) <= 5:
        raise ValueError("Assignment 4 requires 3 to 5 comparisons after the benchmark")

    results = []
    for path, config in zip(config_paths, configs):
        cross_validation = _run_cross_validation(
            config, development, X_development, y_development
        )
        result = {
            "config": config,
            "config_file": path.name,
            **cross_validation,
        }
        result_path = path.with_name(path.stem + ".results.json")
        _write_json(result_path, result)
        results.append(result)

    candidates = [
        result
        for result in results
        if result["config"]["role"] == "comparison"
    ]
    selected = min(candidates, key=lambda result: result["mean_cv_brier_score"])
    selected_config = selected["config"]
    final_model, final_tuning = _final_fit(
        selected_config, development, X_development, y_development
    )
    holdout_probabilities = final_model.predict_proba(X_holdout)[:, 1]
    holdout_brier = float(brier_score_loss(y_holdout, holdout_probabilities))

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "selected_model.joblib"
    joblib.dump(final_model, model_path)
    metadata = {
        "model_version": "a4-1.0.0",
        "selected_config": selected_config["name"],
        "training_date_range": {
            "start": development["sale_date"].min().strftime("%Y-%m-%d"),
            "end": development["sale_date"].max().strftime("%Y-%m-%d"),
        },
        "pluto_version": "24v2",
        "feature_list": list(FEATURE_COLUMNS),
        "decision_threshold": None,
        "primary_metric": "Brier score",
        "mean_cv_brier_score": selected["mean_cv_brier_score"],
        "final_holdout_brier_score": holdout_brier,
    }
    _write_json(artifact_dir / "metadata.json", metadata)

    example_row = development.iloc[0]
    raw_pluto_record = {
        field: example_row[field] for field in RAW_PLUTO_EXAMPLE_FIELDS
    }
    example_feature_values = build_features(
        raw_pluto_record, example_row["sale_date"]
    )
    example_model_features = _prepare_features(
        pd.DataFrame([example_feature_values])
    )
    example_probabilities = final_model.predict_proba(example_model_features)[0]
    example = {
        "sale_date": example_row["sale_date"],
        "raw_pluto_record": raw_pluto_record,
        "features": example_feature_values,
        "prediction": {
            "probability_above_median": float(example_probabilities[1]),
            "predicted_class_at_0_5": int(example_probabilities[1] >= 0.5),
        },
    }
    _write_json(artifact_dir / "example_prediction.json", example)

    drift = {
        feature: _psi(
            X_development[feature],
            X_holdout[feature],
        )
        for feature in ["LotArea", "BldgArea", "BuildingAge"]
    }
    final_result = {
        "selected_config": selected_config["name"],
        "selection_metric": "mean monthly expanding-window development Brier score",
        "selection_brier_score": selected["mean_cv_brier_score"],
        "final_tuning": final_tuning,
        "holdout": {
            "period": "2025-07 through 2025-12",
            "rows": int(len(holdout)),
            "positive_share_pct": round(float(y_holdout.mean() * 100), 1),
            "brier_score": holdout_brier,
        },
        "feature_drift_psi": drift,
        "model_artifact": str(model_path),
        "metadata_artifact": str(artifact_dir / "metadata.json"),
        "example_artifact": str(artifact_dir / "example_prediction.json"),
    }
    final_path = config_dir.parent / "final_holdout.results.json"
    _write_json(final_path, final_result)
    return {"runs": results, "final": final_result}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run A4 model comparisons and one selected-model holdout evaluation."
    )
    a4_dir = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--data",
        type=Path,
        default=a4_dir / "data" / "processed" / "queens_2025_labeled.csv",
    )
    parser.add_argument(
        "--configs",
        type=Path,
        default=a4_dir / "experiments" / "configs",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=a4_dir / "artifacts",
    )
    args = parser.parse_args()
    report = run_experiments(args.data, args.configs, args.artifacts)
    print(json.dumps(report, indent=2, default=_json_default, allow_nan=False))


if __name__ == "__main__":
    main()
