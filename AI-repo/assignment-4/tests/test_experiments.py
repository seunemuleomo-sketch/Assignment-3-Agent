import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from queens_pipeline.explain import summarize_shap_values
from queens_pipeline.experiments import (
    _date_grouped_time_splits,
    _prepare_features,
    load_experiment_config,
    monthly_expanding_splits,
)
from queens_pipeline.features import FEATURE_COLUMNS, build_features


class TestQueensExperiments(unittest.TestCase):
    def test_shap_summary_groups_one_hot_features_by_source_column(self):
        summary = summarize_shap_values(
            [
                "categorical__ZipCode_11434",
                "categorical__ZipCode_11372",
                "lot_area__LotArea",
            ],
            np.asarray([[0.2, -0.1, 0.3], [0.0, -0.2, -0.1]]),
        )

        self.assertEqual(
            summary["source_feature_importance"][0]["feature"], "ZipCode"
        )
        self.assertEqual(
            summary["source_feature_importance"][1]["feature"], "LotArea"
        )
        self.assertAlmostEqual(
            summary["source_feature_importance"][0]["mean_absolute_shap"], 0.25
        )

    def test_monthly_splits_expand_chronologically_without_holdout_months(self):
        development = pd.DataFrame(
            {
                "sale_date": [
                    pd.Timestamp(year=2025, month=month, day=day)
                    for month in range(1, 7)
                    for day in (1, 15)
                ]
            }
        )

        splits = monthly_expanding_splits(development)

        self.assertEqual([split[2] for split in splits], [2, 3, 4, 5, 6])
        for train_indices, validation_indices, validation_month in splits:
            train_months = development.iloc[train_indices]["sale_date"].dt.month
            validation_months = development.iloc[validation_indices][
                "sale_date"
            ].dt.month
            self.assertLess(train_months.max(), validation_month)
            self.assertTrue(validation_months.eq(validation_month).all())

    def test_inner_time_splits_keep_each_sale_date_in_one_side(self):
        dates = pd.Series(
            [
                pd.Timestamp("2025-01-01"),
                pd.Timestamp("2025-01-01"),
                pd.Timestamp("2025-01-02"),
                pd.Timestamp("2025-01-02"),
                pd.Timestamp("2025-01-03"),
                pd.Timestamp("2025-01-03"),
                pd.Timestamp("2025-01-04"),
                pd.Timestamp("2025-01-04"),
            ]
        )

        for train_indices, validation_indices in _date_grouped_time_splits(
            dates, n_splits=2
        ):
            train_dates = dates.iloc[train_indices]
            validation_dates = dates.iloc[validation_indices]
            self.assertLess(train_dates.max(), validation_dates.min())
            self.assertTrue(
                set(train_dates).isdisjoint(set(validation_dates))
            )

    def test_features_use_only_confirmed_prediction_time_columns(self):
        data = pd.DataFrame(
            [
                {
                    "ZipCode": "11434",
                    "BldgClass": "A1",
                    "LotArea": 1800,
                    "BldgArea": 1200,
                    "NumFloors": 2,
                    "UnitsRes": 1,
                    "BuildingAge": 80,
                    "sale_price": 500_000,
                    "label": 1,
                }
            ]
        )

        features = _prepare_features(data)

        self.assertEqual(list(features.columns), list(FEATURE_COLUMNS))
        self.assertNotIn("sale_price", features.columns)
        self.assertNotIn("label", features.columns)
        self.assertEqual(features.iloc[0]["ZipCode"], "11434")
        self.assertEqual(features.iloc[0]["LotArea"], 1800)
        self.assertEqual(
            features.iloc[0].to_dict(),
            build_features(
                {
                    "zipcode": "11434",
                    "bldgclass": "A1",
                    "lotarea": 1800,
                    "bldgarea": 1200,
                    "numfloors": 2,
                    "unitsres": 1,
                    "yearbuilt": 1945,
                },
                "2025-01-01",
            ),
        )

    def test_each_config_records_expectation_and_comparison_count(self):
        config_dir = Path(__file__).parents[1] / "experiments" / "configs"
        configs = [
            load_experiment_config(path)
            for path in sorted(config_dir.glob("*.json"))
            if not path.name.endswith(".results.json")
        ]
        comparisons = [config for config in configs if config["role"] == "comparison"]

        self.assertEqual(configs[0]["family"], "dummy_prior")
        self.assertEqual(len(comparisons), 4)
        self.assertTrue(all(config["expectation"] for config in configs))
        self.assertEqual(
            {config["family"] for config in comparisons},
            {"logistic_regression", "random_forest"},
        )
