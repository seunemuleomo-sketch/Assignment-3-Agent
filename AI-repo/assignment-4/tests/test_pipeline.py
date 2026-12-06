import unittest
from datetime import datetime

import pandas as pd

from queens_pipeline.features import build_features
from queens_pipeline.pipeline import (
    join_sales_to_pluto,
    label_2025_sales,
    prepare_sale_events,
)


class TestQueensPipeline(unittest.TestCase):
    def test_sale_event_eligibility_deduplication_and_price_aggregation(self):
        rows = [
            {
                "borough": 4.0,
                "block": "949",
                "lot": "22",
                "building_class_category": "01 ONE FAMILY DWELLINGS",
                "sale_price": 10_000,
                "sale_date": "2024-01-01",
            },
            {
                "borough": 4.0,
                "block": "949",
                "lot": "22",
                "building_class_category": "01 ONE FAMILY DWELLINGS",
                "sale_price": 10_000,
                "sale_date": "2024-01-01",
            },
            {
                "borough": 4.0,
                "block": "949",
                "lot": "22",
                "building_class_category": "02 TWO FAMILY DWELLINGS",
                "sale_price": 15_000,
                "sale_date": "2024-01-01",
            },
            {
                "borough": 4.0,
                "block": "949",
                "lot": "23",
                "building_class_category": "04 TAX CLASS 1 CONDOS",
                "sale_price": 25_000,
                "sale_date": "2024-02-01",
            },
            {
                "borough": 4.0,
                "block": "949",
                "lot": "24",
                "building_class_category": "03 THREE FAMILY DWELLINGS",
                "sale_price": 9_999,
                "sale_date": "2024-02-01",
            },
        ]

        events, counts = prepare_sale_events([pd.DataFrame(rows)])

        self.assertEqual(counts["exact_duplicate_rows_removed"], 1)
        self.assertEqual(len(events), 1)
        self.assertEqual(events.iloc[0]["sale_price"], 25_000)
        self.assertEqual(events.iloc[0]["distinct_qualifying_prices"], 2)
        self.assertEqual(events.iloc[0]["block_key"], "00949")
        self.assertEqual(events.iloc[0]["lot_key"], "0022")

    def test_join_requires_valid_five_digit_zip_and_matches_queens_bbl(self):
        events = pd.DataFrame(
            [
                {
                    "borough_key": "QN",
                    "block_key": "00949",
                    "lot_key": "0022",
                    "sale_date": pd.Timestamp("2025-01-02"),
                    "sale_price": 100_000,
                },
                {
                    "borough_key": "QN",
                    "block_key": "00949",
                    "lot_key": "0023",
                    "sale_date": pd.Timestamp("2025-01-03"),
                    "sale_price": 100_000,
                },
            ]
        )
        pluto = pd.DataFrame(
            [
                {
                    "borough": "QN",
                    "block": "949",
                    "lot": "22",
                    "zipcode": "11434",
                    "bldgclass": "A1",
                    "lotarea": "1800",
                    "bldgarea": "1200",
                    "numfloors": "2",
                    "unitsres": "1",
                    "yearbuilt": "1945",
                },
                {
                    "borough": "QN",
                    "block": "949",
                    "lot": "23",
                    "zipcode": "1234",
                    "bldgclass": "A1",
                    "lotarea": "1800",
                    "bldgarea": "1200",
                    "numfloors": "2",
                    "unitsres": "1",
                    "yearbuilt": "1945",
                },
            ]
        )

        joined = join_sales_to_pluto(events, pluto)

        self.assertEqual(len(joined), 1)
        self.assertEqual(joined.iloc[0]["zipcode"], "11434")

    def test_label_window_is_inclusive_at_start_and_excludes_same_date(self):
        rows = []
        comparison_dates = [datetime(2024, 1, 31)] + [
            datetime(2024, 2, 1 + offset) for offset in range(18)
        ] + [datetime(2025, 1, 30)]
        for index, sale_date in enumerate(comparison_dates, start=1):
            rows.append(
                {
                    "zipcode": "11372",
                    "sale_date": pd.Timestamp(sale_date),
                    "sale_price": index,
                }
            )
        rows.extend(
            [
                {
                    "zipcode": "11372",
                    "sale_date": pd.Timestamp("2024-01-30"),
                    "sale_price": 999_999,
                },
                {
                    "zipcode": "11372",
                    "sale_date": pd.Timestamp("2025-01-31"),
                    "sale_price": 999_999,
                },
                {
                    "zipcode": "11372",
                    "sale_date": pd.Timestamp("2025-01-31"),
                    "sale_price": 20,
                },
                {
                    "zipcode": "11372",
                    "sale_date": pd.Timestamp("2025-02-01"),
                    "sale_price": 10,
                },
            ]
        )

        labeled = label_2025_sales(pd.DataFrame(rows))
        same_day = labeled.loc[
            labeled["sale_date"].eq(pd.Timestamp("2025-01-31"))
        ]
        target = same_day.loc[same_day["sale_price"].eq(20)]

        self.assertEqual(len(target), 1)
        self.assertEqual(target.iloc[0]["n_comparables"], 20)
        self.assertEqual(target.iloc[0]["label"], 1)
        self.assertEqual(target.iloc[0]["comparison_median"], 10.5)
        self.assertEqual(len(same_day), 2)
        self.assertTrue(same_day["n_comparables"].eq(20).all())

    def test_label_is_zero_when_sale_price_equals_comparison_median(self):
        rows = [
            {
                "zipcode": "11434",
                "sale_date": pd.Timestamp("2024-01-01")
                + pd.Timedelta(days=offset),
                "sale_price": offset + 1,
            }
            for offset in range(21)
        ]
        rows.append(
            {
                "zipcode": "11434",
                "sale_date": pd.Timestamp("2025-01-01"),
                "sale_price": 11,
            }
        )

        labeled = label_2025_sales(pd.DataFrame(rows))

        self.assertEqual(len(labeled), 1)
        self.assertEqual(labeled.iloc[0]["n_comparables"], 21)
        self.assertEqual(labeled.iloc[0]["comparison_median"], 11)
        self.assertEqual(labeled.iloc[0]["label"], 0)

    def test_build_features_uses_prediction_date_and_missing_year_built(self):
        lot = {
            "zipcode": "11434",
            "bldgclass": "A1",
            "lotarea": "1800",
            "bldgarea": "1200",
            "numfloors": "2",
            "unitsres": "1",
            "yearbuilt": "1945",
        }
        missing_year_lot = {**lot, "yearbuilt": "0"}

        features = build_features(lot, pd.Timestamp("2025-01-01"))
        missing_features = build_features(
            missing_year_lot, pd.Timestamp("2025-01-01")
        )

        self.assertEqual(features["BuildingAge"], 80)
        self.assertEqual(features["LotArea"], 1800)
        self.assertEqual(features["BldgClass"], "A1")
        self.assertIsNone(missing_features["BuildingAge"])
