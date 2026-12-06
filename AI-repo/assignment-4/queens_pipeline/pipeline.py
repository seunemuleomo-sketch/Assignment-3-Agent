"""Download, clean, join, and label the supported Queens training data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, build_features


SOURCES = {
    "2024_queens.xlsx": (
        "https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/"
        "annualized-sales/2024/2024_queens.xlsx"
    ),
    "2025_queens.xlsx": (
        "https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/"
        "annualized-sales/2025/2025_queens.xlsx"
    ),
    "nyc_pluto_24v2_csv.zip": (
        "https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/"
        "pluto/nyc_pluto_24v2_csv.zip"
    ),
}
SOURCE_SHA256 = {
    "2024_queens.xlsx": "2A4DD2E74B663A5326463A1CAA60B69C8A88164600E2C62F2992121A61A128B4",
    "2025_queens.xlsx": "98FD6174560C1D4F8E8C2AC7CF39F5125CB6F90FFD678BF19C18F28C83FE1164",
    "nyc_pluto_24v2_csv.zip": "10D784EB19EF42D8158B6E5BE2E52EAC493278E92AA92DA9ADA5F2C28B8C959E",
}

SALE_COLUMNS = {
    "borough",
    "block",
    "lot",
    "building_class_category",
    "sale_price",
    "sale_date",
}
KEY_COLUMNS = ["borough_key", "block_key", "lot_key"]
PLUTO_FEATURE_FIELDS = [
    "zipcode",
    "bldgclass",
    "lotarea",
    "bldgarea",
    "numfloors",
    "unitsres",
    "yearbuilt",
]
REFERENCE_COUNTS = {
    "joined_2025": 7908,
    "labelled_2025": 7894,
    "jan_jun_rows": 3750,
    "jan_jun_positive_share_pct": 54.1,
    "jul_dec_rows": 4144,
    "jul_dec_positive_share_pct": 53.1,
}


def _column_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _borough_key(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip().upper()
    if text.endswith(".0"):
        text = text[:-2]
    boroughs = {
        "1": "MN",
        "2": "BX",
        "3": "BK",
        "4": "QN",
        "5": "SI",
        "MANHATTAN": "MN",
        "BRONX": "BX",
        "BROOKLYN": "BK",
        "QUEENS": "QN",
        "STATEN ISLAND": "SI",
    }
    return boroughs.get(text, text)


def _lot_key(value: object, width: int) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        return None
    return str(int(text)).zfill(width)


def _valid_zip(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if re.fullmatch(r"\d{5}", text) and text != "00000":
        return text
    return None


def download_sources(raw_dir: Path) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for filename, url in SOURCES.items():
        destination = raw_dir / filename
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix + ".part")
            request = urllib.request.Request(
                url, headers={"User-Agent": "A4-Queens-Training-Pipeline/1.0"}
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    with temporary.open("wb") as target:
                        while chunk := response.read(1024 * 1024):
                            target.write(chunk)
                if temporary.stat().st_size == 0:
                    raise ValueError(f"Downloaded an empty source file: {url}")
                os.replace(temporary, destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
        paths[filename] = destination
    return paths


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_sources(paths: dict[str, Path]) -> None:
    for filename, path in paths.items():
        actual = _sha256(path)
        expected = SOURCE_SHA256[filename]
        if actual != expected:
            raise ValueError(
                f"Checksum mismatch for {filename}: expected {expected}, got {actual}. "
                "Update the source manifest only after reviewing the data change."
            )


def load_sales_workbook(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, header=6, engine="openpyxl")
    frame.columns = [_column_name(column) for column in frame.columns]
    frame = frame.dropna(how="all").copy()
    missing = SALE_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing sales columns: {sorted(missing)}")
    return frame


def _parse_sale_dates(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(
            values, unit="D", origin="1899-12-30", errors="coerce"
        )
    return pd.to_datetime(values, errors="coerce")


def prepare_sale_events(
    sales_frames: Iterable[pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter eligible records and aggregate each BBL/date into one sale event."""
    frames = list(sales_frames)
    if not frames:
        raise ValueError("At least one sales workbook is required")
    sales = pd.concat(frames, ignore_index=True, sort=False)
    raw_rows = len(sales)
    sales = sales.drop_duplicates().copy()
    exact_duplicates_removed = raw_rows - len(sales)
    missing = SALE_COLUMNS.difference(sales.columns)
    if missing:
        raise ValueError(f"Sales input is missing columns: {sorted(missing)}")

    sales["sale_date"] = _parse_sale_dates(sales["sale_date"])
    sales["sale_price"] = pd.to_numeric(
        sales["sale_price"]
        .astype("string")
        .str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    sales["borough_key"] = sales["borough"].map(_borough_key)
    sales["block_key"] = sales["block"].map(lambda value: _lot_key(value, 5))
    sales["lot_key"] = sales["lot"].map(lambda value: _lot_key(value, 4))
    categories = (
        sales["building_class_category"]
        .astype("string")
        .str.extract(r"^\s*(\d{2})", expand=False)
    )
    sales["category_code"] = categories
    eligible = sales.loc[
        sales["borough_key"].eq("QN")
        & sales["block_key"].notna()
        & sales["lot_key"].notna()
        & sales["category_code"].isin({"01", "02", "03"})
        & sales["sale_price"].ge(10_000)
        & sales["sale_date"].notna()
        & sales["sale_date"].dt.year.isin({2024, 2025})
    ].copy()

    price_rows = eligible.drop_duplicates(
        subset=KEY_COLUMNS + ["sale_date", "sale_price"]
    )
    events = (
        price_rows.groupby(KEY_COLUMNS + ["sale_date"], as_index=False, sort=False)
        .agg(
            sale_price=("sale_price", "sum"),
            distinct_qualifying_prices=("sale_price", "size"),
        )
        .sort_values(["sale_date"] + KEY_COLUMNS, kind="stable")
        .reset_index(drop=True)
    )
    return events, {
        "raw_sales_rows": raw_rows,
        "exact_duplicate_rows_removed": exact_duplicates_removed,
        "eligible_source_rows": len(eligible),
        "eligible_source_rows_by_year": {
            str(year): int(count)
            for year, count in eligible.groupby(
                eligible["sale_date"].dt.year
            ).size().items()
        },
        "distinct_qualifying_price_rows": len(price_rows),
        "sale_events": len(events),
        "sale_events_by_year": {
            str(year): int(count)
            for year, count in events.groupby(events["sale_date"].dt.year).size().items()
        },
    }


def load_pluto_archive(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        members = [
            member
            for member in archive.namelist()
            if Path(member).name.lower() == "pluto_24v2.csv"
        ]
        if len(members) != 1:
            raise ValueError(
                f"Expected one pluto_24v2.csv in {path.name}, found {len(members)}"
            )
        with archive.open(members[0]) as source:
            frame = pd.read_csv(source, dtype="string", low_memory=False)
    frame.columns = [_column_name(column) for column in frame.columns]
    required = set(PLUTO_FEATURE_FIELDS) | {"borough", "block", "lot"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"PLUTO input is missing columns: {sorted(missing)}")
    return frame


def prepare_pluto_lots(pluto: pd.DataFrame) -> pd.DataFrame:
    lots = pluto.copy()
    lots["borough_key"] = lots["borough"].map(_borough_key)
    lots["block_key"] = lots["block"].map(lambda value: _lot_key(value, 5))
    lots["lot_key"] = lots["lot"].map(lambda value: _lot_key(value, 4))
    lots["zipcode"] = lots["zipcode"].map(_valid_zip)
    lots = lots.loc[
        lots["borough_key"].eq("QN")
        & lots["block_key"].notna()
        & lots["lot_key"].notna()
        & lots["zipcode"].notna()
    ].copy()
    duplicates = lots.duplicated(KEY_COLUMNS, keep=False)
    if duplicates.any():
        count = int(duplicates.sum())
        raise ValueError(f"PLUTO has {count} duplicate Queens BBL rows")
    return lots[KEY_COLUMNS + PLUTO_FEATURE_FIELDS]


def join_sales_to_pluto(
    events: pd.DataFrame, pluto: pd.DataFrame
) -> pd.DataFrame:
    lots = prepare_pluto_lots(pluto)
    return events.merge(
        lots,
        on=KEY_COLUMNS,
        how="inner",
        validate="many_to_one",
    )


def label_2025_sales(
    joined_events: pd.DataFrame, min_comparables: int = 20
) -> pd.DataFrame:
    """Label 2025 events from eligible same-ZIP events in the prior 12 months."""
    if min_comparables < 1:
        raise ValueError("min_comparables must be at least one")
    sort_columns = ["zipcode", "sale_date", "sale_price"] + [
        column for column in KEY_COLUMNS if column in joined_events.columns
    ]
    eligible = joined_events.sort_values(
        sort_columns, kind="stable"
    )
    labeled_rows = []
    for _, zip_group in eligible.groupby("zipcode", sort=False):
        dates = zip_group["sale_date"].to_numpy(dtype="datetime64[ns]")
        prices = zip_group["sale_price"].to_numpy(dtype=float)
        targets = zip_group.loc[zip_group["sale_date"].dt.year.eq(2025)]
        for _, target in targets.iterrows():
            target_date = target["sale_date"]
            start_date = target_date - pd.DateOffset(months=12)
            start_index = int(
                np.searchsorted(dates, np.datetime64(start_date), side="left")
            )
            end_index = int(
                np.searchsorted(dates, np.datetime64(target_date), side="left")
            )
            comparable_prices = prices[start_index:end_index]
            if len(comparable_prices) < min_comparables:
                continue
            median = float(np.median(comparable_prices))
            labeled_rows.append(
                {
                    **target.to_dict(),
                    "n_comparables": int(len(comparable_prices)),
                    "comparison_median": median,
                    "label": int(float(target["sale_price"]) > median),
                }
            )
    if not labeled_rows:
        return pd.DataFrame(
            columns=list(joined_events.columns)
            + ["n_comparables", "comparison_median", "label"]
        )
    labeled = pd.DataFrame(labeled_rows).reset_index(drop=True)
    labeled["sale_date"] = pd.to_datetime(labeled["sale_date"], errors="raise")
    return labeled


def _add_features(labeled: pd.DataFrame) -> pd.DataFrame:
    features = [
        build_features(row, row["sale_date"])
        for _, row in labeled.iterrows()
    ]
    result = labeled.copy()
    for column in FEATURE_COLUMNS:
        result[column] = [feature[column] for feature in features]
    return result


def _data_checks(joined: pd.DataFrame, labeled: pd.DataFrame) -> dict[str, object]:
    joined_2025 = joined.loc[joined["sale_date"].dt.year.eq(2025)]
    labeled = labeled.copy()
    labeled["sale_date"] = pd.to_datetime(labeled["sale_date"], errors="raise")
    labeled["sale_month"] = labeled["sale_date"].dt.month
    jan_jun = labeled.loc[labeled["sale_month"].between(1, 6)]
    jul_dec = labeled.loc[labeled["sale_month"].between(7, 12)]

    def split_summary(rows: pd.DataFrame) -> dict[str, object]:
        count = len(rows)
        share = float(rows["label"].mean() * 100) if count else None
        return {
            "sale_events": count,
            "distinct_qualifying_prices_represented": int(
                rows["distinct_qualifying_prices"].sum()
            ),
            "positive_share_pct": None if share is None else round(share, 1),
        }

    actual = {
        "joined_2025_sale_events": int(len(joined_2025)),
        "joined_2025_distinct_qualifying_prices_represented": int(
            joined_2025["distinct_qualifying_prices"].sum()
        ),
        "labelled_2025_sale_events": int(len(labeled)),
        "labelled_2025_distinct_qualifying_prices_represented": int(
            labeled["distinct_qualifying_prices"].sum()
        ),
        "jan_jun": split_summary(jan_jun),
        "jul_dec": split_summary(jul_dec),
    }
    reference_comparison = {
        "joined_2025_source_rows": {
            "actual": actual["joined_2025_distinct_qualifying_prices_represented"],
            "expected": REFERENCE_COUNTS["joined_2025"],
            "delta": actual["joined_2025_distinct_qualifying_prices_represented"]
            - REFERENCE_COUNTS["joined_2025"],
            "sale_events_after_confirmed_aggregation": actual["joined_2025_sale_events"],
        },
        "labelled_2025_source_rows_represented": {
            "actual": actual[
                "labelled_2025_distinct_qualifying_prices_represented"
            ],
            "expected": REFERENCE_COUNTS["labelled_2025"],
            "delta": actual[
                "labelled_2025_distinct_qualifying_prices_represented"
            ]
            - REFERENCE_COUNTS["labelled_2025"],
            "sale_events_after_confirmed_aggregation": actual[
                "labelled_2025_sale_events"
            ],
        },
        "jan_jun_source_rows_represented": {
            "actual": actual["jan_jun"]["distinct_qualifying_prices_represented"],
            "expected": REFERENCE_COUNTS["jan_jun_rows"],
            "delta": actual["jan_jun"]["distinct_qualifying_prices_represented"]
            - REFERENCE_COUNTS["jan_jun_rows"],
            "sale_events_after_confirmed_aggregation": actual["jan_jun"][
                "sale_events"
            ],
            "event_positive_share_pct": actual["jan_jun"]["positive_share_pct"],
            "reference_positive_share_pct": REFERENCE_COUNTS[
                "jan_jun_positive_share_pct"
            ],
        },
        "jul_dec_source_rows_represented": {
            "actual": actual["jul_dec"]["distinct_qualifying_prices_represented"],
            "expected": REFERENCE_COUNTS["jul_dec_rows"],
            "delta": actual["jul_dec"]["distinct_qualifying_prices_represented"]
            - REFERENCE_COUNTS["jul_dec_rows"],
            "sale_events_after_confirmed_aggregation": actual["jul_dec"][
                "sale_events"
            ],
            "event_positive_share_pct": actual["jul_dec"]["positive_share_pct"],
            "reference_positive_share_pct": REFERENCE_COUNTS[
                "jul_dec_positive_share_pct"
            ],
        },
    }
    return {
        "actual": actual,
        "reference": REFERENCE_COUNTS,
        "reference_comparison": reference_comparison,
    }


def run_pipeline(
    raw_dir: Path,
    output_path: Path,
    download_missing: bool = True,
) -> dict[str, object]:
    if download_missing:
        paths = download_sources(raw_dir)
    else:
        paths = {name: raw_dir / name for name in SOURCES}
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Required source files are missing: {missing}")
    verify_sources(paths)

    source_frames = [
        load_sales_workbook(paths["2024_queens.xlsx"]),
        load_sales_workbook(paths["2025_queens.xlsx"]),
    ]
    events, sales_counts = prepare_sale_events(source_frames)
    pluto = load_pluto_archive(paths["nyc_pluto_24v2_csv.zip"])
    joined = join_sales_to_pluto(events, pluto)
    labeled = label_2025_sales(joined)
    labeled = _add_features(labeled)
    checks = _data_checks(joined, labeled)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    report = {
        "sources": {name: SOURCES[name] for name in paths},
        "source_sha256": SOURCE_SHA256,
        "sales_processing": sales_counts,
        "joined_events": len(joined),
        "unmatched_or_invalid_zip_events": len(events) - len(joined),
        "checks": checks,
        "output": str(output_path),
    }
    report_path = output_path.with_suffix(".checks.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the labeled Queens 2025 sales table from official inputs."
    )
    default_data = Path(__file__).resolve().parents[1] / "data"
    parser.add_argument("--raw-dir", type=Path, default=default_data / "raw")
    parser.add_argument(
        "--output",
        type=Path,
        default=default_data / "processed" / "queens_2025_labeled.csv",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail if any official raw input file is missing instead of downloading it.",
    )
    args = parser.parse_args()
    report = run_pipeline(args.raw_dir, args.output, not args.no_download)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
