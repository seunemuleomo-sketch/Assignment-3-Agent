"""Feature construction shared by A4 training and future A5 serving."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any, Mapping


FEATURE_COLUMNS = (
    "ZipCode",
    "BldgClass",
    "LotArea",
    "BldgArea",
    "NumFloors",
    "UnitsRes",
    "BuildingAge",
)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _sale_year(sale_date: Any) -> int:
    if isinstance(sale_date, (date, datetime)):
        return sale_date.year
    year = getattr(sale_date, "year", None)
    if year is not None:
        return int(year)
    return int(str(sale_date)[:4])


def build_features(pluto_record: Mapping[str, Any], sale_date: Any) -> dict[str, Any]:
    """Build only the confirmed prediction-time features from a PLUTO lot."""
    year_built = _number(pluto_record.get("yearbuilt"))
    building_age = None
    if year_built is not None and year_built > 0:
        building_age = _sale_year(sale_date) - int(year_built)

    zip_code = pluto_record.get("zipcode")
    building_class = pluto_record.get("bldgclass")
    return {
        "ZipCode": None if zip_code is None else str(zip_code).strip(),
        "BldgClass": (
            None if building_class is None else str(building_class).strip() or None
        ),
        "LotArea": _number(pluto_record.get("lotarea")),
        "BldgArea": _number(pluto_record.get("bldgarea")),
        "NumFloors": _number(pluto_record.get("numfloors")),
        "UnitsRes": _number(pluto_record.get("unitsres")),
        "BuildingAge": building_age,
    }
