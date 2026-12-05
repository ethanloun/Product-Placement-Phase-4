"""Loading, cleaning, feature engineering, and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CLASS_NAMES = ["low", "medium", "high"]
GROUP_COLUMNS = ["store_id", "product_id"]
LAG_COLUMNS = [
    "demand",
    "units_sold",
    "inventory_level",
    "units_ordered",
    "price",
    "discount",
    "competitor_pricing",
]


@dataclass
class PreparedData:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    class_cutoffs: tuple[float, float]


def _normalise_name(name: object) -> str:
    return "".join(ch.lower() for ch in str(name).strip() if ch.isalnum())


COLUMN_ALIASES = {
    "date": "date",
    "store": "store_id",
    "storeid": "store_id",
    "product": "product_id",
    "productid": "product_id",
    "category": "category",
    "region": "region",
    "inventory": "inventory_level",
    "inventorylevel": "inventory_level",
    "unitssold": "units_sold",
    "unitsordered": "units_ordered",
    "price": "price",
    "revenue": "revenue",
    "discount": "discount",
    "weather": "weather",
    "weathercondition": "weather",
    "promotion": "promotion",
    "holidaypromotion": "promotion",
    "competitorpricing": "competitor_pricing",
    "seasonality": "seasonality",
    "season": "seasonality",
    "epidemic": "epidemic",
    "demand": "demand",
    "demandforecast": "demand_forecast",
}


def standardise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common versions of the Kaggle column names to one schema."""
    renamed = {}
    for column in frame.columns:
        key = _normalise_name(column)
        renamed[column] = COLUMN_ALIASES.get(key, str(column).strip().lower())
    output = frame.rename(columns=renamed).copy()
    if output.columns.duplicated().any():
        output = output.loc[:, ~output.columns.duplicated()]
    return output


def load_retail_data(path: str | Path) -> pd.DataFrame:
    """Load and clean the Retail Store Inventory and Demand Forecasting CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Retail CSV not found at {path}. Download the Phase 3 dataset first; "
            "see data/README.md."
        )

    frame = standardise_columns(pd.read_csv(path))
    required = {"date", "store_id", "product_id", "demand"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date", "store_id", "product_id", "demand"])
    frame["store_id"] = frame["store_id"].astype(str)
    frame["product_id"] = frame["product_id"].astype(str)

    numeric_columns = [
        "inventory_level",
        "units_sold",
        "units_ordered",
        "price",
        "revenue",
        "discount",
        "competitor_pricing",
        "demand",
        "demand_forecast",
    ]
    for column in numeric_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in [
        "category",
        "region",
        "weather",
        "promotion",
        "seasonality",
        "epidemic",
    ]:
        if column in frame.columns:
            frame[column] = frame[column].astype("string").fillna("unknown").str.strip().str.lower()

    # Invalid negative values are removed rather than silently changing the source data.
    for column in ["inventory_level", "units_sold", "units_ordered", "price", "demand"]:
        if column in frame.columns:
            frame = frame[frame[column].isna() | (frame[column] >= 0)]
    if "price" in frame.columns:
        frame = frame[frame["price"].isna() | (frame["price"] > 0)]

    frame = (
        frame.sort_values(GROUP_COLUMNS + ["date"])
        .drop_duplicates(GROUP_COLUMNS + ["date"], keep="last")
        .reset_index(drop=True)
    )
    return frame


def merge_google_trends(frame: pd.DataFrame, trends_path: str | Path | None) -> pd.DataFrame:
    """Optionally merge date-level Google Trends context from the earlier phase.

    The Google Trends file is optional because the Phase 2 source can have a different
    schema depending on which export was downloaded. If a date column and a numeric
    search-interest column are present, the values are averaged by date and merged.
    Otherwise the retail-only experiment continues and records no fabricated trend data.
    """
    if trends_path is None:
        return frame
    trends_path = Path(trends_path)
    if not trends_path.exists():
        return frame

    trends = standardise_columns(pd.read_csv(trends_path))
    date_column = next(
        (column for column in trends.columns if _normalise_name(column) in {"date", "datetime", "time"}),
        None,
    )
    if date_column is None:
        return frame

    trends["date"] = pd.to_datetime(trends[date_column], errors="coerce").dt.normalize()
    candidate_columns = [
        column
        for column in trends.columns
        if any(token in _normalise_name(column) for token in ["interest", "trend", "search", "value"])
    ]
    numeric_column = next(
        (column for column in candidate_columns if pd.api.types.is_numeric_dtype(trends[column])),
        None,
    )
    if numeric_column is None:
        return frame

    daily = (
        trends[["date", numeric_column]]
        .rename(columns={numeric_column: "trend_interest"})
        .assign(trend_interest=lambda data: pd.to_numeric(data["trend_interest"], errors="coerce"))
        .dropna()
        .groupby("date", as_index=False)["trend_interest"]
        .mean()
    )
    output = frame.copy()
    output["date"] = output["date"].dt.normalize()
    return output.merge(daily, on="date", how="left")


def engineer_features(frame: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Create leakage-safe historical and calendar features."""
    if window < 2:
        raise ValueError("window must be at least 2")
    output = frame.sort_values(GROUP_COLUMNS + ["date"]).copy()
    grouped = output.groupby(GROUP_COLUMNS, sort=False, group_keys=False)

    for column in LAG_COLUMNS:
        if column not in output.columns:
            continue
        for lag in [1, 7, window]:
            output[f"{column}_lag_{lag}"] = grouped[column].shift(lag)
        for period in [7, window]:
            output[f"{column}_rolling_mean_{period}"] = grouped[column].transform(
                lambda values: values.shift(1).rolling(period, min_periods=period).mean()
            )

    output["day_of_week"] = output["date"].dt.dayofweek
    output["month"] = output["date"].dt.month
    output["day_of_year_sin"] = np.sin(2 * np.pi * output["date"].dt.dayofyear / 365.25)
    output["day_of_year_cos"] = np.cos(2 * np.pi * output["date"].dt.dayofyear / 365.25)

    # Current Demand, Units_Sold, Revenue, and Demand Forecast are not allowed as inputs.
    # Only their lagged/rolling versions above can be used.
    excluded = {"demand", "units_sold", "revenue", "demand_forecast", "date"}
    feature_columns = [column for column in output.columns if column not in excluded]
    output = output.dropna(subset=[column for column in feature_columns if "trend_interest" not in column])
    return output.reset_index(drop=True)


def _demand_classes(values: pd.Series, cutoffs: tuple[float, float]) -> pd.Series:
    first, second = cutoffs
    if first >= second:
        second = np.nextafter(first, np.inf)
    return pd.cut(
        values,
        bins=[-np.inf, first, second, np.inf],
        labels=[0, 1, 2],
        include_lowest=True,
    ).astype(int)


def chronological_split(frame: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15):
    """Split by date so no future observation enters an earlier partition."""
    dates = np.array(sorted(frame["date"].dt.normalize().unique()))
    if len(dates) < 3:
        raise ValueError("At least three unique dates are required for a chronological split")
    train_end = dates[max(0, int(len(dates) * train_fraction) - 1)]
    validation_end = dates[max(1, int(len(dates) * (train_fraction + validation_fraction)) - 1)]
    train = frame[frame["date"] <= train_end].copy()
    validation = frame[(frame["date"] > train_end) & (frame["date"] <= validation_end)].copy()
    test = frame[frame["date"] > validation_end].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Chronological split produced an empty partition")
    return train, validation, test


def prepare_data(
    retail_path: str | Path,
    trends_path: str | Path | None = None,
    window: int = 14,
) -> PreparedData:
    """Run the complete Phase 3 preprocessing plan."""
    raw = load_retail_data(retail_path)
    raw = merge_google_trends(raw, trends_path)
    engineered = engineer_features(raw, window=window)
    train, validation, test = chronological_split(engineered)

    cutoffs = tuple(float(value) for value in train["demand"].quantile([1 / 3, 2 / 3]).tolist())
    for partition in [train, validation, test]:
        partition["demand_class"] = _demand_classes(partition["demand"], cutoffs)

    excluded = {"date", "demand", "demand_class", "units_sold", "revenue", "demand_forecast"}
    feature_columns = [column for column in engineered.columns if column not in excluded]
    categorical_features = [
        column
        for column in feature_columns
        if partition_is_categorical(pd.concat([train[[column]], validation[[column]], test[[column]]])[column])
    ]
    numeric_features = [column for column in feature_columns if column not in categorical_features]

    return PreparedData(
        train=train,
        validation=validation,
        test=test,
        feature_columns=feature_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        class_cutoffs=cutoffs,
    )


def partition_is_categorical(values: pd.Series) -> bool:
    return values.dtype == "object" or pd.api.types.is_string_dtype(values) or values.dtype.name == "category"


def feature_matrix(partition: pd.DataFrame, feature_columns: Iterable[str]) -> pd.DataFrame:
    return partition.loc[:, list(feature_columns)].copy()
