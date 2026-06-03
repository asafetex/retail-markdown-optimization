"""Feature engineering for the sell-through forecast.

From the long panel (SKU x store x week), builds a training dataset shaped as
one row per SKU x store x cutoff-week with:

  - features that look ONLY at the past (no future leakage);
  - target = sell-through over the next H weeks (default 8).

Golden rule against leakage: every feature at t uses data from [t-window, t-1];
the target uses (t, t+H]. Never the other way around.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PANEL_KEYS = ["sku_id", "store_id"]


def _rolling_past_sum(grouped: "pd.core.groupby.SeriesGroupBy", window: int) -> pd.Series:
    """Rolling sum of the last `window` weeks, shifted to exclude week t.

    Uses transform to guarantee a Series aligned to the original index, regardless
    of the number of groups (robust to 1 SKU or 100k SKUs). shift(1) ensures the
    feature at t does not include the sale of week t itself.
    """
    return grouped.transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).sum()
    )


def build_training_frame(panel: pd.DataFrame, horizon_weeks: int = 8) -> pd.DataFrame:
    """Turns the panel into a supervised sell-through dataset.

    Args:
        panel: long panel produced by generate_retail_panel.
        horizon_weeks: target horizon (weeks ahead).

    Returns:
        DataFrame with past features + the `sell_through_h` target.
    """
    panel = panel.sort_values(PANEL_KEYS + ["week"]).copy()
    sales_by_key = panel.groupby(PANEL_KEYS)["sales"]

    # --- past-velocity features (excluding the current week) ---
    panel["sales_past_4w"] = _rolling_past_sum(sales_by_key, 4)
    panel["sales_past_8w"] = _rolling_past_sum(sales_by_key, 8)
    panel["vel_past_4w"] = panel["sales_past_4w"] / 4.0
    panel["vel_past_8w"] = panel["sales_past_8w"] / 8.0

    # baseline = historical mean sales of the SKU x store up to t-1 (expanding)
    panel["baseline"] = sales_by_key.transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    panel["vel_relative"] = panel["vel_past_4w"] / panel["baseline"].replace(0, np.nan)

    # --- target: sell-through over the next H weeks ---
    # sell_through = units sold in (t, t+H] / stock available at t
    panel["sales_future_h"] = sales_by_key.transform(
        lambda s: s.shift(-1).rolling(horizon_weeks, min_periods=1).sum()
    )
    panel["sell_through_h"] = (
        panel["sales_future_h"] / panel["stock_start"].replace(0, np.nan)
    ).clip(0, 1)

    # --- cleanup: drop rows without enough past or without a future ---
    feature_cols = [
        "vel_past_4w",
        "vel_past_8w",
        "vel_relative",
        "baseline",
        "weeks_of_life",
        "days_without_sale",
        "seasonal_index",
        "stock_start",
        "price",
        "applied_discount",
    ]
    categorical_cols = ["subcategory", "pyramid_level", "region"]

    frame = panel.dropna(subset=["sell_through_h", "vel_relative"]).copy()
    frame = frame[frame["stock_start"] > 0]

    keep = PANEL_KEYS + ["week"] + feature_cols + categorical_cols + ["sell_through_h"]
    return frame[keep].reset_index(drop=True)


def encode_categoricals(frame: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    """Simple one-hot of the categoricals (enough for trees via gain split)."""
    return pd.get_dummies(frame, columns=categorical_cols, drop_first=False)


FEATURE_COLS = [
    "vel_past_4w",
    "vel_past_8w",
    "vel_relative",
    "baseline",
    "weeks_of_life",
    "days_without_sale",
    "seasonal_index",
    "stock_start",
    "price",
    "applied_discount",
]
CATEGORICAL_COLS = ["subcategory", "pyramid_level", "region"]
TARGET_COL = "sell_through_h"
