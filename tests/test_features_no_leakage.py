"""Feature-engineering tests (layer 1) — focused on ANTI-LEAKAGE.

Future leakage is the most dangerous and silent error in forecasting. These
tests ensure that features at t never see data from t or the future.
"""

import numpy as np
import pandas as pd

from src.features.build_features import build_training_frame


def _toy_panel() -> pd.DataFrame:
    """Minimal deterministic panel: 1 SKU x 1 store, 12 weeks.

    VARIABLE sales (not constant) on purpose: with constant sales,
    shift(1) and shift(0) would give the same value and the leakage test could
    not distinguish a correct feature from a leaked one.
    """
    n = 12
    sales = [1, 9, 2, 8, 3, 7, 4, 6, 5, 4, 3, 2]  # variable -> catches a wrong shift
    return pd.DataFrame(
        {
            "sku_id": ["S1"] * n,
            "store_id": ["L1"] * n,
            "region": ["southeast"] * n,
            "subcategory": ["boot"] * n,
            "pyramid_level": ["core"] * n,
            "week": list(range(n)),
            "weeks_of_life": list(range(n)),
            "price": [200.0] * n,
            "cost": [80.0] * n,
            "applied_discount": [0.0] * n,
            "stock_start": [100 - 3 * i for i in range(n)],
            "sales": sales,
            "seasonal_index": [1.0] * n,
            "days_without_sale": [0] * n,
        }
    )


def test_build_frame_runs():
    frame = build_training_frame(_toy_panel(), horizon_weeks=4)
    assert len(frame) > 0
    assert "sell_through_h" in frame.columns


def test_target_in_valid_range():
    frame = build_training_frame(_toy_panel(), horizon_weeks=4)
    assert frame["sell_through_h"].between(0, 1).all()


def test_past_velocity_excludes_current_week():
    # STRONG TEST: with variable sales, vel_past_4w at t is the mean of the 4
    # PREVIOUS weeks — it can never coincide with the sale of week t.
    # Reconstructs the expected feature manually and compares.
    panel = _toy_panel().sort_values("week").reset_index(drop=True)
    frame = build_training_frame(panel, horizon_weeks=4)
    sales = panel["sales"].tolist()

    merged = frame.merge(panel[["week"]], on="week")
    for _, r in merged.iterrows():
        t = int(r["week"])
        if t < 1:
            continue
        # expected: mean das sales em [t-4, t-1]
        past = sales[max(0, t - 4) : t]
        expected = sum(past) / 4.0
        assert abs(r["vel_past_4w"] - expected) < 1e-9, (
            f"week {t}: vel_past_4w={r['vel_past_4w']} != {expected} "
            "(possible leakage of the current week)"
        )


def test_baseline_never_includes_current_sale():
    # baseline at t = expanding mean up to t-1; can never be pulled by the sale at t.
    panel = _toy_panel().sort_values("week").reset_index(drop=True)
    frame = build_training_frame(panel, horizon_weeks=4)
    sales = panel["sales"].tolist()
    merged = frame.merge(panel[["week"]], on="week")
    for _, r in merged.iterrows():
        t = int(r["week"])
        if t < 1:
            continue
        expected = sum(sales[:t]) / t  # mean of [0, t-1]
        assert abs(r["baseline"] - expected) < 1e-9
