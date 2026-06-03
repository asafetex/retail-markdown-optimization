"""Tests for the causal elasticity estimate (layer 2).

Focus: the project's central thesis — naive gets the SIGN wrong due to confounding;
the causal adjustment recovers it (lift > 1). And log-linear does not explode like linear.
"""

import numpy as np
import pandas as pd

from src.elasticity.causal_elasticity import (
    adjusted_lift_linear,
    adjusted_lift_loglinear,
    ground_truth_lift,
    naive_lift,
)


def _confounded_panel(seed: int = 0) -> pd.DataFrame:
    """Panel with embedded confounding: discount applied to slow-moving SKUs.

    Truth: discount MULTIPLIES sales by ~1.5. But it is given only to low-sales
    items (high days_without_sale) -> the raw correlation flips.
    """
    rng = np.random.default_rng(seed)
    n = 4000
    slowness = rng.random(n)  # 0 = sells well, 1 = slow mover
    discount = np.where(slowness > 0.6, 0.3, 0.0)  # discount only on slow movers
    base = 10 * (1 - slowness)  # slow movers sell little (confounder)
    lift = np.where(discount > 0, 1.5, 1.0)  # true causal effect = 1.5x
    sales = rng.poisson(np.maximum(base * lift, 0.1))
    return pd.DataFrame(
        {
            "sales": sales,
            "sales_cf_no_discount": rng.poisson(np.maximum(base, 0.1)),
            "applied_discount": discount,
            "weeks_of_life": (slowness * 40).astype(int),
            "days_without_sale": (slowness * 100).astype(int),
            "stock_start": rng.integers(5, 80, n),
            "seasonal_index": np.ones(n),
        }
    )


def test_naive_gets_sign_wrong():
    # confounding makes the raw correlation say discount REDUCES sales (<1)
    panel = _confounded_panel()
    assert naive_lift(panel) < 1.0


def test_adjusted_recovers_positive_lift():
    # both adjustments must recover lift > 1 (discount INCREASES sales)
    panel = _confounded_panel()
    assert adjusted_lift_linear(panel) > 1.0
    assert adjusted_lift_loglinear(panel) > 1.0


def test_adjusted_closer_to_truth_than_naive():
    # the causal adjustment should be closer to ground-truth than the naive one
    panel = _confounded_panel()
    gt = ground_truth_lift(panel)
    err_naive = abs(naive_lift(panel) - gt)
    err_adj = abs(adjusted_lift_loglinear(panel) - gt)
    assert err_adj < err_naive


def test_loglinear_does_not_explode():
    # log-linear must not produce absurd lifts (> 5x) even under strong confounding
    panel = _confounded_panel()
    assert 1.0 < adjusted_lift_loglinear(panel) < 5.0


def test_no_discount_returns_nan_gracefully():
    # with no discount applied at all, the estimate must not crash
    panel = _confounded_panel()
    panel["applied_discount"] = 0.0
    assert np.isnan(adjusted_lift_loglinear(panel))
