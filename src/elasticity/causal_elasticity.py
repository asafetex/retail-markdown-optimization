"""Markdown elasticity estimation (layer 2 — the causal core).

The challenge: in retail, discount is NOT random. It is applied precisely to the
SKUs that are already sitting (low sales). So the naive correlation between
discount and sales is CONFOUNDED: it looks like discount reduces sales, when in
fact the slow movement caused both (the discount and the low sales).

This module shows three estimates:
  1. naive        — raw difference of means (wrong, confounded).
  2. adjusted     — controls for confounders (stock, life cycle, seasonality) via
                    regression; approximates the causal effect.
  3. ground_truth — the true lift built into the synthetic generator (validation only).

The project's lesson: the adjusted estimate recovers the correct sign; the naive
one does not.

Confounders (what drives the discount AND affects sales):
  weeks_of_life, days_without_sale, stock_start, seasonal_index, sales baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

CONFOUNDERS = ["weeks_of_life", "days_without_sale", "stock_start", "seasonal_index"]


@dataclass
class ElasticityEstimate:
    """Comparison of markdown lift estimates."""

    naive_lift: float
    adjusted_linear: float
    adjusted_loglinear: float
    ground_truth_lift: float

    @property
    def adjusted_lift(self) -> float:
        """Default causal estimate (log-linear, multiplicative structure)."""
        return self.adjusted_loglinear

    def report(self) -> str:
        return (
            f"naive (confounded):       {self.naive_lift:+.2f}x  <- raw correlation (wrong)\n"
            f"adjusted linear:          {self.adjusted_linear:+.2f}x  <- fixes the sign, but overcorrects per segment\n"
            f"adjusted log-linear:      {self.adjusted_loglinear:+.2f}x  <- robust per segment, but conservative\n"
            f"ground-truth (actual):    {self.ground_truth_lift:+.2f}x  <- true effect built into the simulator\n"
        )


def naive_lift(panel: pd.DataFrame, depth_threshold: float = 0.0) -> float:
    """Naive lift: mean sales with discount / mean sales without discount.

    This is the WRONG estimate that confounding produces.
    """
    com = panel[panel["applied_discount"] > depth_threshold]["sales"].mean()
    sem = panel[panel["applied_discount"] <= depth_threshold]["sales"].mean()
    return com / sem if sem > 0 else np.nan


def adjusted_lift_linear(panel: pd.DataFrame) -> float:
    """Lift adjusted for confounders via LINEAR regression (didactic version).

    Models sales ~ discount + confounders and reads treated/base as a ratio.
    Because the real effect is MULTIPLICATIVE (a lift), reading an additive model
    as a ratio overcorrects in segments with strong interaction. Kept for
    comparison with the log-linear version (see adjusted_lift_loglinear).
    """
    work = panel.dropna(subset=CONFOUNDERS + ["sales", "applied_discount"]).copy()
    x = work[["applied_discount"] + CONFOUNDERS].to_numpy()
    y = work["sales"].to_numpy()
    model = LinearRegression().fit(x, y)

    mean_conf = work[CONFOUNDERS].mean().to_numpy()
    typical_depth = work.loc[work["applied_discount"] > 0, "applied_discount"].mean()
    base = model.predict(np.concatenate([[0.0], mean_conf]).reshape(1, -1))[0]
    treated = model.predict(
        np.concatenate([[typical_depth], mean_conf]).reshape(1, -1)
    )[0]
    return treated / base if base > 0 else np.nan


def adjusted_lift_loglinear(panel: pd.DataFrame) -> float:
    """Lift adjusted via LOG-LINEAR regression (matches the multiplicative structure).

    Models log(sales + 1) ~ discount + confounders. Since the lift is
    multiplicative, the causal effect of discount is exp(coef_discount *
    typical_depth): a discount increase multiplies sales by that factor, isolating
    the confounders. This avoids the overcorrection of the linear version in
    segments with strong interaction.

    Duan's smearing correction is not needed here because we report a RATIO (the
    bias term cancels between treated and base under log-homoscedasticity).
    """
    work = panel.dropna(subset=CONFOUNDERS + ["sales", "applied_discount"]).copy()
    if len(work) < 20 or (work["applied_discount"] > 0).sum() < 10:
        return np.nan
    x = work[["applied_discount"] + CONFOUNDERS].to_numpy()
    y = np.log1p(work["sales"].to_numpy())
    model = LinearRegression().fit(x, y)

    coef_depth = model.coef_[0]  # effect of discount on log-sales
    typical_depth = work.loc[work["applied_discount"] > 0, "applied_discount"].mean()
    return float(np.exp(coef_depth * typical_depth))


# default: log-linear (correct multiplicative structure)
adjusted_lift = adjusted_lift_loglinear


def ground_truth_lift(panel: pd.DataFrame) -> float:
    """True lift via the embedded counterfactual (exists only in synthetic data).

    Compares observed sales (with discount) vs sales_cf_no_discount for the SAME
    SKU x store x week. It is the gold standard the adjusted estimate should approach.
    """
    md = panel[panel["applied_discount"] > 0]
    com = md["sales"].mean()
    cf = md["sales_cf_no_discount"].mean()
    return com / cf if cf > 0 else np.nan


def estimate_all(panel: pd.DataFrame) -> ElasticityEstimate:
    """Runs all estimates and returns the comparison."""
    return ElasticityEstimate(
        naive_lift=naive_lift(panel),
        adjusted_linear=adjusted_lift_linear(panel),
        adjusted_loglinear=adjusted_lift_loglinear(panel),
        ground_truth_lift=ground_truth_lift(panel),
    )


def elasticity_by_segment(
    panel: pd.DataFrame, segment_col: str = "region"
) -> pd.DataFrame:
    """Adjusted elasticity per segment (e.g. region, subcategory).

    Reveals heterogeneity: some segments respond much more to markdown than others.
    """
    rows = []
    for seg, grp in panel.groupby(segment_col):
        if (grp["applied_discount"] > 0).sum() < 50:
            continue
        rows.append(
            {
                segment_col: seg,
                "naive_lift": round(naive_lift(grp), 3),
                "adjusted_linear": round(adjusted_lift_linear(grp), 3),
                "adjusted_loglinear": round(adjusted_lift_loglinear(grp), 3),
                "ground_truth_lift": round(ground_truth_lift(grp), 3),
                "n_obs": len(grp),
            }
        )
    return pd.DataFrame(rows).sort_values("adjusted_loglinear", ascending=False)
