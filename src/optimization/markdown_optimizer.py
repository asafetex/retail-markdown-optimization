"""Markdown discount optimization (layer 3 — the business decision).

Combines the previous layers into an actionable recommendation: for each
SKU x store, it picks the discount depth that MAXIMIZES expected profit, given:

  - the expected base volume (layer 1: predicted sell-through);
  - the lift of each discount range (layer 2: elasticity per segment);
  - the margin guardrail (business rule: net margin >= margin_min).

End-of-horizon objective per SKU:
    units_sold(d) = min(base_volume * lift(d), stock)
    leftover(d)   = stock - units_sold(d)
    profit(d) = units_sold(d) * (price*(1-d) - cost)
              + leftover(d) * (salvage_value - cost)
    subject to: net margin under discount >= margin_min

The second term is the key: stock NOT sold by the end of the horizon is not worth
full price — it is worth the salvage_value (liquidation), typically < cost, turning
into a LOSS. Ignoring this (margin-only model) makes markdown never pay off, which
is unrealistic. Modeling dead stock is what makes the optimization faithful to
real retail.

The recommendation is the argmax over a grid of candidate discounts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEPTH_GRID = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]


@dataclass
class MarkdownDecision:
    """Optimal markdown decision for a single SKU x store."""

    best_depth: float
    expected_profit: float
    margin_ok: bool


def _margin(price: float, cost: float, depth: float) -> float:
    """Net margin under a discount. Negative if it sells below cost."""
    net_price = price * (1 - depth)
    if net_price <= 0:
        return -1.0
    return (net_price - cost) / net_price


def _lift_for_depth(depth: float, elasticity_lift_50: float) -> float:
    """Interpolates the velocity lift for a given discount depth.

    Takes the lift estimated at 50% (from layer 2) and scales it linearly up to
    50%, saturating beyond — mirrors the real curve (gains up to ~50%, then flat).
    """
    if depth <= 0:
        return 1.0
    if depth <= 0.50:
        return 1.0 + (elasticity_lift_50 - 1.0) * (depth / 0.50)
    # beyond 50%: saturates (no further volume gain)
    return elasticity_lift_50


def optimize_sku(
    price: float,
    cost: float,
    volume_base: float,
    elasticity_lift_50: float,
    stock: float,
    salvage_ratio: float = 0.3,
    margin_min: float = 0.15,
    depth_grid: list[float] | None = None,
) -> MarkdownDecision:
    """Finds the discount that maximizes end-of-horizon profit.

    Args:
        stock: available units (caps the sellable volume).
        salvage_ratio: fraction of cost recovered on unsold stock
            (0.3 = liquidation recovers only 30% of cost -> leftover is a loss).
    """
    grid = depth_grid or DEPTH_GRID
    salvage_value = salvage_ratio * cost  # value per dead-stock unit
    best = MarkdownDecision(best_depth=0.0, expected_profit=-np.inf, margin_ok=False)
    for depth in grid:
        if depth > 0 and _margin(price, cost, depth) < margin_min:
            continue  # guardrail only applies to discount > 0
        lift = _lift_for_depth(depth, elasticity_lift_50)
        sold = min(volume_base * lift, stock)
        leftover = max(stock - sold, 0.0)
        profit = sold * (price * (1 - depth) - cost) + leftover * (
            salvage_value - cost
        )
        if profit > best.expected_profit:
            best = MarkdownDecision(
                best_depth=depth, expected_profit=float(profit), margin_ok=True
            )
    return best


def optimize_panel(
    skus: pd.DataFrame,
    predicted_sell_through: pd.Series,
    lift_by_segment: dict[str, float],
    segment_col: str = "subcategory",
    margin_min: float = 0.15,
) -> pd.DataFrame:
    """Applies the optimization to a set of SKUs.

    Args:
        skus: table with price, cost, stock, and the segment column.
        predicted_sell_through: predicted base volume (layer 1), index aligned to skus.
        lift_by_segment: lift at 50% per segment (layer 2).
        segment_col: column used to map the elasticity.
        margin_min: margin guardrail.

    Returns:
        DataFrame with recommended discount, expected profit and comparison vs status quo.
    """
    out = skus.copy().reset_index(drop=True)
    pred = predicted_sell_through.reset_index(drop=True)
    recs = []
    for i, row in out.iterrows():
        stock = float(row["stock"])
        volume_base = float(pred.iloc[i]) * stock
        lift50 = lift_by_segment.get(row[segment_col], 1.5)
        dec = optimize_sku(
            price=float(row["price"]),
            cost=float(row["cost"]),
            volume_base=max(volume_base, 0.1),
            elasticity_lift_50=lift50,
            stock=stock,
            margin_min=margin_min,
        )
        # status quo: profit WITHOUT markdown (same objective, discount=0)
        sq = optimize_sku(
            price=float(row["price"]),
            cost=float(row["cost"]),
            volume_base=max(volume_base, 0.1),
            elasticity_lift_50=lift50,
            stock=stock,
            margin_min=margin_min,
            depth_grid=[0.0],
        )
        profit_no_md = sq.expected_profit
        recs.append(
            {
                "recommended_discount": dec.best_depth,
                "expected_profit": round(dec.expected_profit, 2),
                "profit_no_markdown": round(profit_no_md, 2),
                "gain_vs_status_quo": round(dec.expected_profit - profit_no_md, 2),
                "margin_ok": dec.margin_ok,
            }
        )
    return pd.concat([out, pd.DataFrame(recs)], axis=1)
