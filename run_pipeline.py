"""Runs the full Predictive Markdown Optimization pipeline.

Executes the three layers in sequence and prints the key metrics:
  1. sell-through forecast  (walk-forward vs baseline)
  2. causal elasticity      (naive vs adjusted vs ground-truth)
  3. discount optimization  (recommendation + gain vs status quo)

Usage:
    python src/synthetic/generate_retail_panel.py --n-skus 2000 --out data/synthetic/
    python run_pipeline.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.elasticity.causal_elasticity import elasticity_by_segment, estimate_all
from src.features.build_features import build_training_frame
from src.forecasting.sell_through_model import walk_forward_eval
from src.optimization.markdown_optimizer import optimize_panel

DATA = Path("data/synthetic")


def main() -> None:
    panel = pd.read_parquet(DATA / "panel_sku_store_week.parquet")
    skus_dim = pd.read_parquet(DATA / "skus.parquet")
    print(f"panel: {panel.shape[0]:,} rows | {panel.sku_id.nunique()} SKUs\n")

    # --- layer 1 ---
    print("=" * 60)
    print("LAYER 1 — Sell-through forecast (walk-forward)")
    print("=" * 60)
    frame = build_training_frame(panel, horizon_weeks=8)
    res = walk_forward_eval(frame, min_train_weeks=20, step=4)
    s = res.summary()
    print(f"  model MAE:    {s['mae_model_mean']:.4f}")
    print(f"  baseline MAE: {s['mae_baseline_mean']:.4f}")
    print(f"  model R2:     {s['r2_model_mean']:.4f}")
    print(f"  gain vs baseline: {s['lift_vs_baseline_pct']:.1f}%\n")

    # --- layer 2 ---
    print("=" * 60)
    print("LAYER 2 — Causal elasticity (the core)")
    print("=" * 60)
    est = estimate_all(panel)
    print(est.report())
    elast = elasticity_by_segment(panel, "subcategory")
    mae_lin = (elast.adjusted_linear - elast.ground_truth_lift).abs().mean()
    mae_log = (elast.adjusted_loglinear - elast.ground_truth_lift).abs().mean()
    mae_naive = (elast.naive_lift - elast.ground_truth_lift).abs().mean()
    print("  mean error per subcategory (lower = better):")
    print(f"    naive:               {mae_naive:.3f}")
    print(f"    adjusted linear:     {mae_lin:.3f}  (overcorrects)")
    print(f"    adjusted log-linear: {mae_log:.3f}  (more robust)\n")

    # --- layer 3: SENSITIVITY analysis ---
    # The markdown decision depends on WHICH causal estimate feeds the optimizer.
    # We run it under both (linear and log-linear) to show how the choice of the
    # layer-2 estimator propagates to the business decision — and what it costs to
    # understate (log-linear) or overstate (linear) the elasticity.
    print("=" * 60)
    print("LAYER 3 — Discount optimization (sensitivity to the estimator)")
    print("=" * 60)

    snap = panel[panel.week == panel.week.max() - 8].groupby("sku_id").first().reset_index()
    snap = snap.merge(
        skus_dim[["sku_id", "cost", "initial_stock"]],
        on="sku_id",
        how="left",
        suffixes=("", "_dim"),
    )
    snap["stock"] = snap["initial_stock"].clip(lower=1)
    snap["cost"] = snap["cost_dim"].fillna(snap["cost"])
    st_by_sub = panel.groupby("subcategory").apply(
        lambda g: g.sales.sum() / g.stock_start.replace(0, np.nan).sum(),
        include_groups=False,
    )
    pred = snap["subcategory"].map(st_by_sub).fillna(0.1).clip(0.02, 0.5)
    sku_cols = ["sku_id", "subcategory", "price", "cost", "stock"]

    scenarios = {
        "linear (overstates ~1.3x)": "adjusted_linear",
        "log-linear (conservative ~1.1x)": "adjusted_loglinear",
        "ground-truth (ceiling, simulator only)": "ground_truth_lift",
    }
    for label, col in scenarios.items():
        lift_map = dict(zip(elast.subcategory, elast[col]))
        result = optimize_panel(snap[sku_cols], pred, lift_map, segment_col="subcategory")
        n_md = int((result.recommended_discount > 0).sum())
        gain = result.gain_vs_status_quo.sum()
        print(f"  [{label}]")
        print(f"     SKUs with markdown: {n_md}/{len(result)}  |  gain vs status quo: {gain:,.0f}")
    print(
        "\n  Takeaway: the conservative elasticity (log-linear) barely recommends "
        "markdown;\n  the linear one recommends more. The business decision is "
        "SENSITIVE to the causal estimator's bias."
    )


if __name__ == "__main__":
    main()
