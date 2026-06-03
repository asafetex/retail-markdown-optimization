"""Generates the dashboard images (PNG) for the README.

Produces presentation-quality figures in docs/images/, with REAL numbers
computed from the pipeline (not mocked). GitHub renders PNG in the README;
.ipynb notebooks do not render charts on the page, hence the PNGs.

Usage:
    python src/synthetic/generate_retail_panel.py --n-skus 1500 --out data/synthetic/
    python generate_dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend, to save PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.elasticity.causal_elasticity import elasticity_by_segment, estimate_all
from src.features.build_features import build_training_frame
from src.forecasting.sell_through_model import fit_full, walk_forward_eval
from src.optimization.markdown_optimizer import optimize_panel

OUT = Path("docs/images")
OUT.mkdir(parents=True, exist_ok=True)

# consistent palette
BLUE, RED, GREEN, ORANGE, GRAY = "#2E5E8C", "#C0392B", "#27AE60", "#E08E0B", "#7F8C8D"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load():
    panel = pd.read_parquet("data/synthetic/panel_sku_store_week.parquet")
    skus = pd.read_parquet("data/synthetic/skus.parquet")
    return panel, skus


def fig_forecast(panel: pd.DataFrame) -> dict:
    """Layer 1: walk-forward model vs baseline + feature importance."""
    frame = build_training_frame(panel, horizon_weeks=8)
    res = walk_forward_eval(frame, min_train_weeks=20, step=4, embargo_weeks=8)
    s = res.summary()
    model, feat_cols = fit_full(frame)
    imp = pd.Series(model.feature_importances_, index=feat_cols).sort_values().tail(8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(res.fold_weeks, res.mae_model, "o-", color=BLUE, lw=2, label="model (GBM)")
    ax1.plot(res.fold_weeks, res.mae_baseline, "s--", color=RED, lw=2, label="baseline")
    ax1.fill_between(res.fold_weeks, res.mae_model, res.mae_baseline, color=GREEN, alpha=0.12)
    ax1.set_title("Forecast beats baseline on every fold")
    ax1.set_xlabel("cutoff week (walk-forward with embargo)")
    ax1.set_ylabel("MAE (lower = better)")
    ax1.legend()
    ax1.annotate(
        f"R² {s['r2_model_mean']:.2f}  |  {s['lift_vs_baseline_pct']:.0f}% better than baseline",
        xy=(0.5, 0.95), xycoords="axes fraction", ha="center", fontsize=11,
        fontweight="bold", color=GREEN,
    )

    ax2.barh(imp.index, imp.values, color=BLUE)
    ax2.set_title("What the model relies on")
    ax2.set_xlabel("importance (gain)")
    ax2.grid(axis="y", alpha=0)

    fig.suptitle("LAYER 1 — Sell-through forecast (8 weeks)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "01_forecast.png", bbox_inches="tight")
    plt.close(fig)
    return s


def fig_elasticity(panel: pd.DataFrame):
    """Layer 2: naive vs causal (global) + per segment."""
    est = estimate_all(panel)
    seg = elasticity_by_segment(panel, "subcategory")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = ["naive\n(correlation)", "adjusted\nlinear", "adjusted\nlog-linear", "ground-truth\n(actual)"]
    vals = [est.naive_lift, est.adjusted_linear, est.adjusted_loglinear, est.ground_truth_lift]
    colors = [RED, ORANGE, BLUE, GREEN]
    bars = ax1.bar(labels, vals, color=colors)
    ax1.axhline(1.0, color=GRAY, ls="--", lw=1.5)
    ax1.text(3.4, 1.02, "lift=1\n(no effect)", color=GRAY, fontsize=9, va="bottom", ha="right")
    ax1.set_ylabel("sell-velocity lift")
    ax1.set_title("Correlation says discount HURTS sales. Causal fixes it.")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}×", ha="center", fontweight="bold")

    x = np.arange(len(seg)); w = 0.27
    ax2.bar(x - w, seg.adjusted_linear, w, label="linear", color=ORANGE)
    ax2.bar(x, seg.adjusted_loglinear, w, label="log-linear", color=BLUE)
    ax2.bar(x + w, seg.ground_truth_lift, w, label="ground-truth", color=GREEN)
    ax2.set_xticks(x); ax2.set_xticklabels(seg.subcategory, rotation=30, ha="right")
    ax2.axhline(1.0, color=GRAY, ls="--", lw=1)
    ax2.set_ylabel("lift"); ax2.legend(fontsize=9)
    ax2.set_title("Per segment: log-linear is robust; linear explodes")

    fig.suptitle("LAYER 2 — Causal markdown elasticity", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "02_elasticity.png", bbox_inches="tight")
    plt.close(fig)


def fig_optimization(panel: pd.DataFrame, skus: pd.DataFrame):
    """Layer 3: sensitivity to the estimator + discount per subcategory."""
    elast = elasticity_by_segment(panel, "subcategory")
    snap = panel[panel.week == panel.week.max() - 8].groupby("sku_id").first().reset_index()
    snap = snap.merge(skus[["sku_id", "cost", "initial_stock"]], on="sku_id", how="left", suffixes=("", "_d"))
    snap["stock"] = snap["initial_stock"].clip(lower=1)
    snap["cost"] = snap["cost_d"].fillna(snap["cost"])
    st = panel.groupby("subcategory").apply(
        lambda g: g.sales.sum() / g.stock_start.replace(0, np.nan).sum(), include_groups=False
    )
    pred = snap["subcategory"].map(st).fillna(0.1).clip(0.02, 0.5)
    cols = ["sku_id", "subcategory", "price", "cost", "stock"]

    scen = {"linear": "adjusted_linear", "log-linear": "adjusted_loglinear", "ground-truth": "ground_truth_lift"}
    n_md, results = {}, {}
    for name, col in scen.items():
        lm = dict(zip(elast.subcategory, elast[col]))
        r = optimize_panel(snap[cols], pred, lm, segment_col="subcategory")
        n_md[name] = int((r.recommended_discount > 0).sum())
        results[name] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    bars = ax1.bar(list(n_md), list(n_md.values()), color=[ORANGE, BLUE, GREEN])
    ax1.set_ylabel("SKUs recommended for markdown")
    ax1.set_title("The decision is SENSITIVE to the causal estimator")
    for b, v in zip(bars, n_md.values()):
        ax1.text(b.get_x() + b.get_width() / 2, v + 5, str(v), ha="center", fontweight="bold")
    ax1.annotate("conservative →\nbarely acts", xy=(1, n_md["log-linear"]), xytext=(1, max(n_md.values()) * 0.55),
                 ha="center", fontsize=9, color=GRAY,
                 arrowprops=dict(arrowstyle="->", color=GRAY))

    r = results["linear"]
    tab = r.groupby("subcategory").recommended_discount.mean().sort_values()
    ax2.barh(tab.index, tab.values * 100, color=BLUE)
    ax2.set_xlabel("avg recommended discount (%)")
    ax2.set_title("Tailored discount (linear estimator)")
    ax2.grid(axis="y", alpha=0)

    fig.suptitle("LAYER 3 — Discount optimization", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "03_optimization.png", bbox_inches="tight")
    plt.close(fig)


def fig_executive(panel: pd.DataFrame, fc: dict):
    """2x2 executive panel: the whole story in a single image."""
    est = estimate_all(panel)
    seg = elasticity_by_segment(panel, "subcategory")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Predictive Markdown Optimization — overview", fontsize=17, fontweight="bold")

    # 1: KPIs
    ax = axes[0, 0]; ax.axis("off")
    kpis = [
        ("Forecast R² (walk-forward)", f"{fc['r2_model_mean']:.2f}"),
        ("MAE gain vs baseline", f"{fc['lift_vs_baseline_pct']:.0f}%"),
        ("Causal lift recovered (naive→adjusted)", f"{est.naive_lift:.2f}× → {est.adjusted_linear:.2f}×"),
        ("Subcategories modeled", f"{panel.subcategory.nunique()}"),
        ("SKUs in synthetic panel", f"{panel.sku_id.nunique():,}"),
    ]
    ax.set_title("Key results", loc="left")
    for i, (k, v) in enumerate(kpis):
        y = 0.85 - i * 0.18
        ax.text(0.02, y, k, fontsize=10.5, color=GRAY)
        ax.text(0.98, y, v, fontsize=14, fontweight="bold", color=BLUE, ha="right")

    # 2: global elasticity
    ax = axes[0, 1]
    labels = ["naive", "linear", "log-lin", "real"]
    vals = [est.naive_lift, est.adjusted_linear, est.adjusted_loglinear, est.ground_truth_lift]
    bars = ax.bar(labels, vals, color=[RED, ORANGE, BLUE, GREEN])
    ax.axhline(1.0, color=GRAY, ls="--")
    ax.set_title("Elasticity: correlation misleads, causal corrects")
    ax.set_ylabel("lift")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)

    # 3: sell-through por subcategory (mineracao)
    ax = axes[1, 0]
    st = panel.groupby("subcategory").apply(
        lambda g: g.sales.sum() / g.stock_start.replace(0, np.nan).sum(), include_groups=False
    ).sort_values()
    ax.barh(st.index, st.values * 100, color=GREEN)
    ax.set_title("Sell-through by subcategory (movers vs dead stock)")
    ax.set_xlabel("sell-through (%)"); ax.grid(axis="y", alpha=0)

    # 4: lift por subcategory
    ax = axes[1, 1]
    x = np.arange(len(seg)); w = 0.4
    ax.bar(x - w / 2, seg.adjusted_loglinear, w, label="estimated (log-lin)", color=BLUE)
    ax.bar(x + w / 2, seg.ground_truth_lift, w, label="actual", color=GREEN)
    ax.set_xticks(x); ax.set_xticklabels(seg.subcategory, rotation=30, ha="right")
    ax.axhline(1.0, color=GRAY, ls="--"); ax.legend(fontsize=9)
    ax.set_title("Estimated vs actual lift by subcategory"); ax.set_ylabel("lift")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "00_executive_dashboard.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    panel, skus = load()
    print(f"panel: {panel.shape[0]:,} rows")
    fc = fig_forecast(panel); print("ok 01_forecast.png")
    fig_elasticity(panel); print("ok 02_elasticity.png")
    fig_optimization(panel, skus); print("ok 03_optimization.png")
    fig_executive(panel, fc); print("ok 00_executive_dashboard.png")
    print(f"\nimagens em {OUT}/")


if __name__ == "__main__":
    main()
