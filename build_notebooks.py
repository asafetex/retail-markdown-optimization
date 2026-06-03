"""Gera os notebooks visuais 01-03 do projeto via nbformat.

Each notebook tells one layer of the story with markdown + code + a chart.
Running this script (re)creates the .ipynb files in notebooks/. They are then
executed by jupyter nbconvert to embed the outputs/charts.

Uso:
    python build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NB_DIR = Path("notebooks")
NB_DIR.mkdir(exist_ok=True)


def _nb(cells: list) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    }
    return nb


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


SETUP = """\
import os, sys, pathlib
# garante CWD na raiz do projeto (nbconvert roda a partir de notebooks/)
if pathlib.Path.cwd().name == 'notebooks':
    os.chdir(pathlib.Path.cwd().parent)
sys.path.insert(0, str(pathlib.Path.cwd()))
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = (9, 4.5)
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
panel = pd.read_parquet('data/synthetic/panel_sku_store_week.parquet')
print('panel:', panel.shape, '|', panel.sku_id.nunique(), 'SKUs')"""


# ---------------------------------------------------------------- NB 01: forecast
nb01 = _nb([
    md(
        "# 01 — Sell-through forecast\n\n"
        "**Question:** how fast will each SKU sell over the next 8 weeks?\n\n"
        "Model: Gradient Boosting with **walk-forward validation + embargo** "
        "(training excludes the 8 weeks adjacent to the test window, preventing the "
        "future target from leaking into the evaluation window)."
    ),
    code(SETUP),
    md("## Target distribution (8-week sell-through)"),
    code(
        "from src.features.build_features import build_training_frame\n"
        "frame = build_training_frame(panel, horizon_weeks=8)\n"
        "ax = frame['sell_through_h'].plot(kind='hist', bins=40, color='#4C72B0', edgecolor='white')\n"
        "ax.set_title('8-week sell-through distribution'); ax.set_xlabel('sell-through')\n"
        "plt.show()\n"
        "frame['sell_through_h'].describe().round(3)"
    ),
    md("## Model vs baseline — walk-forward with embargo"),
    code(
        "from src.forecasting.sell_through_model import walk_forward_eval\n"
        "res = walk_forward_eval(frame, min_train_weeks=20, step=4, embargo_weeks=8)\n"
        "s = res.summary()\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot(res.fold_weeks, res.mae_model, 'o-', label='modelo', color='#4C72B0')\n"
        "ax.plot(res.fold_weeks, res.mae_baseline, 's--', label='baseline (subcat mean)', color='#C44E52')\n"
        "ax.set_xlabel('cutoff week (fold)'); ax.set_ylabel('MAE'); ax.legend()\n"
        "ax.set_title(f\"MAE per fold — model {s['mae_model_mean']:.3f} vs baseline {s['mae_baseline_mean']:.3f} (R2={s['r2_model_mean']:.2f})\")\n"
        "plt.show()\n"
        "print(f\"gain vs baseline: {s['lift_vs_baseline_pct']:.1f}%  |  mean R2: {s['r2_model_mean']:.3f}\")"
    ),
    md(
        "## Feature importance\n\n"
        "Which signals the model uses to predict sell-through."
    ),
    code(
        "from src.forecasting.sell_through_model import fit_full\n"
        "model, feat_cols = fit_full(frame)\n"
        "imp = pd.Series(model.feature_importances_, index=feat_cols).sort_values().tail(12)\n"
        "imp.plot(kind='barh', color='#55A868'); plt.title('Top features (gain)'); plt.tight_layout(); plt.show()"
    ),
    md(
        "**Takeaway:** the model beats the baseline by ~66% on MAE, with R² ~0.80 "
        "under honest validation (with embargo). Past-velocity and life-cycle "
        "features dominate — consistent with the domain."
    ),
])

# ----------------------------------------------------- NB 02: causal elasticity
nb02 = _nb([
    md(
        "# 02 — Causal elasticity (the core of the project)\n\n"
        "**Question:** does discount actually increase sales? And by how much?\n\n"
        "In retail, discount is **not random** — it goes precisely to the SKUs that "
        "are already sitting. That confounds the raw correlation, which ends up "
        "saying *discount reduces sales*. Here we show how to correct it."
    ),
    code(SETUP),
    md("## The trap: raw correlation says discount REDUCES sales"),
    code(
        "from src.elasticity.causal_elasticity import estimate_all, elasticity_by_segment\n"
        "est = estimate_all(panel)\n"
        "labels = ['naive\\n(correlation)','adjusted\\nlinear','adjusted\\nlog-linear','ground-truth\\n(actual)']\n"
        "vals = [est.naive_lift, est.adjusted_linear, est.adjusted_loglinear, est.ground_truth_lift]\n"
        "colors = ['#C44E52','#DD8452','#4C72B0','#55A868']\n"
        "fig, ax = plt.subplots()\n"
        "bars = ax.bar(labels, vals, color=colors)\n"
        "ax.axhline(1.0, color='gray', ls='--', label='lift=1 (no effect)')\n"
        "ax.set_ylabel('velocity lift'); ax.legend()\n"
        "ax.set_title('Markdown lift: naive gets the SIGN wrong; causal adjustment recovers it')\n"
        "for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2, v+0.02, f'{v:.2f}x', ha='center')\n"
        "plt.show()"
    ),
    md(
        "The naive estimate (`< 1`) says discount **reduces** sales — a confounding "
        "artifact. The adjusted estimators recover `> 1` (discount **increases** sales)."
    ),
    md("## Why the confounding happens: who gets the discount?"),
    code(
        "viz = panel.rename(columns={'applied_discount':'discount','days_without_sale':'days_without_sale','weeks_of_life':'weeks_of_life'})\n"
        "fig, axes = plt.subplots(1, 2, figsize=(11,4))\n"
        "for ax, col, t in zip(axes, ['days_without_sale','weeks_of_life'], ['days without a sale','weeks of life']):\n"
        "    viz.boxplot(column=col, by='discount', ax=ax)\n"
        "    ax.set_title(f'{t} by discount level'); ax.set_xlabel('applied discount')\n"
        "plt.suptitle('Discount goes to older, slower SKUs (confounders)'); plt.tight_layout(); plt.show()"
    ),
    md("## Linear vs log-linear per segment — the honest trade-off"),
    code(
        "seg = elasticity_by_segment(panel, 'subcategory')\n"
        "x = np.arange(len(seg)); w = 0.2\n"
        "fig, ax = plt.subplots(figsize=(11,4.5))\n"
        "ax.bar(x-1.5*w, seg.naive_lift, w, label='naive', color='#C44E52')\n"
        "ax.bar(x-0.5*w, seg.adjusted_linear, w, label='adjusted linear', color='#DD8452')\n"
        "ax.bar(x+0.5*w, seg.adjusted_loglinear, w, label='adjusted log-linear', color='#4C72B0')\n"
        "ax.bar(x+1.5*w, seg.ground_truth_lift, w, label='ground-truth', color='#55A868')\n"
        "ax.set_xticks(x); ax.set_xticklabels(seg.subcategory, rotation=30); ax.legend()\n"
        "ax.set_ylabel('lift'); ax.set_title('Elasticity by subcategory: log-linear does not explode like the linear')\n"
        "plt.tight_layout(); plt.show()\n"
        "seg.round(3)"
    ),
    md(
        "**Honest trade-off:** the **linear** estimator overcorrects (lifts of 2.7× in "
        "some segments); the **log-linear** is robust (no explosions) but conservative "
        "(understates the level). Neither is perfect — the confounding is strong and "
        "the estimators are simple. Natural next step: Double ML."
    ),
])

# ------------------------------------------------------ NB 03: optimization discount
nb03 = _nb([
    md(
        "# 03 — Discount optimization\n\n"
        "**Question:** given the forecast (01) and the causal elasticity (02), which "
        "discount maximizes each SKU's profit?\n\n"
        "The objective function includes the **cost of dead stock** — without it, "
        "markdown would never pay off on pure margin."
    ),
    code(SETUP),
    code(
        "from src.elasticity.causal_elasticity import elasticity_by_segment\n"
        "from src.optimization.markdown_optimizer import optimize_panel, optimize_sku\n"
        "skus_dim = pd.read_parquet('data/synthetic/skus.parquet')\n"
        "elast = elasticity_by_segment(panel, 'subcategory')\n"
        "lift_map = dict(zip(elast.subcategory, elast.adjusted_loglinear))  # causal estimate, not the oracle"
    ),
    md("## Profit vs discount curve for a slow-moving SKU"),
    code(
        "depths = [0,0.1,0.2,0.3,0.4,0.5]\n"
        "from src.optimization.markdown_optimizer import _lift_for_depth, _margin\n"
        "price, cost, stock, vbase, lift50 = 200, 80, 60, 4, 1.8\n"
        "salv = 0.3*cost\n"
        "profits = []\n"
        "for d in depths:\n"
        "    lift=_lift_for_depth(d,lift50); sold=min(vbase*lift,stock); leftover=stock-sold\n"
        "    profits.append(sold*(price*(1-d)-cost)+leftover*(salv-cost))\n"
        "best=depths[int(np.argmax(profits))]\n"
        "plt.plot([f'{int(d*100)}%' for d in depths], profits, 'o-', color='#4C72B0')\n"
        "plt.axvline([f'{int(d*100)}%' for d in depths].index(f'{int(best*100)}%'), color='#55A868', ls='--', label=f'optimum: {int(best*100)}%')\n"
        "plt.ylabel('expected profit'); plt.xlabel('discount'); plt.legend()\n"
        "plt.title('Slow-moving SKU: profit maximizes at an interior discount'); plt.show()"
    ),
    md("## Panel recommendation: tailored discount by subcategory"),
    code(
        "snap = panel[panel.week==panel.week.max()-8].groupby('sku_id').first().reset_index()\n"
        "snap = snap.merge(skus_dim[['sku_id','cost','initial_stock']], on='sku_id', how='left', suffixes=('','_dim'))\n"
        "snap['stock']=snap['initial_stock'].clip(lower=1); snap['cost']=snap['cost_dim'].fillna(snap['cost'])\n"
        "st=panel.groupby('subcategory').apply(lambda g:g.sales.sum()/g.stock_start.replace(0,np.nan).sum(), include_groups=False)\n"
        "pred=snap['subcategory'].map(st).fillna(0.1).clip(0.02,0.5)\n"
        "res=optimize_panel(snap[['sku_id','subcategory','price','cost','stock']], pred, lift_map, segment_col='subcategory')\n"
        "tab=res.groupby('subcategory').recommended_discount.mean().sort_values()\n"
        "tab.plot(kind='barh', color='#DD8452'); plt.xlabel('avg recommended discount')\n"
        "plt.title('Tailored discount: fast movers get less'); plt.tight_layout(); plt.show()\n"
        "print(f'SKUs with markdown: {(res.recommended_discount>0).sum()}/{len(res)}')\n"
        "print(f'total gain vs status quo: {res.gain_vs_status_quo.sum():,.0f}')"
    ),
    md(
        "**Takeaway:** the optimizer recommends a **tailored** discount — concentrated "
        "on the items that actually sit, and zero for those that move on their own. "
        "This is the actionable output the whole pipeline produces."
    ),
])

for name, nb in [("01_forecast_sell_through.ipynb", nb01),
                 ("02_causal_elasticity.ipynb", nb02),
                 ("03_markdown_optimization.ipynb", nb03)]:
    path = NB_DIR / name
    nbf.write(nb, path)
    print(f"written: {path}")
