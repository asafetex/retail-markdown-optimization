# Predictive Markdown Optimization for Fashion Retail

> An end-to-end pipeline that decides **how much to discount each product** in a
> fashion retail network: it forecasts sell-through, estimates the **causal** price
> elasticity (correcting the bias that fools naive analysis), and recommends the
> discount that maximizes profit while accounting for the cost of dead stock.

[![CI](https://github.com/asafetex/retail-markdown-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/asafetex/retail-markdown-optimization/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11+-blue)](.)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Executive dashboard](docs/images/00_executive_dashboard.png)

---

## The business problem

Every fashion retailer faces the same weekly decision: **what discount should each
SKU get?** Getting it wrong is expensive both ways:

- Discounting an item that would have sold at full price → **margin thrown away**.
- Not discounting an item that will end up dead at season's end → **stranded
  inventory** (later liquidated at a fraction of cost, or written off entirely).

A markdown engine has to answer, per SKU × store: *will it sell on its own, or does
it need a push? And if it does, what discount pays for itself?*

## The solution in three layers

```
  [1] FORECAST            [2] CAUSAL ELASTICITY          [3] OPTIMIZATION
  sell-through (8w)   →   how much discount moves sales →  discount that
  (Gradient Boosting)     (removes confounding)            maximizes profit
```

| Layer | Question | Technique | Result (synthetic data) |
|-------|----------|-----------|-------------------------|
| **1. Forecast** | How fast will it sell? | Gradient Boosting, walk-forward **with embargo** | MAE **0.046** vs baseline 0.132 → **66% better**; R² **0.80** |
| **2. Elasticity** | Does discount move sales? | Causal adjustment (linear + **log-linear**) | naive gets the sign wrong; adjustment recovers lift > 1 |
| **3. Optimization** | Which discount? | argmax profit w/ dead-stock cost + **sensitivity analysis** | the decision depends on the layer-2 estimator |

Each layer also has a **visual notebook** in [`notebooks/`](notebooks/) and the whole
thing runs together via `python run_pipeline.py`.

## ⭐ The core idea: causal elasticity, not correlation

![Causal elasticity](docs/images/02_elasticity.png)

In retail, **discounts are not random** — they are applied precisely to the items
that are already moving slowly. This confounds the analysis: the raw correlation
says *discounts reduce sales* (because discounted items are, by construction, the
slow movers).

This is the difference between a junior and a senior read of the data:

```
naive (correlation):       0.71×   →  "discount CUTS sales by 29%"     ❌ confounded
adjusted linear:           1.42×   →  recovers the sign, but overcorrects per segment
adjusted log-linear:       1.15×   →  robust per segment, but conservative
ground-truth (simulator):  1.74×   →  the true effect built into the simulator
```

The causal adjustment recovers the correct sign (discount **increases** sales).
And the project doesn't stop at a pretty number — it shows the **trade-off between
two estimators**: a linear regression overcorrects/explodes in some segments; the
log-linear model (the correct multiplicative structure) is robust but conservative.
**Neither is perfect** — the confounding is strong and the estimators are simple.

It goes one step further: layer 3 runs a **sensitivity analysis** showing how the
choice of estimator propagates all the way to the business decision (hundreds of
SKUs flagged for markdown under the linear estimator, almost none under the
conservative log-linear one). The business decision is sensitive to the causal
bias — knowing that is what separates modeling from deciding.

## Forecast & optimization

![Forecast](docs/images/01_forecast.png)

![Optimization](docs/images/03_optimization.png)

## How to run

```bash
git clone <repo> && cd retail-markdown-optimization
pip install -r requirements.txt

# 1. generate the synthetic panel (SKU x store x week) — no external dependency
python src/synthetic/generate_retail_panel.py --n-skus 1500 --out data/synthetic/

# 2. run the full pipeline (all three layers, with metrics)
python run_pipeline.py

# 3. regenerate the dashboard images
python generate_dashboard.py

# 4. visual notebooks
jupyter lab notebooks/

# 5. tests
python -m pytest tests/ -q
```

## Project layout

```
retail-markdown-optimization/
├── README.md
├── requirements.txt
├── run_pipeline.py              # runs all three layers and prints metrics
├── generate_dashboard.py        # renders the PNG dashboards in docs/images/
├── build_notebooks.py           # (re)builds the visual notebooks via nbformat
├── data/synthetic/              # generated (gitignored)
├── docs/
│   ├── images/                  # dashboard PNGs rendered for this README
│   └── methodology.md           # assumptions, confounding, declared limitations
├── notebooks/                   # 01-03: executed visual narrative
├── src/
│   ├── synthetic/               # synthetic retail-panel generator
│   ├── features/                # leakage-free feature engineering
│   ├── forecasting/             # layer 1: sell-through forecast
│   ├── elasticity/              # layer 2: causal elasticity (the core)
│   └── optimization/            # layer 3: discount optimization
└── tests/                       # 18 tests (strong anti-leakage + elasticity + economics)
```

## Methodological honesty (what I do NOT hide)

- **100% synthetic data**, with parameters reflecting typical fashion-retail
  dynamics (elasticity, seasonality, life cycle). It demonstrates **method**, not
  production numbers. The clean R² (0.80) reflects clean data — stated, not sold as
  magic.
- **Walk-forward with embargo**: because the target is an 8-week future window, the
  training set excludes the 8 weeks adjacent to the test window. Without it, the
  training target bleeds into the test set and the metric inflates silently. The
  embargo is what makes the validation honest — and it's the first question a
  forecasting interviewer asks.
- **The causal adjustment is a starting point**, not the state of the art. The
  aggregate error is small, but per segment the estimators show residual bias —
  documented in [docs/methodology.md](docs/methodology.md) with the evolution path
  (log-multiplicative model, Double ML).
- **Layer 3 consumes the causal estimate**, not the simulator's ground-truth —
  mirroring what would exist in production.
- **Two methodological bugs were caught and fixed** during development (boundary
  leakage in the walk-forward; an optimizer that ignored dead-stock cost). They're
  documented, not swept under the rug.

## Stack

`Python` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `pytest`

## License

Released under the [MIT License](LICENSE).
