# Methodology & decisions

> Methodological honesty is the point of this project. This page states the
> assumptions, limitations and conscious trade-offs — nothing is hidden.

## Synthetic data

The whole dataset is produced by `src/synthetic/generate_retail_panel.py`. The
parameters reflect dynamics that are typical and publicly understood in fashion
retail (no company-specific numbers):

| Injected parameter | Where | Value |
|--------------------|-------|-------|
| Moderate markdown (20-50%) | `markdown_lift` | raises sell-velocity |
| Deep markdown (>50%) | `markdown_lift` | saturates: burns margin without proportional volume |
| Closed footwear (boot, loafer) | `SUBCATEGORIES` | tends to move on its own |
| Summer items (sandal, flat) | `SUBCATEGORIES` | sit longer, more promo-dependent |
| Seasonality per subcategory | `_seasonal_index` | cosine centered on the peak |
| Life-cycle decay | `lifecycle` | sales fall after the initial peak |

The values are illustrative, chosen so the simulator produces realistic dynamics.

## The central trap: discount is NOT random (confounding)

In retail, markdown is applied **reactively** to SKUs that are already sitting.
So discount and low sales share a common cause (the slow movement). The raw
correlation between discount and sales gets **inverted**: it looks like discount
reduces sales.

The generator reproduces this on purpose (reactive policy in `generate_panel`) and
embeds the **causal ground-truth** (`lift_real`, `vendas_cf_sem_desconto`) so the
correction can be validated. Layer 2 shows:

- **naive** (correlation): lift < 1 → "discount reduces sales" (wrong).
- **adjusted** (controls confounders): lift > 1 → recovers the real signal.
- **ground-truth**: the true lift built into the simulator.

This is the key lesson: the difference between an analyst who reports correlation
and one who isolates the causal effect.

## Two causal estimators — and the trade-off between them

The effect of discount is **multiplicative** (a lift), not additive. So the module
implements and compares two estimators:

- **`adjusted_lift_linear`**: regression `sales ~ discount + confounders`, reading
  `treated/base` as a ratio. It fixes the sign, but because the model is additive
  it **overcorrects** in segments with strong interaction (lifts up to ~2.7×).
- **`adjusted_lift_loglinear`** (default): regression `log(sales+1) ~ discount +
  confounders`; the lift is `exp(coef · depth)`, aligned with the multiplicative
  structure. It is **robust** (no explosions, lower per-segment error) but
  **conservative** (it understates the level).

Neither is perfect — they trade one bias (overcorrection) for another
(understatement). That's honest: the confounding is strong and the estimators are
simple. The evolution path is Double ML / matching / meta-learners.

### Propagation to the decision (sensitivity)

Layer 3 runs the optimization under **both** estimators (and under the
ground-truth, as a ceiling). The result shows the business decision is **sensitive
to the estimator bias**: the linear estimator flags markdown for a large share of
SKUs; the conservative log-linear one barely flags any. Knowing that the choice of
causal estimator changes the action — and by how much — is the heart of the project.

## Why dead-stock cost matters in Layer 3

A first version of the optimizer only weighed margin × volume and **never**
recommended a discount — because with a moderate lift the margin loss almost always
beats the volume gain. That's mathematically correct but unrealistic: it ignores
that **unsold inventory at season's end is a loss** (liquidation recovers only a
fraction of cost). The final objective includes the salvage value of leftover
stock — so markdown pays off for slow movers but not for items that turn on their
own. This was a conceptual bug found and fixed during development (documented for
honesty).

## Honest validation

- Forecast: **walk-forward** (temporal) validation, never a random split.
- **Horizon embargo**: since the target spans 8 future weeks, training excludes the
  `embargo_weeks` weeks immediately before the test window. Without the embargo, the
  training target leaks into the test window (boundary leakage) and inflates R².
- Explicit baseline (per-subcategory mean) before reporting the model.
- Anti-leakage: velocity features use `[t-window, t-1]` (via `shift(1)`); state
  features known at decision time (stock, weeks-of-life, current discount, seasonal
  index) use the value at `t` — correct, since they are observable when the markdown
  decision is made.
- Elasticity validated against the embedded counterfactual ground-truth.

## Limitations

- Synthetic data is cleaner than a real catalog (no typos, no extreme imbalance).
  R² ~0.80 reflects that — it demonstrates **method**, not transferable numbers.
- The causal correction via regression is a starting point, not the state of the art.

## Future work

- **Double ML / matching** for the causal estimate, replacing the simple regression
  — would remove the overcorrect (linear) vs understate (log-linear) trade-off.
- **Debiasing the log-linear** estimator (Duan smearing) to reduce the conservative
  bias without losing per-segment robustness.
- **Percentage uplift** in Layer 3, alongside the absolute figure.
- **Price-conditional forecast**: today Layer 1 forecasts sell-through and Layer 2
  estimates elasticity separately; merging them into a single price-response model
  is the natural next step.
