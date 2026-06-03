"""Synthetic retail panel generator (SKU x store x week) for the
Predictive Markdown Optimization project.

The data is 100% synthetic. The parameters reflect TYPICAL, publicly understood
patterns of fashion retail (no numbers from any specific company):

  - Moderate markdown (20-50%) tends to raise sell-velocity.
  - Deep markdown (>50%) saturates: burns margin without proportional volume gain.
  - Closed footwear (boot, loafer) usually turns better; summer items
    (sandal, slipper) sit longer and rely more on promotion.
  - Seasonality per subcategory (summer vs winter).
  - Life cycle: sales fall after the initial peak.

No proprietary data, number or identifier was used. The values below are
ILLUSTRATIVE, chosen so the simulator produces realistic dynamics.

Output: long panel (one row per SKU x store x week) + a SKU table.

Usage:
    python src/synthetic/generate_retail_panel.py --n-skus 2000 --n-weeks 52 --out data/synthetic/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --- domain parameters (ILLUSTRATIVE, typical fashion-retail pattern) ---

SUBCATEGORIES = {
    # subcat: (sell_through_base, seasonal_peak_week, seasonal_amplitude)
    "boot": (0.17, 22, 0.9),     # winter, tends to turn well
    "loafer": (0.16, 18, 0.6),   # closed
    "pump": (0.15, 40, 0.7),
    "flat": (0.18, 36, 0.5),
    "sandal": (0.10, 48, 1.0),   # summer, sits longer, promo-dependent
    "slipper": (0.11, 50, 1.0),  # summer
}

REGIONS = {
    # region: markdown_sensitivity (promo-dependence, illustrative values)
    "southeast": 0.85,
    "south": 0.90,
    "northeast": 1.20,    # regions with higher promo dependence
    "midwest": 1.25,
    "north": 1.10,
}

LIFECYCLE_STAGES = ["newness", "core", "essential"]  # pyramid level

# illustrative elasticity curve: velocity lift per discount range
# (depth -> multiplier over base velocity)
def markdown_lift(depth: float, region_sensitivity: float) -> float:
    """Velocity lift given the discount (illustrative retail curve).

    depth=0 -> 1.0 (no effect); 20-50% -> ~1.85; >50% -> saturates/declines.
    """
    if depth <= 0.0:
        return 1.0
    if depth <= 0.50:
        # grows to ~+85% in the middle of the 20-50% range
        base_lift = 1.0 + 1.75 * depth  # depth=0.5 -> 1.875
    else:
        # beyond 50%, saturates: burns margin without gaining volume
        base_lift = 1.0 + 1.75 * 0.50 - 0.3 * (depth - 0.50)
    # region modulates the sensitivity
    return 1.0 + (base_lift - 1.0) * region_sensitivity


def _seasonal_index(week: int, peak_week: int, amplitude: float) -> float:
    """Seasonal index [1-amp, 1+amp] as a cosine centered on the peak."""
    phase = 2 * np.pi * (week - peak_week) / 52.0
    return 1.0 + amplitude * np.cos(phase)


def _make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_skus(rng: np.random.Generator, n_skus: int) -> pd.DataFrame:
    """Generates the SKU dimension with static attributes."""
    subcats = rng.choice(list(SUBCATEGORIES), size=n_skus)
    cost = rng.gamma(3.0, 40.0, n_skus).round(2)
    markup = rng.uniform(2.2, 3.2, n_skus)
    price = (cost * markup).round(2)
    return pd.DataFrame(
        {
            "sku_id": [f"SKU{i:06d}" for i in range(n_skus)],
            "subcategory": subcats,
            "pyramid_level": rng.choice(LIFECYCLE_STAGES, n_skus, p=[0.3, 0.5, 0.2]),
            "cost": cost,
            "price": price,
            "initial_stock": rng.integers(5, 120, n_skus),
            "launch_week": rng.integers(0, 30, n_skus),
        }
    )


def generate_panel(
    n_skus: int = 2000, n_weeks: int = 52, n_stores: int = 8, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generates the long SKU x store x week panel with demand + markdown decisions."""
    rng = _make_rng(seed)
    skus = generate_skus(rng, n_skus)
    stores = rng.choice(list(REGIONS), size=n_stores)
    store_ids = [f"L{j:03d}" for j in range(n_stores)]

    rows = []
    for _, sku in skus.iterrows():
        st_base, peak, amp = SUBCATEGORIES[sku.subcategory]
        for j, store in enumerate(store_ids):
            region = stores[j]
            sens = REGIONS[region]
            stock = int(sku.initial_stock)
            applied_depth = 0.0  # current discount (simple slow-mover policy)
            days_without_sale = 0
            for week in range(n_weeks):
                if week < sku.launch_week:
                    continue
                weeks_of_life = week - sku.launch_week
                if stock <= 0:
                    continue

                # base demand WITHOUT discount: sell-through * seasonality * cycle
                seasonal = _seasonal_index(week, peak, amp)
                lifecycle = np.exp(-max(0, weeks_of_life - 8) / 20.0)  # falls after peak
                lam_base = max(st_base * seasonal * lifecycle * stock * 0.15, 0.0)

                # causal lift of the current discount (elasticity ground-truth)
                lift = markdown_lift(applied_depth, sens)
                lam_obs = lam_base * lift

                # observed sales (with current discount) and counterfactual (without)
                sales = min(int(rng.poisson(lam_obs)), stock)
                # counterfactual: what would sell WITHOUT discount, same SKU/week
                sales_cf_no_disc = min(int(rng.poisson(lam_base)), stock)

                revenue = sales * sku.price * (1 - applied_depth)
                full_price = sales if applied_depth == 0 else 0

                rows.append(
                    {
                        "sku_id": sku.sku_id,
                        "store_id": store,
                        "region": region,
                        "subcategory": sku.subcategory,
                        "pyramid_level": sku.pyramid_level,
                        "week": week,
                        "weeks_of_life": weeks_of_life,
                        "price": sku.price,
                        "cost": sku.cost,
                        "applied_discount": round(applied_depth, 2),
                        "stock_start": stock,
                        "sales": sales,
                        "revenue": round(revenue, 2),
                        "full_price_units": full_price,
                        "seasonal_index": round(seasonal, 3),
                        "days_without_sale": days_without_sale * 7,
                        # --- causal ground-truth (evaluation only, never a feature) ---
                        "lift_true": round(lift, 4),
                        "sales_cf_no_discount": sales_cf_no_disc,
                        "lam_base": round(lam_base, 4),
                    }
                )

                stock -= sales
                days_without_sale = 0 if sales > 0 else days_without_sale + 1

                # reactive markdown policy (heuristic):
                # if slow-moving (lots of stock late in the cycle), apply a discount
                weeks_of_stock = stock / max(sales, 0.5)
                if weeks_of_life >= 12 and weeks_of_stock > 15 and applied_depth < 0.4:
                    applied_depth = min(applied_depth + 0.2, 0.4)

    panel = pd.DataFrame(rows)
    return skus, panel


def save(skus: pd.DataFrame, panel: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    skus.to_parquet(out_dir / "skus.parquet", index=False)
    panel.to_parquet(out_dir / "panel_sku_store_week.parquet", index=False)
    panel.head(500).to_csv(out_dir / "panel_sample.csv", index=False)
    print(f"written: skus.parquet ({len(skus)} SKUs)")
    print(f"written: panel_sku_store_week.parquet ({len(panel)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generates a synthetic retail panel.")
    parser.add_argument("--n-skus", type=int, default=2000)
    parser.add_argument("--n-weeks", type=int, default=52)
    parser.add_argument("--n-stores", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()
    skus, panel = generate_panel(
        n_skus=args.n_skus, n_weeks=args.n_weeks, n_stores=args.n_stores, seed=args.seed
    )
    save(skus, panel, args.out)


if __name__ == "__main__":
    main()
