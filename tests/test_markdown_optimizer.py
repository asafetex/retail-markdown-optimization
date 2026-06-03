"""Testes das funcoes puras do optimizer de markdown (layer 3).

Focus: correct economic behavior and respect for guardrails — the parts where a
silent bug would cost real money.
"""

import numpy as np

from src.optimization.markdown_optimizer import (
    _lift_for_depth,
    _margin,
    optimize_sku,
)


def test_margin_no_discount():
    # margin with no discount: (200-80)/200 = 0.6
    assert abs(_margin(200, 80, 0.0) - 0.6) < 1e-9


def test_margin_with_discount_shrinks():
    # discount reduces the margin
    assert _margin(200, 80, 0.4) < _margin(200, 80, 0.0)


def test_margin_below_cost_is_negative():
    # vender muito abaixo do cost -> margin negativa
    assert _margin(100, 90, 0.5) < 0


def test_lift_monotonic_until_50():
    # lift grows with discount up to 50%
    lifts = [_lift_for_depth(d, 2.0) for d in [0.0, 0.2, 0.4, 0.5]]
    assert lifts == sorted(lifts)
    assert lifts[0] == 1.0  # no discount = no lift


def test_lift_saturates_after_50():
    # beyond 50% there is no additional volume gain
    assert _lift_for_depth(0.6, 2.0) == _lift_for_depth(0.5, 2.0)


def test_fast_seller_gets_no_markdown():
    # self-selling SKU (low stock, sells out at full price) -> 0% discount
    dec = optimize_sku(
        price=200, cost=80, volume_base=15, elasticity_lift_50=1.7, stock=12
    )
    assert dec.best_depth == 0.0


def test_dead_stock_gets_markdown():
    # slow-moving SKU (high stock, low sales) -> recommends discount > 0
    dec = optimize_sku(
        price=200, cost=80, volume_base=3, elasticity_lift_50=2.5, stock=60
    )
    assert dec.best_depth > 0.0


def test_margin_guardrail_blocks_deep_discount():
    # cost proximo do price: discount profundo violaria margin minima
    dec = optimize_sku(
        price=100,
        cost=80,
        volume_base=5,
        elasticity_lift_50=2.0,
        stock=50,
        margin_min=0.15,
    )
    # any discount > 0 would push margin < 15%, so it must stay at 0
    assert dec.best_depth == 0.0


def test_higher_lift_enables_deeper_discount():
    # higher elasticity justifies a deeper discount on the same slow-moving SKU
    low = optimize_sku(200, 80, 3, elasticity_lift_50=1.5, stock=60)
    high = optimize_sku(200, 80, 3, elasticity_lift_50=4.0, stock=60)
    assert high.best_depth >= low.best_depth
