"""
Unit test suite for Pre-Trade Economic Cost Hurdle Filter (src/cost_filter.py).
Verifies expected return calculation, round-trip friction formulation,
hurdle rejections, volatility passes, and boundary conditions.
"""

import pytest
from src.cost_filter import CostAwareTradeFilter


def test_cost_filter_initialization_defaults():
    filter_gate = CostAwareTradeFilter()
    assert filter_gate.hurdle_multiplier == 2.5
    assert pytest.approx(filter_gate.slippage_base) == 0.0001
    assert pytest.approx(filter_gate.sec_fee_rate) == 0.0000278
    assert filter_gate.diagnostics.total_evaluated == 0


def test_roundtrip_friction_calculation():
    filter_gate = CostAwareTradeFilter(
        hurdle_multiplier=2.5,
        slippage_base_bps=1.0,
        sec_fee_rate=0.0000278,
        finra_taf_per_share=0.000166,
    )
    # Entry price: $100.00, half_spread_cs: 0.0005 (5 bps)
    # 2 * (0.0005 + 0.0001) = 0.00120 (12 bps)
    # SEC fee: 0.0000278
    # FINRA TAF: 0.000166 / 100 = 0.00000166
    # Total friction: 0.00122946
    friction = filter_gate.estimate_roundtrip_friction(
        half_spread_cs=0.0005, entry_price=100.0
    )
    expected = 2.0 * (0.0005 + 0.0001) + 0.0000278 + (0.000166 / 100.0)
    assert pytest.approx(friction, rel=1e-5) == expected


def test_expected_return_formula():
    filter_gate = CostAwareTradeFilter(atr_conditional_scale=0.85)
    # p_up = 0.60 => conviction = 2 * (0.60 - 0.50) = 0.20
    # price = $100.0, atr14 = $2.50
    # vol_scale = 0.85 * (2.5 / 100) = 0.85 * 0.025 = 0.02125
    # E[R] = 0.20 * 0.02125 = 0.00425 (42.5 bps)
    exp_ret = filter_gate.estimate_expected_return(
        p_up=0.60, entry_price=100.0, atr14=2.5
    )
    assert pytest.approx(exp_ret, rel=1e-5) == 0.00425


def test_hurdle_admission_positive_edge():
    filter_gate = CostAwareTradeFilter(hurdle_multiplier=2.5)
    # p_up = 0.65 (strong conviction), entry = $100.0, atr14 = $3.0 (3% ATR)
    # E[R] = 2 * (0.15) * 0.85 * (3 / 100) = 0.30 * 0.0255 = 0.00765
    # Friction ~ 0.00123 => Hurdle = 2.5 * 0.00123 = 0.003075
    # E[R] (0.00765) > Hurdle (0.003075) => PASS
    res = filter_gate.evaluate(
        ticker="NVDA",
        p_up=0.65,
        entry_price=100.0,
        atr14=3.0,
        half_spread_cs=0.0005,
    )
    assert res.admitted is True
    assert res.reason == "ADMITTED"
    assert filter_gate.diagnostics.total_admitted == 1
    assert filter_gate.diagnostics.total_suppressed == 0


def test_hurdle_rejection_low_conviction():
    filter_gate = CostAwareTradeFilter(hurdle_multiplier=2.5)
    # Marginal signal: p_up = 0.51 (almost coin flip)
    # E[R] = 2 * 0.01 * 0.85 * (1.5 / 100) = 0.02 * 0.01275 = 0.000255 (2.55 bps)
    # Friction ~ 0.00123 => Hurdle = 2.5 * 0.00123 = 0.003075 (30.75 bps)
    # E[R] < Hurdle => REJECT
    res = filter_gate.evaluate(
        ticker="AAPL",
        p_up=0.51,
        entry_price=100.0,
        atr14=1.5,
        half_spread_cs=0.0005,
    )
    assert res.admitted is False
    assert "BELOW_HURDLE" in res.reason
    assert filter_gate.diagnostics.total_suppressed == 1
    assert filter_gate.diagnostics.total_admitted == 0


def test_boundary_conditions_and_nans():
    filter_gate = CostAwareTradeFilter()
    # Negative price
    res_neg = filter_gate.evaluate(
        "TEST", p_up=0.60, entry_price=-10.0, atr14=1.0, half_spread_cs=0.0005
    )
    assert res_neg.admitted is False
    assert res_neg.reason == "INVALID_ENTRY_PRICE"

    # NaN conviction
    res_nan = filter_gate.evaluate(
        "TEST", p_up=float("nan"), entry_price=100.0, atr14=1.0, half_spread_cs=0.0005
    )
    assert res_nan.admitted is False

    # p_up <= 0.50 should result in 0 expected return and rejection
    res_under = filter_gate.evaluate(
        "TEST", p_up=0.48, entry_price=100.0, atr14=2.0, half_spread_cs=0.0005
    )
    assert res_under.expected_return == 0.0
    assert res_under.admitted is False


def test_reset_diagnostics():
    filter_gate = CostAwareTradeFilter()
    filter_gate.evaluate(
        "NVDA", p_up=0.65, entry_price=100.0, atr14=3.0, half_spread_cs=0.0005
    )
    filter_gate.evaluate(
        "AAPL", p_up=0.51, entry_price=100.0, atr14=1.5, half_spread_cs=0.0005
    )
    assert filter_gate.diagnostics.total_evaluated == 2
    filter_gate.reset_diagnostics()
    assert filter_gate.diagnostics.total_evaluated == 0
    assert len(filter_gate.diagnostics.admitted_orders) == 0
    assert len(filter_gate.diagnostics.suppressed_orders) == 0


def test_structural_volatility_floor_filter():
    """Verify that candidate signals with ATR14/Price < 1.25% are rejected by volatility floor."""
    filter_gate = CostAwareTradeFilter(min_atr_pct=0.0125)

    # 1. Low volatility asset (e.g. PG): Price = $150.0, ATR14 = $1.50 => 1.0% ATR (< 1.25%)
    # Even with high AI probability (0.75), it must be rejected
    res_low_vol = filter_gate.evaluate(
        ticker="PG",
        p_up=0.75,
        entry_price=150.0,
        atr14=1.50,
        half_spread_cs=0.0002,
    )
    assert res_low_vol.admitted is False
    assert res_low_vol.reason == "VOLATILITY_BELOW_MINIMUM_HURDLE"

    # 2. Sufficient volatility asset: Price = $150.0, ATR14 = $3.00 => 2.0% ATR (>= 1.25%)
    res_high_vol = filter_gate.evaluate(
        ticker="CAT",
        p_up=0.65,
        entry_price=150.0,
        atr14=3.00,
        half_spread_cs=0.0002,
    )
    assert res_high_vol.admitted is True
    assert res_high_vol.reason == "ADMITTED"
