"""
Unit test suite for institutional risk-constrained position sizing (src/position_sizing.py).
"""

import pytest
from src.position_sizing import calculate_risk_constrained_shares


def test_standard_equity_sizing():
    # Equity = $10,000, Cash = $10,000, Entry = $100, Stop = $90 (delta = $10)
    # Risk budget = 2% of $10,000 = $200. N_risk = 200 / 10 = 20 shares.
    # Exposure cap = 25% of $10,000 = $2,500. N_exposure = 2500 / 100 = 25 shares.
    # Cash limit = ($10,000 - $1,000) / (100 * 1.01) = 9000 / 101 = 89.1 shares.
    # Min = 20 shares.
    shares = calculate_risk_constrained_shares(
        ticker="AAPL",
        entry_price=100.0,
        stop_loss_price=90.0,
        total_equity=10000.0,
        available_cash=10000.0,
        risk_fraction=0.02,
        max_position_equity_pct=0.25,
        cash_buffer=1000.0,
    )
    assert isinstance(shares, int)
    assert shares == 20


def test_exposure_bound_dominance():
    # Stop distance is tiny ($1), so N_risk would be 200 / 1 = 200 shares ($20,000).
    # But exposure cap (25% = $2,500) restricts it to 25 shares.
    shares = calculate_risk_constrained_shares(
        ticker="AAPL",
        entry_price=100.0,
        stop_loss_price=99.0,
        total_equity=10000.0,
        available_cash=10000.0,
        risk_fraction=0.02,
        max_position_equity_pct=0.25,
        cash_buffer=1000.0,
    )
    assert shares == 25


def test_cash_bound_dominance():
    # Only $1,500 cash available ($1,000 moat => $500 spendable).
    # N_cash = 500 / 101 = 4 shares.
    shares = calculate_risk_constrained_shares(
        ticker="AAPL",
        entry_price=100.0,
        stop_loss_price=90.0,
        total_equity=10000.0,
        available_cash=1500.0,
        risk_fraction=0.02,
        max_position_equity_pct=0.25,
        cash_buffer=1000.0,
    )
    assert shares == 4


def test_non_positive_stop_distance_fails_closed():
    # Stop >= Entry
    shares = calculate_risk_constrained_shares(
        ticker="AAPL",
        entry_price=100.0,
        stop_loss_price=105.0,
        total_equity=10000.0,
        available_cash=10000.0,
    )
    assert shares == 0


def test_zero_cash_fails_closed():
    shares = calculate_risk_constrained_shares(
        ticker="AAPL",
        entry_price=100.0,
        stop_loss_price=90.0,
        total_equity=10000.0,
        available_cash=500.0,  # Below $1,000 cash moat
        cash_buffer=1000.0,
    )
    assert shares == 0


def test_gap_protected_sizing_dampens_shares():
    # Equity = $10,000, Delta = $10, ATR = $5
    # Baseline: N_risk = 200 / 10 = 20 shares
    # Gap-Protected (gamma=1.0): N_risk = 200 / (10 + 5) = 200 / 15 = 13 shares
    shares_base = calculate_risk_constrained_shares(
        ticker="AAPL",
        entry_price=100.0,
        stop_loss_price=90.0,
        total_equity=10000.0,
        available_cash=10000.0,
        gamma_gap=0.0,
    )
    assert shares_base == 20

    shares_gap = calculate_risk_constrained_shares(
        ticker="AAPL",
        entry_price=100.0,
        stop_loss_price=90.0,
        total_equity=10000.0,
        available_cash=10000.0,
        atr14=5.0,
        gamma_gap=1.0,
    )
    assert shares_gap == 13
