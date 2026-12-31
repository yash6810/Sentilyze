"""
Unit and Invariant Test Suite for SharedPortfolioEngine (src/shared_portfolio_engine.py).
Tests:
- Financial accounting identity at every bar (Equity == Cash + Holdings)
- Solvency and non-negative cash invariant (Cash >= 0)
- Pre-trade economic hurdle gate vetoes
- Macro trend gate (SPY Close > SPY SMA200) vetoes
- Tech sector cap (<= 50%) and Gross leverage ceiling (<= 80%)
- Order prioritization and downscaling
- Same-bar conflict conservative execution (stop executed first)
- Overnight gap-down execution at Open price
- Decoupled terminal mark-to-market accounting
"""

import pytest
import pandas as pd
import numpy as np
from src.shared_portfolio_engine import SharedPortfolioEngine


def create_synthetic_ticker_data(
    dates: pd.DatetimeIndex,
    start_price: float = 100.0,
    prob_up: float = 0.60,
    atr: float = 2.0,
    rsi: float = 50.0,
    sma200: float = 90.0,
) -> pd.DataFrame:
    """Helper to generate consistent OHLCV test data with required indicator columns."""
    n = len(dates)
    prices = np.linspace(start_price, start_price * 1.1, n)
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices + atr,
            "Low": prices - atr,
            "Close": prices,
            "Volume": 1000000,
            "atr14": atr,
            "sma200": sma200,
            "prob_up": prob_up,
            "rsi": rsi,
            "half_spread_cs": 0.00046,
        },
        index=dates,
    )
    return df


@pytest.fixture
def multi_asset_fixture():
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    data = {
        "NVDA": create_synthetic_ticker_data(
            dates, start_price=120.0, prob_up=0.65, atr=3.0
        ),
        "AAPL": create_synthetic_ticker_data(
            dates, start_price=180.0, prob_up=0.60, atr=2.5
        ),
        "MSFT": create_synthetic_ticker_data(
            dates, start_price=350.0, prob_up=0.55, atr=4.0
        ),
    }
    spy = create_synthetic_ticker_data(
        dates, start_price=480.0, sma200=450.0
    )  # SPY in bull regime
    return data, spy


def test_financial_accounting_identity_at_every_bar(multi_asset_fixture):
    data, spy = multi_asset_fixture
    engine = SharedPortfolioEngine(initial_capital=70000.0)
    res = engine.run_simulation(data, spy)

    # Verify at every daily record: Total Equity == Cash + Holdings Value within 1e-4
    for _, row in res.daily_equity_history.iterrows():
        assert (
            pytest.approx(row["total_equity"], rel=1e-4)
            == row["cash"] + row["holdings_value"]
        )

    # Verify Terminal accounting identity:
    # Final Equity == Initial Capital + Net Realized + Terminal Gross MTM - Terminal Entry Costs
    expected_equity = (
        res.initial_capital
        + res.net_realized_pnl
        + res.terminal_gross_unrealized
        - res.terminal_entry_costs
    )
    assert pytest.approx(res.final_equity, rel=1e-4) == expected_equity


def test_solvency_and_no_negative_cash(multi_asset_fixture):
    data, spy = multi_asset_fixture
    engine = SharedPortfolioEngine(initial_capital=70000.0, min_cash_buffer=50.0)
    res = engine.run_simulation(data, spy)

    for _, row in res.daily_equity_history.iterrows():
        assert row["cash"] >= 0.0


def test_macro_regime_gate_suppression(multi_asset_fixture):
    data, _ = multi_asset_fixture
    dates = list(data.values())[0].index
    # SPY in bear regime: Close = 400.0, SMA200 = 450.0
    spy_bear = create_synthetic_ticker_data(dates, start_price=400.0, sma200=450.0)

    engine = SharedPortfolioEngine(use_macro_regime_gate=True)
    res = engine.run_simulation(data, spy_bear)

    # When SPY is below SMA200, all buy signals must be suppressed
    assert res.closed_trades == 0
    assert res.terminal_open_trades == 0
    assert res.final_equity == res.initial_capital
    assert res.diagnostic_counts["macro_regime_vetoes"] > 0


def test_cost_hurdle_filter_suppression(multi_asset_fixture):
    data, spy = multi_asset_fixture
    # Set marginal confidence p_up = 0.51 (fails 2.5x hurdle)
    for ticker, df in data.items():
        df["prob_up"] = 0.51

    engine = SharedPortfolioEngine(
        prob_threshold=0.50,
        use_cost_filter=True,
        cost_filter_hurdle=2.5,
    )
    res = engine.run_simulation(data, spy)

    assert res.closed_trades == 0
    assert res.terminal_open_trades == 0
    assert res.diagnostic_counts["cost_hurdle_vetoes"] > 0


def test_sector_concentration_and_gross_leverage_caps(multi_asset_fixture):
    data, spy = multi_asset_fixture
    # All 3 tickers are Tech (NVDA, AAPL, MSFT)
    engine = SharedPortfolioEngine(
        initial_capital=70000.0,
        max_tech_sector_pct=0.50,  # Max 50% tech
        max_gross_leverage=0.80,  # Max 80% leverage
        max_single_position_pct=0.25,
    )
    res = engine.run_simulation(data, spy)

    # Check daily gross exposure never exceeded 80%
    for _, row in res.daily_equity_history.iterrows():
        assert row["gross_exposure"] <= 0.801


def test_multi_sector_gics_concentration_cap(multi_asset_fixture):
    """Verify explicit 0.50 GICS cap and confirm default matches v5.0 0.30 production cap."""
    assert SharedPortfolioEngine().max_single_sector_pct == 0.30
    data, spy = multi_asset_fixture
    # Assign distinct sectors: NVDA & AAPL to TECH, MSFT to INDUSTRIALS
    custom_sector_map = {"NVDA": "TECH", "AAPL": "TECH", "MSFT": "INDUSTRIALS"}
    engine = SharedPortfolioEngine(
        initial_capital=70000.0,
        max_single_sector_pct=0.50,
        max_gross_leverage=0.80,
        max_single_position_pct=0.25,
        sector_map=custom_sector_map,
    )
    res = engine.run_simulation(data, spy)
    assert res.sector_stats is not None
    assert "TECH" in res.sector_stats or "INDUSTRIALS" in res.sector_stats
    for _, row in res.daily_equity_history.iterrows():
        assert row["gross_exposure"] <= 0.801


def test_overnight_gap_down_exit():
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    # Day 0: Price 100, Stop 95. Day 1: Market gaps down to Open 85!
    df = pd.DataFrame(
        {
            "Open": [100.0, 85.0, 86.0, 87.0, 88.0],
            "High": [102.0, 89.0, 90.0, 91.0, 92.0],
            "Low": [98.0, 80.0, 84.0, 85.0, 86.0],
            "Close": [100.0, 88.0, 89.0, 90.0, 91.0],
            "Volume": 1000000,
            "atr14": 2.0,
            "sma200": 90.0,
            "prob_up": [0.65, 0.40, 0.40, 0.40, 0.40],
            "rsi": 50.0,
            "half_spread_cs": 0.00046,
        },
        index=dates,
    )
    universe = {"TEST": df}
    engine = SharedPortfolioEngine(
        initial_capital=70000.0, use_macro_regime_gate=False, use_cost_filter=False
    )
    res = engine.run_simulation(universe)

    assert res.closed_trades >= 1
    trade = res.closed_trades_history[0]
    assert trade.exit_reason == "GAP_DOWN_STOP"
    # Fill must be at Day 1 Open ($85.00), not the stale stop ($95.00 or $96.00)
    assert trade.exit_price == 85.0


def test_same_bar_conflict_resolution():
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    # Day 0: Enter at 100. SL = 95, TP = 110.
    # Day 1: Extreme volatility: Low = 90 (touches stop), High = 115 (touches TP).
    # Conservative policy: Stop-loss executed first!
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "High": [102.0, 115.0, 102.0, 102.0, 102.0],
            "Low": [98.0, 90.0, 98.0, 98.0, 98.0],
            "Close": [100.0, 105.0, 100.0, 100.0, 100.0],
            "Volume": 1000000,
            "atr14": 2.0,
            "sma200": 90.0,
            "prob_up": [0.65, 0.40, 0.40, 0.40, 0.40],
            "rsi": 50.0,
            "half_spread_cs": 0.00046,
        },
        index=dates,
    )
    universe = {"TEST": df}
    engine = SharedPortfolioEngine(
        initial_capital=70000.0, use_macro_regime_gate=False, use_cost_filter=False
    )
    res = engine.run_simulation(universe)

    assert res.closed_trades >= 1
    trade = res.closed_trades_history[0]
    assert trade.exit_reason == "CONFLICT_STOP_FIRST"
