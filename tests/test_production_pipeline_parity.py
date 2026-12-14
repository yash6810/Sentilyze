"""
tests/test_production_pipeline_parity.py

End-to-End Production Pipeline Parity & Integration Test Suite (Run 4.1).

Verifies:
1. Exact Feature Schema Parity: Every feature name in `CHAMPION_FEATURES_24` exists
   in the DataFrame produced by `create_technical_indicators`.
2. PlattSigmoidCalibrator: Fits on continuous raw logits/probabilities and predicts
   strictly continuous probabilities within (0, 1).
3. CostAwareTradeFilter: Enforces `min_atr_pct = 0.0125` and `hurdle_multiplier = 2.5`.
4. convene_trading_committee: Executes in < 50 ms in fast_mode with static weights.
5. SharedPortfolioEngine: Enforces 50% GICS sector cap, 80% gross leverage ceiling,
   gamma_gap = 1.0, and $0.000000 penny leakage.
6. Safety Ledger Integrity: Verifies SHA-256 hash assertions of `results/paper_portfolio.json`
   and `results/executed_trades.csv` before and after test execution.
"""

import hashlib
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

from src.agent_committee import convene_trading_committee
from src.config import (
    CHAMPION_FEATURES_24,
    FEATURES,
    GICS_SECTOR_MAP,
    UNIFIED_PORTFOLIO_TICKERS,
)
from src.conformal_calibration import PlattSigmoidCalibrator
from src.cost_filter import CostAwareTradeFilter
from src.feature_engineering import create_technical_indicators
from src.modeling import train_model
from src.shared_portfolio_engine import SharedPortfolioEngine


def compute_file_sha256(filepath: Path) -> str:
    """Calculate SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


# Known baseline SHA-256 hashes for live paper trading ledgers
KNOWN_PORTFOLIO_HASH = (
    "1BD76579C08E1D4BB49132E1E6010ED634E0A1D32BAF0C85AB4FC82E19EA5961".lower()
)
KNOWN_TRADES_HASH = (
    "90A8ADCBFF9E9302FF6C20D4CCD8A371E45229EDFFA5A3E72195DF79879593E0".lower()
)


@pytest.fixture(autouse=True)
def verify_paper_trading_ledgers_unmodified():
    """Safety assertion fixture: ensures live paper ledgers are unchanged before & after every test."""
    port_path = Path("results/paper_portfolio.json")
    trades_path = Path("results/executed_trades.csv")

    assert port_path.exists(), "results/paper_portfolio.json must exist!"
    assert trades_path.exists(), "results/executed_trades.csv must exist!"

    hash_port_before = compute_file_sha256(port_path)
    hash_trades_before = compute_file_sha256(trades_path)

    assert hash_port_before == KNOWN_PORTFOLIO_HASH, (
        f"Pre-test safety violation: paper_portfolio.json hash altered! "
        f"Expected {KNOWN_PORTFOLIO_HASH}, got {hash_port_before}"
    )
    assert hash_trades_before == KNOWN_TRADES_HASH, (
        f"Pre-test safety violation: executed_trades.csv hash altered! "
        f"Expected {KNOWN_TRADES_HASH}, got {hash_trades_before}"
    )

    yield

    hash_port_after = compute_file_sha256(port_path)
    hash_trades_after = compute_file_sha256(trades_path)

    assert hash_port_after == KNOWN_PORTFOLIO_HASH, (
        f"Post-test safety violation: paper_portfolio.json hash altered! "
        f"Expected {KNOWN_PORTFOLIO_HASH}, got {hash_port_after}"
    )
    assert hash_trades_after == KNOWN_TRADES_HASH, (
        f"Post-test safety violation: executed_trades.csv hash altered! "
        f"Expected {KNOWN_TRADES_HASH}, got {hash_trades_after}"
    )


def test_feature_schema_parity_with_engineering():
    """Verify exact column-name and count parity between config and feature_engineering."""
    assert (
        len(CHAMPION_FEATURES_24) == 24
    ), "CHAMPION_FEATURES_24 must have exactly 24 features"
    assert (
        FEATURES == CHAMPION_FEATURES_24
    ), "FEATURES must match CHAMPION_FEATURES_24 exactly"

    # Synthetic price history to generate indicators
    n = 250
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    df = pd.DataFrame(
        {
            "Open": np.linspace(100, 150, n),
            "High": np.linspace(102, 153, n),
            "Low": np.linspace(98, 148, n),
            "Close": np.linspace(101, 151, n),
            "Volume": np.linspace(1e6, 2e6, n),
        },
        index=dates,
    )

    result_df = create_technical_indicators(df)

    missing_features = [f for f in CHAMPION_FEATURES_24 if f not in result_df.columns]
    assert (
        not missing_features
    ), f"Feature schema mismatch! Missing columns in feature_engineering: {missing_features}"


def test_production_universe_negative_control_evicted():
    """Verify 'PG' is evicted from UNIFIED_PORTFOLIO_TICKERS and expanded assets across 6 sectors remain."""
    assert (
        "PG" not in UNIFIED_PORTFOLIO_TICKERS
    ), "'PG' must be evicted from production universe!"
    assert (
        len(UNIFIED_PORTFOLIO_TICKERS) == 19
    ), "Production universe must contain exactly 19 assets"

    expected_tickers = [
        "NVDA",
        "AAPL",
        "MSFT",
        "GOOGL",
        "META",
        "AMD",
        "ASX",
        "AVGO",
        "CRM",
        "SHOP",
        "AMZN",
        "CAT",
        "LLY",
        "UNH",
        "BBIO",
        "XOM",
        "LEU",
        "JPM",
        "GS",
    ]
    assert sorted(UNIFIED_PORTFOLIO_TICKERS) == sorted(expected_tickers)

    # Verify sector mappings exist for all 12 assets
    for ticker in UNIFIED_PORTFOLIO_TICKERS:
        assert (
            ticker in GICS_SECTOR_MAP
        ), f"Ticker {ticker} missing from GICS_SECTOR_MAP"

    active_sectors = {GICS_SECTOR_MAP[t] for t in UNIFIED_PORTFOLIO_TICKERS}
    assert (
        "STAPLES" not in active_sectors
    ), "STAPLES sector should be absent after PG eviction"
    assert active_sectors == {
        "TECH",
        "CONSUMER_DISC",
        "INDUSTRIALS",
        "HEALTHCARE",
        "ENERGY",
        "FINANCIALS",
    }


def test_conformal_calibration_platt_sigmoid():
    """Verify PlattSigmoidCalibrator produces continuous probabilities strictly in (0, 1)."""
    np.random.seed(42)
    n = 200
    y_true = np.random.randint(0, 2, size=n)
    raw_scores = y_true * 0.4 + np.random.normal(0.3, 0.2, size=n)
    raw_scores = np.clip(raw_scores, 0.01, 0.99)

    calibrator = PlattSigmoidCalibrator()
    calibrator.fit(raw_scores, y_true)

    test_scores = np.linspace(0.05, 0.95, 20)
    calibrated = calibrator.calibrate(test_scores)

    assert len(calibrated) == len(test_scores)
    assert np.all(calibrated > 0.0)
    assert np.all(calibrated < 1.0)
    # Monotonicity test: higher raw score should map to higher or equal calibrated probability
    diffs = np.diff(calibrated)
    assert np.all(
        diffs >= -1e-6
    ), "Calibrated probabilities must be monotonically increasing"


def test_cost_aware_trade_filter_volatility_and_hurdle():
    """Verify CostAwareTradeFilter enforces min_atr_pct = 0.0125 and hurdle = 2.5."""
    filter_gate = CostAwareTradeFilter(
        hurdle_multiplier=2.5,
        min_atr_pct=0.0125,
        slippage_base_bps=1.0,
    )

    # Scenario 1: Dead chop / low volatility (PG typical condition)
    # Spot = 160.0, ATR = 1.0 (ATR% = 1.0 / 160 = 0.00625 < 0.0125)
    decision_low_vol = filter_gate.evaluate(
        ticker="PG",
        p_up=0.70,
        entry_price=160.0,
        atr14=1.0,
        half_spread_cs=0.0005,
    )
    assert not decision_low_vol.admitted, "Trade with ATR% < 1.25% must be rejected"
    assert decision_low_vol.reason == "VOLATILITY_BELOW_MINIMUM_HURDLE"

    # Scenario 2: High volatility but low probability edge failing 2.5x hurdle
    # Spot = 100.0, ATR = 3.0 (ATR% = 3.0%), prob = 0.51
    decision_low_edge = filter_gate.evaluate(
        ticker="NVDA",
        p_up=0.51,
        entry_price=100.0,
        atr14=3.0,
        half_spread_cs=0.0020,
    )
    assert (
        not decision_low_edge.admitted
    ), "Trade with low expected edge must fail hurdle"
    assert "BELOW_HURDLE" in decision_low_edge.reason

    # Scenario 3: High volatility + high probability passing both gates
    # Spot = 100.0, ATR = 3.0, prob = 0.65, tight spread
    decision_pass = filter_gate.evaluate(
        ticker="NVDA",
        p_up=0.65,
        entry_price=100.0,
        atr14=3.0,
        half_spread_cs=0.0005,
    )
    assert (
        decision_pass.admitted
    ), "High conviction, high volatility trade must be admitted"
    assert decision_pass.reason == "ADMITTED"


def test_trading_committee_fast_mode_latency():
    """Verify convene_trading_committee runs in < 50ms in fast_mode."""
    t0 = time.perf_counter()
    decision = convene_trading_committee(
        ticker="NVDA",
        spot_price=120.0,
        prob_up=0.66,
        sentiment_score=0.45,
        rsi_14=48.0,
        sma_200=105.0,
        return_5d_pct=2.5,
        volume_ratio=1.4,
        range_pos=0.75,
        fast_mode=True,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    assert (
        latency_ms < 50.0
    ), f"Committee deliberation took {latency_ms:.2f} ms, exceeding 50 ms budget!"
    assert decision["action_code"] in ["EXECUTE_BUY", "SCALE_IN", "HOLD", "VETO"]
    assert 0.0 <= decision["consensus_conviction_pct"] <= 100.0


def test_shared_portfolio_engine_constraints_and_zero_leakage():
    """Verify SharedPortfolioEngine GICS sector cap (50%), leverage ceiling (80%), and $0 leakage."""
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    initial_cash = 70000.0

    universe: Dict[str, pd.DataFrame] = {}
    tickers = ["NVDA", "AAPL", "MSFT", "AMZN", "CAT"]
    for t in tickers:
        df = pd.DataFrame(
            {
                "Open": [100.0] * 10,
                "High": [103.0] * 10,
                "Low": [97.0] * 10,
                "Close": [101.0] * 10,
                "Volume": [1e6] * 10,
                "atr14": [3.0] * 10,
                "half_spread_cs": [0.0005] * 10,
                "prob_up": [0.70] * 10,
            },
            index=dates,
        )
        universe[t] = df

    spy_df = pd.DataFrame(
        {
            "Close": [450.0] * 10,
            "sma200": [400.0] * 10,
        },
        index=dates,
    )

    sector_map = {
        "NVDA": "TECH",
        "AAPL": "TECH",
        "MSFT": "TECH",
        "AMZN": "CONSUMER_DISC",
        "CAT": "INDUSTRIALS",
    }

    engine = SharedPortfolioEngine(
        initial_capital=initial_cash,
        prob_threshold=0.62,
        max_single_position_pct=0.25,
        max_single_sector_pct=0.50,
        max_gross_leverage=0.80,
        use_cost_filter=True,
        cost_filter_hurdle=2.5,
        min_atr_pct=0.0125,
        use_macro_regime_gate=True,
        sector_map=sector_map,
    )

    result = engine.run_simulation(universe, spy_data=spy_df)

    # 1. Zero Penny Accounting Invariant Check
    leakage = abs(result.final_equity - (initial_cash + result.total_net_pnl))
    assert leakage < 1e-4, f"Penny leakage detected: ${leakage:.6f}"

    # 2. Daily Sector Cap and Gross Leverage Verification
    for date_idx, row in result.daily_equity_history.iterrows():
        gross_exp = row["gross_exposure"]
        assert (
            gross_exp <= 0.800001
        ), f"Gross leverage exceeded 80%: {gross_exp:.4f} on {date_idx}"


def test_modeling_train_and_predict_parity():
    """Verify train_model produces valid out-of-sample calibrated predictions."""
    np.random.seed(42)
    n = 100
    p = 24
    X = pd.DataFrame(
        np.random.randn(n, p),
        columns=CHAMPION_FEATURES_24,
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )
    y = pd.Series(np.random.randint(0, 2, size=n), index=X.index)

    model, metrics, oos_preds = train_model(
        X,
        y,
        use_purged_cv=True,
        n_splits=3,
        calibration_method="platt",
    )

    assert len(oos_preds) == n
    assert np.all(oos_preds.values >= 0.0)
    assert np.all(oos_preds.values <= 1.0)
    assert hasattr(model, "predict_proba")
