"""
tests/test_canary_deployment.py

Automated Test Suite for Run 5.0 Canary Deployment & MLOps Integration.

Verifies:
1. Model Artifact Verification: All 12 production models and calibration metadata exist in
   models/production_v4_1/ and match manifest.json SHA-256 hashes.
2. Zero Pickle/Joblib Rule: Confirms zero pickle or joblib imports or references in the model
   loading path and model files are valid native XGBoost JSON.
3. Canary Autonomous Trader Cycle: Evaluates a full session across all 12 tickers, respects
   the 50% GICS sector cap, 80% gross leverage ceiling, logs diagnostic vetoes, and generates
   valid execution records.
4. Isolated Canary Ledger Verification: Confirms results/canary_paper_portfolio.json exists,
   initialized at $70,000 baseline, and updates atomically.
5. Strict Legacy Ledger Protection: Cryptographically asserts that results/paper_portfolio.json
   and results/executed_trades.csv remain 100% untouched before and after test execution.
"""

import hashlib
import json
from pathlib import Path

import pytest

from src.canary_trader import CanaryAutonomousTrader, get_canary_telemetry
from src.config import (
    CRYPTO_PRODUCTION_TICKERS,
    GICS_SECTOR_MAP,
    UNIFIED_PORTFOLIO_TICKERS,
)


def compute_file_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest().lower()


@pytest.fixture(autouse=True)
def enforce_legacy_ledger_safety():
    """Verify results/paper_portfolio.json and results/executed_trades.csv remain untouched."""
    port_path = Path("results/paper_portfolio.json")
    trades_path = Path("results/executed_trades.csv")

    assert port_path.exists(), "results/paper_portfolio.json missing!"
    assert trades_path.exists(), "results/executed_trades.csv missing!"

    hash_port_before = compute_file_sha256(port_path)
    hash_trades_before = compute_file_sha256(trades_path)

    yield

    assert compute_file_sha256(port_path) == hash_port_before
    assert compute_file_sha256(trades_path) == hash_trades_before


def test_production_model_artifacts_and_manifest_integrity():
    """Verify all 12 production models and calibration files match manifest.json."""
    models_dir = Path("models/production_v4_1")
    manifest_path = models_dir / "manifest.json"

    assert manifest_path.exists(), "manifest.json missing in models/production_v4_1/"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert len(manifest["tickers"]) == len(UNIFIED_PORTFOLIO_TICKERS)
    assert set(manifest["tickers"]) == set(UNIFIED_PORTFOLIO_TICKERS)

    for ticker in UNIFIED_PORTFOLIO_TICKERS:
        xgb_file = models_dir / f"{ticker}_xgb.json"
        cal_file = models_dir / f"{ticker}_calibration.json"

        assert xgb_file.exists(), f"Missing XGBoost model: {xgb_file}"
        assert cal_file.exists(), f"Missing calibration file: {cal_file}"

        # Verify SHA-256 against manifest
        assert (
            compute_file_sha256(xgb_file)
            == manifest["artifacts"][ticker]["xgb_model"]["sha256"]
        )
        assert (
            compute_file_sha256(cal_file)
            == manifest["artifacts"][ticker]["calibration"]["sha256"]
        )

        # Verify calibration metadata contents
        with open(cal_file, "r", encoding="utf-8") as cf:
            cal_data = json.load(cf)

        assert cal_data["ticker"] == ticker
        assert cal_data["model_format"] == "xgboost_native_json"
        assert "slope_A" in cal_data["platt_parameters"]
        assert "intercept_B" in cal_data["platt_parameters"]
        assert len(cal_data["features"]) == 24

    # Verify calibrated 24/7 crypto pilot artifacts
    crypto_tickers = manifest.get("crypto_tickers", [])
    assert set(crypto_tickers) == set(CRYPTO_PRODUCTION_TICKERS)
    for ticker in crypto_tickers:
        xgb_file = models_dir / f"{ticker}_xgb.json"
        cal_file = models_dir / f"{ticker}_calibration.json"
        assert xgb_file.exists(), f"Missing Crypto XGBoost model: {xgb_file}"
        assert cal_file.exists(), f"Missing Crypto calibration file: {cal_file}"
        assert (
            compute_file_sha256(xgb_file)
            == manifest["crypto_artifacts"][ticker]["xgb_model"]["sha256"]
        )
        assert (
            compute_file_sha256(cal_file)
            == manifest["crypto_artifacts"][ticker]["calibration"]["sha256"]
        )


def test_zero_pickle_and_joblib_security_invariant():
    """Verify zero pickle or joblib serialization is present in production models or loader code."""
    # Check canary_trader.py source
    canary_src = Path("src/canary_trader.py").read_text(encoding="utf-8")
    assert "import pickle" not in canary_src
    assert "import joblib" not in canary_src
    assert "pickle.load" not in canary_src
    assert "joblib.load" not in canary_src

    # Check model files are valid JSON and not binary pickles
    models_dir = Path("models/production_v4_1")
    for ticker in UNIFIED_PORTFOLIO_TICKERS:
        xgb_file = models_dir / f"{ticker}_xgb.json"
        with open(xgb_file, "r", encoding="utf-8") as f:
            content = json.load(f)
            assert isinstance(content, dict)
            # XGBoost JSON booster has learner property
            assert "learner" in content or "version" in content


def test_canary_trader_dry_run_cycle():
    """Verify a complete dry-run session evaluates all 12 tickers and respects risk caps."""
    trader = CanaryAutonomousTrader(dry_run=True)
    summary = trader.run_daily_session(dry_run=True)

    assert summary["dry_run"] is True
    assert "macro_regime" in summary
    assert "portfolio_summary" in summary
    assert len(summary["diagnostic_table"]) == len(UNIFIED_PORTFOLIO_TICKERS)

    # Check that diagnostic reasons exist for each ticker
    tickers_evaluated = [row["ticker"] for row in summary["diagnostic_table"]]
    assert set(tickers_evaluated) == set(UNIFIED_PORTFOLIO_TICKERS)

    # Gross exposure cap check
    assert summary["portfolio_summary"]["gross_exposure"] <= 0.80001

    # Check that each admitted ticker cleared hurdle
    for row in summary["diagnostic_table"]:
        if row["admitted"]:
            assert row["hurdle_decision"] == "CLEARED_HURDLE"
            assert row["status"] == "ADMITTED"
        else:
            assert not row["admitted"]
            assert row["status"].startswith("VETO_") or row["status"] == "HELD"


def test_canary_ledger_persistence_and_isolation(tmp_path):
    """Verify isolated Canary paper ledger initialization and execution."""
    test_port = tmp_path / "test_canary_portfolio.json"
    test_trades = tmp_path / "test_canary_trades.csv"

    trader = CanaryAutonomousTrader(
        portfolio_path=test_port,
        trades_path=test_trades,
        initial_cash=70000.0,
        dry_run=False,
    )

    assert test_port.exists()
    assert test_trades.exists()

    with open(test_port, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["initial_cash"] == 70000.0
    assert data["cash"] == 70000.0

    # Run session
    summary = trader.run_daily_session(dry_run=False)
    assert summary["portfolio_summary"]["total_equity"] > 0.0
    assert test_port.exists()

    with open(test_port, "r", encoding="utf-8") as f:
        updated_data = json.load(f)

    # Cash + holdings should balance within total equity
    holdings_sum = sum(p["mtm_value"] for p in updated_data["open_positions"].values())
    assert (
        abs(updated_data["total_equity"] - (updated_data["cash"] + holdings_sum)) < 1e-2
    )

    # Verify sector cap invariant on open positions
    sector_sums = {}
    for p in updated_data["open_positions"].values():
        sec = GICS_SECTOR_MAP.get(p["ticker"], "OTHER")
        sector_sums[sec] = sector_sums.get(sec, 0.0) + p["mtm_value"]

    for sec, val in sector_sums.items():
        sec_pct = val / max(updated_data["total_equity"], 1.0)
        assert sec_pct <= 0.50001, f"Sector {sec} exceeded 50% cap: {sec_pct:.2%}"


def test_canary_telemetry_and_graduation_gates(tmp_path):
    """Verify get_canary_telemetry computes open positions, sector exposure, and 4 graduation gates."""
    test_port = tmp_path / "test_canary_portfolio.json"
    test_trades = tmp_path / "test_canary_trades.csv"

    trader = CanaryAutonomousTrader(
        portfolio_path=test_port,
        trades_path=test_trades,
        initial_cash=70000.0,
        dry_run=False,
    )
    trader.run_daily_session(dry_run=False)

    telemetry = get_canary_telemetry(portfolio_path=test_port, trades_path=test_trades)
    assert telemetry["status"] == "ACTIVE"
    assert telemetry["total_equity"] > 0.0
    assert telemetry["trading_days_logged"] == 1

    # Running again on the same bar date should deduplicate history entry
    trader.run_daily_session(dry_run=False)
    telemetry_after = get_canary_telemetry(
        portfolio_path=test_port, trades_path=test_trades
    )
    assert telemetry_after["trading_days_logged"] == 1

    gates = telemetry["graduation_gates"]
    assert set(gates.keys()) == {
        "cumulative_net_pnl",
        "max_drawdown",
        "profit_factor",
        "forward_psr",
    }


def test_alpaca_paper_sync_guard_ratchet_and_bear_sgov(mocker):
    """Verify duplicate-order guard, breakeven stop ratchet sync, and bear-regime SGOV parking."""
    from scripts.run_canary_paper_session import (
        _find_open_stop_order_id,
        _sync_alpaca_paper_orders,
    )

    sample_orders = [
        {
            "id": "parent-1",
            "symbol": "NVDA",
            "side": "buy",
            "legs": [
                {
                    "id": "sl-nvda-1",
                    "type": "stop",
                    "status": "held",
                    "qty": "10",
                    "stop_price": "130.00",
                },
                {
                    "id": "tp-nvda-1",
                    "type": "limit",
                    "status": "held",
                    "qty": "10",
                    "limit_price": "160.00",
                },
            ],
        }
    ]
    assert _find_open_stop_order_id(sample_orders, "NVDA") == "sl-nvda-1"

    mock_bridge = mocker.MagicMock()
    mock_bridge.is_connected.return_value = True
    mock_bridge.get_open_positions.return_value = [{"symbol": "NVDA", "qty": "10"}]
    mock_bridge.get_open_orders.return_value = sample_orders
    mock_bridge.get_account_summary.return_value = {"cash": 100000.0}
    mock_bridge.replace_order_stop_price.return_value = {"status": "REPLACED"}
    mock_bridge.submit_market_order.return_value = {"status": "SUBMITTED"}
    mock_bridge.submit_bracket_order.return_value = {"status": "SUBMITTED"}

    mocker.patch(
        "scripts.run_canary_paper_session.AlpacaBrokerBridge",
        return_value=mock_bridge,
    )
    mocker.patch(
        "scripts.run_canary_paper_session.get_us_market_session",
        return_value={"is_open": True, "can_execute_extended": True},
    )

    summary = {
        "macro_regime": {"is_bull": False, "spy_close": 728.0, "spy_sma200": 732.0},
        "portfolio_summary": {"open_positions_count": 0},
        "closed_trades": [],
        "ratcheted_stops": [{"ticker": "NVDA", "new_stop_price": 140.0}],
        "executed_orders": [
            {
                "ticker": "NVDA",
                "shares": 10,
                "initial_sl": 130.0,
                "initial_tp": 160.0,
            },
            {
                "ticker": "META",
                "shares": 5,
                "initial_sl": 600.0,
                "initial_tp": 700.0,
            },
        ],
    }

    actions = _sync_alpaca_paper_orders(summary)

    # 1. Breakeven ratchet called on NVDA stop leg
    mock_bridge.replace_order_stop_price.assert_called_once_with("sl-nvda-1", 140.0)
    # 2. Bear-regime SGOV cash parking submitted
    mock_bridge.submit_market_order.assert_called_once()
    assert mock_bridge.submit_market_order.call_args[0][0] == "SGOV"
    # 3. NVDA skipped as duplicate, META submitted as bracket order
    mock_bridge.submit_bracket_order.assert_called_once()
    assert mock_bridge.submit_bracket_order.call_args[1]["ticker"] == "META"
    assert any("Skipped duplicate BUY NVDA" in a for a in actions)


def test_alpaca_paper_sync_23h_extended_hours(mocker):
    """Option A: block new extended-hours limit buys when regular market is closed."""
    from scripts.run_canary_paper_session import _sync_alpaca_paper_orders

    mock_bridge = mocker.MagicMock()
    mock_bridge.is_connected.return_value = True
    mock_bridge.get_open_positions.return_value = []
    mock_bridge.get_open_orders.return_value = []
    mock_bridge.get_account_summary.return_value = {"cash": 70000.0}

    mocker.patch(
        "scripts.run_canary_paper_session.AlpacaBrokerBridge",
        return_value=mock_bridge,
    )
    mocker.patch(
        "scripts.run_canary_paper_session.get_us_market_session",
        return_value={"is_open": False, "can_execute_extended": True},
    )

    summary = {
        "macro_regime": {"is_bull": True, "spy_close": 740.0, "spy_sma200": 732.0},
        "portfolio_summary": {"open_positions_count": 0},
        "closed_trades": [],
        "ratcheted_stops": [],
        "executed_orders": [
            {
                "ticker": "ASX",
                "shares": 100,
                "price": 30.68,
                "initial_sl": 25.0,
                "initial_tp": 36.0,
            }
        ],
    }

    actions = _sync_alpaca_paper_orders(summary)
    mock_bridge.submit_extended_hours_limit_order.assert_not_called()
    mock_bridge.submit_bracket_order.assert_not_called()
    assert any("Blocked BUY 100 ASX" in a for a in actions)


def test_predict_calibrated_prob_opt_in_prior_shift(monkeypatch):
    """Default stays Platt; opt-in prior_shift preserves raw logit slope."""
    import math
    import pandas as pd

    trader = CanaryAutonomousTrader.__new__(CanaryAutonomousTrader)

    class _DummyBooster:
        def predict(self, dmatrix):
            return [0.75]

    trader.boosters = {"TEST": _DummyBooster()}
    trader.calibration_meta = {
        "TEST": {
            "features": ["f1"],
            "platt_parameters": {"slope_A": 0.05, "intercept_B": 0.10},
        }
    }
    feat = pd.Series({"f1": 1.0})
    logit_75 = math.log(0.75 / 0.25)

    monkeypatch.delenv("SENTILYZE_CALIBRATION_METHOD", raising=False)
    p_default = trader.predict_calibrated_prob("TEST", feat)
    expected_platt = 1.0 / (1.0 + math.exp(-(0.05 * logit_75 + 0.10)))
    assert abs(p_default - expected_platt) < 1e-6

    # Fail closed when prior_shift_parameters.shift_B is absent (never reuse Platt intercept!)
    import pytest

    with pytest.raises(ValueError, match="prior_shift_parameters.shift_B"):
        trader.predict_calibrated_prob("TEST", feat, method="prior_shift")

    # Dedicated prior_shift_parameters.shift_B preserves raw logit slope (1.0)
    trader.calibration_meta["TEST"]["prior_shift_parameters"] = {"shift_B": -0.20}
    p_prior_arg = trader.predict_calibrated_prob("TEST", feat, method="prior_shift")
    expected_override = 1.0 / (1.0 + math.exp(-(logit_75 - 0.20)))
    assert abs(p_prior_arg - expected_override) < 1e-6
    assert p_prior_arg > p_default

    monkeypatch.setenv("SENTILYZE_CALIBRATION_METHOD", "prior_shift")
    p_prior_env = trader.predict_calibrated_prob("TEST", feat)
    assert abs(p_prior_env - expected_override) < 1e-6


def test_reconcile_open_positions_with_alpaca():
    """Verify Canary entry prices & breakeven stop state align to real Alpaca fills."""
    from src.canary_trader import CanaryPosition

    trader = CanaryAutonomousTrader.__new__(CanaryAutonomousTrader)
    trader.params = {"breakeven_trigger_atr": 1.0}

    open_positions = {
        "CVX": CanaryPosition(
            ticker="CVX",
            shares=83,
            entry_price=209.78,
            entry_timestamp="2026-12-27T14:46:27Z",
            trailing_stop_price=209.78,
            take_profit_price=220.09,
            atr14_entry=4.12,
            entry_cost=10.45,
            current_price=215.17,
            mtm_value=17859.11,
            unrealized_pnl=447.37,
            high_water_mark=216.04,
            breakeven_locked=True,
        ),
        "XOM": CanaryPosition(
            ticker="XOM",
            shares=105,
            entry_price=160.16,
            entry_timestamp="2026-12-27T14:46:48Z",
            trailing_stop_price=160.16,
            take_profit_price=168.45,
            atr14_entry=3.32,
            entry_cost=10.09,
            current_price=162.84,
            mtm_value=17097.68,
            unrealized_pnl=280.88,
            high_water_mark=163.64,
            breakeven_locked=True,
        ),
    }

    broker_positions = [
        {"symbol": "CVX", "avg_entry_price": "211.02"},
        {"symbol": "XOM", "avg_entry_price": "161.0114"},
    ]

    adj = trader.reconcile_open_positions_with_alpaca(
        open_positions,
        broker_positions=broker_positions,
        broker_stop_prices={},
        broker_orders_ok=True,
    )
    assert len(adj) == 2
    # CVX HWM 216.04 - 211.02 = 5.02 >= 1.0 * 4.12 -> breakeven stays locked AT true fill 211.02!
    assert open_positions["CVX"].entry_price == 211.02
    assert open_positions["CVX"].breakeven_locked is True
    assert open_positions["CVX"].trailing_stop_price == 211.02
    # XOM HWM 163.64 - 161.0114 = 2.63 < 1.0 * 3.32 -> false breakeven unlocked!
    assert open_positions["XOM"].entry_price == 161.0114
    assert open_positions["XOM"].breakeven_locked is False
