"""Unit tests for the Anti-Overfitting & Agent Memory Integrity Guard."""

import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, ".")

from src.config import CHAMPION_FEATURES_24
from src.overfitting_guard import (
    validate_agent_memory_payload,
    validate_model_integrity,
)


def test_model_integrity_passes_healthy_model():
    res = validate_model_integrity(
        ticker="NVDA",
        features=CHAMPION_FEATURES_24,
        training_samples=1174,
        oof_brier=0.2512,
        oof_ece=0.0346,
        oof_accuracy=0.5417,
        in_sample_accuracy=0.6100,
        slope_a=5.38,
        intercept_b=-0.54,
    )
    assert res.passed is True
    assert res.reasons == []
    assert res.overfit_gap < 0.15


def test_model_integrity_blocks_overfitting_and_bad_schema():
    res = validate_model_integrity(
        ticker="FAKE",
        features=["rsi", "macd"],
        training_samples=100,
        oof_brier=0.31,
        oof_ece=0.22,
        oof_accuracy=0.49,
        in_sample_accuracy=0.92,
        slope_a=-1.0,
        intercept_b=0.0,
    )
    assert res.passed is False
    assert any("INSUFFICIENT_SAMPLES" in r for r in res.reasons)
    assert "FEATURE_SCHEMA_MISMATCH" in res.reasons
    assert any("OVERFIT_GAP_EXCEEDED" in r for r in res.reasons)
    assert any("NON_POSITIVE_PLATT_SLOPE" in r for r in res.reasons)


def test_agent_memory_validation_detects_staleness_and_corruption():
    old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    stale = validate_agent_memory_payload(
        payload={
            "last_updated": old_ts,
            "adaptive_kelly_multiplier": 1.08,
            "win_rate_pct": 47.37,
        },
        weights={"Tech": 0.5, "Risk": 0.5},
    )
    assert stale.valid is True
    assert stale.freshness == "STALE_LEGACY"

    corrupt = validate_agent_memory_payload(
        payload={
            "last_updated": (
                datetime.now(timezone.utc) + timedelta(days=2)
            ).isoformat(),
            "adaptive_kelly_multiplier": 5.0,
            "win_rate_pct": 120.0,
        },
        weights={"Tech": 0.01, "Risk": 0.99},
    )
    assert corrupt.valid is False
    assert corrupt.freshness == "FUTURE_INVALID"
    assert any("KELLY_OUT_OF_BOUNDS" in r for r in corrupt.reasons)
    assert any("WEIGHT_BELOW_FLOOR" in r for r in corrupt.reasons)


def test_canary_benzinga_and_form4_catalyst_seams():
    from unittest.mock import patch

    from src.canary_trader import CanaryAutonomousTrader

    with patch(
        "src.benzinga_news_trader.get_latest_benzinga_scan_report",
        return_value={
            "catalysts": [
                {"ticker": "NVDA", "sentiment_score": 0.85},
                {"ticker": "AAPL", "sentiment_score": -0.90},
            ]
        },
    ):
        bz = CanaryAutonomousTrader._load_benzinga_sentiment_map()
    assert bz["NVDA"] == 0.25
    assert bz["AAPL"] == -0.25

    with patch(
        "src.sec_form4_crawler.get_insider_cluster_radar",
        return_value={"cluster_signal": "CLUSTER_SELL"},
    ):
        veto, boost, sig = CanaryAutonomousTrader._check_insider_form4_veto("NVDA")
    assert veto is True
    assert boost == 0.0
    assert sig == "CLUSTER_SELL"

    with patch(
        "src.sec_form4_crawler.get_insider_cluster_radar",
        return_value={"cluster_signal": "CLUSTER_BUY"},
    ):
        veto, boost, sig = CanaryAutonomousTrader._check_insider_form4_veto("MSFT")
    assert veto is False
    assert boost == 0.015
    assert sig == "CLUSTER_BUY"


def test_post_mortem_learner_blocks_corrupted_memory_write(tmp_path):
    from unittest.mock import patch

    import pandas as pd

    from src.post_mortem_learner import TradePostMortemLearner

    trades_csv = tmp_path / "trades.csv"
    portfolio_json = tmp_path / "portfolio.json"
    weights_json = tmp_path / "weights.json"
    memory_json = tmp_path / "memory.json"

    learner = TradePostMortemLearner(
        trades_csv_path=str(trades_csv),
        portfolio_json_path=str(portfolio_json),
        weights_path=str(weights_json),
        memory_path=str(memory_json),
    )
    sample_df = pd.DataFrame(
        [{"ticker": "NVDA", "pnl": 120.0, "return_pct": 2.4, "exit_reason": "TP1"}]
    )

    with (
        patch.object(learner, "load_executed_trades", return_value=sample_df),
        patch.object(
            learner,
            "update_weights_bayesian",
            return_value={"Tech": 0.01, "Risk": 0.99},
        ),
    ):
        res = learner.run_post_mortem_cycle()

    assert res["status"] == "BLOCKED_BY_INTEGRITY_GUARD"
    assert not weights_json.exists()
    assert not memory_json.exists()


def test_canary_live_benzinga_wire_aggregation():
    from unittest.mock import patch

    from src.canary_trader import BEAR_DEFENSIVE_TICKERS, CanaryAutonomousTrader

    assert "GLD" in BEAR_DEFENSIVE_TICKERS
    assert "LLY" in BEAR_DEFENSIVE_TICKERS

    with (
        patch(
            "src.benzinga_news_trader.get_latest_benzinga_scan_report",
            return_value={},
        ),
        patch(
            "src.benzinga_news_trader.fetch_top_benzinga_news_wire",
            return_value=[
                {"tickers": ["NVDA"], "sentiment_score": 1.0},
                {"tickers": ["NVDA"], "sentiment_score": 1.0},
            ],
        ),
    ):
        scores = CanaryAutonomousTrader._load_benzinga_sentiment_map(refresh_live=True)

    assert scores["NVDA"] == 0.25
