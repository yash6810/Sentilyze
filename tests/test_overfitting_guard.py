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
