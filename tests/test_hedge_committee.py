"""
Unit Test Suite for Run 3.4 Multiplicative Weights (Hedge) Calibrator & Deliberation Latency.
Tests:
- HedgeWeightCalibrator normalization, Brier loss calculation, and weight updates.
- Floor enforcement (w_min = 0.05) preventing specialist starvation.
- Persistence (save/load) and reset functionality.
- Deterministic deliberation latency (<50 ms threshold verification).
"""

import time
import numpy as np
from src.agent_committee import (
    HedgeWeightCalibrator,
    evaluate_specialist_convictions,
    convene_trading_committee,
)


def test_hedge_calibrator_initialization():
    cal = HedgeWeightCalibrator()
    w = cal.get_normalized_weights()

    assert len(w) == 4
    assert set(w.keys()) == {"technical", "sentiment", "forensic", "scout"}
    assert np.isclose(sum(w.values()), 1.0, atol=1e-5)
    assert np.isclose(w["technical"], 0.35, atol=1e-3)
    assert np.isclose(w["sentiment"], 0.25, atol=1e-3)
    assert np.isclose(w["forensic"], 0.20, atol=1e-3)
    assert np.isclose(w["scout"], 0.20, atol=1e-3)


def test_hedge_calibrator_brier_loss_update():
    cal = HedgeWeightCalibrator(eta=0.20)
    w_initial = cal.get_normalized_weights()

    # Agent predictions:
    # technical predicts 0.90 (bullish), sentiment predicts 0.10 (bearish)
    # scout predicts 0.80 (bullish), forensic predicts 0.50 (neutral)
    # Realized outcome y = 1 (UP)
    convictions = {
        "technical": 0.90,
        "sentiment": 0.10,
        "forensic": 0.50,
        "scout": 0.80,
    }

    w_updated = cal.update(convictions, outcome=1, ticker="NVDA")

    # Technical should gain weight (low loss = 0.01)
    # Sentiment should lose weight (high loss = 0.81)
    assert w_updated["technical"] > w_initial["technical"]
    assert w_updated["sentiment"] < w_initial["sentiment"]
    assert np.isclose(sum(w_updated.values()), 1.0, atol=1e-5)
    assert len(cal.history) == 1
    assert cal.history[0]["outcome"] == 1


def test_hedge_calibrator_floor_enforcement():
    cal = HedgeWeightCalibrator(eta=0.50, w_min=0.05)

    # Subject sentiment to 20 consecutive catastrophic losses
    bad_convictions = {
        "technical": 0.80,
        "sentiment": 0.05,
        "forensic": 0.70,
        "scout": 0.75,
    }

    for _ in range(20):
        cal.update(bad_convictions, outcome=1)

    w_final = cal.get_normalized_weights()

    # Sentiment weight must never drop below w_min
    assert w_final["sentiment"] >= 0.05 - 1e-6
    assert np.isclose(sum(w_final.values()), 1.0, atol=1e-5)
    assert w_final["technical"] > w_final["sentiment"]


def test_hedge_consensus_computation():
    cal = HedgeWeightCalibrator()
    convictions = {
        "technical": 0.80,
        "sentiment": 0.60,
        "forensic": 0.70,
        "scout": 0.75,
    }
    consensus = cal.compute_consensus(convictions)
    expected = (
        0.35 * 0.80 + 0.25 * 0.60 + 0.20 * 0.70 + 0.20 * 0.75
    )  # 0.28 + 0.15 + 0.14 + 0.15 = 0.72
    assert np.isclose(consensus, expected, atol=1e-3)


def test_hedge_persistence(tmp_path):
    cal = HedgeWeightCalibrator()
    cal.update(
        {"technical": 0.9, "sentiment": 0.1, "forensic": 0.5, "scout": 0.8}, outcome=1
    )

    save_file = str(tmp_path / "test_weights.json")
    cal.save(save_file)

    cal2 = HedgeWeightCalibrator()
    cal2.load(save_file)

    w1 = cal.get_normalized_weights()
    w2 = cal2.get_normalized_weights()

    for k in w1:
        assert np.isclose(w1[k], w2[k], atol=1e-5)


def test_evaluate_specialist_convictions_bounds():
    convs = evaluate_specialist_convictions(
        ticker="NVDA",
        spot_price=150.0,
        rsi_14=45.0,
        sma_200=120.0,
        return_5d_pct=4.2,
        volume_ratio=1.6,
        range_pos=0.85,
        sentiment_score=0.45,
    )

    for k, v in convs.items():
        assert 0.0 <= v <= 1.0

    # Bullish indicators should produce high conviction
    assert convs["technical"] >= 0.70
    assert convs["scout"] >= 0.70
    assert convs["sentiment"] >= 0.70


def test_deterministic_deliberation_latency():
    """Verify average execution latency is <50 ms over 100 warm iterations."""
    latencies = []
    cal = HedgeWeightCalibrator()

    for _ in range(100):
        t0 = time.perf_counter()
        res = convene_trading_committee(
            ticker="NVDA",
            spot_price=120.0,
            vix_level=16.0,
            fast_mode=True,
            calibrator=cal,
            rsi_14=48.0,
            sma_200=100.0,
            return_5d_pct=2.5,
            volume_ratio=1.3,
            range_pos=0.70,
            sentiment_score=0.25,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

    avg_latency = float(np.mean(latencies))
    max_latency = float(np.max(latencies))

    assert avg_latency < 50.0, f"Average latency {avg_latency:.2f} ms exceeded 50 ms"
    assert max_latency < 50.0, f"Max latency {max_latency:.2f} ms exceeded 50 ms"
    assert res["action_code"] in ["EXECUTE_BUY", "SCALE_IN", "HOLD", "VETO"]
    assert res["execution_mode"] == "FAST_VECTORIZED_IN_MEMORY"
