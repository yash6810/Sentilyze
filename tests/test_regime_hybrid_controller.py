"""
Unit test suite for RegimeHybridController (Run 3.5).
"""

from src.regime_hybrid_controller import RegimeHybridController


def test_regime_classification():
    """Verify regime classifies properly around VIX threshold."""
    controller = RegimeHybridController(vix_threshold=22.0)
    assert controller.classify_regime(15.5) == "NORMAL"
    assert controller.classify_regime(22.0) == "NORMAL"
    assert controller.classify_regime(22.01) == "STRESS"
    assert controller.classify_regime(35.0) == "STRESS"


def test_hybrid_deliberation_switching():
    """Verify deliberation routes to Config C when VIX <= 22 and Config D when VIX > 22."""
    controller = RegimeHybridController(vix_threshold=22.0)
    convictions = {
        "technical": 0.80,
        "sentiment": 0.50,
        "forensic": 0.70,
        "scout": 0.60,
    }

    # 1. Normal regime (VIX = 18.0) -> Config C
    res_normal = controller.deliberate(
        ticker="AAPL",
        spot_price=150.0,
        vix_level=18.0,
        specialist_convictions=convictions,
        base_prob=0.65,
        date_str="2023-05-01",
    )
    assert res_normal["regime"] == "NORMAL"
    assert res_normal["active_config"] == "CONFIG_C_STATIC"
    assert res_normal["active_weights"]["technical"] == 0.35

    # 2. Stress regime (VIX = 28.5) -> Config D
    res_stress = controller.deliberate(
        ticker="AAPL",
        spot_price=145.0,
        vix_level=28.5,
        specialist_convictions=convictions,
        base_prob=0.65,
        date_str="2023-05-02",
    )
    assert res_stress["regime"] == "STRESS"
    assert res_stress["active_config"] == "CONFIG_D_HEDGE"

    # Verify switch was counted
    assert controller.regime_switches == 1


def test_telemetry_summary():
    """Verify telemetry summary tracks counts and percentages."""
    controller = RegimeHybridController(vix_threshold=20.0)
    convictions = {"technical": 0.5, "sentiment": 0.5, "forensic": 0.5, "scout": 0.5}

    for vix in [15.0, 18.0, 25.0, 19.0, 30.0]:
        controller.deliberate("NVDA", 100.0, vix, convictions, 0.60)

    summary = controller.get_telemetry_summary()
    assert summary["total_deliberations"] == 5
    assert summary["normal_regime_count"] == 3
    assert summary["stress_regime_count"] == 2
    assert (
        summary["regime_switches"] == 3
    )  # 15(N) -> 18(N) -> 25(S) [1] -> 19(N) [2] -> 30(S) [3]
