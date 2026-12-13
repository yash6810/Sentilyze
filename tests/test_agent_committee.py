from src.agent_committee import (
    TechnicalAlphaAgent,
    SentimentCatalystAgent,
    ForensicFundamentalAgent,
    ChiefRiskOfficerAgent,
    compute_fractional_kelly_sizing,
    convene_trading_committee,
    audit_full_universe_committee,
)


def test_fractional_kelly_sizing():
    # 1. Positive Edge Test (53.3% win rate, 1.75 payoff ratio, Quarter-Kelly)
    res_pos = compute_fractional_kelly_sizing(
        win_rate=0.533, payoff_ratio=1.75, kelly_fraction=0.25
    )
    assert res_pos["status"] == "POSITIVE_EXPECTANCY"
    assert res_pos["full_kelly_pct"] > 0.0
    assert 0.0 < res_pos["fractional_kelly_pct"] <= 15.0
    assert res_pos["edge"] > 0.0

    # 2. Negative Edge Test (30% win rate, 1.0 payoff ratio)
    res_neg = compute_fractional_kelly_sizing(
        win_rate=0.30, payoff_ratio=1.0, kelly_fraction=0.25
    )
    assert res_neg["status"] == "NEGATIVE_EXPECTANCY_NO_ALLOCATION"
    assert res_neg["fractional_kelly_pct"] == 0.0


def test_technical_alpha_agent():
    agent = TechnicalAlphaAgent()
    rep = agent.evaluate("NVDA", spot_price=220.0)
    assert rep["agent_name"] == "Technical Momentum Specialist"
    assert rep["vote"] in ["BUY", "NEUTRAL", "HOLD"]
    assert 0.0 <= rep["conviction_score"] <= 100.0
    assert "estimated_rsi" in rep["key_metrics"]


def test_sentiment_catalyst_agent():
    agent = SentimentCatalystAgent()
    rep = agent.evaluate("NVDA")
    assert rep["agent_name"] == "Sentiment & Alternative Data Specialist"
    assert rep["vote"] in ["BUY", "HOLD", "SELL"]
    assert 0.0 <= rep["conviction_score"] <= 100.0


def test_forensic_fundamental_agent():
    agent = ForensicFundamentalAgent()
    rep = agent.evaluate("NVDA", spot_price=220.0)
    assert rep["agent_name"] == "Forensic & Valuation Auditor"
    assert "piotroski_f_score" in rep["key_metrics"]
    assert "altman_z_score" in rep["key_metrics"]


def test_cro_agent_approval_and_veto(mocker):
    import numpy as np
    import pandas as pd

    dates = pd.date_range("2026-01-01", periods=250, freq="B")
    close = np.linspace(180.0, 220.0, 250)
    bull_df = pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(250, 5_000_000.0),
        },
        index=dates,
    )
    mocker.patch("src.agent_committee.get_price_history", return_value=bull_df)
    mocker.patch("src.data_ingestion.get_price_history", return_value=bull_df)
    mocker.patch(
        "src.options_gex.calculate_options_gex",
        return_value={"total_gex": 1_000_000.0, "gamma_regime": "POSITIVE"},
    )
    mock_uq = mocker.MagicMock()
    mock_uq.evaluate_macro_blackout.return_value = {"is_blackout_active": False}
    mock_uq.evaluate_asset_full_quantum.return_value = {
        "cusum_alarm": False,
        "cusum_direction": "UP",
        "hmm_regime": "Bull",
        "macro_blackout": {"is_blackout_active": False},
        "conformal_lower_bound": 0.0,
    }
    mock_uq.evaluate_grossman_zhou_allocation.return_value = {
        "at_floor": False,
        "allocation_pct": 1.0,
    }
    mocker.patch("src.ultra_quant_engine.get_ultra_quant_engine", return_value=mock_uq)
    mocker.patch(
        "src.risk_guardian.evaluate_mahalanobis_sentinel",
        return_value={
            "is_anomaly": False,
            "mahalanobis_distance": 1.0,
            "p_value": 0.90,
        },
    )
    mocker.patch(
        "src.meta_labeling_filter.evaluate_meta_labeling_barrier_probability",
        return_value={"approved": True, "probability": 0.75},
    )
    mocker.patch(
        "src.reddit_comment_miner.RedditCommentMiner.analyze_market_cashflow_and_shifts",
        return_value={
            "market_shift_verdict": "NORMAL",
            "metrics": {"double_crash_probability_pct": 0.0},
        },
    )
    try:
        import src.finjepa_engine  # noqa: F401

        mocker.patch(
            "src.finjepa_engine.evaluate_finjepa_physics_gate",
            return_value={
                "status": "CLEAR",
                "cro_veto": False,
                "veto_triggered": False,
                "physics_confidence": 0.90,
                "latent_displacement": 0.1,
                "kelly_multiplier": 1.0,
                "regime": "NORMAL",
            },
        )
    except ImportError:
        pass

    cro = ChiefRiskOfficerAgent()

    # 1. Normal Approval
    mock_reports = [
        {
            "agent_name": "Technical Momentum Specialist",
            "vote": "BUY",
            "conviction_score": 80.0,
        },
        {
            "agent_name": "Sentiment & Alternative Data Specialist",
            "vote": "BUY",
            "conviction_score": 75.0,
        },
        {
            "agent_name": "Forensic & Valuation Auditor",
            "vote": "BUY",
            "conviction_score": 70.0,
            "key_metrics": {"data_available": True},
        },
    ]
    signoff = cro.evaluate_and_sign_off("NVDA", 220.0, mock_reports, vix_level=15.0)
    assert signoff["action_code"] in ["EXECUTE_BUY", "SCALE_IN"]
    assert signoff["approved_leverage"] >= 1.0
    assert signoff["vix_veto_triggered"] is False
    assert signoff["kelly_allocation_pct"] > 0.0

    # 2. VIX Panic Veto
    signoff_panic = cro.evaluate_and_sign_off(
        "NVDA", 220.0, mock_reports, vix_level=32.0, vix_change_pct=15.0
    )
    assert signoff_panic["action_code"] == "VETO"
    assert signoff_panic["approved_leverage"] == 0.0
    assert signoff_panic["vix_veto_triggered"] is True


def test_convene_trading_committee(tmp_path, mocker):
    mocker.patch(
        "src.agent_committee.COMMITTEE_FILE", str(tmp_path / "test_resolutions.json")
    )
    res = convene_trading_committee("NVDA", vix_level=16.0)
    assert res["ticker"] == "NVDA"
    assert "final_resolution" in res
    assert len(res["agent_testimonies"]) == 5
    assert "cro_signoff" in res


def test_audit_full_universe_committee(tmp_path, mocker):
    mocker.patch(
        "src.agent_committee.COMMITTEE_FILE",
        str(tmp_path / "test_resolutions_universe.json"),
    )
    summary = audit_full_universe_committee(universe_tickers=["NVDA", "AAPL"])
    assert summary["total_audited"] == 2
    assert "NVDA" in summary["resolutions"]
    assert "AAPL" in summary["resolutions"]


def test_tree_of_thought_deliberator():
    from src.agent_committee import TreeOfThoughtDeliberator

    tot = TreeOfThoughtDeliberator(n_simulations=100, horizon_days=5)

    mock_reports = [
        {"agent": "Technical", "recommendation": "BUY", "conviction": 80},
        {"agent": "Sentiment", "recommendation": "STRONG_BUY", "conviction": 85},
        {"agent": "Valuation", "recommendation": "HOLD", "conviction": 50},
        {"agent": "Scout", "recommendation": "BUY", "conviction": 70},
        {"agent": "RedTeam", "recommendation": "SELL", "conviction": 60},
    ]

    res = tot.deliberate(spot_price=150.0, atr=3.0, agent_reports=mock_reports)

    assert res["status"] == "SUCCESS"
    assert "evaluated_tree" in res
    assert len(res["evaluated_tree"]) == 3
    assert "rollout_results" in res
    assert "dominant_branch" in res["rollout_results"]
    assert res["recommended_action"] in ["PROCEED_BUY", "DEFENSIVE_HOLD"]
