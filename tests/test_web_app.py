"""Unit tests for the pure-Python NiceGUI web terminal (web_app.py)."""

import sys

sys.path.insert(0, ".")

import web_app


from src.config import CRYPTO_PRODUCTION_TICKERS, UNIFIED_PORTFOLIO_TICKERS


def test_web_app_manifest_and_benchmark_loaders():
    """Verify web_app loads real serialized 40+5 manifest and benchmark JSON."""
    manifest = web_app.load_manifest_summary()
    assert len(manifest.get("tickers", [])) == len(UNIFIED_PORTFOLIO_TICKERS)
    assert set(manifest.get("crypto_tickers", [])) == set(CRYPTO_PRODUCTION_TICKERS)

    bench = web_app.load_benchmark_summary()
    assert "canary_plus_winners" in bench


def test_web_app_figures_and_regime():
    """Verify Plotly dark figures and SPY regime loader execute without errors."""
    regime = web_app.load_spy_regime_status()
    assert "bull" in regime and "close" in regime

    price_fig = web_app.load_price_chart_figure(
        "NVDA",
        lookback_days=65,
        chart_mode="candles",
        show_bb=True,
        show_rsi=True,
        show_vwap=True,
    )
    assert len(price_fig.data) >= 5

    from nicegui import json as nicegui_json

    serialized = nicegui_json.dumps(price_fig.to_plotly_json())
    assert isinstance(serialized, str) and len(serialized) > 0

    bench_fig = web_app.load_benchmark_figure(web_app.load_benchmark_summary())
    assert len(bench_fig.data) >= 1
    assert "SR 1.00" in " ".join(bench_fig.data[0].text)

    news = web_app.load_cached_news("NVDA")
    assert len(news) >= 1 and "title" in news[0] and news[0]["title"]

    snap = web_app.load_ticker_snapshot("NVDA")
    assert "<polyline" in snap.get("spark_svg", "")

    sig = web_app.compute_live_ticker_signal("NVDA")
    assert sig["available"] is True
    assert 0.0 < sig["p_up"] < 1.0
    assert len(sig["top_xai"]) >= 1

    crypto_sig = web_app.compute_live_ticker_signal("BTC-USD")
    assert crypto_sig["available"] is True
    assert 0.0 < crypto_sig["p_up"] < 1.0

    brain = web_app.load_agent_brain_state()
    assert "execution_log" in brain and "learning_memory" in brain
    papers = web_app.list_research_papers()
    assert len(papers) >= 15
