"""
Unit tests for Benzinga-first news routing and 23h Discord Briefing dispatcher.
"""

import pandas as pd

from scripts.send_discord_briefing import (
    build_discord_briefing_payload,
    dispatch_discord_briefing,
)


def test_get_news_prioritizes_benzinga_then_web_scraper(monkeypatch, tmp_path):
    """Verify get_news searches Benzinga first and combines website scraper results."""
    from src import data_ingestion

    call_order = []

    def mock_benzinga(ticker):
        call_order.append("benzinga")
        return pd.DataFrame(
            [{"Title": f"{ticker} Benzinga Catalyst", "Source": "Benzinga"}]
        )

    def mock_web_scraper(ticker):
        call_order.append("web_scraper")
        return pd.DataFrame([{"Title": f"{ticker} Web Article", "Source": "Yahoo/Web"}])

    def mock_google(ticker):
        call_order.append("google")
        return pd.DataFrame()

    monkeypatch.setattr(data_ingestion, "_fetch_benzinga_news", mock_benzinga)
    monkeypatch.setattr(data_ingestion, "_fetch_google_news_rss", mock_google)
    monkeypatch.setattr(data_ingestion, "_fetch_sec_8k_news", lambda t: pd.DataFrame())
    monkeypatch.setattr(
        data_ingestion, "_fetch_reddit_financial_news", lambda t: pd.DataFrame()
    )
    monkeypatch.setattr(
        "src.universal_web_scraper.scrape_ticker_news_from_web", mock_web_scraper
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True, exist_ok=True)

    df = data_ingestion.get_news("NVDA", use_cache=False)
    assert call_order[:2] == ["benzinga", "web_scraper"]
    titles = df["Title"].tolist()
    assert any("Benzinga Catalyst" in t for t in titles)
    assert any("Web Article" in t for t in titles)


def test_build_and_dispatch_discord_briefing(monkeypatch):
    """Verify Discord briefing embed builds cleanly from Canary + Alpaca + Benzinga catalysts."""
    mock_summary = {
        "latest_bar_date": "2026-12-15",
        "macro_regime": {"is_bull": False, "spy_close": 695.36, "spy_sma200": 733.38},
        "diagnostic_table": [
            {
                "ticker": "AMD",
                "close": 414.15,
                "atr_pct": "7.73%",
                "p_eff": 0.7327,
                "status": "VETO_MACRO_REGIME",
            },
            {
                "ticker": "GS",
                "close": 773.41,
                "atr_pct": "2.94%",
                "p_eff": 0.7317,
                "status": "VETO_MACRO_REGIME",
            },
        ],
    }

    class MockTrader:
        def __init__(self, dry_run=True):
            self.dry_run = dry_run

        def run_daily_session(self, dry_run=True):
            return mock_summary

    class MockBridge:
        def __init__(self, base_url="", is_paper=True):
            pass

        def is_connected(self):
            return True

        def get_account_summary(self):
            return {"equity": 102040.53, "cash": 20481.18}

        def get_open_positions(self):
            return [{"symbol": "SGOV", "qty": "811", "market_value": "81559.35"}]

    monkeypatch.setattr(
        "scripts.send_discord_briefing.CanaryAutonomousTrader", MockTrader
    )
    monkeypatch.setattr("scripts.send_discord_briefing.AlpacaBrokerBridge", MockBridge)
    monkeypatch.setattr(
        "scripts.send_discord_briefing.fetch_top_news_catalysts",
        lambda tickers, max_per_ticker=2: {"AMD": ["AMD AI Chip Upgrade on Benzinga"]},
    )

    payload = build_discord_briefing_payload()
    embed = payload["embeds"][0]
    assert "2026-12-15" in embed["title"]
    field_text = " ".join(f["value"] for f in embed["fields"])
    assert "695.36" in field_text
    assert "102,040.53" in field_text
    assert "AMD" in field_text
    assert "Benzinga" in field_text

    posted = {}

    class MockResp:
        status_code = 204

    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.example/webhook")
    monkeypatch.setattr(
        "scripts.send_discord_briefing.requests.post",
        lambda url, json, timeout=10: posted.update({"url": url, "json": json})
        or MockResp(),
    )
    assert dispatch_discord_briefing(payload) is True
    assert posted["url"] == "https://discord.example/webhook"
