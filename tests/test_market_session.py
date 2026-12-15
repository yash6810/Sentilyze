"""
Unit tests for US Market Session & Calendar Engine.
"""

from datetime import datetime, date
from src.market_session import (
    get_us_market_session,
    check_market_hours_preflight,
    US_MARKET_HOLIDAYS,
)


def test_get_us_market_session_keys():
    session = get_us_market_session()
    assert "status" in session
    assert "is_open" in session
    assert "time_edt" in session
    assert "date_edt" in session
    assert "utc_time" in session
    assert isinstance(session["is_open"], bool)


def test_us_market_holidays_present():
    assert date(2026, 1, 1) in US_MARKET_HOLIDAYS
    assert date(2026, 12, 25) in US_MARKET_HOLIDAYS
    assert date(2026, 7, 3) in US_MARKET_HOLIDAYS


def test_preflight_check():
    # Forced execution should always return True
    res = check_market_hours_preflight(allow_force_execution=True)
    assert res is True


def test_23h_overnight_and_extended_sessions(monkeypatch):
    from zoneinfo import ZoneInfo
    from src import market_session
    from src.alpaca_broker import AlpacaBrokerBridge

    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)

    # Tuesday 22:30 ET -> OVERNIGHT_24H (extended limit execution allowed)
    tue_night = datetime(2026, 12, 15, 22, 30, 0, tzinfo=ZoneInfo("America/New_York"))
    monkeypatch.setattr(market_session, "get_current_ny_time", lambda: tue_night)
    sess = market_session.get_us_market_session()
    assert sess["status"] == "OVERNIGHT_24H"
    assert sess["is_open"] is False
    assert sess["is_extended_open"] is True
    assert sess["can_execute_extended"] is True
    assert sess["order_mode"] == "limit_extended_hours"
    assert market_session.is_asset_market_open("NVDA", allow_extended=True) is True
    assert market_session.check_market_hours_preflight(allow_extended=True) is True

    # Sunday 21:00 ET -> OVERNIGHT_24H open
    sun_night = datetime(2026, 12, 20, 21, 0, 0, tzinfo=ZoneInfo("America/New_York"))
    monkeypatch.setattr(market_session, "get_current_ny_time", lambda: sun_night)
    assert market_session.get_us_market_session()["status"] == "OVERNIGHT_24H"

    # Friday 20:30 ET -> MARKET_CLOSED_WEEKEND
    fri_night = datetime(2026, 12, 18, 20, 30, 0, tzinfo=ZoneInfo("America/New_York"))
    monkeypatch.setattr(market_session, "get_current_ny_time", lambda: fri_night)
    assert market_session.get_us_market_session()["status"] == "MARKET_CLOSED_WEEKEND"

    # Simulated extended-hours limit order
    broker = AlpacaBrokerBridge(api_key="", secret_key="")
    res = broker.submit_extended_hours_limit_order(
        "NVDA", qty=5, side="buy", limit_price=140.55
    )
    assert res["status"] == "SIMULATED_SUCCESS"
    assert res["extended_hours"] is True

    # Simulated 24/7 fractional crypto order
    crypto_res = broker.submit_crypto_order("BTC-USD", side="buy", notional=500.0)
    assert crypto_res["status"] == "SIMULATED_SUCCESS"
    assert crypto_res["symbol"] == "BTC/USD"
    assert crypto_res["notional"] == 500.0
