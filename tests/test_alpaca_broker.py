import pytest
from unittest.mock import MagicMock, patch
from src.alpaca_broker import AlpacaBrokerBridge


def test_alpaca_broker_initialization():
    broker = AlpacaBrokerBridge(
        api_key="TEST_KEY",
        secret_key="TEST_SECRET",
        base_url="https://paper-api.alpaca.markets",
        is_paper=True,
    )
    assert broker.api_key == "TEST_KEY"
    assert broker.secret_key == "TEST_SECRET"
    assert broker.base_url == "https://paper-api.alpaca.markets"
    assert broker.headers["APCA-API-KEY-ID"] == "TEST_KEY"


@patch("src.alpaca_broker.requests.get")
def test_alpaca_broker_is_connected(mock_get):
    mock_get.return_value.status_code = 200
    broker = AlpacaBrokerBridge(
        api_key="TEST_KEY",
        secret_key="TEST_SECRET",
        base_url="https://paper-api.alpaca.markets",
    )
    assert broker.is_connected() is True


@patch("src.alpaca_broker.requests.get")
def test_alpaca_broker_get_account_summary(mock_get):
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = {
        "equity": "100000.00",
        "cash": "100000.00",
        "buying_power": "400000.00",
        "currency": "USD",
        "account_number": "PA3TEST12345",
    }
    broker = AlpacaBrokerBridge(
        api_key="TEST_KEY",
        secret_key="TEST_SECRET",
        base_url="https://paper-api.alpaca.markets",
    )
    summary = broker.get_account_summary()
    assert summary["status"] == "CONNECTED"
    assert summary["equity"] == 100000.0
    assert summary["cash"] == 100000.0
    assert summary["buying_power"] == 400000.0
    assert summary["account_number"] == "PA3TEST12345"


@patch("src.alpaca_broker.requests.post")
@patch("src.alpaca_broker.requests.get")
def test_alpaca_broker_submit_bracket_order(mock_get, mock_post):
    mock_get.return_value.status_code = 200
    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = {
        "id": "order-uuid-12345",
        "symbol": "NVDA",
        "qty": "10",
        "side": "buy",
        "order_class": "bracket",
    }

    broker = AlpacaBrokerBridge(
        api_key="TEST_KEY",
        secret_key="TEST_SECRET",
        base_url="https://paper-api.alpaca.markets",
    )
    res = broker.submit_bracket_order(
        ticker="NVDA", qty=10, take_profit_price=135.0, stop_loss_price=120.0
    )
    assert res["status"] == "SUBMITTED"
    assert res["order"]["id"] == "order-uuid-12345"


def test_alpaca_broker_fail_closed_when_disconnected(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    broker = AlpacaBrokerBridge(api_key="", secret_key="")
    summary = broker.get_account_summary()
    assert summary["status"] == "DISCONNECTED"
    assert summary["equity"] is None
    assert summary["cash"] is None
    assert summary["buying_power"] is None

    res = broker.submit_bracket_order("NVDA", 1, 150.0, 120.0)
    assert res["status"] == "DISCONNECTED"


@patch("src.alpaca_broker.requests.post")
@patch("src.alpaca_broker.requests.get")
def test_alpaca_broker_trading_halt_and_limit_collar(mock_get, mock_post, monkeypatch):
    mock_get.return_value.status_code = 200
    mock_post.return_value.status_code = 201
    mock_post.return_value.json.return_value = {"id": "lim-1"}
    broker = AlpacaBrokerBridge(api_key="K", secret_key="S")

    monkeypatch.setenv("TRADING_HALT", "true")
    halted = broker.submit_bracket_order("AAPL", 5, 250.0, 210.0)
    assert halted["status"] == "HALTED"
    mock_post.assert_not_called()

    monkeypatch.delenv("TRADING_HALT", raising=False)
    submitted = broker.submit_bracket_order(
        "AAPL",
        5,
        250.0,
        210.0,
        limit_price=225.50,
        time_in_force="day",
        client_order_id="v5-AAPL-20261230",
        timeout=10,
    )
    assert submitted["status"] == "SUBMITTED"
    payload = mock_post.call_args.kwargs["json"]
    assert payload["type"] == "limit"
    assert payload["limit_price"] == 225.5
    assert payload["time_in_force"] == "day"
    assert payload["client_order_id"] == "v5-AAPL-20261230"
    assert mock_post.call_args.kwargs["timeout"] == 10


def test_alpaca_broker_live_connection_integration():
    """
    Real integration test: connects to Alpaca's actual paper API endpoint
    using environment credentials from .env. Skips gracefully if credentials
    are not provided.
    """
    import os
    from dotenv import load_dotenv

    load_dotenv()

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        pytest.skip(
            "ALPACA_API_KEY or ALPACA_SECRET_KEY not found in environment; skipping live integration test."
        )

    broker = AlpacaBrokerBridge(
        api_key=api_key,
        secret_key=secret_key,
        base_url="https://paper-api.alpaca.markets",
        is_paper=True,
    )

    is_conn = broker.is_connected()
    assert is_conn is True, "Expected active connection to Alpaca paper endpoint"

    summary = broker.get_account_summary()
    assert summary["status"] == "CONNECTED"
    assert "equity" in summary
    assert "cash" in summary
    assert "buying_power" in summary
    assert summary["mode"] == "ALPACA PAPER"


@patch("src.alpaca_broker.requests.delete")
@patch("src.alpaca_broker.requests.get")
def test_alpaca_broker_close_position(mock_get, mock_delete):
    mock_get.return_value.status_code = 200
    mock_delete.return_value.status_code = 200

    broker = AlpacaBrokerBridge(
        api_key="TEST_KEY",
        secret_key="TEST_SECRET",
        base_url="https://paper-api.alpaca.markets",
    )
    res = broker.close_position("NVDA")
    assert res["status"] == "CLOSED"
    assert res["ticker"] == "NVDA"


@patch("src.alpaca_broker.requests.delete")
@patch("src.alpaca_broker.requests.get")
def test_alpaca_broker_close_all_positions(mock_get, mock_delete):
    mock_get.return_value.status_code = 200
    mock_delete.return_value.status_code = 200

    broker = AlpacaBrokerBridge(
        api_key="TEST_KEY",
        secret_key="TEST_SECRET",
        base_url="https://paper-api.alpaca.markets",
    )
    res = broker.close_all_positions()
    assert res["status"] == "LIQUIDATED_ALL"
