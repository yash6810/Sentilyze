"""Mocked-broker tests for Alpaca held-leg breakeven stop ratchet sync.

Strictly uses mocks and tmp_path; never calls live Alpaca or mutates real ledgers.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import run_canary_paper_session as runner
from src.alpaca_broker import AlpacaBrokerBridge
from src.canary_trader import CanaryAutonomousTrader


def _make_trader_with_pos(
    tmp_path: Path, ticker: str = "CVX", shares: int = 83
) -> CanaryAutonomousTrader:
    p_path = tmp_path / "canary_portfolio.json"
    t_path = tmp_path / "canary_trades.csv"
    state = {
        "version": "v4_1_canary",
        "initial_cash": 70000.0,
        "cash": 50000.0,
        "total_equity": 70000.0,
        "gross_exposure": 0.25,
        "net_realized_pnl": 0.0,
        "open_positions": {
            ticker: {
                "ticker": ticker,
                "shares": shares,
                "entry_price": 211.02,
                "entry_timestamp": "2026-12-28T14:33:15+00:00",
                "trailing_stop_price": 211.02,
                "take_profit_price": 220.09,
                "atr14_entry": 4.12,
                "entry_cost": 10.45,
                "current_price": 216.00,
                "mtm_value": 17928.00,
                "unrealized_pnl": 413.34,
                "high_water_mark": 216.04,
                "breakeven_locked": True,
            }
        },
        "history": [],
    }
    p_path.write_text(json.dumps(state), encoding="utf-8")
    t_path.write_text(
        "trade_id,ticker,side,shares,entry_price,exit_price,entry_time,exit_time,pnl_gross,costs,pnl_net,exit_reason\n",
        encoding="utf-8",
    )
    return CanaryAutonomousTrader(
        portfolio_path=p_path, trades_path=t_path, dry_run=False
    )


def _summary_with_ratchet(
    ticker: str = "CVX",
    shares: int = 83,
    prev_sl: float = 197.41,
    new_sl: float = 211.02,
) -> dict:
    return {
        "session_timestamp": "2026-12-31T14:35:00+00:00",
        "latest_bar_date": "2026-12-31",
        "macro_regime": {"is_bull": True, "spy_close": 600.0, "spy_sma200": 550.0},
        "portfolio_summary": {
            "open_positions_count": 1,
            "total_equity": 70000.0,
            "gross_exposure": 0.25,
        },
        "closed_trades": [],
        "executed_orders": [],
        "ratcheted_stops": [
            {
                "ticker": ticker,
                "shares": shares,
                "previous_stop_price": prev_sl,
                "previous_breakeven_locked": False,
                "new_stop_price": new_sl,
            }
        ],
    }


def _nested_order(
    symbol: str, qty: str, stop_id: str, stop_price: str, stop_status: str = "held"
) -> dict:
    return {
        "id": "parent-buy-1",
        "symbol": symbol,
        "side": "buy",
        "order_class": "bracket",
        "type": "market",
        "status": "filled",
        "legs": [
            {
                "id": "tp-leg-1",
                "symbol": symbol,
                "type": "limit",
                "qty": qty,
                "limit_price": "220.09",
                "status": "new",
            },
            {
                "id": stop_id,
                "symbol": symbol,
                "type": "stop",
                "qty": qty,
                "stop_price": stop_price,
                "status": stop_status,
            },
        ],
    }


def test_find_matching_stop_leg_finds_held_and_checks_qty():
    orders = [
        _nested_order("CVX", "83", "sl-held-83", "197.41", stop_status="held"),
        _nested_order("CVX", "10", "sl-held-10", "205.00", stop_status="held"),
        _nested_order("XOM", "105", "sl-canceled", "150.21", stop_status="canceled"),
    ]
    hit = runner._find_matching_stop_leg(orders, "CVX", expected_qty=83)
    assert hit is not None and hit["id"] == "sl-held-83"
    assert runner._find_matching_stop_leg(orders, "CVX", expected_qty=50) is None
    assert runner._find_matching_stop_leg(orders, "XOM", expected_qty=105) is None


def test_sync_replaces_held_stop_and_confirms_locally(tmp_path: Path):
    trader = _make_trader_with_pos(tmp_path, "CVX", 83)
    bridge = MagicMock()
    bridge.is_connected.return_value = True
    bridge.get_open_positions.return_value = [{"symbol": "CVX", "qty": "83"}]
    bridge.get_open_orders.side_effect = (
        lambda nested=True, status="open", limit=None: (
            [_nested_order("CVX", "83", "sl-cvx-83", "197.41", stop_status="held")]
            if status == "all"
            else []
        )
    )
    bridge.replace_order_stop_price.return_value = {"status": "REPLACED"}

    with patch.object(runner, "AlpacaBrokerBridge", return_value=bridge):
        actions = runner._sync_alpaca_paper_orders(
            _summary_with_ratchet("CVX", 83, 197.41, 211.02), trader=trader
        )

    bridge.replace_order_stop_price.assert_called_once_with("sl-cvx-83", 211.02)
    assert any("REPLACED" in a for a in actions)
    saved = json.loads(trader.portfolio_path.read_text(encoding="utf-8"))[
        "open_positions"
    ]["CVX"]
    assert saved["breakeven_locked"] is True
    assert saved["alpaca_stop_confirmed"] is True
    assert saved["alpaca_stop_price"] == 211.02


def test_sync_never_lowers_existing_stop(tmp_path: Path):
    trader = _make_trader_with_pos(tmp_path, "CVX", 83)
    bridge = MagicMock()
    bridge.is_connected.return_value = True
    bridge.get_open_positions.return_value = [{"symbol": "CVX", "qty": "83"}]
    bridge.get_open_orders.side_effect = (
        lambda nested=True, status="open", limit=None: (
            [_nested_order("CVX", "83", "sl-cvx-83", "213.50", stop_status="held")]
            if status == "all"
            else []
        )
    )

    with patch.object(runner, "AlpacaBrokerBridge", return_value=bridge):
        actions = runner._sync_alpaca_paper_orders(
            _summary_with_ratchet("CVX", 83, 197.41, 211.02), trader=trader
        )

    bridge.replace_order_stop_price.assert_not_called()
    assert any("refusing to lower stop" in a for a in actions)
    saved = json.loads(trader.portfolio_path.read_text(encoding="utf-8"))[
        "open_positions"
    ]["CVX"]
    assert saved["alpaca_stop_confirmed"] is True
    assert saved["alpaca_stop_price"] == 213.50


def test_sync_failure_alerts_and_reverts_local_protection(tmp_path: Path):
    trader = _make_trader_with_pos(tmp_path, "CVX", 83)
    bridge = MagicMock()
    bridge.is_connected.return_value = True
    bridge.get_open_positions.return_value = [{"symbol": "CVX", "qty": "83"}]
    bridge.get_open_orders.side_effect = (
        lambda nested=True, status="open", limit=None: (
            [_nested_order("CVX", "83", "sl-cvx-83", "197.41", stop_status="held")]
            if status == "all"
            else []
        )
    )
    bridge.replace_order_stop_price.return_value = {
        "status": "REJECTED",
        "details": "err",
    }

    with patch.object(runner, "AlpacaBrokerBridge", return_value=bridge):
        actions = runner._sync_alpaca_paper_orders(
            _summary_with_ratchet("CVX", 83, 197.41, 211.02), trader=trader
        )

    assert any(a.startswith("ALERT:") and "REJECTED" in a for a in actions)
    saved = json.loads(trader.portfolio_path.read_text(encoding="utf-8"))[
        "open_positions"
    ]["CVX"]
    assert saved["breakeven_locked"] is False
    assert saved["trailing_stop_price"] == 197.41
    assert saved["alpaca_stop_confirmed"] is False


def test_sync_missing_matching_leg_alerts_and_reverts_local_protection(tmp_path: Path):
    trader = _make_trader_with_pos(tmp_path, "CVX", 83)
    bridge = MagicMock()
    bridge.is_connected.return_value = True
    bridge.get_open_positions.return_value = [{"symbol": "CVX", "qty": "83"}]
    bridge.get_open_orders.return_value = [
        _nested_order("CVX", "12", "sl-wrong-qty", "197.41", stop_status="held")
    ]

    with patch.object(runner, "AlpacaBrokerBridge", return_value=bridge):
        actions = runner._sync_alpaca_paper_orders(
            _summary_with_ratchet("CVX", 83, 197.41, 211.02), trader=trader
        )

    bridge.replace_order_stop_price.assert_not_called()
    assert any(a.startswith("ALERT:") and "no matching" in a for a in actions)
    saved = json.loads(trader.portfolio_path.read_text(encoding="utf-8"))[
        "open_positions"
    ]["CVX"]
    assert saved["breakeven_locked"] is False
    assert saved["trailing_stop_price"] == 197.41
    assert saved["alpaca_stop_confirmed"] is False


def test_broker_get_open_orders_passes_status_and_limit():
    b = AlpacaBrokerBridge(api_key="k", secret_key="s", is_paper=True)
    resp = MagicMock(status_code=200)
    resp.json.return_value = []
    with patch("src.alpaca_broker.requests.get", return_value=resp) as mock_get:
        b.get_open_orders(nested=True, status="all", limit=100)
    called_url = mock_get.call_args[0][0]
    assert (
        "status=all" in called_url
        and "nested=true" in called_url
        and "limit=100" in called_url
    )


def test_option_a_blocks_buys_when_closed_but_allows_exits_and_ratchets(tmp_path: Path):
    trader = _make_trader_with_pos(tmp_path, "CVX", 83)
    bridge = MagicMock()
    bridge.is_connected.return_value = True
    bridge.get_open_positions.return_value = [
        {"symbol": "CVX", "qty": "83"},
        {"symbol": "RTX", "qty": "82"},
    ]
    bridge.get_open_orders.side_effect = (
        lambda nested=True, status="open", limit=None: (
            [_nested_order("CVX", "83", "sl-cvx-83", "197.41", stop_status="held")]
            if status == "all"
            else []
        )
    )
    bridge.close_position.return_value = {"status": "CLOSED"}
    bridge.replace_order_stop_price.return_value = {"status": "REPLACED"}

    summary = _summary_with_ratchet("CVX", 83, 197.41, 211.02)
    summary["closed_trades"] = [{"ticker": "RTX", "shares": 82}]
    summary["executed_orders"] = [
        {
            "ticker": "AAPL",
            "shares": 10,
            "price": 340.0,
            "initial_sl": 320.0,
            "initial_tp": 360.0,
        }
    ]
    summary["macro_regime"]["is_bull"] = False
    summary["portfolio_summary"]["open_positions_count"] = 0

    closed_session = {"is_open": False, "can_execute_extended": True}
    with (
        patch.object(runner, "AlpacaBrokerBridge", return_value=bridge),
        patch.object(runner, "get_us_market_session", return_value=closed_session),
    ):
        actions = runner._sync_alpaca_paper_orders(summary, trader=trader)

    # New buys (single-stock AND SGOV) strictly blocked when market is closed.
    bridge.submit_bracket_order.assert_not_called()
    bridge.submit_extended_hours_limit_order.assert_not_called()
    bridge.submit_market_order.assert_not_called()
    assert any("Blocked BUY 10 AAPL" in a for a in actions)
    assert any("Blocked SGOV BUY" in a for a in actions)
    # Risk-reducing exit and stop ratchet still proceed!
    bridge.close_position.assert_called_once_with("RTX")
    bridge.replace_order_stop_price.assert_called_once_with("sl-cvx-83", 211.02)
