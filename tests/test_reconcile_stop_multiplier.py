"""Unit tests for exact broker-stop reconciliation, regime ATR fallback, and failure safety."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.canary_trader import CanaryAutonomousTrader, CanaryPosition


def _xom_pos(
    entry: float = 161.0114,
    stop: float = 154.3778,
    locked: bool = False,
) -> CanaryPosition:
    return CanaryPosition(
        ticker="XOM",
        shares=105,
        entry_price=entry,
        entry_timestamp="2026-12-27T14:46:48+00:00",
        trailing_stop_price=stop,
        take_profit_price=168.45,
        atr14_entry=3.3167857142857105,
        entry_cost=10.09,
        current_price=162.99,
        mtm_value=17113.95,
        unrealized_pnl=207.75,
        high_water_mark=163.64,
        breakeven_locked=locked,
    )


def test_bear_regime_keeps_xom_at_exact_confirmed_alpaca_stop_150_21(tmp_path: Path):
    trader = CanaryAutonomousTrader(
        portfolio_path=tmp_path / "p.json", trades_path=tmp_path / "t.csv", dry_run=True
    )
    pos_map = {"XOM": _xom_pos(entry=161.0114, stop=154.3778, locked=False)}
    trader.reconcile_open_positions_with_alpaca(
        pos_map,
        broker_positions=[{"symbol": "XOM", "avg_entry_price": "161.0114"}],
        is_macro_bull=False,
        broker_stop_prices={"XOM": 150.21},
        broker_orders_ok=True,
    )
    p = pos_map["XOM"]
    # Must match Alpaca's held stop EXACTLY — NOT bear 1.5x ATR (156.0362) or old 2.0x (154.3778).
    assert p.trailing_stop_price == 150.21
    assert p.alpaca_stop_price == 150.21
    assert p.alpaca_stop_confirmed is True
    assert p.breakeven_locked is False


def test_confirmed_broker_stop_sets_exact_price_even_when_lower_than_calculated(
    tmp_path: Path,
):
    trader = CanaryAutonomousTrader(
        portfolio_path=tmp_path / "p.json", trades_path=tmp_path / "t.csv", dry_run=True
    )
    pos_map = {"XOM": _xom_pos(entry=160.16, stop=160.16, locked=True)}
    trader.reconcile_open_positions_with_alpaca(
        pos_map,
        broker_positions=[{"symbol": "XOM", "avg_entry_price": "161.0114"}],
        is_macro_bull=False,
        broker_stop_prices={"XOM": 150.21},
        broker_orders_ok=True,
    )
    p = pos_map["XOM"]
    assert p.trailing_stop_price == 150.21
    assert p.alpaca_stop_confirmed is True
    assert p.breakeven_locked is False


def test_no_broker_stop_uses_regime_atr_and_alerts_unprotected(tmp_path: Path, caplog):
    trader = CanaryAutonomousTrader(
        portfolio_path=tmp_path / "p.json", trades_path=tmp_path / "t.csv", dry_run=True
    )
    # Bull -> 3.0x ATR
    pos_bull = {"XOM": _xom_pos(entry=160.16, stop=160.16, locked=True)}
    with caplog.at_level(logging.ERROR):
        trader.reconcile_open_positions_with_alpaca(
            pos_bull,
            broker_positions=[{"symbol": "XOM", "avg_entry_price": "161.0114"}],
            is_macro_bull=True,
            broker_stop_prices={},
            broker_orders_ok=True,
        )
    assert pos_bull["XOM"].trailing_stop_price == round(
        161.0114 - 3.0 * 3.3167857142857105, 4
    )
    assert pos_bull["XOM"].alpaca_stop_confirmed is False
    assert "UNPROTECTED" in caplog.text

    # Bear -> 1.5x ATR
    caplog.clear()
    pos_bear = {"XOM": _xom_pos(entry=160.16, stop=160.16, locked=True)}
    with caplog.at_level(logging.ERROR):
        trader.reconcile_open_positions_with_alpaca(
            pos_bear,
            broker_positions=[{"symbol": "XOM", "avg_entry_price": "161.0114"}],
            is_macro_bull=False,
            broker_stop_prices={},
            broker_orders_ok=True,
        )
    assert pos_bear["XOM"].trailing_stop_price == round(
        161.0114 - 1.5 * 3.3167857142857105, 4
    )
    assert pos_bear["XOM"].alpaca_stop_confirmed is False
    assert "UNPROTECTED" in caplog.text


def test_broker_orders_query_failure_leaves_ledger_unchanged_and_alerts(
    tmp_path: Path, caplog, monkeypatch
):
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
    trader = CanaryAutonomousTrader(
        portfolio_path=tmp_path / "p.json", trades_path=tmp_path / "t.csv", dry_run=True
    )
    pos_map = {"XOM": _xom_pos(entry=160.16, stop=154.3778, locked=False)}

    pos_resp = MagicMock(status_code=200)
    pos_resp.json.return_value = [{"symbol": "XOM", "avg_entry_price": "161.0114"}]
    ord_resp = MagicMock(status_code=503)

    with (
        patch("src.canary_trader.requests.get", side_effect=[pos_resp, ord_resp]),
        caplog.at_level(logging.ERROR),
    ):
        adj = trader.reconcile_open_positions_with_alpaca(pos_map, is_macro_bull=False)

    assert adj == []
    assert pos_map["XOM"].entry_price == 160.16
    assert pos_map["XOM"].trailing_stop_price == 154.3778
    assert "ALERT:" in caplog.text
