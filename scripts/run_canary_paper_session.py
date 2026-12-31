"""
Canary Paper Trading Session CLI Runner (scripts/run_canary_paper_session.py).

Executes a daily Canary paper session over the 12-asset multi-sector universe.
Enforces Run 4.1 Champion gates:
- Macro trend gate (SPY 200 SMA lookback warmup)
- Native JSON XGBoost + Platt Sigmoid probability inference
- 4-Agent fast-mode committee deliberation
- CostAwareTradeFilter (min_atr_pct = 0.0125, hurdle = 2.5x)
- 30% GICS sector cap, 80% gross leverage ceiling, gamma_gap = 1.0 sizing
- Isolated ledger persistence in results/canary_paper_portfolio.json and results/canary_executed_trades.csv

Usage:
  python scripts/run_canary_paper_session.py --dry-run
  python scripts/run_canary_paper_session.py --execute-paper [--notify-discord] [--sync-alpaca-paper]
  python scripts/run_canary_paper_session.py --train-models
"""

import argparse
import logging
import math
import os
import sys
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

sys.path.insert(0, ".")

from src.alpaca_broker import ALPACA_PAPER_BASE_URL, AlpacaBrokerBridge  # noqa: E402
from src.canary_trader import CanaryAutonomousTrader  # noqa: E402
from src.data_ingestion import get_price_history  # noqa: E402
from src.market_session import get_us_market_session  # noqa: E402

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def _send_canary_discord_report(
    summary: Dict[str, Any], alpaca_actions: Optional[List[str]] = None
) -> None:
    """Post a formatted Canary session summary embed to DISCORD_WEBHOOK_URL."""
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url or not webhook_url.startswith("http"):
        logger.warning("DISCORD_WEBHOOK_URL not configured; skipping Discord alert.")
        return

    macro = summary["macro_regime"]
    port = summary["portfolio_summary"]
    orders = summary.get("executed_orders", [])
    closed = summary.get("closed_trades", [])

    orders_str = (
        "\n".join(
            f"• BUY {o['shares']} {o['ticker']} @ ${o['entry_price']:.2f} "
            f"(SL: ${o['initial_sl']:.2f}, TP: ${o['initial_tp']:.2f})"
            for o in orders
        )
        if orders
        else "None (Macro/Hurdle vetoed or fully deployed)"
    )
    closed_str = (
        "\n".join(
            f"• SELL {t['shares']} {t['ticker']} @ ${t['exit_price']:.2f} "
            f"({t['exit_reason']}, Net: ${t['pnl_net']:+,.2f})"
            for t in closed
        )
        if closed
        else "None"
    )
    alpaca_str = (
        "\n".join(f"• {a}" for a in alpaca_actions)
        if alpaca_actions
        else "Not synced / No broker changes"
    )

    has_alert = any(str(a).startswith("ALERT:") for a in (alpaca_actions or []))
    payload = {
        "embeds": [
            {
                "title": "🛡️ Sentilyze Canary Production Desk (v4.1) — Daily Report",
                "color": (
                    0xEF4444
                    if has_alert
                    else (0x10B981 if macro["is_bull"] else 0xF59E0B)
                ),
                "fields": [
                    {
                        "name": "Latest Bar Date",
                        "value": str(summary.get("latest_bar_date", "N/A")),
                        "inline": True,
                    },
                    {
                        "name": "SPY vs SMA200",
                        "value": f"${macro['spy_close']:.2f} vs ${macro['spy_sma200']:.2f} "
                        f"({'BULL' if macro['is_bull'] else 'BEAR — T-Bill Mode'})",
                        "inline": True,
                    },
                    {
                        "name": "Total Equity",
                        "value": f"${port['total_equity']:,.2f}",
                        "inline": True,
                    },
                    {
                        "name": "Gross Exposure",
                        "value": f"{port['gross_exposure']:.2%}",
                        "inline": True,
                    },
                    {
                        "name": "Admitted Orders",
                        "value": orders_str[:1024],
                        "inline": False,
                    },
                    {
                        "name": "Closed Exits",
                        "value": closed_str[:1024],
                        "inline": False,
                    },
                    {
                        "name": "Alpaca Paper Sync",
                        "value": alpaca_str[:1024],
                        "inline": False,
                    },
                ],
                "timestamp": summary["session_timestamp"],
            }
        ]
    }
    try:
        resp = requests.post(webhook_url, json=payload, timeout=8)
        logger.info(f"Discord Canary report dispatched (HTTP {resp.status_code}).")
    except Exception as e:
        logger.warning(f"Failed to dispatch Discord Canary report: {e}")


_ACTIVE_STOP_STATUSES = {"held", "new", "accepted", "pending_new", "partially_filled"}


def _parse_optional_float(val: Any) -> Optional[float]:
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _find_matching_stop_leg(
    orders: List[Dict[str, Any]],
    ticker: str,
    expected_qty: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Locate an active stop/stop_limit order or nested child leg (including status='held').

    Matches exact symbol AND (when provided) exact quantity. Never returns filled,
    canceled, expired, rejected, or replaced legs.
    """
    tk = ticker.upper().strip()
    candidates: List[Dict[str, Any]] = []

    def _consider(item: Dict[str, Any], parent_symbol: Optional[str] = None) -> None:
        item_sym = str(item.get("symbol") or parent_symbol or "").upper().strip()
        if item_sym != tk:
            return
        if str(item.get("type", "")).lower() not in ("stop", "stop_limit"):
            return
        status = str(item.get("status", "")).lower()
        if status not in _ACTIVE_STOP_STATUSES:
            return
        if expected_qty is not None:
            leg_qty = _parse_optional_float(item.get("qty"))
            if leg_qty is None or abs(leg_qty - float(expected_qty)) > 1e-6:
                return
        oid = item.get("id")
        if not oid:
            return
        candidates.append(item)

    for order in orders:
        parent_sym = str(order.get("symbol", "")).upper().strip()
        _consider(order, parent_sym)
        for leg in order.get("legs") or []:
            if isinstance(leg, dict):
                _consider(leg, parent_sym)

    if not candidates:
        return None
    # If multiple matches exist, pick the one with the highest current stop_price
    # (defensive: never choose a lower stale leg over an active higher one).
    return max(
        candidates,
        key=lambda c: _parse_optional_float(c.get("stop_price")) or 0.0,
    )


def _find_open_stop_order_id(
    open_orders: List[Dict[str, Any]],
    ticker: str,
    expected_qty: Optional[float] = None,
) -> Optional[str]:
    """Locate the active stop/stop_limit child (incl. 'held') or standalone order ID."""
    leg = _find_matching_stop_leg(open_orders, ticker, expected_qty=expected_qty)
    return str(leg["id"]) if leg and leg.get("id") else None


def _sync_alpaca_paper_orders(
    summary: Dict[str, Any],
    trader: Optional[CanaryAutonomousTrader] = None,
) -> List[str]:
    """Mirror Canary orders, breakeven ratchets, and bear-regime SGOV yield strictly to Alpaca Paper."""
    actions: List[str] = []
    bridge = AlpacaBrokerBridge(base_url=ALPACA_PAPER_BASE_URL, is_paper=True)
    if not bridge.is_connected():
        logger.error(
            "ALERT: Alpaca Paper API not connected; skipping Alpaca Paper order mirroring "
            "and leaving stop ratchets unconfirmed locally."
        )
        if trader is not None:
            for r in summary.get("ratcheted_stops", []):
                trader.record_stop_sync_confirmation(
                    r["ticker"],
                    confirmed=False,
                    previous_stop_price=r.get("previous_stop_price"),
                    previous_breakeven_locked=bool(
                        r.get("previous_breakeven_locked", False)
                    ),
                )
        return ["ALERT: Alpaca Paper API disconnected"]

    existing_positions = {
        p.get("symbol"): p for p in bridge.get_open_positions() if p.get("symbol")
    }
    open_orders = bridge.get_open_orders(nested=True)
    # Include 'held' OCO bracket stop-loss child legs (hidden by status=open on Alpaca).
    try:
        all_orders = bridge.get_open_orders(nested=True, status="all", limit=100)
    except TypeError:
        # Backward compatibility for simple mocks exposing get_open_orders(nested=True) only.
        all_orders = open_orders
    open_buy_symbols = {
        o.get("symbol")
        for o in open_orders
        if o.get("side") == "buy" and o.get("symbol")
    }

    # 1. Close exited positions
    for t in summary.get("closed_trades", []):
        res = bridge.close_position(t["ticker"])
        msg = f"Close {t['ticker']}: {res.get('status')}"
        actions.append(msg)
        logger.info(f"[Alpaca Paper Mirror] {msg}")

    # 2. Mirror +1.0x ATR breakeven stop ratchets onto live stop-loss legs (incl. status='held')
    for r in summary.get("ratcheted_stops", []):
        tk = str(r["ticker"]).upper()
        new_sl = round(float(r["new_stop_price"]), 2)
        prev_sl = r.get("previous_stop_price")
        prev_locked = bool(r.get("previous_breakeven_locked", False))
        expected_qty = _parse_optional_float(r.get("shares"))
        if expected_qty is None and tk in existing_positions:
            expected_qty = _parse_optional_float(existing_positions[tk].get("qty"))

        stop_leg = _find_matching_stop_leg(all_orders, tk, expected_qty=expected_qty)
        if not stop_leg:
            msg = (
                f"ALERT: Ratchet SL {tk} -> ${new_sl:.2f} FAILED "
                f"(no matching held/open stop leg for qty={expected_qty}) — NOT marked protected locally"
            )
            actions.append(msg)
            logger.error(f"[Alpaca Paper Mirror] {msg}")
            if trader is not None:
                trader.record_stop_sync_confirmation(
                    tk,
                    confirmed=False,
                    previous_stop_price=prev_sl,
                    previous_breakeven_locked=prev_locked,
                )
            continue

        current_sl = _parse_optional_float(stop_leg.get("stop_price")) or 0.0
        # Safety invariant: NEVER lower an existing broker stop-loss order.
        if new_sl < current_sl - 1e-6:
            msg = (
                f"Skipped SL ratchet {tk}: target ${new_sl:.2f} < existing Alpaca stop "
                f"${current_sl:.2f} (refusing to lower stop)"
            )
            actions.append(msg)
            logger.warning(f"[Alpaca Paper Mirror] {msg}")
            if trader is not None:
                trader.record_stop_sync_confirmation(
                    tk,
                    confirmed=True,
                    broker_stop_price=current_sl,
                )
            continue
        if abs(new_sl - current_sl) <= 1e-6:
            msg = f"Ratchet SL {tk} already at ${current_sl:.2f} on Alpaca (CONFIRMED)"
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")
            if trader is not None:
                trader.record_stop_sync_confirmation(
                    tk,
                    confirmed=True,
                    broker_stop_price=current_sl,
                )
            continue

        stop_id = str(stop_leg["id"])
        res = bridge.replace_order_stop_price(stop_id, new_sl)
        status = str(res.get("status", "UNKNOWN"))
        if status == "REPLACED":
            msg = (
                f"Ratchet SL {tk} ${current_sl:.2f} -> ${new_sl:.2f} "
                f"(qty={expected_qty}): REPLACED"
            )
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")
            if trader is not None:
                trader.record_stop_sync_confirmation(
                    tk,
                    confirmed=True,
                    broker_stop_price=new_sl,
                )
        else:
            msg = (
                f"ALERT: Ratchet SL {tk} ${current_sl:.2f} -> ${new_sl:.2f} FAILED "
                f"({status}) — NOT marked protected locally"
            )
            actions.append(msg)
            logger.error(f"[Alpaca Paper Mirror] {msg}")
            if trader is not None:
                trader.record_stop_sync_confirmation(
                    tk,
                    confirmed=False,
                    previous_stop_price=prev_sl,
                    previous_breakeven_locked=prev_locked,
                )

    # 3. Bear-Regime Defensive T-Bill Yield (SGOV) vs Bull-Regime Unwind
    session = get_us_market_session()
    market_is_open = bool(session.get("is_open", False))
    is_bull = bool(summary["macro_regime"]["is_bull"])
    open_equity_count = int(summary["portfolio_summary"].get("open_positions_count", 0))
    if is_bull and "SGOV" in existing_positions:
        res = bridge.close_position("SGOV")
        msg = f"Unwind Defensive SGOV (Bull Regime): {res.get('status')}"
        actions.append(msg)
        logger.info(f"[Alpaca Paper Mirror] {msg}")
    elif not is_bull and open_equity_count == 0 and "SGOV" not in existing_positions:
        if not market_is_open:
            msg = "Blocked SGOV BUY (market closed — Option A forbids extended-hours entries)"
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")
        else:
            acc = bridge.get_account_summary()
            alpaca_cash = float(acc.get("cash", 0.0))
            sgov_price = 100.0
            try:
                sgov_df = get_price_history("SGOV", period="5d", use_cache=False)
                if sgov_df is not None and not sgov_df.empty:
                    sgov_price = float(sgov_df["Close"].iloc[-1])
            except Exception:
                pass
            sgov_qty = int(math.floor((alpaca_cash * 0.80) / max(sgov_price, 1.0)))
            if sgov_qty > 0 and "SGOV" not in open_buy_symbols:
                res = bridge.submit_market_order("SGOV", qty=sgov_qty, side="buy")
                msg = f"Park Bear Cash in {sgov_qty} SGOV (~${sgov_qty * sgov_price:,.2f}): {res.get('status')}"
                actions.append(msg)
                logger.info(f"[Alpaca Paper Mirror] {msg}")

    # 4. Submit new Bracket BUY during regular market hours ONLY (Option A).
    # Extended-hours entries are disabled because Alpaca does not trigger stop legs outside RTH.
    for o in summary.get("executed_orders", []):
        ticker = o["ticker"]
        qty = int(o["shares"])
        if qty <= 0:
            continue
        if not market_is_open:
            msg = (
                f"Blocked BUY {qty} {ticker} (market closed — Option A forbids "
                f"unprotected extended-hours entries)"
            )
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")
            continue
        if ticker in existing_positions or ticker in open_buy_symbols:
            msg = f"Skipped duplicate BUY {ticker} (already held/pending on Alpaca)"
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")
            continue
        res = bridge.submit_bracket_order(
            ticker=ticker,
            qty=qty,
            take_profit_price=float(o["initial_tp"]),
            stop_loss_price=float(o["initial_sl"]),
            side="buy",
        )
        msg = f"Bracket BUY {qty} {ticker} (SL ${o['initial_sl']:.2f} / TP ${o['initial_tp']:.2f}): {res.get('status')}"
        actions.append(msg)
        logger.info(f"[Alpaca Paper Mirror] {msg}")

    return actions


def main():
    parser = argparse.ArgumentParser(
        description="Sentilyze Canary Paper Trading Session Runner (Run 5.2)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate today's Canary session without mutating paper trading ledgers",
    )
    parser.add_argument(
        "--execute-paper",
        action="store_true",
        help="Execute today's Canary session and persist state to results/canary_paper_portfolio.json",
    )
    parser.add_argument(
        "--notify-discord",
        action="store_true",
        help="Post formatted session summary to DISCORD_WEBHOOK_URL when executing paper",
    )
    parser.add_argument(
        "--sync-alpaca-paper",
        action="store_true",
        help="Mirror whole-share bracket orders to Alpaca Paper (paper-api.alpaca.markets)",
    )
    parser.add_argument(
        "--train-models",
        action="store_true",
        help="Retrain and serialize production model artifacts to models/production_v4_1/",
    )

    args = parser.parse_args()

    if args.train_models:
        from scripts.serialize_production_models import train_and_serialize_all

        logger.info("Executing production model training & serialization...")
        train_and_serialize_all()
        return

    # Default to dry-run if neither is explicitly passed
    is_dry_run = True if args.dry_run or not args.execute_paper else False

    logger.info(f"Initializing Canary Autonomous Trader (Dry Run: {is_dry_run})...")
    trader = CanaryAutonomousTrader(dry_run=is_dry_run)
    summary = trader.run_daily_session(dry_run=is_dry_run)

    print("\n" + "=" * 105)
    print(f"SENTILYZE CANARY PAPER TRADING SESSION ({summary['session_timestamp']})")
    print(
        f"Latest Bar Date: {summary.get('latest_bar_date', 'N/A')} | "
        f"Mode: {'DRY RUN (Simulated Only - No Ledger Mutation)' if is_dry_run else 'LIVE PAPER EXECUTION (Ledger Mutated)'}"
    )
    print("=" * 105)

    macro = summary["macro_regime"]
    print(
        f"Macro Gate : SPY Close = ${macro['spy_close']:.2f} | SMA200 = ${macro['spy_sma200']:.2f} | Bull Market: {macro['is_bull']}"
    )

    port = summary["portfolio_summary"]
    print(
        f"Portfolio  : Cash = ${port['cash']:,.2f} | Holdings = ${port['holdings_value']:,.2f} | "
        f"Total Equity = ${port['total_equity']:,.2f} | Gross Exposure = {port['gross_exposure']:.2%}"
    )
    print("-" * 105)

    print(
        f"DIAGNOSTIC ADMISSION & VETO MATRIX ({len(summary['diagnostic_table'])} ASSETS):"
    )
    print(
        f"{'Ticker':<7} {'Sector':<14} {'Close':<9} {'ATR%':<8} {'P_up':<8} {'P_eff':<8} {'Decision':<24} {'Hurdle Reason'}"
    )
    print("-" * 105)
    for row in summary["diagnostic_table"]:
        close_str = (
            f"${row['close']:.2f}"
            if isinstance(row["close"], (int, float))
            else str(row["close"])
        )
        p_up_str = (
            f"{row['p_up']:.4f}"
            if isinstance(row["p_up"], (int, float))
            else str(row["p_up"])
        )
        p_eff_str = (
            f"{row['p_eff']:.4f}"
            if isinstance(row["p_eff"], (int, float))
            else str(row["p_eff"])
        )
        print(
            f"{row['ticker']:<7} {row['sector']:<14} {close_str:<9} {row['atr_pct']:<8} "
            f"{p_up_str:<8} {p_eff_str:<8} {row['status']:<24} {row['hurdle_decision']}"
        )
    print("-" * 105)

    if summary["executed_orders"]:
        print(f"EXECUTED / PROPOSED ORDERS ({len(summary['executed_orders'])}):")
        for o in summary["executed_orders"]:
            print(
                f"  🟢 BUY {o['shares']} shares of {o['ticker']} @ ${o['entry_price']:.2f} "
                f"(Capital: ${o['allocated_capital']:,.2f}, Initial SL: ${o['initial_sl']:.2f}, "
                f"Initial TP: ${o['initial_tp']:.2f}, Frictions: ${o['costs']:.2f})"
            )
    else:
        print(
            "EXECUTED / PROPOSED ORDERS: None (All signals vetoed or capital fully deployed)."
        )

    if summary["closed_trades"]:
        print(f"\nCLOSED TRADES THIS SESSION ({len(summary['closed_trades'])}):")
        for t in summary["closed_trades"]:
            print(
                f"  🔴 SELL {t['shares']} shares of {t['ticker']} @ ${t['exit_price']:.2f} | "
                f"Reason: {t['exit_reason']} | Net PnL: ${t['pnl_net']:,.2f}"
            )

    print("=" * 105)

    if not is_dry_run:
        alpaca_actions: Optional[List[str]] = None
        if args.sync_alpaca_paper:
            alpaca_actions = _sync_alpaca_paper_orders(summary, trader=trader)
        if args.notify_discord:
            _send_canary_discord_report(summary, alpaca_actions=alpaca_actions)


if __name__ == "__main__":
    main()
