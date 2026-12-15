"""
Canary Paper Trading Session CLI Runner (scripts/run_canary_paper_session.py).

Executes a daily Canary paper session over the 12-asset multi-sector universe.
Enforces Run 4.1 Champion gates:
- Macro trend gate (SPY 200 SMA lookback warmup)
- Native JSON XGBoost + Platt Sigmoid probability inference
- 4-Agent fast-mode committee deliberation
- CostAwareTradeFilter (min_atr_pct = 0.0125, hurdle = 2.5x)
- 50% GICS sector cap, 80% gross leverage ceiling, gamma_gap = 1.0 sizing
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

    payload = {
        "embeds": [
            {
                "title": "🛡️ Sentilyze Canary Production Desk (v4.1) — Daily Report",
                "color": 0x10B981 if macro["is_bull"] else 0xF59E0B,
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
                        "name": "Alpaca Paper Sync ([REDACTED_ALPACA_ACCOUNT_ID])",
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


def _find_open_stop_order_id(
    open_orders: List[Dict[str, Any]], ticker: str
) -> Optional[str]:
    """Locate the open stop/stop_limit child or standalone order ID for a ticker."""
    tk = ticker.upper()
    for order in open_orders:
        if order.get("symbol") == tk and order.get("type") in ("stop", "stop_limit"):
            return order.get("id")
        for leg in order.get("legs") or []:
            if leg.get("symbol", tk) == tk and leg.get("type") in (
                "stop",
                "stop_limit",
            ):
                if leg.get("status") not in ("filled", "canceled", "expired"):
                    return leg.get("id")
    return None


def _sync_alpaca_paper_orders(summary: Dict[str, Any]) -> List[str]:
    """Mirror Canary orders, breakeven ratchets, and bear-regime SGOV yield strictly to Alpaca Paper."""
    actions: List[str] = []
    bridge = AlpacaBrokerBridge(base_url=ALPACA_PAPER_BASE_URL, is_paper=True)
    if not bridge.is_connected():
        logger.warning(
            "Alpaca Paper API not connected; skipping Alpaca Paper order mirroring."
        )
        return ["Alpaca Paper API disconnected"]

    existing_positions = {
        p.get("symbol"): p for p in bridge.get_open_positions() if p.get("symbol")
    }
    open_orders = bridge.get_open_orders(nested=True)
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

    # 2. Mirror +1.0x ATR breakeven stop ratchets onto live stop-loss legs
    for r in summary.get("ratcheted_stops", []):
        stop_id = _find_open_stop_order_id(open_orders, r["ticker"])
        if stop_id:
            res = bridge.replace_order_stop_price(stop_id, float(r["new_stop_price"]))
            msg = f"Ratchet SL {r['ticker']} -> ${r['new_stop_price']:.2f}: {res.get('status')}"
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")

    # 3. Bear-Regime Defensive T-Bill Yield (SGOV) vs Bull-Regime Unwind
    session = get_us_market_session()
    use_extended_limit = not session.get("is_open", False) and session.get(
        "can_execute_extended", False
    )
    is_bull = bool(summary["macro_regime"]["is_bull"])
    open_equity_count = int(summary["portfolio_summary"].get("open_positions_count", 0))
    if is_bull and "SGOV" in existing_positions:
        res = bridge.close_position("SGOV")
        msg = f"Unwind Defensive SGOV (Bull Regime): {res.get('status')}"
        actions.append(msg)
        logger.info(f"[Alpaca Paper Mirror] {msg}")
    elif not is_bull and open_equity_count == 0 and "SGOV" not in existing_positions:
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
            if use_extended_limit:
                res = bridge.submit_extended_hours_limit_order(
                    "SGOV",
                    qty=sgov_qty,
                    side="buy",
                    limit_price=round(sgov_price * 1.001, 2),
                )
            else:
                res = bridge.submit_market_order("SGOV", qty=sgov_qty, side="buy")
            msg = f"Park Bear Cash in {sgov_qty} SGOV (~${sgov_qty * sgov_price:,.2f}): {res.get('status')}"
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")

    # 4. Submit new Bracket BUY (regular hours) or Extended-Hours Limit BUY (23h session)
    for o in summary.get("executed_orders", []):
        ticker = o["ticker"]
        qty = int(o["shares"])
        if qty <= 0:
            continue
        if ticker in existing_positions or ticker in open_buy_symbols:
            msg = f"Skipped duplicate BUY {ticker} (already held/pending on Alpaca)"
            actions.append(msg)
            logger.info(f"[Alpaca Paper Mirror] {msg}")
            continue
        if use_extended_limit:
            limit_px = round(float(o.get("price", o["initial_tp"] * 0.9)) * 1.001, 2)
            res = bridge.submit_extended_hours_limit_order(
                ticker=ticker,
                qty=qty,
                side="buy",
                limit_price=limit_px,
            )
            msg = f"Extended Limit BUY {qty} {ticker} @ ${limit_px:.2f}: {res.get('status')}"
        else:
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
            alpaca_actions = _sync_alpaca_paper_orders(summary)
        if args.notify_discord:
            _send_canary_discord_report(summary, alpaca_actions=alpaca_actions)


if __name__ == "__main__":
    main()
