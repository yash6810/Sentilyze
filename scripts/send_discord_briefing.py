"""
Sentilyze 23-Hour Cloud Discord Briefing Dispatcher.

Generates a structured pre-market / overnight intelligence briefing combining:
1. 23h US Market Session & SPY Macro Regime Gate (Close vs SMA200)
2. Live Alpaca Paper Account State ([REDACTED_ALPACA_ACCOUNT_ID]: Equity, Cash, Holdings)
3. Top Canary 19-Asset Watchlist Signals (dry-run only; zero ledger mutation)
4. Live News Catalysts (Benzinga primary + multi-hub website scraper)

Usage:
  python scripts/send_discord_briefing.py --dry-run
  python scripts/send_discord_briefing.py --notify-discord
"""

import argparse
import logging
import os
import sys
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

sys.path.insert(0, ".")

from src.alpaca_broker import ALPACA_PAPER_BASE_URL, AlpacaBrokerBridge  # noqa: E402
from src.canary_trader import CanaryAutonomousTrader  # noqa: E402
from src.data_ingestion import get_news  # noqa: E402
from src.market_session import get_us_market_session  # noqa: E402

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("discord_briefing")


def fetch_top_news_catalysts(
    tickers: List[str], max_per_ticker: int = 2
) -> Dict[str, List[str]]:
    """Fetch top Benzinga-first & multi-website news headlines for watchlist tickers."""
    catalysts: Dict[str, List[str]] = {}
    for ticker in tickers:
        try:
            df = get_news(ticker, use_cache=False)
            if df is not None and not df.empty:
                title_col = "Title" if "Title" in df.columns else "title"
                if title_col in df.columns:
                    raw_titles = [
                        str(t).strip()[:120]
                        for t in df[title_col].dropna().tolist()
                        if str(t).strip()
                    ]
                    real_titles = [
                        t
                        for t in raw_titles
                        if "[Ephemeral_Key]" not in t and "[_0xWhale]" not in t
                    ]
                    titles = real_titles[:max_per_ticker]
                    if titles:
                        catalysts[ticker] = titles
        except Exception as exc:
            logger.debug(f"News catalyst fetch notice for {ticker}: {exc}")
    return catalysts


def build_discord_briefing_payload(
    max_watchlist: int = 5, max_news_tickers: int = 3
) -> Dict[str, Any]:
    """Build the Discord embed payload without mutating any portfolio ledger."""
    session = get_us_market_session()
    trader = CanaryAutonomousTrader(dry_run=True)
    summary = trader.run_daily_session(dry_run=True)

    macro = summary.get("macro_regime", {})
    is_bull = bool(macro.get("is_bull", False))
    spy_close = float(macro.get("spy_close", 0.0))
    spy_sma200 = float(macro.get("spy_sma200", 0.0))
    bar_date = summary.get("latest_bar_date", "N/A")

    # Alpaca Paper state (read-only)
    alpaca_lines: List[str] = []
    bridge = AlpacaBrokerBridge(base_url=ALPACA_PAPER_BASE_URL, is_paper=True)
    if bridge.is_connected():
        acc = bridge.get_account_summary()
        equity = float(acc.get("equity", 0.0))
        cash = float(acc.get("cash", 0.0))
        positions = bridge.get_open_positions()
        pos_str = (
            ", ".join(
                f"{p.get('symbol')} ({p.get('qty')} sh, ${float(p.get('market_value', 0)):,.2f})"
                for p in positions
            )
            if positions
            else "None"
        )
        alpaca_lines.append(
            f"**Equity:** `${equity:,.2f}` | **Cash:** `${cash:,.2f}`\n**Holdings:** {pos_str}"
        )
    else:
        alpaca_lines.append("Alpaca Paper not connected in current environment.")

    def _safe_peff(row: Dict[str, Any]) -> float:
        try:
            return float(row.get("p_eff", 0.0))
        except (TypeError, ValueError):
            return -1.0

    # Rank watchlist candidates by effective conviction P_eff
    diag = sorted(
        summary.get("diagnostic_table", []),
        key=_safe_peff,
        reverse=True,
    )
    top_rows = diag[:max_watchlist]
    watchlist_lines = []
    for r in top_rows:
        close_val = (
            r["close"] if isinstance(r["close"], str) else f"${float(r['close']):.2f}"
        )
        atr_val = (
            r["atr_pct"]
            if isinstance(r["atr_pct"], str)
            else f"{float(r['atr_pct'])*100:.2f}%"
        )
        peff_num = _safe_peff(r)
        peff_str = f"{peff_num:.3f}" if peff_num >= 0 else "N/A"
        status_str = r.get("status", r.get("decision", "UNKNOWN"))
        watchlist_lines.append(
            f"• **{r['ticker']}** (`{close_val}`, ATR `{atr_val}`, "
            f"`P_eff={peff_str}`) → `{status_str}`"
        )

    # Fetch Benzinga-first + website scraper headlines for top signals
    news_tickers = [r["ticker"] for r in diag[:max_news_tickers]]
    catalysts = fetch_top_news_catalysts(news_tickers)
    news_lines = []
    for tk, headlines in catalysts.items():
        joined = " | ".join(headlines)
        news_lines.append(f"• **{tk}:** {joined}")
    if not news_lines:
        news_lines.append("No fresh catalysts returned for top watchlist.")

    color = 0x10B981 if is_bull else 0xF59E0B
    regime_badge = (
        "🟢 BULL (Equities Enabled)" if is_bull else "🟡 BEAR (SGOV Shield Active)"
    )

    embed = {
        "title": f"📡 Sentilyze 23h Market Briefing — {bar_date}",
        "description": (
            f"**Session:** {session.get('icon', '')} `{session.get('status', 'UNKNOWN')}` "
            f"(`{session.get('time_edt', '')}`)\n"
            f"**Order Mode:** `{session.get('order_mode', 'closed')}`"
        ),
        "color": color,
        "fields": [
            {
                "name": "🏛️ Macro Regime Gate",
                "value": (
                    f"{regime_badge}\n"
                    f"`SPY Close: ${spy_close:.2f}` vs `SMA200: ${spy_sma200:.2f}`"
                ),
                "inline": False,
            },
            {
                "name": "💼 Alpaca Paper Desk ([REDACTED_ALPACA_ACCOUNT_ID])",
                "value": "\n".join(alpaca_lines),
                "inline": False,
            },
            {
                "name": f"🎯 Top {len(top_rows)} Watchlist Signals ({len(summary.get('diagnostic_table', []))}-Asset Universe)",
                "value": "\n".join(watchlist_lines) if watchlist_lines else "None",
                "inline": False,
            },
            {
                "name": "📰 Live Catalysts (Benzinga + Web Scraper)",
                "value": "\n".join(news_lines)[:1024],
                "inline": False,
            },
        ],
        "footer": {
            "text": "Sentilyze Cloud Briefing • Read-Only Diagnostic (Zero Ledger Mutation)"
        },
    }
    return {"embeds": [embed]}


def dispatch_discord_briefing(payload: Dict[str, Any]) -> bool:
    """Send the briefing embed to DISCORD_WEBHOOK_URL."""
    webhook = os.getenv("DISCORD_WEBHOOK_URL") or os.getenv("TRADE_BOT")
    if not webhook:
        logger.warning("DISCORD_WEBHOOK_URL not configured; skipping Discord post.")
        return False
    res = requests.post(webhook, json=payload, timeout=10)
    if res.status_code in (200, 204):
        logger.info("Sentilyze Discord briefing delivered successfully.")
        return True
    logger.warning(f"Discord briefing webhook failed ({res.status_code}).")
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Sentilyze 23h Cloud Discord Briefing Dispatcher"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print briefing without posting to Discord",
    )
    parser.add_argument(
        "--notify-discord",
        action="store_true",
        help="Post briefing embed to DISCORD_WEBHOOK_URL",
    )
    args = parser.parse_args()

    payload = build_discord_briefing_payload()
    embed = payload["embeds"][0]
    print("=" * 88)
    print(embed["title"])
    print(embed["description"])
    for field in embed["fields"]:
        print(f"\n[{field['name']}]\n{field['value']}")
    print("=" * 88)

    if args.notify_discord and not args.dry_run:
        ok = dispatch_discord_briefing(payload)
        if not ok:
            logger.error("Discord briefing dispatch failed — exiting non-zero.")
            sys.exit(1)


if __name__ == "__main__":
    main()
