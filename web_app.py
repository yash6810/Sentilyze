"""
Sentilyze — Pure-Python Institutional Quant Terminal (NiceGUI).

Production-grade 3-pane Bloomberg / TradingView workstation written in 100% Python:
- Single-row 44px Command Bar with live 23h session clock & SPY 200-SMA Regime Gate
- Clean borderless benchmark tape strip (hidden scrollbar, instant readability)
- Left Pane: Searchable & sector-filterable 39-asset Canary Watchlist (36 Equities + 3 Crypto)
- Center Pane: TradingView-style OHLCV + Volume chart with timeframe pills (1M/3M/6M/1Y) & live OHLC bar
  + Expansion Benchmark with real Sharpe ratios (0.23 -> 0.56 -> 1.00)
- Right Pane: Canary v4.1 Ledger + 4 Graduation Gates + Selected Asset Model/Backtest Telemetry
  + Live Alpaca Paper Desk ([REDACTED_ALPACA_ACCOUNT_ID]) + Live Benzinga/EDGAR Catalysts

Run locally with:
    python web_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from nicegui import run, ui
from plotly.subplots import make_subplots

from src.canary_trader import get_canary_telemetry
from src.config import (
    COMPANY_NAMES,
    CRYPTO_PRODUCTION_TICKERS,
    GICS_SECTOR_MAP,
    UNIFIED_PORTFOLIO_TICKERS,
)
from src.market_session import get_us_market_session

load_dotenv()

MANIFEST_PATH = Path("models/production_v4_1/manifest.json")
BENCHMARK_PATH = Path("results/sp100_expansion_benchmark.json")
CRYPTO_PORTFOLIO_PATH = Path("results/pilot_crypto_portfolio.json")

TERMINAL_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg-canvas: #080A0F;
    --bg-panel: #0D1117;
    --bg-elevated: #161B22;
    --border-hairline: #1B222C;
    --border-active: #30363D;
    --text-primary: #E6EDF3;
    --text-muted: #7D8590;
    --accent-bull: #10B981;
    --accent-bear: #EF4444;
    --accent-warn: #F59E0B;
    --accent-info: #38BDF8;
  }
  body, .q-page, .nicegui-content {
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  }
  /* Sleek dark scrollbars everywhere */
  ::-webkit-scrollbar {
    width: 5px;
    height: 5px;
  }
  ::-webkit-scrollbar-track {
    background: transparent;
  }
  ::-webkit-scrollbar-thumb {
    background: #1B222C;
    border-radius: 3px;
  }
  ::-webkit-scrollbar-thumb:hover {
    background: #30363D;
  }
  .no-scrollbar::-webkit-scrollbar {
    display: none;
  }
  .no-scrollbar {
    -ms-overflow-style: none;
    scrollbar-width: none;
  }
  .mono-num {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
  }
  .desk-panel {
    background-color: var(--bg-panel);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    transition: border-color 150ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .desk-panel:hover {
    border-color: var(--border-active);
  }
  .desk-row {
    border-bottom: 1px solid rgba(27, 34, 44, 0.7);
    transition: background-color 120ms cubic-bezier(0.22, 1, 0.36, 1),
                border-color 120ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .desk-row:hover {
    background-color: var(--bg-elevated);
  }
  .btn-tactile {
    transition: background-color 120ms ease-out, color 120ms ease-out,
                border-color 120ms ease-out, transform 100ms ease-out;
  }
  .btn-tactile:active {
    transform: scale(0.97);
  }
  @keyframes panel-enter {
    from {
      opacity: 0;
      transform: translateY(4px);
    }
    to {
      opacity: 1;
      transform: translateY(0);
    }
  }
  .animate-enter {
    animation: panel-enter 200ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  @keyframes pulse-dot {
    0%, 100% {
      opacity: 1;
      transform: scale(1);
    }
    50% {
      opacity: 0.45;
      transform: scale(0.82);
    }
  }
  .live-dot {
    display: inline-block;
    animation: pulse-dot 2.2s ease-in-out infinite;
  }
  @keyframes ticker-marquee {
    0% {
      transform: translateX(0);
    }
    100% {
      transform: translateX(-50%);
    }
  }
  .ticker-track {
    display: flex;
    flex-wrap: nowrap;
    width: max-content;
    animation: ticker-marquee 42s linear infinite;
  }
  .ticker-viewport:hover .ticker-track {
    animation-play-state: paused;
  }
  @media (prefers-reduced-motion: reduce) {
    .animate-enter, .live-dot, .ticker-track {
      animation: none !important;
    }
    .desk-panel, .desk-row, .btn-tactile {
      transition: none !important;
    }
  }
  .q-table__container {
    background-color: var(--bg-panel) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
  }
  .q-table th {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted) !important;
    border-bottom: 1px solid var(--border-hairline) !important;
  }
  .q-table td {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    border-bottom: 1px solid rgba(27, 34, 44, 0.55) !important;
  }
</style>
"""


def load_manifest_summary() -> Dict[str, Any]:
    """Load the serialized 36-equity + 3-crypto production model manifest."""
    if not MANIFEST_PATH.exists():
        return {
            "tickers": [],
            "artifacts": {},
            "crypto_tickers": [],
            "crypto_artifacts": {},
        }
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_benchmark_summary() -> Dict[str, Any]:
    """Load Phase 1 S&P 100 expansion benchmark metrics if present."""
    if not BENCHMARK_PATH.exists():
        return {}
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_spy_regime_status() -> Dict[str, Any]:
    """Compute SPY Close vs SMA200 from local cached SPY bars."""
    spy_path = Path("data/raw/SPY_price_history.csv")
    if not spy_path.exists():
        return {
            "available": False,
            "bull": False,
            "close": 0.0,
            "sma200": 0.0,
            "date": "N/A",
        }
    df = pd.read_csv(spy_path, index_col=0, parse_dates=True).sort_index()
    if df.empty or "Close" not in df.columns:
        return {
            "available": False,
            "bull": False,
            "close": 0.0,
            "sma200": 0.0,
            "date": "N/A",
        }
    close = float(df["Close"].iloc[-1])
    sma200 = (
        float(df["Close"].rolling(200).mean().iloc[-1]) if len(df) >= 200 else close
    )
    return {
        "available": True,
        "bull": close > sma200,
        "close": close,
        "sma200": sma200,
        "date": str(df.index[-1].date()),
    }


def load_ticker_snapshot(ticker: str) -> Dict[str, Any]:
    """Return latest OHLCV, 1D % change, and bar date for a ticker."""
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    if not csv_path.exists():
        return {
            "open": 0.0,
            "high": 0.0,
            "low": 0.0,
            "close": 0.0,
            "volume": 0.0,
            "pct_1d": 0.0,
            "date": "N/A",
        }
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    if df.empty or "Close" not in df.columns:
        return {
            "open": 0.0,
            "high": 0.0,
            "low": 0.0,
            "close": 0.0,
            "volume": 0.0,
            "pct_1d": 0.0,
            "date": "N/A",
        }
    last = df.iloc[-1]
    close = float(last["Close"])
    prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else close
    pct_1d = ((close / prev) - 1.0) * 100.0 if prev > 0 else 0.0
    return {
        "open": float(last.get("Open", close)),
        "high": float(last.get("High", close)),
        "low": float(last.get("Low", close)),
        "close": close,
        "volume": float(last.get("Volume", 0.0)),
        "pct_1d": pct_1d,
        "date": str(df.index[-1].date()),
    }


def load_price_chart_figure(ticker: str, lookback_days: int = 180) -> go.Figure:
    """Build a TradingView-style dual-pane OHLCV + Volume Plotly figure."""
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.76, 0.24],
    )
    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
        if lookback_days > 0:
            df = df.tail(lookback_days)
        x_dates = df.index.strftime("%Y-%m-%d").tolist()
        opens = df["Open"].astype(float).tolist()
        highs = df["High"].astype(float).tolist()
        lows = df["Low"].astype(float).tolist()
        closes = df["Close"].astype(float).tolist()

        fig.add_trace(
            go.Candlestick(
                x=x_dates,
                open=opens,
                high=highs,
                low=lows,
                close=closes,
                name=ticker,
                increasing_line_color="#10B981",
                increasing_fillcolor="#10B981",
                decreasing_line_color="#EF4444",
                decreasing_fillcolor="#EF4444",
            ),
            row=1,
            col=1,
        )
        if len(df) >= 20:
            sma20 = df["Close"].rolling(20).mean()
            std20 = df["Close"].rolling(20).std()
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=sma20.tolist(),
                    mode="lines",
                    name="SMA 20",
                    line={"color": "#38BDF8", "width": 1.4},
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=(sma20 + 2 * std20).tolist(),
                    mode="lines",
                    name="BB Upper",
                    line={
                        "color": "rgba(56, 189, 248, 0.24)",
                        "width": 1.0,
                        "dash": "dot",
                    },
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=(sma20 - 2 * std20).tolist(),
                    mode="lines",
                    name="BB Lower",
                    line={
                        "color": "rgba(56, 189, 248, 0.24)",
                        "width": 1.0,
                        "dash": "dot",
                    },
                    fill="tonexty",
                    fillcolor="rgba(56, 189, 248, 0.04)",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
        if len(df) >= 50:
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=df["Close"].rolling(50).mean().tolist(),
                    mode="lines",
                    name="SMA 50",
                    line={"color": "#F59E0B", "width": 1.4},
                ),
                row=1,
                col=1,
            )
        if "Volume" in df.columns:
            vol_colors = [
                "rgba(16, 185, 129, 0.55)" if c >= o else "rgba(239, 68, 68, 0.55)"
                for o, c in zip(opens, closes)
            ]
            fig.add_trace(
                go.Bar(
                    x=x_dates,
                    y=df["Volume"].astype(float).tolist(),
                    name="Volume",
                    marker_color=vol_colors,
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1117",
        plot_bgcolor="#080A0F",
        margin={"l": 10, "r": 10, "t": 22, "b": 10},
        height=420,
        xaxis_rangeslider_visible=False,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 10},
        },
        hovermode="x unified",
    )
    fig.update_xaxes(
        gridcolor="rgba(27, 34, 44, 0.65)",
        showspikes=True,
        spikecolor="#38BDF8",
        spikethickness=1,
    )
    fig.update_yaxes(
        gridcolor="rgba(27, 34, 44, 0.65)",
        side="right",
    )
    return fig


def load_benchmark_figure(bench: Dict[str, Any]) -> go.Figure:
    """Build a crisp dark-mode Plotly comparison chart with real Sharpe ratios."""
    fig = go.Figure()
    configs = []
    returns = []
    sharpes = []
    for key, label in [
        ("baseline_22", "22-Asset Baseline"),
        ("all_candidates", "52-Asset Sweep"),
        ("canary_plus_winners", "36-Asset Champion"),
    ]:
        if key in bench:
            configs.append(label)
            returns.append(round(float(bench[key].get("total_return_pct", 0.0)), 2))
            sharpes.append(round(float(bench[key].get("sharpe_ratio", 0.0)), 2))

    if configs:
        fig.add_trace(
            go.Bar(
                x=configs,
                y=returns,
                name="Net Return (%)",
                marker_color=["#475569", "#38BDF8", "#10B981"],
                text=[f"{r:+.1f}% | SR {s:.2f}" for r, s in zip(returns, sharpes)],
                textposition="outside",
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1117",
        plot_bgcolor="#080A0F",
        margin={"l": 10, "r": 10, "t": 18, "b": 10},
        height=210,
        yaxis_title="Return (%)",
        yaxis_range=[0, max(returns, default=80) * 1.28],
    )
    fig.update_xaxes(gridcolor="rgba(27, 34, 44, 0.5)")
    fig.update_yaxes(gridcolor="rgba(27, 34, 44, 0.5)")
    return fig


def fetch_alpaca_snapshot() -> Dict[str, Any]:
    """Fetch Alpaca Paper account & open positions safely without leaking keys."""
    if not (os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY")):
        return {
            "connected": False,
            "error": "Alpaca credentials not configured in .env",
        }
    try:
        from src.alpaca_broker import AlpacaBrokerBridge

        broker = AlpacaBrokerBridge(is_paper=True)
        account = broker.get_account_summary()
        if account.get("status") != "CONNECTED":
            return {
                "connected": False,
                "error": f"Alpaca status: {account.get('status', 'DISCONNECTED')}",
            }
        positions = broker.get_open_positions()
        return {
            "connected": True,
            "equity": float(account.get("equity", 0.0)),
            "cash": float(account.get("cash", 0.0)),
            "buying_power": float(account.get("buying_power", 0.0)),
            "positions": positions,
        }
    except Exception as exc:
        return {"connected": False, "error": str(exc)}


def load_crypto_pilot_snapshot() -> Dict[str, Any]:
    """Read 24/7 crypto pilot state from results/pilot_crypto_portfolio.json."""
    if not CRYPTO_PORTFOLIO_PATH.exists():
        return {"available": False}
    try:
        with open(CRYPTO_PORTFOLIO_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {"available": True, "data": data}
    except Exception:
        return {"available": False}


def load_cached_news(ticker: str) -> List[Dict[str, Any]]:
    """Read cached live news headlines from data/raw/{ticker}_news.csv (case-insensitive)."""
    news_path = Path(f"data/raw/{ticker}_news.csv")
    if not news_path.exists():
        return []
    df = pd.read_csv(news_path)
    if df.empty:
        return []
    col_map = {c.lower(): c for c in df.columns}
    title_col = col_map.get("title") or col_map.get("headline")
    source_col = col_map.get("source")
    pub_col = (
        col_map.get("publishedat") or col_map.get("published_at") or col_map.get("date")
    )
    url_col = col_map.get("url")
    out: List[Dict[str, Any]] = []
    for _, row in df.head(20).iterrows():
        title = str(row[title_col]) if title_col and pd.notna(row[title_col]) else ""
        if not title:
            continue
        raw_src = (
            str(row[source_col]).strip()
            if source_col and pd.notna(row[source_col])
            else "Market Feed"
        )
        if raw_src.startswith("{") and "'name':" in raw_src:
            try:
                import ast

                parsed_src = ast.literal_eval(raw_src)
                if isinstance(parsed_src, dict) and parsed_src.get("name"):
                    raw_src = str(parsed_src["name"])
            except Exception:
                pass
        out.append(
            {
                "title": title,
                "source": raw_src,
                "publishedAt": (
                    str(row[pub_col]) if pub_col and pd.notna(row[pub_col]) else ""
                ),
                "url": str(row[url_col]) if url_col and pd.notna(row[url_col]) else "",
            }
        )
    return out


def fetch_live_news_sync(ticker: str) -> List[Dict[str, Any]]:
    """Trigger live Benzinga + SEC EDGAR + Web news fetch for a ticker."""
    from src.data_ingestion import get_news

    get_news(ticker)
    return load_cached_news(ticker)


def _build_watchlist_rows(
    manifest: Dict[str, Any], bench: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Build enriched 36-equity + 3-crypto watchlist metadata with backtest stats."""
    per_ticker_bt = bench.get("canary_plus_winners", {}).get("per_ticker", {})
    rows: List[Dict[str, Any]] = []
    for t in list(UNIFIED_PORTFOLIO_TICKERS) + list(CRYPTO_PRODUCTION_TICKERS):
        snap = load_ticker_snapshot(t)
        is_crypto = t in CRYPTO_PRODUCTION_TICKERS
        art = (
            manifest.get("crypto_artifacts", {}).get(t, {})
            if is_crypto
            else manifest.get("artifacts", {}).get(t, {})
        )
        bt = per_ticker_bt.get(t, {})
        rows.append(
            {
                "ticker": t,
                "name": COMPANY_NAMES.get(t, t),
                "sector": "CRYPTO" if is_crypto else GICS_SECTOR_MAP.get(t, "EQUITY"),
                "open": snap["open"],
                "high": snap["high"],
                "low": snap["low"],
                "close": snap["close"],
                "volume": snap["volume"],
                "pct_1d": snap["pct_1d"],
                "date": snap["date"],
                "brier": float(art.get("oof_brier", 0.0)),
                "ece": float(art.get("oof_ece", 0.0)),
                "slope_a": float(art.get("slope_A", 0.0)),
                "sha": art.get("xgb_model", {}).get("sha256", "")[:12],
                "bt_pnl": float(bt.get("net_pnl", 0.0)),
                "bt_wr": float(bt.get("win_rate_pct", 0.0)),
                "bt_trades": int(bt.get("trades", 0)),
            }
        )
    return rows


@ui.page("/")
def index_page() -> None:
    """Render the Sentilyze Pure-Python NiceGUI Institutional Quant Terminal."""
    ui.dark_mode().enable()
    ui.add_head_html(TERMINAL_CSS)
    ui.colors(
        primary="#10B981",
        secondary="#38BDF8",
        accent="#6366F1",
        dark="#080A0F",
        positive="#10B981",
        negative="#EF4444",
        warning="#F59E0B",
    )

    session = get_us_market_session()
    regime = load_spy_regime_status()
    telemetry = get_canary_telemetry()
    manifest = load_manifest_summary()
    bench = load_benchmark_summary()
    watchlist_rows = _build_watchlist_rows(manifest, bench)
    row_by_ticker = {r["ticker"]: r for r in watchlist_rows}

    state: Dict[str, Any] = {
        "ticker": "NVDA",
        "view": "terminal",
        "sector_filter": "ALL",
        "query": "",
        "lookback": 180,
    }

    # --- 1. ULTRA-SLIM COMMAND BAR ---
    nav_buttons: Dict[str, Any] = {}
    with ui.header(elevated=False).classes(
        "bg-[#080A0F] border-b border-[#1B222C] px-4 py-1.5 flex flex-nowrap items-center justify-between gap-4"
    ):
        with ui.row().classes("items-center gap-3 flex-nowrap shrink-0"):
            ui.label("SENTILYZE").classes(
                "text-sm font-bold tracking-widest text-[#E6EDF3]"
            )
            ui.label("QUANT OS v4.1").classes(
                "mono-num text-[10px] px-1.5 py-0.5 rounded bg-[#161B22] border border-[#1B222C] text-[#38BDF8]"
            )
            sess_name = session.get("status", "UNKNOWN")
            sess_time = session.get("time_edt", "")
            sess_color = (
                "text-[#10B981]"
                if sess_name == "REGULAR_MARKET_OPEN"
                else (
                    "text-[#38BDF8]"
                    if sess_name in {"PRE_MARKET", "AFTER_HOURS"}
                    else "text-[#A78BFA]"
                )
            )
            ui.label("●").classes(f"mono-num text-[10px] {sess_color} live-dot")
            clock_label = ui.label(f"{sess_name} {sess_time}".strip()).classes(
                f"mono-num text-[11px] font-semibold {sess_color} whitespace-nowrap"
            )

            def _tick_clock() -> None:
                s = get_us_market_session()
                clock_label.set_text(
                    f"{s.get('status', 'UNKNOWN')} {s.get('time_edt', '')}".strip()
                )

            ui.timer(1.0, _tick_clock)
            if regime["available"]:
                reg_text = (
                    f"SPY ${regime['close']:.2f} > SMA200 ${regime['sma200']:.2f} [BULL]"
                    if regime["bull"]
                    else f"SPY ${regime['close']:.2f} < SMA200 ${regime['sma200']:.2f} [BEAR SHIELD]"
                )
                reg_cls = (
                    "text-[#10B981] bg-[#10B981]/10 border-[#10B981]/30"
                    if regime["bull"]
                    else "text-[#F59E0B] bg-[#F59E0B]/10 border-[#F59E0B]/30"
                )
                ui.label(reg_text).classes(
                    f"mono-num text-[11px] px-2 py-0.5 rounded border {reg_cls} whitespace-nowrap"
                )

        with ui.row().classes("items-center gap-1.5 flex-nowrap shrink-0"):
            for key, label in [
                ("terminal", "TERMINAL"),
                ("universe", f"MODELS ({len(watchlist_rows)})"),
                ("broker", "ALPACA & CRYPTO"),
            ]:
                btn = ui.button(label, on_click=lambda k=key: switch_view(k)).props(
                    "flat dense no-caps"
                )
                nav_buttons[key] = btn

            ui.button(icon="refresh", on_click=lambda: ui.navigate.reload()).props(
                "flat dense size=sm color=secondary"
            )

    # --- 2. LIVE CONTINUOUS BENCHMARK TAPE MARQUEE (PAUSES ON HOVER) ---
    strip_tickers = [
        "SPY",
        "NVDA",
        "AAPL",
        "MSFT",
        "MRK",
        "ANET",
        "AMD",
        "GLD",
        "BTC-USD",
        "ETH-USD",
        "SOL-USD",
    ]
    tape_snapshots = [(st_t, load_ticker_snapshot(st_t)) for st_t in strip_tickers]
    with ui.element("div").classes(
        "w-full bg-[#0D1117] border-b border-[#1B222C] py-1.5 overflow-hidden ticker-viewport"
    ):
        with ui.element("div").classes("ticker-track items-center gap-6 px-4"):
            for _pass in range(2):
                for st_t, snap in tape_snapshots:
                    c_cls = (
                        "text-[#10B981]" if snap["pct_1d"] >= 0 else "text-[#EF4444]"
                    )
                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-nowrap"):
                        ui.label(st_t).classes(
                            "mono-num text-[11px] font-bold text-[#E6EDF3]"
                        )
                        ui.label(f"${snap['close']:,.2f}").classes(
                            "mono-num text-[11px] text-[#9CA3AF]"
                        )
                        ui.label(f"{snap['pct_1d']:+.2f}%").classes(
                            f"mono-num text-[11px] font-semibold {c_cls}"
                        )

    # --- 3. VIEW CONTAINER ---
    main_views = ui.column().classes("w-full")

    def switch_view(target: str) -> None:
        state["view"] = target
        for k, btn in nav_buttons.items():
            if k == target:
                btn.classes(
                    replace="mono-num text-[11px] px-2.5 py-1 rounded bg-[#1B222C] text-[#E6EDF3] font-semibold whitespace-nowrap border border-[#30363D]"
                )
            else:
                btn.classes(
                    replace="mono-num text-[11px] px-2.5 py-1 rounded text-[#7D8590] hover:text-[#E6EDF3] whitespace-nowrap"
                )
        render_active_view()

    def render_active_view() -> None:
        main_views.clear()
        with main_views:
            if state["view"] == "terminal":
                _render_terminal_workspace()
            elif state["view"] == "universe":
                _render_models_view()
            else:
                _render_broker_view()

    def _render_terminal_workspace() -> None:
        with ui.element("div").classes(
            "w-full grid grid-cols-1 lg:grid-cols-12 gap-2 p-3"
        ):
            # === LEFT PANE (3 cols): CLICKABLE 39-ASSET WATCHLIST ===
            with ui.element("div").classes(
                "lg:col-span-3 desk-panel flex flex-col overflow-hidden"
            ):
                with ui.row().classes(
                    "w-full items-center justify-between px-3 py-2 border-b border-[#1B222C] bg-[#080A0F] gap-2 flex-nowrap"
                ):
                    ui.label("WATCHLIST").classes(
                        "mono-num text-[11px] font-bold tracking-wider text-[#7D8590] shrink-0"
                    )
                    search_inp = (
                        ui.input(placeholder="Search...")
                        .props("dense borderless")
                        .classes(
                            "mono-num text-[11px] w-24 bg-[#161B22] border border-[#1B222C] rounded px-2"
                        )
                    )
                    sectors = ["ALL"] + sorted({r["sector"] for r in watchlist_rows})
                    sector_sel = (
                        ui.select(
                            options=sectors,
                            value=state["sector_filter"],
                        )
                        .props("dense borderless options-dense")
                        .classes(
                            "mono-num text-[11px] w-24 bg-[#161B22] border border-[#1B222C] rounded px-1.5"
                        )
                    )

                list_scroll = ui.scroll_area().classes("w-full h-[660px]")

                def populate_watchlist() -> None:
                    list_scroll.clear()
                    flt = state["sector_filter"]
                    q = str(state["query"]).strip().upper()
                    filtered = [
                        r
                        for r in watchlist_rows
                        if (flt == "ALL" or r["sector"] == flt)
                        and (not q or q in r["ticker"] or q in r["name"].upper())
                    ]
                    with list_scroll:
                        for r in filtered:
                            is_active = r["ticker"] == state["ticker"]
                            bg = (
                                "bg-[#161B22] border-l-2 border-[#38BDF8]"
                                if is_active
                                else ""
                            )
                            pct_cls = (
                                "text-[#10B981]"
                                if r["pct_1d"] >= 0
                                else "text-[#EF4444]"
                            )
                            with (
                                ui.row()
                                .classes(
                                    f"w-full items-center justify-between px-3 py-1.5 desk-row cursor-pointer {bg}"
                                )
                                .on("click", lambda t=r["ticker"]: select_ticker(t))
                            ):
                                with ui.column().classes("gap-0"):
                                    ui.label(r["ticker"]).classes(
                                        "mono-num text-xs font-bold text-[#E6EDF3]"
                                    )
                                    ui.label(f"{r['sector']} • {r['name']}").classes(
                                        "text-[10px] text-[#7D8590] truncate max-w-[140px]"
                                    )
                                with ui.column().classes("items-end gap-0"):
                                    ui.label(f"${r['close']:,.2f}").classes(
                                        "mono-num text-xs font-semibold text-[#E6EDF3]"
                                    )
                                    ui.label(f"{r['pct_1d']:+.2f}%").classes(
                                        f"mono-num text-[10px] font-semibold {pct_cls}"
                                    )

                search_inp.on_value_change(
                    lambda e: (
                        state.__setitem__("query", e.value or ""),
                        populate_watchlist(),
                    )
                )
                sector_sel.on_value_change(
                    lambda e: (
                        state.__setitem__("sector_filter", e.value),
                        populate_watchlist(),
                    )
                )

            # === CENTER PANE (6 cols): TRADINGVIEW OHLCV+VOL & BENCHMARK ===
            with ui.element("div").classes("lg:col-span-6 flex flex-col gap-2"):
                chart_card = ui.column().classes(
                    "w-full desk-panel p-3 gap-1.5 animate-enter"
                )

                def set_lookback(days: int) -> None:
                    state["lookback"] = days
                    render_center_chart()

                def render_center_chart() -> None:
                    chart_card.clear()
                    t = state["ticker"]
                    meta = row_by_ticker.get(t, {})
                    pct_val = float(meta.get("pct_1d", 0.0))
                    pct_cls = "text-[#10B981]" if pct_val >= 0 else "text-[#EF4444]"
                    with chart_card:
                        with ui.row().classes(
                            "w-full items-center justify-between flex-nowrap"
                        ):
                            with ui.row().classes("items-baseline gap-2"):
                                ui.label(t).classes(
                                    "mono-num text-lg font-bold text-[#E6EDF3]"
                                )
                                ui.label(meta.get("name", t)).classes(
                                    "text-xs text-[#7D8590]"
                                )
                                ui.label(meta.get("sector", "")).classes(
                                    "mono-num text-[10px] px-1.5 py-0.5 rounded bg-[#161B22] border border-[#1B222C] text-[#38BDF8]"
                                )
                            with ui.row().classes("items-center gap-1"):
                                for d_lbl, d_val in [
                                    ("1M", 22),
                                    ("3M", 65),
                                    ("6M", 130),
                                    ("1Y", 252),
                                    ("MAX", 0),
                                ]:
                                    active_tf = state["lookback"] == d_val
                                    tf_cls = (
                                        "btn-tactile mono-num text-[10px] px-2 py-0.5 rounded bg-[#1B222C] text-[#E6EDF3] border border-[#30363D]"
                                        if active_tf
                                        else "btn-tactile mono-num text-[10px] px-2 py-0.5 rounded text-[#7D8590] hover:text-[#E6EDF3]"
                                    )
                                    ui.button(
                                        d_lbl, on_click=lambda d=d_val: set_lookback(d)
                                    ).props("flat dense no-caps").classes(tf_cls)
                            with ui.row().classes("items-baseline gap-2"):
                                ui.label(f"${meta.get('close', 0.0):,.2f}").classes(
                                    "mono-num text-lg font-bold text-[#E6EDF3]"
                                )
                                ui.label(f"{pct_val:+.2f}%").classes(
                                    f"mono-num text-xs font-semibold {pct_cls}"
                                )

                        # OHLCV Strip
                        ui.label(
                            f"O ${meta.get('open', 0.0):,.2f}   "
                            f"H ${meta.get('high', 0.0):,.2f}   "
                            f"L ${meta.get('low', 0.0):,.2f}   "
                            f"C ${meta.get('close', 0.0):,.2f}   "
                            f"VOL {meta.get('volume', 0.0):,.0f}   "
                            f"BAR {meta.get('date', 'N/A')}"
                        ).classes("mono-num text-[10px] text-[#7D8590]")

                        fig = load_price_chart_figure(
                            t, lookback_days=state["lookback"]
                        )
                        plot = ui.plotly(fig).classes("w-full")
                        plot._props["options"]["config"] = {"displayModeBar": False}

                with ui.element("div").classes("w-full desk-panel p-3"):
                    champ = bench.get("canary_plus_winners", {})
                    with ui.row().classes("w-full items-center justify-between mb-1"):
                        ui.label("EXPANSION BENCHMARK (2022–2026)").classes(
                            "mono-num text-[11px] font-bold tracking-wider text-[#7D8590]"
                        )
                        ui.label(
                            f"36-Asset Champion: +${champ.get('net_pnl', 0.0):,.2f} "
                            f"({champ.get('total_return_pct', 0.0):+.2f}%) | "
                            f"Sharpe {champ.get('sharpe_ratio', 0.0):.2f} | "
                            f"MaxDD {champ.get('max_drawdown_pct', 0.0):.2f}%"
                        ).classes("mono-num text-[11px] font-semibold text-[#10B981]")
                    b_plot = ui.plotly(load_benchmark_figure(bench)).classes("w-full")
                    b_plot._props["options"]["config"] = {"displayModeBar": False}

            # === RIGHT PANE (3 cols): CANARY, MODEL ALPHA, ALPACA & CATALYSTS ===
            with ui.element("div").classes("lg:col-span-3 flex flex-col gap-2"):
                equity = float(telemetry.get("total_equity", 70000.0))
                cash = float(telemetry.get("cash", 70000.0))
                net_pnl = float(telemetry.get("net_pnl", 0.0))
                gross_exp = float(telemetry.get("gross_exposure_pct", 0.0))
                max_dd = float(telemetry.get("max_drawdown_pct", 0.0))
                gates = telemetry.get("graduation_gates", {})

                # Card 1: Canary Ledger + 4 Gates
                with ui.element("div").classes("w-full desk-panel p-2.5"):
                    ui.label("CANARY LEDGER (v4.1)").classes(
                        "mono-num text-[10px] font-bold tracking-wider text-[#7D8590] mb-1.5"
                    )
                    with ui.grid(columns=2).classes("w-full gap-1.5 mb-2"):
                        for lbl, val, col in [
                            ("EQUITY", f"${equity:,.2f}", "text-[#E6EDF3]"),
                            (
                                "NET P&L",
                                f"${net_pnl:+,.2f}",
                                "text-[#10B981]" if net_pnl >= 0 else "text-[#EF4444]",
                            ),
                            ("CASH", f"${cash:,.2f}", "text-[#38BDF8]"),
                            (
                                "GROSS / DD",
                                f"{gross_exp:.1f}% / {max_dd:.1f}%",
                                "text-[#F59E0B]",
                            ),
                        ]:
                            with ui.column().classes(
                                "bg-[#080A0F] border border-[#1B222C] rounded p-1.5 gap-0"
                            ):
                                ui.label(lbl).classes(
                                    "mono-num text-[9px] text-[#7D8590]"
                                )
                                ui.label(val).classes(
                                    f"mono-num text-[11px] font-bold {col}"
                                )
                    for g_lbl, g_ok in [
                        ("Net P&L > $0", gates.get("net_pnl_positive", False)),
                        ("Max DD < 13.8%", gates.get("drawdown_controlled", True)),
                        ("Profit Factor >= 1.25", gates.get("profit_factor_ok", False)),
                        ("PSR(>0) >= 0.90", gates.get("psr_ok", False)),
                    ]:
                        with ui.row().classes(
                            "w-full items-center justify-between py-0.5 border-t border-[#1B222C]"
                        ):
                            ui.label(g_lbl).classes(
                                "mono-num text-[10px] text-[#7D8590]"
                            )
                            ui.label("PASS" if g_ok else "WAIT").classes(
                                "mono-num text-[10px] font-bold "
                                + ("text-[#10B981]" if g_ok else "text-[#F59E0B]")
                            )

                # Card 2: Selected Asset Model & Backtest Telemetry
                model_card = ui.column().classes(
                    "w-full desk-panel p-2.5 gap-1 animate-enter"
                )

                def render_model_card() -> None:
                    model_card.clear()
                    t = state["ticker"]
                    m = row_by_ticker.get(t, {})
                    bt_pnl = float(m.get("bt_pnl", 0.0))
                    pnl_col = "text-[#10B981]" if bt_pnl >= 0 else "text-[#EF4444]"
                    with model_card:
                        ui.label(f"MODEL & ALPHA — {t}").classes(
                            "mono-num text-[10px] font-bold tracking-wider text-[#7D8590]"
                        )
                        with ui.grid(columns=3).classes("w-full gap-1.5"):
                            for lbl, val, col in [
                                (
                                    "OOF BRIER",
                                    f"{m.get('brier', 0.0):.4f}",
                                    "text-[#E6EDF3]",
                                ),
                                (
                                    "OOF ECE",
                                    f"{m.get('ece', 0.0):.4f}",
                                    "text-[#38BDF8]",
                                ),
                                (
                                    "PLATT A",
                                    f"{m.get('slope_a', 0.0):.2f}",
                                    "text-[#E6EDF3]",
                                ),
                                ("BT P&L", f"${bt_pnl:+,.0f}", pnl_col),
                                (
                                    "WIN RATE",
                                    f"{m.get('bt_wr', 0.0):.1f}%",
                                    "text-[#E6EDF3]",
                                ),
                                (
                                    "TRADES",
                                    str(m.get("bt_trades", 0)),
                                    "text-[#7D8590]",
                                ),
                            ]:
                                with ui.column().classes(
                                    "bg-[#080A0F] border border-[#1B222C] rounded p-1.5 gap-0"
                                ):
                                    ui.label(lbl).classes(
                                        "mono-num text-[9px] text-[#7D8590]"
                                    )
                                    ui.label(val).classes(
                                        f"mono-num text-[11px] font-bold {col}"
                                    )

                # Card 3: Alpaca Paper Desk
                alpaca_panel = ui.column().classes("w-full desk-panel p-2.5 gap-1")

                async def load_alpaca_side_panel() -> None:
                    alpaca_panel.clear()
                    with alpaca_panel:
                        ui.label("ALPACA PAPER ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                            "mono-num text-[10px] font-bold tracking-wider text-[#7D8590]"
                        )
                        ui.label("Connecting...").classes(
                            "mono-num text-[10px] text-[#7D8590]"
                        )
                    snap = await run.io_bound(fetch_alpaca_snapshot)
                    alpaca_panel.clear()
                    with alpaca_panel:
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("ALPACA PAPER ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                                "mono-num text-[10px] font-bold tracking-wider text-[#7D8590]"
                            )
                            ui.label(
                                "LIVE" if snap.get("connected") else "OFFLINE"
                            ).classes(
                                "mono-num text-[10px] font-bold "
                                + (
                                    "text-[#10B981]"
                                    if snap.get("connected")
                                    else "text-[#F59E0B]"
                                )
                            )
                        if snap.get("connected"):
                            ui.label(
                                f"Eq ${snap['equity']:,.2f}  |  Cash ${snap['cash']:,.2f}"
                            ).classes(
                                "mono-num text-[11px] font-semibold text-[#E6EDF3]"
                            )
                            for p in snap.get("positions", [])[:4]:
                                upl = float(p.get("unrealized_pl", 0.0))
                                ucls = (
                                    "text-[#10B981]" if upl >= 0 else "text-[#EF4444]"
                                )
                                with ui.row().classes(
                                    "w-full justify-between bg-[#080A0F] border border-[#1B222C] rounded px-2 py-1"
                                ):
                                    ui.label(
                                        f"{p.get('symbol')} ({p.get('qty')} sh)"
                                    ).classes(
                                        "mono-num text-[10px] font-bold text-[#E6EDF3]"
                                    )
                                    ui.label(
                                        f"${float(p.get('market_value', 0.0)):,.2f} ({upl:+.2f})"
                                    ).classes(f"mono-num text-[10px] {ucls}")
                        else:
                            ui.label(snap.get("error", "Disconnected")).classes(
                                "mono-num text-[10px] text-[#7D8590]"
                            )

                # Card 4: Catalysts Feed with Live Sync
                news_panel = ui.column().classes("w-full desk-panel p-2.5 gap-1")

                async def sync_live_news() -> None:
                    t = state["ticker"]
                    await run.io_bound(fetch_live_news_sync, t)
                    render_side_news()

                def render_side_news() -> None:
                    news_panel.clear()
                    t = state["ticker"]
                    items = load_cached_news(t)
                    with news_panel:
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(f"CATALYSTS — {t}").classes(
                                "mono-num text-[10px] font-bold tracking-wider text-[#7D8590]"
                            )
                            ui.button("Sync Live", on_click=sync_live_news).props(
                                "flat dense no-caps"
                            ).classes("mono-num text-[10px] text-[#38BDF8] px-1")
                        if not items:
                            ui.label("No headlines yet — click Sync Live.").classes(
                                "mono-num text-[10px] text-[#7D8590]"
                            )
                        for it in items[:5]:
                            with ui.column().classes(
                                "w-full gap-0 py-1 border-b border-[#1B222C]"
                            ):
                                ui.label(str(it.get("title", ""))).classes(
                                    "text-[11px] leading-snug text-[#E6EDF3]"
                                )
                                pub = str(it.get("publishedAt", ""))[:10]
                                meta_str = (
                                    f"{it.get('source', '')} • {pub}"
                                    if pub
                                    else str(it.get("source", ""))
                                )
                                ui.label(meta_str).classes(
                                    "mono-num text-[9px] text-[#7D8590]"
                                )

                def select_ticker(t: str) -> None:
                    state["ticker"] = t
                    populate_watchlist()
                    render_center_chart()
                    render_model_card()
                    render_side_news()

                populate_watchlist()
                render_center_chart()
                render_model_card()
                render_side_news()
                ui.timer(0.05, load_alpaca_side_panel, once=True)

    def _render_models_view() -> None:
        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-3"):
            ui.label(
                f"CERTIFIED PRODUCTION MANIFEST ({len(watchlist_rows)} MODELS: 36 EQUITIES + 3 CRYPTO)"
            ).classes("mono-num text-xs font-bold tracking-wider text-[#E6EDF3]")
            ui.table(
                columns=[
                    {
                        "name": "ticker",
                        "label": "Ticker",
                        "field": "ticker",
                        "sortable": True,
                    },
                    {
                        "name": "sector",
                        "label": "Sector",
                        "field": "sector",
                        "sortable": True,
                    },
                    {
                        "name": "close",
                        "label": "Close ($)",
                        "field": "close",
                        "sortable": True,
                    },
                    {
                        "name": "pct_1d",
                        "label": "1D %",
                        "field": "pct_1d",
                        "sortable": True,
                    },
                    {
                        "name": "brier",
                        "label": "OOF Brier",
                        "field": "brier",
                        "sortable": True,
                    },
                    {
                        "name": "ece",
                        "label": "OOF ECE",
                        "field": "ece",
                        "sortable": True,
                    },
                    {
                        "name": "slope_a",
                        "label": "Platt A",
                        "field": "slope_a",
                        "sortable": True,
                    },
                    {
                        "name": "bt_pnl",
                        "label": "BT Net P&L",
                        "field": "bt_pnl",
                        "sortable": True,
                    },
                    {"name": "sha", "label": "XGB SHA-256", "field": "sha"},
                ],
                rows=[
                    {
                        **r,
                        "close": f"{r['close']:,.2f}",
                        "pct_1d": f"{r['pct_1d']:+.2f}%",
                        "brier": f"{r['brier']:.4f}",
                        "ece": f"{r['ece']:.4f}",
                        "slope_a": f"{r['slope_a']:.4f}",
                        "bt_pnl": f"${r['bt_pnl']:+,.2f}",
                    }
                    for r in watchlist_rows
                ],
                pagination=15,
            ).classes("w-full")

    def _render_broker_view() -> None:
        with ui.column().classes("w-full max-w-6xl mx-auto p-4 gap-3"):
            snap = fetch_alpaca_snapshot()
            crypto_snap = load_crypto_pilot_snapshot()
            with ui.element("div").classes("w-full desk-panel p-4"):
                ui.label("ALPACA PAPER EXECUTION DESK ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                    "mono-num text-xs font-bold tracking-wider text-[#7D8590] mb-2"
                )
                if snap.get("connected"):
                    with ui.grid(columns=3).classes("w-full gap-3 mb-3"):
                        for lbl, val in [
                            ("EQUITY", f"${snap['equity']:,.2f}"),
                            ("CASH", f"${snap['cash']:,.2f}"),
                            ("BUYING POWER", f"${snap['buying_power']:,.2f}"),
                        ]:
                            with ui.column().classes(
                                "bg-[#080A0F] border border-[#1B222C] rounded p-3 gap-0"
                            ):
                                ui.label(lbl).classes(
                                    "mono-num text-[10px] text-[#7D8590]"
                                )
                                ui.label(val).classes(
                                    "mono-num text-base font-bold text-[#10B981]"
                                )
                    pos = snap.get("positions", [])
                    if pos:
                        ui.table(
                            columns=[
                                {
                                    "name": "symbol",
                                    "label": "Symbol",
                                    "field": "symbol",
                                },
                                {"name": "qty", "label": "Qty", "field": "qty"},
                                {
                                    "name": "market_value",
                                    "label": "Market Value",
                                    "field": "market_value",
                                },
                                {
                                    "name": "unrealized_pl",
                                    "label": "Unrealized P&L",
                                    "field": "unrealized_pl",
                                },
                            ],
                            rows=pos,
                        ).classes("w-full")
                else:
                    ui.label(snap.get("error", "Disconnected")).classes(
                        "mono-num text-xs text-[#F59E0B]"
                    )

            with ui.element("div").classes("w-full desk-panel p-4"):
                ui.label(
                    "24/7 CRYPTO PILOT LEDGER (BTC-USD, ETH-USD, SOL-USD)"
                ).classes(
                    "mono-num text-xs font-bold tracking-wider text-[#7D8590] mb-1"
                )
                if crypto_snap.get("available"):
                    cdata = crypto_snap["data"]
                    ui.label(
                        f"Cash: ${float(cdata.get('cash', 0.0)):,.2f} | "
                        f"Open Positions: {len(cdata.get('positions', {}))}"
                    ).classes("mono-num text-xs text-[#E6EDF3]")
                else:
                    ui.label("No crypto pilot ledger initialized yet.").classes(
                        "mono-num text-xs text-[#7D8590]"
                    )

    switch_view("terminal")


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="Sentilyze Quant OS", port=8502, reload=False, show=False)
