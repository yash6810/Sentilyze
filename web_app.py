"""
Sentilyze — Pure-Python Institutional Quant Terminal (NiceGUI).

High-density, 3-pane Bloomberg/TradingView-grade execution workstation
written in 100% Python. Features:
- 44px Command Bar with live 23h session clock & SPY 200-SMA Regime Gate
- Live benchmark ticker strip (SPY, Tech Leaders, 24/7 Crypto)
- 3-Pane Terminal: Clickable 39-Asset Watchlist | Dual-Subplot OHLCV+Volume Chart | Execution & Risk Desk
- Auto-loaded Alpaca Paper Desk ([REDACTED_ALPACA_ACCOUNT_ID]), 24/7 Crypto Pilot, and Benzinga/EDGAR Catalysts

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
  .mono-num {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
  }
  .desk-panel {
    background-color: var(--bg-panel);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
  }
  .desk-row {
    border-bottom: 1px solid var(--border-hairline);
    transition: background-color 0.12s ease;
  }
  .desk-row:hover {
    background-color: var(--bg-elevated);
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
    border-bottom: 1px solid rgba(30, 37, 48, 0.55) !important;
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
    """Return latest Close, 1D % change, and bar date for a ticker."""
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    if not csv_path.exists():
        return {"close": 0.0, "pct_1d": 0.0, "date": "N/A"}
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    if df.empty or "Close" not in df.columns:
        return {"close": 0.0, "pct_1d": 0.0, "date": "N/A"}
    close = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else close
    pct_1d = ((close / prev) - 1.0) * 100.0 if prev > 0 else 0.0
    return {"close": close, "pct_1d": pct_1d, "date": str(df.index[-1].date())}


def load_price_chart_figure(ticker: str) -> go.Figure:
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
        df = df.tail(180)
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
                        "color": "rgba(56, 189, 248, 0.28)",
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
                        "color": "rgba(56, 189, 248, 0.28)",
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
        margin={"l": 12, "r": 12, "t": 28, "b": 12},
        height=440,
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
        gridcolor="rgba(30, 37, 48, 0.6)",
        showspikes=True,
        spikecolor="#38BDF8",
        spikethickness=1,
    )
    fig.update_yaxes(
        gridcolor="rgba(30, 37, 48, 0.6)",
        side="right",
    )
    return fig


def load_benchmark_figure(bench: Dict[str, Any]) -> go.Figure:
    """Build a crisp dark-mode Plotly comparison chart for Canary expansion."""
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
            sharpes.append(round(float(bench[key].get("sharpe", 0.0)), 2))

    if configs:
        fig.add_trace(
            go.Bar(
                x=configs,
                y=returns,
                name="Net Return (%)",
                marker_color=["#475569", "#38BDF8", "#10B981"],
                text=[f"{r:+.1f}% (SR {s:.2f})" for r, s in zip(returns, sharpes)],
                textposition="outside",
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1117",
        plot_bgcolor="#080A0F",
        margin={"l": 12, "r": 12, "t": 28, "b": 12},
        height=240,
        yaxis_title="Return (%)",
        yaxis_range=[0, max(returns, default=80) * 1.25],
    )
    fig.update_xaxes(gridcolor="rgba(30, 37, 48, 0.5)")
    fig.update_yaxes(gridcolor="rgba(30, 37, 48, 0.5)")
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
    """Read cached live news headlines from data/raw/{ticker}_news.csv."""
    news_path = Path(f"data/raw/{ticker}_news.csv")
    if not news_path.exists():
        return []
    df = pd.read_csv(news_path)
    cols = [c for c in ["publishedAt", "source", "title", "url"] if c in df.columns]
    return df[cols].head(20).fillna("").to_dict(orient="records")


def _build_watchlist_rows(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build enriched 36-equity + 3-crypto watchlist metadata."""
    rows: List[Dict[str, Any]] = []
    for t in list(UNIFIED_PORTFOLIO_TICKERS) + list(CRYPTO_PRODUCTION_TICKERS):
        snap = load_ticker_snapshot(t)
        is_crypto = t in CRYPTO_PRODUCTION_TICKERS
        art = (
            manifest.get("crypto_artifacts", {}).get(t, {})
            if is_crypto
            else manifest.get("artifacts", {}).get(t, {})
        )
        rows.append(
            {
                "ticker": t,
                "name": COMPANY_NAMES.get(t, t),
                "sector": "CRYPTO" if is_crypto else GICS_SECTOR_MAP.get(t, "EQUITY"),
                "close": snap["close"],
                "pct_1d": snap["pct_1d"],
                "date": snap["date"],
                "brier": float(art.get("oof_brier", 0.0)),
                "ece": float(art.get("oof_ece", 0.0)),
                "slope_a": float(art.get("slope_A", 0.0)),
                "sha": art.get("xgb_model", {}).get("sha256", "")[:12],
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
        dark="#090C10",
        positive="#10B981",
        negative="#EF4444",
        warning="#F59E0B",
    )

    session = get_us_market_session()
    regime = load_spy_regime_status()
    telemetry = get_canary_telemetry()
    manifest = load_manifest_summary()
    bench = load_benchmark_summary()
    watchlist_rows = _build_watchlist_rows(manifest)
    row_by_ticker = {r["ticker"]: r for r in watchlist_rows}

    state = {"ticker": "NVDA", "view": "terminal", "sector_filter": "ALL", "query": ""}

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
            ui.label(f"● {sess_name} {sess_time}".strip()).classes(
                f"mono-num text-[11px] font-semibold {sess_color} whitespace-nowrap"
            )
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

    # --- 2. LIVE BENCHMARK TAPE STRIP ---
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
    with ui.row().classes(
        "w-full bg-[#0D1117] border-b border-[#1B222C] px-4 py-1.5 flex-nowrap items-center justify-between overflow-x-auto gap-4"
    ):
        for st_t in strip_tickers:
            snap = load_ticker_snapshot(st_t)
            c_cls = "text-[#10B981]" if snap["pct_1d"] >= 0 else "text-[#EF4444]"
            with ui.row().classes("items-center gap-1.5 shrink-0 flex-nowrap"):
                ui.label(st_t).classes("mono-num text-[11px] font-bold text-[#E6EDF3]")
                ui.label(f"${snap['close']:,.2f}").classes(
                    "mono-num text-[11px] text-[#9CA3AF]"
                )
                ui.label(f"{snap['pct_1d']:+.2f}%").classes(
                    f"mono-num text-[11px] font-semibold {c_cls}"
                )

    # --- 3. VIEW CONTAINER (Inside <main>, never inside <header>) ---
    main_views = ui.column().classes("w-full")

    def switch_view(target: str) -> None:
        state["view"] = target
        for k, btn in nav_buttons.items():
            if k == target:
                btn.classes(
                    replace="mono-num text-[11px] px-2.5 py-1 rounded bg-[#1B222C] text-[#E6EDF3] font-semibold whitespace-nowrap"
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
                    "w-full items-center justify-between px-3 py-2 border-b border-[#1B222C] bg-[#080A0F] gap-2"
                ):
                    ui.label("WATCHLIST").classes(
                        "mono-num text-[11px] font-bold tracking-wider text-[#7D8590]"
                    )
                    search_inp = (
                        ui.input(placeholder="Filter...")
                        .props("dense borderless")
                        .classes("mono-num text-[11px] w-20")
                    )
                    sectors = ["ALL"] + sorted({r["sector"] for r in watchlist_rows})
                    sector_sel = (
                        ui.select(
                            options=sectors,
                            value=state["sector_filter"],
                        )
                        .props("dense borderless options-dense")
                        .classes("mono-num text-[11px] w-24")
                    )

                list_scroll = ui.scroll_area().classes("w-full h-[620px]")

                def populate_watchlist() -> None:
                    list_scroll.clear()
                    flt = state["sector_filter"]
                    q = state["query"].strip().upper()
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
            with ui.element("div").classes("lg:col-span-6 flex flex-col gap-3"):
                chart_card = ui.column().classes("w-full desk-panel p-3 gap-2")

                def render_center_chart() -> None:
                    chart_card.clear()
                    t = state["ticker"]
                    meta = row_by_ticker.get(t, {})
                    pct_val = float(meta.get("pct_1d", 0.0))
                    pct_cls = "text-[#10B981]" if pct_val >= 0 else "text-[#EF4444]"
                    with chart_card:
                        with ui.row().classes("w-full items-baseline justify-between"):
                            with ui.row().classes("items-baseline gap-2.5"):
                                ui.label(t).classes(
                                    "mono-num text-lg font-bold text-[#E6EDF3]"
                                )
                                ui.label(meta.get("name", t)).classes(
                                    "text-xs text-[#7D8590]"
                                )
                                ui.label(meta.get("sector", "")).classes(
                                    "mono-num text-[10px] px-1.5 py-0.5 rounded bg-[#151B24] border border-[#1E2530] text-[#38BDF8]"
                                )
                            with ui.row().classes("items-baseline gap-2"):
                                ui.label(f"${meta.get('close', 0.0):,.2f}").classes(
                                    "mono-num text-lg font-bold text-[#E6EDF3]"
                                )
                                ui.label(f"{pct_val:+.2f}%").classes(
                                    f"mono-num text-xs font-semibold {pct_cls}"
                                )
                        ui.plotly(load_price_chart_figure(t)).classes("w-full")

                # Bottom Benchmark + Graduation Strip
                with ui.element("div").classes("w-full desk-panel p-3"):
                    with ui.row().classes("w-full items-center justify-between mb-1"):
                        ui.label("EXPANSION BENCHMARK (2022–2026)").classes(
                            "mono-num text-[11px] font-bold tracking-wider text-[#7D8590]"
                        )
                        ui.label("36-Asset Sharpe 1.00 | +71.81%").classes(
                            "mono-num text-[11px] font-semibold text-[#10B981]"
                        )
                    ui.plotly(load_benchmark_figure(bench)).classes("w-full")

            # === RIGHT PANE (3 cols): CANARY DESK, ALPACA PAPER & CATALYSTS ===
            with ui.element("div").classes("lg:col-span-3 flex flex-col gap-3"):
                equity = float(telemetry.get("total_equity", 70000.0))
                cash = float(telemetry.get("cash", 70000.0))
                net_pnl = float(telemetry.get("net_pnl", 0.0))
                gross_exp = float(telemetry.get("gross_exposure_pct", 0.0))
                max_dd = float(telemetry.get("max_drawdown_pct", 0.0))

                with ui.element("div").classes("w-full desk-panel p-3"):
                    ui.label("CANARY LEDGER (v4.1)").classes(
                        "mono-num text-[11px] font-bold tracking-wider text-[#7D8590] mb-2"
                    )
                    with ui.grid(columns=2).classes("w-full gap-2"):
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
                                "bg-[#0B0E14] border border-[#1E2530] rounded p-2 gap-0"
                            ):
                                ui.label(lbl).classes(
                                    "mono-num text-[10px] text-[#7D8590]"
                                )
                                ui.label(val).classes(
                                    f"mono-num text-xs font-bold {col}"
                                )

                alpaca_panel = ui.column().classes("w-full desk-panel p-3 gap-1.5")

                async def load_alpaca_side_panel() -> None:
                    alpaca_panel.clear()
                    with alpaca_panel:
                        ui.label("ALPACA PAPER ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                            "mono-num text-[11px] font-bold tracking-wider text-[#7D8590]"
                        )
                        ui.label("Syncing broker state...").classes(
                            "mono-num text-[11px] text-[#7D8590]"
                        )
                    snap = await run.io_bound(fetch_alpaca_snapshot)
                    alpaca_panel.clear()
                    with alpaca_panel:
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("ALPACA PAPER ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                                "mono-num text-[11px] font-bold tracking-wider text-[#7D8590]"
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
                            ).classes("mono-num text-xs font-semibold text-[#E6EDF3]")
                            for p in snap.get("positions", [])[:5]:
                                upl = float(p.get("unrealized_pl", 0.0))
                                ucls = (
                                    "text-[#10B981]" if upl >= 0 else "text-[#EF4444]"
                                )
                                with ui.row().classes(
                                    "w-full justify-between bg-[#0B0E14] border border-[#1E2530] rounded px-2 py-1"
                                ):
                                    ui.label(
                                        f"{p.get('symbol')} ({p.get('qty')} sh)"
                                    ).classes(
                                        "mono-num text-[11px] font-bold text-[#E6EDF3]"
                                    )
                                    ui.label(
                                        f"${float(p.get('market_value', 0.0)):,.2f} ({upl:+.2f})"
                                    ).classes(f"mono-num text-[11px] {ucls}")
                        else:
                            ui.label(snap.get("error", "Disconnected")).classes(
                                "mono-num text-[11px] text-[#7D8590]"
                            )

                news_panel = ui.column().classes("w-full desk-panel p-3 gap-1.5")

                def render_side_news() -> None:
                    news_panel.clear()
                    t = state["ticker"]
                    items = load_cached_news(t)
                    with news_panel:
                        ui.label(f"CATALYSTS — {t}").classes(
                            "mono-num text-[11px] font-bold tracking-wider text-[#7D8590]"
                        )
                        if not items:
                            ui.label("No cached headlines.").classes(
                                "mono-num text-[11px] text-[#7D8590]"
                            )
                        for it in items[:6]:
                            with ui.column().classes(
                                "w-full gap-0 py-1.5 border-b border-[#1E2530]"
                            ):
                                ui.label(str(it.get("title", ""))).classes(
                                    "text-[11px] leading-snug text-[#E6EDF3]"
                                )
                                ui.label(
                                    f"{it.get('source', '')} • {str(it.get('publishedAt', ''))[:10]}"
                                ).classes("mono-num text-[10px] text-[#7D8590]")

                def select_ticker(t: str) -> None:
                    state["ticker"] = t
                    populate_watchlist()
                    render_center_chart()
                    render_side_news()

                populate_watchlist()
                render_center_chart()
                render_side_news()
                ui.timer(0.1, load_alpaca_side_panel, once=True)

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
                                "bg-[#0B0E14] border border-[#1E2530] rounded p-3 gap-0"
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
