"""
Sentilyze — Pure-Python Institutional Quant Terminal (NiceGUI).

High-speed, WebSocket-driven web application written in 100% Python.
Displays live 23h market sessions, Bear-Regime SGOV shield status,
36-equity + 3-crypto Canary models, Alpaca Paper Desk, and live news catalysts.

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


def load_price_chart_figure(ticker: str) -> go.Figure:
    """Build a dark-mode Plotly candlestick + SMA20/SMA200 figure for a ticker."""
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    fig = go.Figure()
    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
        df = df.tail(180)
        x_dates = df.index.strftime("%Y-%m-%d").tolist()
        fig.add_trace(
            go.Candlestick(
                x=x_dates,
                open=df["Open"].astype(float).tolist(),
                high=df["High"].astype(float).tolist(),
                low=df["Low"].astype(float).tolist(),
                close=df["Close"].astype(float).tolist(),
                name=ticker,
                increasing_line_color="#10B981",
                decreasing_line_color="#EF4444",
            )
        )
        if len(df) >= 20:
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=df["Close"].rolling(20).mean().tolist(),
                    mode="lines",
                    name="SMA 20",
                    line={"color": "#38BDF8", "width": 1.6},
                )
            )
        if len(df) >= 50:
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=df["Close"].rolling(50).mean().tolist(),
                    mode="lines",
                    name="SMA 50",
                    line={"color": "#F59E0B", "width": 1.4, "dash": "dot"},
                )
            )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        margin={"l": 16, "r": 16, "t": 32, "b": 16},
        height=420,
        xaxis_rangeslider_visible=False,
        title=f"{ticker} — {COMPANY_NAMES.get(ticker, ticker)} (Daily OHLCV)",
    )
    return fig


def load_benchmark_figure(bench: Dict[str, Any]) -> go.Figure:
    """Build a dark-mode Plotly comparison chart for Phase 1 Canary expansion."""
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
                name="Total Return (%)",
                marker_color=["#64748B", "#38BDF8", "#10B981"],
                text=[f"{r:+.2f}%" for r in returns],
                textposition="outside",
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        margin={"l": 16, "r": 16, "t": 36, "b": 16},
        height=320,
        title="Canary Expansion Benchmark (2022-01-03 to 2026-09-09)",
        yaxis_title="Total Return (%)",
    )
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


@ui.page("/")
def index_page() -> None:
    """Render the Sentilyze Pure-Python NiceGUI Institutional Quant Terminal."""
    ui.dark_mode().enable()
    ui.colors(
        primary="#10B981",
        secondary="#38BDF8",
        accent="#6366F1",
        dark="#0B0F19",
        positive="#10B981",
        negative="#EF4444",
        warning="#F59E0B",
    )

    session = get_us_market_session()
    regime = load_spy_regime_status()
    telemetry = get_canary_telemetry()
    manifest = load_manifest_summary()
    bench = load_benchmark_summary()

    all_tickers = list(UNIFIED_PORTFOLIO_TICKERS) + list(CRYPTO_PRODUCTION_TICKERS)
    state = {"ticker": all_tickers[0] if all_tickers else "NVDA"}

    # --- Top Navigation Header ---
    with ui.header().classes(
        "bg-slate-950/95 border-b border-slate-800 px-6 py-3 flex items-center justify-between"
    ):
        with ui.row().classes("items-center gap-3"):
            ui.icon("show_chart", size="28px").classes("text-emerald-400")
            with ui.column().classes("gap-0"):
                ui.label("SENTILYZE QUANT OS").classes(
                    "text-lg font-extrabold tracking-tight text-slate-100"
                )
                ui.label("Pure-Python Web Terminal • 36 Equities + 3 Crypto").classes(
                    "text-xs text-slate-400"
                )

        with ui.row().classes("items-center gap-3"):
            sess_name = session.get("session", "UNKNOWN")
            sess_color = (
                "positive"
                if sess_name == "REGULAR"
                else (
                    "secondary"
                    if sess_name in {"PRE_MARKET", "AFTER_HOURS"}
                    else "accent"
                )
            )
            ui.badge(
                f"23H: {sess_name} ({session.get('time_et', '')})", color=sess_color
            ).classes("px-3 py-1 text-xs font-bold")
            if regime["available"]:
                reg_label = (
                    f"BULL | SPY ${regime['close']:.2f} > ${regime['sma200']:.2f}"
                    if regime["bull"]
                    else f"BEAR SHIELD | SPY ${regime['close']:.2f} < ${regime['sma200']:.2f}"
                )
                ui.badge(
                    reg_label, color="positive" if regime["bull"] else "warning"
                ).classes("px-3 py-1 text-xs font-bold")
            ui.button(
                "Refresh", icon="refresh", on_click=lambda: ui.navigate.reload()
            ).props("flat dense color=secondary")

    # --- Main Content ---
    with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-5"):
        with ui.tabs().classes(
            "w-full bg-slate-900/70 rounded-xl border border-slate-800"
        ) as tabs:
            tab_overview = ui.tab("Canary Overview", icon="shield")
            tab_universe = ui.tab("36+3 Signals & Models", icon="insights")
            tab_broker = ui.tab("Alpaca & 24/7 Crypto", icon="account_balance")
            tab_news = ui.tab("Live Catalysts", icon="newspaper")

        with ui.tab_panels(tabs, value=tab_overview).classes("w-full bg-transparent"):
            # === TAB 1: CANARY OVERVIEW ===
            with ui.tab_panel(tab_overview).classes("p-0 pt-2 gap-4"):
                equity = float(telemetry.get("total_equity", 70000.0))
                cash = float(telemetry.get("cash", 70000.0))
                net_pnl = float(telemetry.get("net_pnl", 0.0))
                gross_exp = float(telemetry.get("gross_exposure_pct", 0.0))
                open_pos = telemetry.get("open_positions", [])

                with ui.grid(columns=4).classes("w-full gap-4"):
                    for title, val, sub, color in [
                        (
                            "Canary Equity",
                            f"${equity:,.2f}",
                            f"Net P&L: ${net_pnl:+,.2f}",
                            "text-emerald-400",
                        ),
                        (
                            "Available Cash",
                            f"${cash:,.2f}",
                            "Isolated Canary Ledger",
                            "text-sky-400",
                        ),
                        (
                            "Open Positions",
                            str(len(open_pos)),
                            "Max 50% Sector / 80% Gross",
                            "text-indigo-400",
                        ),
                        (
                            "Gross Exposure",
                            f"{gross_exp:.2f}%",
                            f"Models Ready: {len(manifest.get('tickers', []))}+3",
                            "text-amber-400",
                        ),
                    ]:
                        with ui.card().classes(
                            "bg-slate-900/80 border border-slate-800 rounded-xl p-4"
                        ):
                            ui.label(title).classes(
                                "text-xs uppercase tracking-wider text-slate-400"
                            )
                            ui.label(val).classes(
                                f"text-2xl font-extrabold mt-1 {color}"
                            )
                            ui.label(sub).classes("text-xs text-slate-400 mt-1")

                with ui.grid(columns=2).classes("w-full gap-4 mt-4"):
                    with ui.card().classes(
                        "bg-slate-900/80 border border-slate-800 rounded-xl p-4"
                    ):
                        ui.plotly(load_benchmark_figure(bench)).classes("w-full")

                    with ui.card().classes(
                        "bg-slate-900/80 border border-slate-800 rounded-xl p-4 gap-2"
                    ):
                        ui.label(
                            "4 Real-Money Graduation Gates (120-Day Window)"
                        ).classes("text-sm font-bold text-slate-200")
                        gates = telemetry.get("graduation_gates", {})
                        gate_rows = [
                            (
                                "1. Cumulative Net P&L > $0.00",
                                f"${net_pnl:+,.2f}",
                                gates.get("net_pnl_positive", False),
                            ),
                            (
                                "2. Max Drawdown < 13.80%",
                                f"{telemetry.get('max_drawdown_pct', 0.0):.2f}%",
                                gates.get("drawdown_controlled", True),
                            ),
                            (
                                "3. Profit Factor >= 1.25",
                                f"{telemetry.get('profit_factor', 0.0):.2f}",
                                gates.get("profit_factor_ok", False),
                            ),
                            (
                                "4. Forward PSR(>0) >= 0.90",
                                f"{telemetry.get('psr', 0.0):.3f}",
                                gates.get("psr_ok", False),
                            ),
                        ]
                        for label, val, passed in gate_rows:
                            with ui.row().classes(
                                "w-full items-center justify-between bg-slate-950/60 px-3 py-2 rounded-lg border border-slate-800"
                            ):
                                ui.label(label).classes("text-xs text-slate-300")
                                ui.badge(
                                    f"{val} {'PASS' if passed else 'WAIT'}",
                                    color="positive" if passed else "warning",
                                ).classes("text-xs")

            # === TAB 2: 36+3 SIGNALS & MODELS ===
            with ui.tab_panel(tab_universe).classes("p-0 pt-2 gap-4"):
                with ui.card().classes(
                    "w-full bg-slate-900/80 border border-slate-800 rounded-xl p-4"
                ):
                    with ui.row().classes("w-full items-center justify-between gap-4"):
                        ticker_select = ui.select(
                            options={
                                t: f"{t} — {COMPANY_NAMES.get(t, t)} ({GICS_SECTOR_MAP.get(t, 'CRYPTO')})"
                                for t in all_tickers
                            },
                            value=state["ticker"],
                            label="Select Canary Production Asset (36 Equities + 3 Crypto)",
                        ).classes("w-96")
                        chart_container = ui.column().classes("w-full")

                    def render_selected_chart(t: str) -> None:
                        chart_container.clear()
                        with chart_container:
                            ui.plotly(load_price_chart_figure(t)).classes("w-full")

                    render_selected_chart(state["ticker"])
                    ticker_select.on_value_change(
                        lambda e: render_selected_chart(e.value)
                    )

                model_rows = []
                for t in manifest.get("tickers", []):
                    art = manifest.get("artifacts", {}).get(t, {})
                    model_rows.append(
                        {
                            "ticker": t,
                            "type": GICS_SECTOR_MAP.get(t, "EQUITY"),
                            "brier": art.get("oof_brier", 0.0),
                            "ece": art.get("oof_ece", 0.0),
                            "slope_a": art.get("slope_A", 0.0),
                            "sha": art.get("xgb_model", {}).get("sha256", "")[:12],
                        }
                    )
                for t in manifest.get("crypto_tickers", []):
                    art = manifest.get("crypto_artifacts", {}).get(t, {})
                    model_rows.append(
                        {
                            "ticker": t,
                            "type": "CRYPTO_24_7",
                            "brier": art.get("oof_brier", 0.0),
                            "ece": art.get("oof_ece", 0.0),
                            "slope_a": art.get("slope_A", 0.0),
                            "sha": art.get("xgb_model", {}).get("sha256", "")[:12],
                        }
                    )

                with ui.card().classes(
                    "w-full bg-slate-900/80 border border-slate-800 rounded-xl p-4 mt-4"
                ):
                    ui.label(
                        f"Certified Model Manifest ({len(model_rows)} Models)"
                    ).classes("text-sm font-bold text-slate-200 mb-2")
                    ui.table(
                        columns=[
                            {
                                "name": "ticker",
                                "label": "Ticker",
                                "field": "ticker",
                                "sortable": True,
                            },
                            {
                                "name": "type",
                                "label": "Sector / Class",
                                "field": "type",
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
                                "label": "Platt Slope A",
                                "field": "slope_a",
                                "sortable": True,
                            },
                            {"name": "sha", "label": "XGB SHA-256", "field": "sha"},
                        ],
                        rows=model_rows,
                        pagination=12,
                    ).classes("w-full")

            # === TAB 3: ALPACA PAPER & 24/7 CRYPTO ===
            with ui.tab_panel(tab_broker).classes("p-0 pt-2 gap-4"):
                alpaca_box = ui.column().classes("w-full gap-4")

                async def refresh_broker_panel() -> None:
                    alpaca_box.clear()
                    with alpaca_box:
                        ui.label(
                            "Loading live Alpaca Paper & Crypto 24/7 state..."
                        ).classes("text-xs text-slate-400")
                    snap = await run.io_bound(fetch_alpaca_snapshot)
                    crypto_snap = load_crypto_pilot_snapshot()
                    alpaca_box.clear()
                    with alpaca_box:
                        with ui.card().classes(
                            "w-full bg-slate-900/80 border border-slate-800 rounded-xl p-4"
                        ):
                            ui.label("Alpaca Paper Desk ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                                "text-sm font-bold text-slate-200 mb-2"
                            )
                            if snap.get("connected"):
                                with ui.grid(columns=3).classes("w-full gap-4 mb-3"):
                                    ui.label(f"Equity: ${snap['equity']:,.2f}").classes(
                                        "text-lg font-bold text-emerald-400"
                                    )
                                    ui.label(f"Cash: ${snap['cash']:,.2f}").classes(
                                        "text-lg font-bold text-sky-400"
                                    )
                                    ui.label(
                                        f"Buying Power: ${snap['buying_power']:,.2f}"
                                    ).classes("text-lg font-bold text-indigo-400")
                                pos = snap.get("positions", [])
                                if pos:
                                    ui.table(
                                        columns=[
                                            {
                                                "name": "symbol",
                                                "label": "Symbol",
                                                "field": "symbol",
                                            },
                                            {
                                                "name": "qty",
                                                "label": "Qty",
                                                "field": "qty",
                                            },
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
                                    ui.label("No open Alpaca positions.").classes(
                                        "text-xs text-slate-400"
                                    )
                            else:
                                ui.label(
                                    f"Alpaca disconnected: {snap.get('error', '')}"
                                ).classes("text-xs text-amber-400")

                        with ui.card().classes(
                            "w-full bg-slate-900/80 border border-slate-800 rounded-xl p-4"
                        ):
                            ui.label("24/7 Calibrated Crypto Pilot").classes(
                                "text-sm font-bold text-slate-200 mb-1"
                            )
                            if crypto_snap.get("available"):
                                cdata = crypto_snap["data"]
                                ui.label(
                                    f"Cash: ${float(cdata.get('cash', 0.0)):,.2f} | "
                                    f"Open Positions: {len(cdata.get('positions', {}))}"
                                ).classes("text-xs text-slate-300")
                            else:
                                ui.label(
                                    "No crypto pilot ledger initialized yet."
                                ).classes("text-xs text-slate-400")

                ui.button(
                    "Load Live Alpaca Snapshot",
                    icon="sync",
                    on_click=refresh_broker_panel,
                ).props("color=primary")

            # === TAB 4: LIVE CATALYSTS ===
            with ui.tab_panel(tab_news).classes("p-0 pt-2 gap-4"):
                with ui.card().classes(
                    "w-full bg-slate-900/80 border border-slate-800 rounded-xl p-4 gap-3"
                ):
                    news_ticker = ui.select(
                        options=all_tickers,
                        value="NVDA",
                        label="Catalyst Ticker",
                    ).classes("w-60")
                    news_list = ui.column().classes("w-full gap-2")

                    def render_news(t: str) -> None:
                        news_list.clear()
                        rows = load_cached_news(t)
                        with news_list:
                            if not rows:
                                ui.label(f"No cached news found for {t}.").classes(
                                    "text-xs text-slate-400"
                                )
                            for item in rows[:12]:
                                with ui.row().classes(
                                    "w-full items-center justify-between bg-slate-950/60 px-3 py-2 rounded-lg border border-slate-800"
                                ):
                                    with ui.column().classes("gap-0"):
                                        ui.label(str(item.get("title", ""))).classes(
                                            "text-xs font-semibold text-slate-200"
                                        )
                                        ui.label(
                                            f"{item.get('source', '')} • {item.get('publishedAt', '')}"
                                        ).classes("text-[11px] text-slate-400")

                    render_news("NVDA")
                    news_ticker.on_value_change(lambda e: render_news(e.value))


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="Sentilyze Quant OS", port=8502, reload=False, show=False)
