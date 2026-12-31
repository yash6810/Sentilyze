"""
Sentilyze — Pure-Python Fluid Fintech Workstation (NiceGUI).

Editorial, non-blocky financial workspace inspired by Perplexity Finance,
Griffin, and Robinhood Legend — built in 100% Python:
- Seamless full-bleed dark canvas (#090B10) with ambient radial wash & 1px ruled hairlines
- Continuous hover-pausing benchmark marquee + live 1s ET clock + keyboard shortcuts (/ to search)
- Left Rail: Pill-filtered 45-asset watchlist (40 equities + 5 crypto) with 14-day SVG mini-sparklines
- Center Canvas: Oversized hero price header, Area/Candles toggle, BB/RSI/VWAP indicator pills,
  1M/3M/6M/1Y/MAX timeframe pills, fluid Plotly chart, and ruled Expansion Benchmark
- Right Rail: Unified pill-tabbed Intelligence Dock (Desk & Gates | Alpha & XAI | Catalysts)
  with 4-Agent Committee live scan, CostAwareTradeFilter verdict, XGBoost XAI drivers, & GICS exposure
- Execution View: Live Alpaca Paper Desk ([REDACTED_ALPACA_ACCOUNT_ID]), 40-Equity Option B Canary Scanner, & Trade Blotter

Run locally with:
    python web_app.py
"""

from __future__ import annotations

import ast
import json
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import defusedxml.ElementTree as ET
import pandas as pd
import plotly.graph_objects as go
import xgboost as xgb
from dotenv import load_dotenv
from nicegui import run, ui
from plotly.subplots import make_subplots

from src.agent_committee import convene_trading_committee
from src.canary_trader import get_canary_telemetry
from src.overfitting_guard import validate_agent_memory_payload
from src.ui_nicegui_cockpits import render_risk_quant_view, render_smart_money_view
from src.config import (
    CHAMPION_FEATURES_24,
    CHAMPION_STRATEGY_PARAMS,
    COMPANY_NAMES,
    CRYPTO_PRODUCTION_TICKERS,
    GICS_SECTOR_MAP,
    UNIFIED_PORTFOLIO_TICKERS,
)
from src.cost_filter import CostAwareTradeFilter
from src.feature_engineering import create_technical_indicators
from src.market_session import get_us_market_session

load_dotenv()

MANIFEST_PATH = Path("models/production_v4_1/manifest.json")
BENCHMARK_PATH = Path("results/sp100_expansion_benchmark.json")
CRYPTO_PORTFOLIO_PATH = Path("results/pilot_crypto_portfolio.json")
CANARY_TRADES_PATH = Path("results/canary_executed_trades.csv")
MODELS_DIR = Path("models/production_v4_1")

_CACHE: Dict[str, tuple[float, Any]] = {}


def _get_cached(key: str, ttl_seconds: float, loader: Any) -> Any:
    """Lightweight TTL memoization to avoid re-reading 40+ CSVs on the event loop."""
    now = time.monotonic()
    entry = _CACHE.get(key)
    if entry is not None and (now - entry[0]) < ttl_seconds:
        return entry[1]
    val = loader()
    _CACHE[key] = (now, val)
    return val


TERMINAL_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    color-scheme: dark;
    --bg-canvas: #090B10;
    --bg-elevated: #0F131B;
    --bg-surface: #141923;
    --bg-hover: #1A2130;
    --hairline: #1F2633;
    --hairline-strong: #2E3749;
    --text-primary: #F1F5F9;
    --text-secondary: #9BA8BC;
    --text-muted: #7E8CA0;
    --accent-bull: #10B981;
    --accent-bear: #F43F5E;
    --accent-warn: #F59E0B;
    --accent-info: #4C82FB;
  }
  html {
    background: var(--bg-canvas);
    color-scheme: dark;
    -webkit-tap-highlight-color: transparent;
  }
  @media (pointer: fine) {
    html {
      overscroll-behavior: none;
    }
  }
  ::selection {
    background: rgba(76, 130, 251, 0.28);
    color: var(--text-primary);
  }
  body, .q-page, .nicegui-content {
    background: var(--bg-canvas) !important;
    padding-bottom: 32px !important;
    color: var(--text-primary) !important;
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    overflow-x: hidden;
  }
  button, a, input, select {
    touch-action: manipulation;
  }
  button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, .q-field--focused .q-field__control {
    outline: 2px solid var(--accent-info) !important;
    outline-offset: 2px !important;
    border-radius: 4px;
  }
  ::-webkit-scrollbar {
    width: 6px;
    height: 6px;
  }
  ::-webkit-scrollbar-track {
    background: transparent;
  }
  ::-webkit-scrollbar-thumb {
    background: var(--hairline-strong);
    border-radius: 3px;
  }
  ::-webkit-scrollbar-thumb:hover {
    background: #3F4B63;
  }
  .mono-num {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
  }
  .ruled-row {
    border-bottom: 1px solid var(--hairline);
    transition: background-color 140ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .ruled-row:hover {
    background-color: var(--bg-hover);
  }
  .pill-track {
    background: var(--bg-elevated);
    border: 1px solid var(--hairline);
    border-radius: 6px;
  }
  .btn-tactile {
    transition: background-color 140ms ease-out, color 140ms ease-out,
                border-color 140ms ease-out, transform 100ms ease-out;
  }
  .btn-tactile:active {
    transform: scale(0.98);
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
    animation: panel-enter 180ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  @keyframes pulse-dot {
    0%, 100% {
      opacity: 1;
      transform: scale(1);
    }
    50% {
      opacity: 0.45;
      transform: scale(0.85);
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
    animation: ticker-marquee 44s linear infinite;
  }
  .ticker-viewport:hover .ticker-track {
    animation-play-state: paused;
  }
  .q-table__container {
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--hairline) !important;
    border-radius: 4px !important;
    box-shadow: none !important;
  }
  .q-table th {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10.5px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted) !important;
    background-color: var(--bg-surface) !important;
    border-bottom: 1px solid var(--hairline) !important;
  }
  .q-table td {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
    font-size: 12px !important;
    color: var(--text-primary) !important;
    border-bottom: 1px solid var(--hairline) !important;
  }
  .q-table tbody tr:hover {
    background-color: var(--bg-hover) !important;
  }
  .md-viewer {
    width: 100%;
    max-width: 100%;
    overflow-x: hidden !important;
    overflow-wrap: anywhere !important;
    word-break: break-word !important;
    font-size: 13px !important;
    line-height: 1.62 !important;
    color: var(--text-primary) !important;
  }
  .md-viewer h1 {
    font-size: 17px !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    text-wrap: balance;
    margin: 0.5rem 0 0.5rem 0 !important;
    color: var(--text-primary) !important;
  }
  .md-viewer h2 {
    font-size: 14px !important;
    font-weight: 600 !important;
    line-height: 1.35 !important;
    margin: 0.85rem 0 0.35rem 0 !important;
    color: var(--accent-info) !important;
  }
  .md-viewer h3 {
    font-size: 13px !important;
    font-weight: 600 !important;
    line-height: 1.35 !important;
    margin: 0.55rem 0 0.25rem 0 !important;
    color: var(--text-primary) !important;
  }
  .md-viewer pre, .md-viewer code {
    white-space: pre-wrap !important;
    word-break: break-word !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
  }
  .md-viewer table {
    display: block !important;
    overflow-x: auto !important;
    font-size: 11px !important;
  }
  @media (prefers-reduced-motion: reduce) {
    .animate-enter, .live-dot, .ticker-track {
      animation: none !important;
    }
    .ruled-row, .btn-tactile {
      transition: none !important;
    }
  }
</style>
"""


def _status_badge(label: str, tone: str = "neutral") -> Any:
    """Render a high-contrast institutional freshness/status pill without emojis."""
    palette = {
        "live": "border-[#10B981]/45 bg-[#10B981]/12 text-[#34D399]",
        "stale": "border-[#F59E0B]/45 bg-[#F59E0B]/12 text-[#FBBF24]",
        "error": "border-[#F43F5E]/45 bg-[#F43F5E]/12 text-[#FB7185]",
        "info": "border-[#4C82FB]/45 bg-[#4C82FB]/12 text-[#60A5FA]",
        "neutral": "border-[#2E3749] bg-[#141923] text-[#9BA8BC]",
    }
    cls = palette.get(tone, palette["neutral"])
    return ui.label(label).classes(
        f"mono-num text-[10px] font-medium px-1.5 py-0.5 rounded border whitespace-nowrap leading-none {cls}"
    )


def _is_legacy_canary_stale(telemetry: Dict[str, Any]) -> bool:
    """True if local Canary ledger snapshot is missing history or predates the current week."""
    hist = telemetry.get("history", []) or []
    last_ts = str(
        telemetry.get("last_updated") or (hist[-1].get("date") if hist else "") or ""
    )[:10]
    if not last_ts:
        return True
    try:
        dt = datetime.strptime(last_ts, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).days > 3
    except Exception:
        return True


def load_manifest_summary() -> Dict[str, Any]:
    """Load the serialized production model manifest (40 equities + 5 crypto)."""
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


def _fmt_usd_signed(val: float) -> str:
    """Format signed USD cleanly with sign before dollar: +$185.09 / -$95.71."""
    v = float(val)
    return f"+${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}"


def _build_sparkline_svg(closes: List[float], positive: Optional[bool] = None) -> str:
    """Render a lightweight 44x16 inline SVG sparkline for watchlist rows."""
    if len(closes) < 2:
        return '<svg width="44" height="16"></svg>'
    lo, hi = min(closes), max(closes)
    span = (hi - lo) if hi > lo else 1.0
    pts = []
    n = len(closes) - 1
    for i, val in enumerate(closes):
        x = round((i / n) * 42 + 1, 1)
        y = round(14 - ((val - lo) / span) * 12, 1)
        pts.append(f"{x},{y}")
    is_pos = (closes[-1] >= closes[0]) if positive is None else bool(positive)
    color = "#10B981" if is_pos else "#F43F5E"
    return (
        '<svg width="44" height="16" viewBox="0 0 44 16" fill="none">'
        f'<polyline points="{" ".join(pts)}" stroke="{color}" '
        'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />'
        "</svg>"
    )


def load_ticker_snapshot(ticker: str) -> Dict[str, Any]:
    """Return latest OHLCV, 1D % change, bar date, and 14-day SVG sparkline."""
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
            "spark_svg": _build_sparkline_svg([]),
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
            "spark_svg": _build_sparkline_svg([]),
        }
    last = df.iloc[-1]
    close = float(last["Close"])
    prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else close
    pct_1d = ((close / prev) - 1.0) * 100.0 if prev > 0 else 0.0
    tail_closes = df["Close"].tail(14).astype(float).tolist()
    return {
        "open": float(last.get("Open", close)),
        "high": float(last.get("High", close)),
        "low": float(last.get("Low", close)),
        "close": close,
        "volume": float(last.get("Volume", 0.0)),
        "pct_1d": pct_1d,
        "date": str(df.index[-1].date()),
        "spark_svg": _build_sparkline_svg(tail_closes, positive=(pct_1d >= 0)),
    }


def _compute_rsi_series(closes: pd.Series, period: int = 14) -> pd.Series:
    """Compute standard Wilder/EMA-free 14-day RSI series."""
    delta = closes.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, float("nan"))
    return 100.0 - (100.0 / (1.0 + rs))


def load_price_chart_figure(
    ticker: str,
    lookback_days: int = 180,
    chart_mode: str = "area",
    show_bb: bool = False,
    show_rsi: bool = False,
    show_vwap: bool = False,
) -> go.Figure:
    """Build a fluid Area/Candles Plotly chart with optional BB, VWAP, and RSI-14 pane."""
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    if show_rsi:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.035,
            row_heights=[0.64, 0.16, 0.20],
        )
    else:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.80, 0.20],
        )

    if csv_path.exists():
        full_df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
        # Compute indicators before slicing lookback window
        full_df["SMA20"] = full_df["Close"].rolling(20).mean()
        full_df["STD20"] = full_df["Close"].rolling(20).std()
        full_df["SMA50"] = full_df["Close"].rolling(50).mean()
        full_df["RSI14"] = _compute_rsi_series(full_df["Close"], 14)
        tp = (full_df["High"] + full_df["Low"] + full_df["Close"]) / 3.0
        vol_sum = full_df["Volume"].rolling(20).sum().replace(0.0, float("nan"))
        full_df["VWAP20"] = (tp * full_df["Volume"]).rolling(20).sum() / vol_sum

        df = full_df.tail(lookback_days) if lookback_days > 0 else full_df
        x_dates = df.index.strftime("%Y-%m-%d").tolist()
        opens = df["Open"].astype(float).tolist()
        highs = df["High"].astype(float).tolist()
        lows = df["Low"].astype(float).tolist()
        closes = df["Close"].astype(float).tolist()

        is_up = len(closes) >= 2 and closes[-1] >= closes[0]
        line_hex = "#10B981" if is_up else "#F43F5E"
        fill_rgba = "rgba(16, 185, 129, 0.14)" if is_up else "rgba(239, 68, 68, 0.14)"

        if chart_mode == "candles":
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
                    decreasing_line_color="#F43F5E",
                    decreasing_fillcolor="#F43F5E",
                ),
                row=1,
                col=1,
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=closes,
                    mode="lines",
                    name=ticker,
                    line={"color": line_hex, "width": 2.2},
                    fill="tozeroy",
                    fillcolor=fill_rgba,
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=df["SMA20"].astype(float).tolist(),
                mode="lines",
                name="SMA 20",
                line={"color": "#4C82FB", "width": 1.3, "dash": "dot"},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=df["SMA50"].astype(float).tolist(),
                mode="lines",
                name="SMA 50",
                line={"color": "#F59E0B", "width": 1.3, "dash": "dot"},
            ),
            row=1,
            col=1,
        )

        if show_bb:
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=(df["SMA20"] + 2 * df["STD20"]).astype(float).tolist(),
                    mode="lines",
                    name="BB Upper",
                    line={"color": "rgba(167, 139, 250, 0.55)", "width": 1.0},
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=(df["SMA20"] - 2 * df["STD20"]).astype(float).tolist(),
                    mode="lines",
                    name="BB Lower",
                    line={"color": "rgba(167, 139, 250, 0.55)", "width": 1.0},
                    fill="tonexty",
                    fillcolor="rgba(167, 139, 250, 0.06)",
                ),
                row=1,
                col=1,
            )

        if show_vwap:
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=df["VWAP20"].astype(float).tolist(),
                    mode="lines",
                    name="VWAP 20",
                    line={"color": "#E879F9", "width": 1.4},
                ),
                row=1,
                col=1,
            )

        if "Volume" in df.columns:
            vol_colors = [
                "rgba(16, 185, 129, 0.35)" if c >= o else "rgba(239, 68, 68, 0.35)"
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

        if show_rsi:
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=df["RSI14"].astype(float).tolist(),
                    mode="lines",
                    name="RSI 14",
                    line={"color": "#A78BFA", "width": 1.5},
                ),
                row=3,
                col=1,
            )
            fig.add_hline(
                y=70,
                line_dash="dot",
                line_color="rgba(239, 68, 68, 0.4)",
                row=3,
                col=1,
            )
            fig.add_hline(
                y=30,
                line_dash="dot",
                line_color="rgba(16, 185, 129, 0.4)",
                row=3,
                col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 4, "r": 4, "t": 12, "b": 4},
        height=430 if show_rsi else 390,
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
        gridcolor="rgba(255, 255, 255, 0.04)",
        showspikes=True,
        spikecolor="rgba(56, 189, 248, 0.55)",
        spikethickness=1,
    )
    fig.update_yaxes(
        gridcolor="rgba(255, 255, 255, 0.04)",
        side="right",
    )
    return fig


def load_benchmark_figure(bench: Dict[str, Any]) -> go.Figure:
    """Build a minimal transparent-canvas comparison chart with real Sharpe ratios."""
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
                x=returns,
                y=configs,
                orientation="h",
                name="Net Return (%)",
                marker_color=[
                    "rgba(148,163,184,0.35)",
                    "rgba(56,189,248,0.65)",
                    "#10B981",
                ],
                text=[f" {r:+.1f}%  (SR {s:.2f})" for r, s in zip(returns, sharpes)],
                textposition="outside",
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 120, "r": 24, "t": 8, "b": 8},
        height=155,
        xaxis_range=[0, max(returns, default=80) * 1.48],
        xaxis_showgrid=True,
        xaxis_gridcolor="rgba(255, 255, 255, 0.04)",
        yaxis_showgrid=False,
    )
    return fig


def build_echart_price_options(
    ticker: str,
    lookback_days: int = 180,
    chart_mode: str = "area",
    show_bb: bool = False,
    show_rsi: bool = False,
    show_vwap: bool = False,
) -> Dict[str, Any]:
    """Build an institutional Apache ECharts multi-pane candlestick/area + volume + RSI config."""
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    if not csv_path.exists():
        return {
            "backgroundColor": "transparent",
            "title": {
                "text": f"No price bars for {ticker}",
                "left": "center",
                "top": "middle",
                "textStyle": {"color": "#94A3B8", "fontSize": 13},
            },
        }

    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].tail(max(lookback_days + 50, 120))
    if df.empty or len(df) < 5:
        return {"backgroundColor": "transparent"}

    close_s = df["Close"].astype(float)
    sma20 = close_s.rolling(20).mean()
    sma50 = close_s.rolling(50).mean()
    std20 = close_s.rolling(20).std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20

    prev_c = close_s.shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_c).abs(),
            (df["Low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14_val = (
        float(tr.rolling(14).mean().iloc[-1])
        if len(tr) >= 14
        else float(close_s.iloc[-1]) * 0.02
    )
    if math.isnan(atr14_val):
        atr14_val = float(close_s.iloc[-1]) * 0.02

    delta = close_s.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))

    vwap_win = ((df["High"] + df["Low"] + close_s) / 3.0 * df["Volume"]).rolling(
        20
    ).sum() / df["Volume"].rolling(20).sum().replace(0.0, float("nan"))

    view = df.tail(lookback_days)
    idx = view.index
    dates = [d.strftime("%Y-%m-%d") for d in idx]

    def _ser_list(s: pd.Series) -> List[Any]:
        aligned = s.loc[idx]
        return [None if pd.isna(v) else round(float(v), 2) for v in aligned]

    closes = [round(float(v), 2) for v in view["Close"]]
    # ECharts candlestick order: [open, close, low, high]
    ohlc = [
        [
            round(float(r["Open"]), 2),
            round(float(r["Close"]), 2),
            round(float(r["Low"]), 2),
            round(float(r["High"]), 2),
        ]
        for _, r in view.iterrows()
    ]
    vols = [
        {
            "value": round(float(r["Volume"]), 0),
            "itemStyle": {
                "color": (
                    "rgba(0, 192, 118, 0.55)"
                    if float(r["Close"]) >= float(r["Open"])
                    else "rgba(239, 68, 68, 0.55)"
                )
            },
        }
        for _, r in view.iterrows()
    ]

    last_c = float(view["Close"].iloc[-1])
    first_c = float(view["Close"].iloc[0])
    is_up = last_c >= first_c
    line_col = "#10B981" if is_up else "#F43F5E"
    grad_top = "rgba(16, 185, 129, 0.28)" if is_up else "rgba(239, 68, 68, 0.28)"

    tp_lvl = round(last_c + 2.5 * atr14_val, 2)
    sl_lvl = round(last_c - 1.5 * atr14_val, 2)

    grids = (
        [
            {"left": 14, "right": 58, "top": 18, "height": "52%"},
            {"left": 14, "right": 58, "top": "68%", "height": "12%"},
            {"left": 14, "right": 58, "top": "83%", "height": "11%"},
        ]
        if show_rsi
        else [
            {"left": 14, "right": 58, "top": 18, "height": "62%"},
            {"left": 14, "right": 58, "top": "77%", "height": "14%"},
        ]
    )

    x_axes = [
        {
            "type": "category",
            "data": dates,
            "gridIndex": 0,
            "boundaryGap": chart_mode == "candles",
            "axisLine": {"lineStyle": {"color": "#1F2633"}},
            "axisLabel": {
                "show": not show_rsi and False,
                "color": "#94A3B8",
                "fontSize": 10,
            },
            "splitLine": {"show": False},
        },
        {
            "type": "category",
            "data": dates,
            "gridIndex": 1,
            "boundaryGap": True,
            "axisLine": {"lineStyle": {"color": "#1F2633"}},
            "axisLabel": {"show": not show_rsi, "color": "#94A3B8", "fontSize": 10},
            "splitLine": {"show": False},
        },
    ]
    y_axes = [
        {
            "scale": True,
            "gridIndex": 0,
            "position": "right",
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.04)"}},
            "axisLabel": {"color": "#94A3B8", "fontSize": 10, "formatter": "${value}"},
        },
        {
            "scale": True,
            "gridIndex": 1,
            "position": "right",
            "splitNumber": 2,
            "splitLine": {"show": False},
            "axisLabel": {"show": False},
        },
    ]

    mark_lines = {
        "silent": True,
        "symbol": ["none", "none"],
        "label": {
            "position": "insideStartTop",
            "fontSize": 10,
            "fontFamily": "JetBrains Mono",
        },
        "data": [
            {
                "yAxis": tp_lvl,
                "lineStyle": {
                    "color": "rgba(16, 185, 129, 0.55)",
                    "type": "dashed",
                    "width": 1,
                },
                "label": {
                    "position": "insideStartTop",
                    "formatter": f"TP +2.5 ATR ${tp_lvl:.2f}",
                    "color": "#10B981",
                },
            },
            {
                "yAxis": sl_lvl,
                "lineStyle": {
                    "color": "rgba(244, 63, 94, 0.55)",
                    "type": "dashed",
                    "width": 1,
                },
                "label": {
                    "position": "insideStartBottom",
                    "formatter": f"SL -1.5 ATR ${sl_lvl:.2f}",
                    "color": "#F43F5E",
                },
            },
        ],
    }

    series: List[Dict[str, Any]] = []
    if chart_mode == "candles":
        series.append(
            {
                "name": ticker,
                "type": "candlestick",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": ohlc,
                "itemStyle": {
                    "color": "#10B981",
                    "color0": "#F43F5E",
                    "borderColor": "#10B981",
                    "borderColor0": "#F43F5E",
                },
                "markLine": mark_lines,
            }
        )
    else:
        series.append(
            {
                "name": ticker,
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": closes,
                "smooth": 0.15,
                "showSymbol": False,
                "lineStyle": {"color": line_col, "width": 2},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 0,
                        "y": 0,
                        "x2": 0,
                        "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": grad_top},
                            {"offset": 1, "color": "rgba(11, 14, 20, 0.0)"},
                        ],
                    }
                },
                "markLine": mark_lines,
            }
        )

    series.extend(
        [
            {
                "name": "SMA 20",
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": _ser_list(sma20),
                "showSymbol": False,
                "lineStyle": {"color": "#4C82FB", "width": 1.2, "type": "dotted"},
            },
            {
                "name": "SMA 50",
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": _ser_list(sma50),
                "showSymbol": False,
                "lineStyle": {"color": "#F59E0B", "width": 1.2, "type": "dashed"},
            },
            {
                "name": "Volume",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": vols,
            },
        ]
    )

    if show_bb:
        series.extend(
            [
                {
                    "name": "BB Upper",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": _ser_list(bb_upper),
                    "showSymbol": False,
                    "lineStyle": {
                        "color": "rgba(148,163,184,0.45)",
                        "width": 1,
                        "type": "dotted",
                    },
                },
                {
                    "name": "BB Lower",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": _ser_list(bb_lower),
                    "showSymbol": False,
                    "lineStyle": {
                        "color": "rgba(148,163,184,0.45)",
                        "width": 1,
                        "type": "dotted",
                    },
                },
            ]
        )
    if show_vwap:
        series.append(
            {
                "name": "VWAP 20",
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": _ser_list(vwap_win),
                "showSymbol": False,
                "lineStyle": {"color": "#A78BFA", "width": 1.3},
            }
        )
    if show_rsi:
        x_axes.append(
            {
                "type": "category",
                "data": dates,
                "gridIndex": 2,
                "axisLine": {"lineStyle": {"color": "#1F2633"}},
                "axisLabel": {"color": "#94A3B8", "fontSize": 10},
                "splitLine": {"show": False},
            }
        )
        y_axes.append(
            {
                "min": 0,
                "max": 100,
                "interval": 30,
                "gridIndex": 2,
                "position": "right",
                "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.04)"}},
                "axisLabel": {"color": "#94A3B8", "fontSize": 9},
            }
        )
        series.append(
            {
                "name": "RSI 14",
                "type": "line",
                "xAxisIndex": 2,
                "yAxisIndex": 2,
                "data": _ser_list(rsi),
                "showSymbol": False,
                "lineStyle": {"color": "#4C82FB", "width": 1.4},
                "markLine": {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "data": [
                        {
                            "yAxis": 70,
                            "lineStyle": {
                                "color": "rgba(239,68,68,0.4)",
                                "type": "dashed",
                            },
                        },
                        {
                            "yAxis": 30,
                            "lineStyle": {
                                "color": "rgba(16,185,129,0.4)",
                                "type": "dashed",
                            },
                        },
                    ],
                },
            }
        )

    axis_indices = [0, 1, 2] if show_rsi else [0, 1]
    return {
        "backgroundColor": "transparent",
        "animationDuration": 280,
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {
                "type": "cross",
                "lineStyle": {"color": "rgba(56,189,248,0.45)"},
            },
            "backgroundColor": "#0F131B",
            "borderColor": "#1F2633",
            "textStyle": {
                "color": "#F1F5F9",
                "fontSize": 11,
                "fontFamily": "JetBrains Mono",
            },
        },
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "legend": {
            "top": 0,
            "left": 12,
            "textStyle": {"color": "#94A3B8", "fontSize": 10},
            "itemWidth": 12,
            "itemHeight": 8,
        },
        "grid": grids,
        "xAxis": x_axes,
        "yAxis": y_axes,
        "dataZoom": [
            {"type": "inside", "xAxisIndex": axis_indices, "start": 0, "end": 100},
        ],
        "series": series,
    }


def build_echart_benchmark_options(bench: Dict[str, Any]) -> Dict[str, Any]:
    """Build an Apache ECharts horizontal gradient bar chart for Expansion Benchmarks."""
    labels: List[str] = []
    values: List[Dict[str, Any]] = []
    palette = [
        ("baseline_22", "22-Asset Baseline", "#475569"),
        ("all_candidates", "52-Asset Sweep", "#4C82FB"),
        ("canary_plus_winners", "Option B Bench Champion", "#10B981"),
    ]
    for key, label, color in palette:
        if key in bench:
            ret = round(float(bench[key].get("total_return_pct", 0.0)), 1)
            sr = round(float(bench[key].get("sharpe_ratio", 0.0)), 2)
            labels.append(label)
            values.append(
                {
                    "value": ret,
                    "sr": sr,
                    "itemStyle": {"color": color, "borderRadius": [0, 4, 4, 0]},
                }
            )

    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "backgroundColor": "#0F131B",
            "borderColor": "#1F2633",
            "textStyle": {
                "color": "#F1F5F9",
                "fontSize": 11,
                "fontFamily": "JetBrains Mono",
            },
        },
        "grid": {"left": 125, "right": 56, "top": 8, "bottom": 18},
        "xAxis": {
            "type": "value",
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.04)"}},
            "axisLabel": {"color": "#94A3B8", "fontSize": 10, "formatter": "{value}%"},
        },
        "yAxis": {
            "type": "category",
            "data": labels,
            "axisLine": {"lineStyle": {"color": "#1F2633"}},
            "axisLabel": {"color": "#F1F5F9", "fontSize": 11},
        },
        "series": [
            {
                "name": "Net Return (%)",
                "type": "bar",
                "barWidth": 14,
                "data": values,
                "label": {
                    "show": True,
                    "position": "right",
                    "color": "#F1F5F9",
                    "fontSize": 11,
                    "fontFamily": "JetBrains Mono",
                    "formatter": "{c}%",
                },
            }
        ],
    }


def build_echart_agent_radar_options(
    votes: Dict[str, Any], p_up: float
) -> Dict[str, Any]:
    """Build an Apache ECharts 5-axis Conviction Radar for the Committee & XGBoost."""
    axes = [
        ("Technical", float(votes.get("technical", 0.5)) * 100.0),
        ("Sentiment", float(votes.get("sentiment", 0.5)) * 100.0),
        ("Forensic", float(votes.get("forensic", 0.5)) * 100.0),
        ("Scout", float(votes.get("scout", 0.5)) * 100.0),
        ("Platt P(up)", float(p_up) * 100.0),
    ]
    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "backgroundColor": "#0F131B",
            "borderColor": "#1F2633",
            "textStyle": {
                "color": "#F1F5F9",
                "fontSize": 11,
                "fontFamily": "JetBrains Mono",
            },
        },
        "radar": {
            "indicator": [{"name": name, "max": 100} for name, _ in axes],
            "radius": "64%",
            "splitNumber": 4,
            "axisName": {"color": "#94A3B8", "fontSize": 10},
            "splitLine": {"lineStyle": {"color": "#1F2633"}},
            "splitArea": {
                "areaStyle": {"color": ["rgba(18,22,31,0.4)", "rgba(11,14,20,0.4)"]}
            },
            "axisLine": {"lineStyle": {"color": "#1F2633"}},
        },
        "series": [
            {
                "type": "radar",
                "data": [
                    {
                        "value": [round(val, 1) for _, val in axes],
                        "name": "Committee Conviction",
                        "symbol": "circle",
                        "symbolSize": 5,
                        "lineStyle": {"color": "#10B981", "width": 2},
                        "itemStyle": {"color": "#10B981"},
                        "areaStyle": {"color": "rgba(0, 192, 118, 0.22)"},
                    }
                ],
            }
        ],
    }


def build_echart_equity_options(
    telemetry: Dict[str, Any], live_snap: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Build an Apache ECharts equity curve using live Alpaca equity when available."""
    hist = telemetry.get("history", []) or []
    valid_hist = [h for h in hist if h.get("total_equity") is not None]
    is_live = bool(live_snap and live_snap.get("connected"))
    if is_live and live_snap is not None:
        live_eq = round(float(live_snap.get("equity") or 0.0), 2)
        if valid_hist:
            dates = [str(h.get("date", "")) for h in valid_hist] + ["Alpaca Live"]
            equities = [round(float(h["total_equity"]), 2) for h in valid_hist] + [
                live_eq
            ]
        else:
            dates = ["Alpaca Live"]
            equities = [live_eq]
        series_name = "Alpaca Paper (LIVE)"
        line_col = "#10B981"
    elif valid_hist:
        dates = [str(h.get("date", "")) for h in valid_hist]
        equities = [round(float(h["total_equity"]), 2) for h in valid_hist]
        series_name = "Canary Snapshot (STALE_LEGACY)"
        line_col = "#F59E0B"
    else:
        dates = ["Unavailable"]
        equities = [0.0]
        series_name = "Equity (DATA_UNAVAILABLE)"
        line_col = "#7E8CA0"
    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "#0F131B",
            "borderColor": "#1F2633",
            "textStyle": {
                "color": "#F1F5F9",
                "fontSize": 11,
                "fontFamily": "JetBrains Mono",
            },
        },
        "grid": {"left": 62, "right": 20, "top": 14, "bottom": 24},
        "xAxis": {
            "type": "category",
            "data": dates,
            "axisLine": {"lineStyle": {"color": "#1F2633"}},
            "axisLabel": {"color": "#9BA8BC", "fontSize": 10},
        },
        "yAxis": {
            "type": "value",
            "scale": True,
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.04)"}},
            "axisLabel": {"color": "#9BA8BC", "fontSize": 10, "formatter": "${value}"},
        },
        "series": [
            {
                "name": series_name,
                "type": "line",
                "data": equities,
                "smooth": 0.2,
                "lineStyle": {"color": line_col, "width": 2},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 0,
                        "y": 0,
                        "x2": 0,
                        "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": "rgba(16, 185, 129, 0.22)"},
                            {"offset": 1, "color": "rgba(9, 11, 16, 0.0)"},
                        ],
                    }
                },
            }
        ],
    }


def compute_live_ticker_signal(ticker: str) -> Dict[str, Any]:
    """Run live Platt-XGBoost inference, 4-Agent Committee, Cost Hurdle & XAI importance."""
    xgb_path = MODELS_DIR / f"{ticker}_xgb.json"
    cal_path = MODELS_DIR / f"{ticker}_calibration.json"
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    if not (xgb_path.exists() and cal_path.exists() and csv_path.exists()):
        return {"available": False, "error": f"Artifacts or bars missing for {ticker}"}

    raw_df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None)
    raw_df = raw_df[~raw_df.index.duplicated(keep="last")]
    ti = create_technical_indicators(raw_df)
    if ti.empty:
        return {"available": False, "error": "Insufficient bar history"}

    X_row = pd.DataFrame(index=[ti.index[-1]])
    for col in CHAMPION_FEATURES_24:
        X_row[col] = float(ti[col].iloc[-1]) if col in ti.columns else 0.0
    X_row = X_row[CHAMPION_FEATURES_24].fillna(0.0)

    booster = xgb.Booster()
    booster.load_model(str(xgb_path))
    with open(cal_path, "r", encoding="utf-8") as f:
        cal_meta = json.load(f)

    dmat = xgb.DMatrix(X_row)
    p_raw = float(booster.predict(dmat)[0])
    p_raw_clipped = max(1e-6, min(1.0 - 1e-6, p_raw))
    logit = math.log(p_raw_clipped / (1.0 - p_raw_clipped))
    slope_a = float(cal_meta["platt_parameters"]["slope_A"])
    intercept_b = float(cal_meta["platt_parameters"]["intercept_B"])
    p_up = 1.0 / (1.0 + math.exp(-(slope_a * logit + intercept_b)))

    latest_close = float(raw_df["Close"].iloc[-1])
    atr14 = float(ti["atr"].iloc[-1]) if "atr" in ti.columns else latest_close * 0.02

    # 4-Agent Fast Committee
    verdict = convene_trading_committee(
        ticker=ticker,
        xgboost_prob=p_up,
        technical_data={
            "rsi": float(ti["rsi"].iloc[-1]) if "rsi" in ti.columns else 50.0,
            "macd": float(ti["macd"].iloc[-1]) if "macd" in ti.columns else 0.0,
            "ma_spread": (
                float(ti["ma_spread"].iloc[-1]) if "ma_spread" in ti.columns else 0.0
            ),
        },
        sentiment_data={"mean_sentiment_score": 0.0},
        fast_mode=True,
    )
    p_eff = float(verdict.get("effective_prob", p_up))

    # CostAwareTradeFilter
    cfilter = CostAwareTradeFilter(
        hurdle_multiplier=CHAMPION_STRATEGY_PARAMS["cost_filter_hurdle"],
        slippage_base_bps=CHAMPION_STRATEGY_PARAMS["slippage_bps"],
        min_atr_pct=CHAMPION_STRATEGY_PARAMS["min_atr_pct"],
    )
    regime = load_spy_regime_status()
    is_bull = bool(regime.get("bull", True)) or (ticker in CRYPTO_PRODUCTION_TICKERS)
    res = cfilter.evaluate(
        ticker=ticker,
        p_up=p_eff,
        entry_price=latest_close,
        atr14=atr14,
        half_spread_cs=0.0002,
    )
    if not is_bull:
        decision = "VETO_MACRO_REGIME"
    elif p_eff < CHAMPION_STRATEGY_PARAMS["prob_threshold"]:
        decision = "BELOW_CONVICTION_0.62"
    elif not res.admitted:
        decision = res.reason
    else:
        decision = "ADMITTED"

    # XAI Top Feature Importances (Gain)
    raw_scores = booster.get_score(importance_type="gain")
    total_gain = sum(raw_scores.values()) or 1.0
    top_xai = sorted(
        [(k, round((v / total_gain) * 100.0, 1)) for k, v in raw_scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )[:6]

    return {
        "available": True,
        "ticker": ticker,
        "p_raw": p_raw,
        "p_up": p_up,
        "p_eff": p_eff,
        "decision": decision,
        "expected_return_bps": res.expected_return * 10000.0,
        "hurdle_bps": res.hurdle_threshold * 10000.0,
        "atr_pct": (atr14 / latest_close) * 100.0 if latest_close > 0 else 0.0,
        "votes": verdict.get("specialist_convictions", verdict.get("votes", {})),
        "microstructure": {
            "vpin_proxy": float(X_row["vpin_proxy"].iloc[0]),
            "vwap_dist_pct": float(X_row["vwap_distance_pct"].iloc[0]) * 100.0,
            "poc_dist_pct": float(X_row["poc_distance_pct"].iloc[0]) * 100.0,
            "rsi": float(X_row["rsi"].iloc[0]),
        },
        "top_xai": top_xai,
    }


def load_canary_trade_blotter() -> List[Dict[str, Any]]:
    """Load executed trades from results/canary_executed_trades.csv."""
    if not CANARY_TRADES_PATH.exists():
        return []
    df = pd.read_csv(CANARY_TRADES_PATH)
    if df.empty:
        return []
    return df.tail(50).iloc[::-1].fillna("").to_dict(orient="records")


def load_agent_brain_state() -> Dict[str, Any]:
    """Load live Canary brain telemetry, execution log, learning memory, committee weights, and Reddit findings."""
    out: Dict[str, Any] = {
        "canary_brain": {},
        "execution_log": {},
        "learning_memory": {},
        "committee_weights": {},
        "reddit_signals": {},
    }
    mapping = [
        ("canary_brain", Path("results/canary_brain_telemetry.json")),
        ("execution_log", Path("results/autonomous_execution_log.json")),
        ("learning_memory", Path("results/agent_learning_memory.json")),
        ("committee_weights", Path("results/agent_memory/committee_weights.json")),
        ("reddit_signals", Path("results/reddit_mined_signals_latest.json")),
    ]
    for key, path in mapping:
        if path.exists():
            try:
                out[key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                out[key] = {}
    return out


def list_research_papers() -> List[str]:
    """Return sorted list of internal quant research markdown reports."""
    docs_dir = Path("docs/research")
    if not docs_dir.exists():
        return []
    return sorted([p.name for p in docs_dir.glob("*.md")])


def read_research_paper(filename: str) -> str:
    """Safely read an internal markdown research report from docs/research/."""
    safe_name = Path(filename).name
    target = Path("docs/research") / safe_name
    if not target.exists():
        return "Report not found."
    return target.read_text(encoding="utf-8", errors="ignore")


def search_arxiv_papers(query: str, max_results: int = 6) -> List[Dict[str, str]]:
    """Query arXiv public Atom API safely with defusedxml for quant finance papers."""
    q_encoded = urllib.parse.quote(
        query.strip() or "quantitative trading machine learning"
    )
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{q_encoded}"
        f"&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Sentilyze-QuantOS/4.1"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers: List[Dict[str, str]] = []
    for entry in root.findall("atom:entry", ns):
        title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
        summary = (
            (entry.findtext("atom:summary", "", ns) or "").strip().replace("\n", " ")
        )
        published = (entry.findtext("atom:published", "", ns) or "")[:10]
        link = (entry.findtext("atom:id", "", ns) or "").strip()
        authors = [
            (a.findtext("atom:name", "", ns) or "").strip()
            for a in entry.findall("atom:author", ns)[:3]
        ]
        papers.append(
            {
                "title": title,
                "authors": ", ".join(authors),
                "published": published,
                "url": link,
                "summary": summary[:320] + ("..." if len(summary) > 320 else ""),
            }
        )
    return papers


def fetch_fundamentals_and_insider(ticker: str) -> Dict[str, Any]:
    """Fetch Piotroski F-Score, Altman Z-Score, DCF, Beneish M-Score & Form 4 Insider conviction."""
    if ticker in CRYPTO_PRODUCTION_TICKERS:
        return {"available": False, "reason": "Fundamentals apply to equities only."}
    out: Dict[str, Any] = {"available": True, "ticker": ticker}
    try:
        from src.fundamental_valuation import (
            calculate_altman_z_score,
            calculate_dcf_fair_value,
            calculate_piotroski_f_score,
            fetch_financial_statements,
        )

        fin = fetch_financial_statements(ticker)
        out["piotroski"] = calculate_piotroski_f_score(ticker, fin)
        out["altman"] = calculate_altman_z_score(ticker, fin)
        out["dcf"] = calculate_dcf_fair_value(ticker, fin)
    except Exception as exc:
        out["fundamental_error"] = str(exc)
    try:
        from src.forensic_accounting import calculate_beneish_m_score

        out["beneish"] = calculate_beneish_m_score(ticker)
    except Exception as exc:
        out["beneish_error"] = str(exc)
    try:
        from src.insider_signals import calculate_insider_conviction_score

        out["insider"] = calculate_insider_conviction_score(ticker, days_back=90)
    except Exception as exc:
        out["insider_error"] = str(exc)
    return out


def run_canary_dry_run_scan() -> List[Dict[str, Any]]:
    """Execute CanaryAutonomousTrader(dry_run=True) across all 40 equities (Option B)."""
    from src.canary_trader import CanaryAutonomousTrader

    trader = CanaryAutonomousTrader(dry_run=True)
    result = trader.run_daily_session()
    return result.get("decisions", [])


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
    """Build enriched watchlist metadata (dynamic manifest counts) with sparklines & backtest stats."""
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
                "spark_svg": snap["spark_svg"],
                "brier": float(art.get("oof_brier", 0.0)),
                "ece": float(art.get("oof_ece", 0.0)),
                "slope_a": float(art.get("slope_A", 0.0)),
                "overfit_ok": bool(art.get("overfit_guard_passed", True)),
                "overfit_gap": float(art.get("overfit_gap", 0.0)),
                "train_end": str(art.get("training_end_date", "N/A")),
                "sha": art.get("xgb_model", {}).get("sha256", "")[:12],
                "bt_pnl": float(bt.get("net_pnl", 0.0)),
                "bt_wr": float(bt.get("win_rate_pct", 0.0)),
                "bt_trades": int(bt.get("trades", 0)),
            }
        )
    return rows


def _load_us_ranker_latest() -> Optional[Dict[str, Any]]:
    """Read shadow-only full-U.S. XGBoost Ranker output (never fabricates data)."""
    path = Path("results") / "us_ranker_latest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _render_us_ranker_view() -> None:
    """Clean, institutional shadow-only view for the 1,000-stock U.S. XGBoost Ranker."""
    data = _load_us_ranker_latest()
    if not data:
        with ui.column().classes("w-full px-6 py-10 items-center gap-2"):
            ui.label("US Market Ranker snapshot unavailable").classes(
                "text-sm font-semibold text-[#F1F5F9]"
            )
            ui.label(
                "Run `python scripts/train_us_liquid_ranker.py` to generate results/us_ranker_latest.json."
            ).classes("mono-num text-xs text-[#94A3B8]")
        return

    spy_bull = bool(data.get("spy_bull", False))
    spy_c = float(data.get("spy_close", 0.0))
    spy_s = float(data.get("spy_sma200", 0.0))
    alloc = data.get("target_allocation", {})
    w_spy = round(float(alloc.get("SPY", 0.0)) * 100.0, 1)
    w_rk = round(float(alloc.get("RANKER_T30", 0.0)) * 100.0, 1)
    w_sgov = round(float(alloc.get("SGOV", 0.0)) * 100.0, 1)
    bench = data.get("oos_benchmark", {})
    rows = data.get("top_30", [])

    with ui.row().classes(
        "w-full bg-[#0F131B] border-b border-[#1F2633] px-5 py-2 items-center justify-between gap-4 flex-wrap"
    ):
        with ui.row().classes("items-center gap-3 flex-wrap"):
            ui.label("US LIQUID RANKER").classes(
                "mono-num text-[11px] font-semibold tracking-wider text-[#F1F5F9]"
            )
            ui.label("SHADOW ONLY · NO LIVE ORDERS").classes(
                "mono-num text-[10px] px-2 py-0.5 rounded border border-[#4C82FB]/40 bg-[#4C82FB]/10 text-[#4C82FB]"
            )
            ui.label(
                f"{data.get('universe_stocks_latest_day', 0):,} stocks · ${data.get('min_price_usd', 10.0):.0f}+ non-penny"
            ).classes("mono-num text-[11px] text-[#94A3B8]")
        with ui.row().classes("items-center gap-4 flex-wrap"):
            reg_col = "text-[#10B981]" if spy_bull else "text-[#F59E0B]"
            reg_lbl = "BULL (EQUITIES ON)" if spy_bull else "DEFENSIVE (SGOV SHIELD)"
            ui.label(f"SPY ${spy_c:.2f} / SMA200 ${spy_s:.2f} · {reg_lbl}").classes(
                f"mono-num text-[11px] {reg_col}"
            )
            ui.label(
                f"BAR {data.get('latest_bar_date', 'N/A')} · SHA {data.get('model_sha256_short', 'N/A')}"
            ).classes("mono-num text-[11px] text-[#8592A6]")

    with ui.column().classes("w-full px-5 py-4 gap-4"):
        with ui.element("div").classes(
            "w-full grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch"
        ):
            with ui.column().classes(
                "lg:col-span-5 bg-[#0F131B] border border-[#1F2633] rounded p-4 gap-2"
            ):
                ui.label("TARGET ALLOCATION (CURRENT REGIME)").classes(
                    "mono-num text-[10px] tracking-wider text-[#94A3B8]"
                )
                ui.echart(
                    {
                        "backgroundColor": "transparent",
                        "tooltip": {
                            "trigger": "axis",
                            "axisPointer": {"type": "shadow"},
                        },
                        "grid": {
                            "left": 8,
                            "right": 32,
                            "top": 10,
                            "bottom": 22,
                            "containLabel": True,
                        },
                        "xAxis": {
                            "type": "value",
                            "max": 100,
                            "axisLabel": {
                                "color": "#8592A6",
                                "fontSize": 10,
                                "formatter": "{value}%",
                            },
                            "splitLine": {"lineStyle": {"color": "#1E2430"}},
                        },
                        "yAxis": {"type": "category", "data": ["Mix"], "show": False},
                        "series": [
                            {
                                "name": "SPY",
                                "type": "bar",
                                "stack": "mix",
                                "barWidth": 22,
                                "data": [w_spy],
                                "itemStyle": {"color": "#4C82FB"},
                            },
                            {
                                "name": "Ranker T30",
                                "type": "bar",
                                "stack": "mix",
                                "barWidth": 22,
                                "data": [w_rk],
                                "itemStyle": {"color": "#10B981"},
                            },
                            {
                                "name": "SGOV",
                                "type": "bar",
                                "stack": "mix",
                                "barWidth": 22,
                                "data": [w_sgov],
                                "itemStyle": {"color": "#7E8CA0"},
                            },
                        ],
                    }
                ).classes("w-full h-16")
                with ui.row().classes(
                    "items-center justify-between text-[11px] mono-num"
                ):
                    ui.label(f"SPY {w_spy:.0f}%").classes("text-[#4C82FB]")
                    ui.label(f"Ranker T30 {w_rk:.0f}%").classes("text-[#10B981]")
                    ui.label(f"SGOV T-Bills {w_sgov:.0f}%").classes("text-[#94A3B8]")

            with ui.element("div").classes(
                "lg:col-span-7 grid grid-cols-2 sm:grid-cols-4 gap-3"
            ):
                for lbl, val, sub, col in [
                    (
                        "OOS RETURN (2023–26)",
                        f"+{float(bench.get('return_pct', 0.0)):.2f}%",
                        f"vs 67/33 +{float(bench.get('vs_67_33_spy_sgov_return_pct', 0.0)):.1f}%",
                        "text-[#10B981]",
                    ),
                    (
                        "MAX DRAWDOWN",
                        f"{float(bench.get('max_drawdown_pct', 0.0)):.2f}%",
                        f"vs SPY {float(bench.get('spy_max_drawdown_pct', -17.02)):.2f}%",
                        "text-[#F1F5F9]",
                    ),
                    (
                        "SHARPE RATIO",
                        f"{float(bench.get('sharpe', 0.0)):.2f}",
                        f"vs 67/33 {float(bench.get('vs_67_33_spy_sgov_sharpe', 1.35)):.2f}",
                        "text-[#4C82FB]",
                    ),
                    (
                        "CALMAR RATIO",
                        f"{float(bench.get('calmar', 0.0)):.2f}",
                        "3-Seed Bagged T30",
                        "text-[#F1F5F9]",
                    ),
                ]:
                    with ui.column().classes(
                        "bg-[#0F131B] border border-[#1F2633] rounded p-3.5 justify-between gap-1"
                    ):
                        ui.label(lbl).classes(
                            "mono-num text-[10px] tracking-wider text-[#94A3B8]"
                        )
                        ui.label(val).classes(f"mono-num text-xl font-semibold {col}")
                        ui.label(sub).classes("mono-num text-[10px] text-[#8592A6]")

        with ui.column().classes(
            "w-full bg-[#0F131B] border border-[#1F2633] rounded overflow-hidden gap-0"
        ):
            with ui.row().classes(
                "w-full px-4 py-2.5 border-b border-[#1F2633] items-center justify-between"
            ):
                ui.label(
                    "TOP 30 RANKED LIQUID U.S. COMPANIES ($10+ NON-PENNY)"
                ).classes(
                    "mono-num text-[11px] font-semibold tracking-wider text-[#F1F5F9]"
                )
                ui.label(
                    "Inverse-volatility sleeve weights · Live orders stay on 40-stock Option B"
                ).classes("mono-num text-[10px] text-[#8592A6]")

            columns = [
                {
                    "name": "ticker",
                    "label": "TICKER",
                    "field": "ticker",
                    "align": "left",
                    "sortable": True,
                },
                {
                    "name": "close",
                    "label": "CLOSE",
                    "field": "close",
                    "align": "right",
                    "sortable": True,
                },
                {
                    "name": "ret_5d_pct",
                    "label": "5D %",
                    "field": "ret_5d_pct",
                    "align": "right",
                    "sortable": True,
                },
                {
                    "name": "ret_21d_pct",
                    "label": "21D %",
                    "field": "ret_21d_pct",
                    "align": "right",
                    "sortable": True,
                },
                {
                    "name": "vol_21d_pct",
                    "label": "21D VOL",
                    "field": "vol_21d_pct",
                    "align": "right",
                    "sortable": True,
                },
                {
                    "name": "rsi_14",
                    "label": "RSI-14",
                    "field": "rsi_14",
                    "align": "right",
                    "sortable": True,
                },
                {
                    "name": "score",
                    "label": "SCORE",
                    "field": "score",
                    "align": "right",
                    "sortable": True,
                },
                {
                    "name": "sleeve_weight_pct",
                    "label": "SLEEVE %",
                    "field": "sleeve_weight_pct",
                    "align": "right",
                    "sortable": True,
                },
                {
                    "name": "portfolio_weight_pct",
                    "label": "PORTFOLIO %",
                    "field": "portfolio_weight_pct",
                    "align": "right",
                    "sortable": True,
                },
            ]
            tbl_rows = [
                {
                    "ticker": r["ticker"],
                    "close": f"${float(r['close']):,.2f}",
                    "ret_5d_pct": f"{float(r['ret_5d_pct']):+.2f}%",
                    "ret_21d_pct": f"{float(r['ret_21d_pct']):+.2f}%",
                    "vol_21d_pct": f"{float(r['vol_21d_pct']):.1f}%",
                    "rsi_14": f"{float(r['rsi_14']):.1f}",
                    "score": f"{float(r['score']):.4f}",
                    "sleeve_weight_pct": f"{float(r['sleeve_weight_pct']):.2f}%",
                    "portfolio_weight_pct": f"{float(r['portfolio_weight_pct']):.2f}%",
                }
                for r in rows
            ]
            rk_tbl = (
                ui.table(
                    columns=columns,
                    rows=tbl_rows,
                    row_key="ticker",
                    pagination=15,
                )
                .props("flat dense dark")
                .classes("w-full mono-num text-xs bg-[#10141D]")
            )
            rk_tbl.add_slot(
                "body-cell-ret_5d_pct",
                "<q-td :props=\"props\"><span :class=\"String(props.value).startsWith('-') ? 'text-[#FB7185]' : 'text-[#34D399]'\">{{ props.value }}</span></q-td>",
            )
            rk_tbl.add_slot(
                "body-cell-ret_21d_pct",
                "<q-td :props=\"props\"><span :class=\"String(props.value).startsWith('-') ? 'text-[#FB7185]' : 'text-[#34D399]'\">{{ props.value }}</span></q-td>",
            )

        ui.label(
            f"Note: {bench.get('survivorship_note', '')} · Active live Option B rules: prior_shift · thr=0.58 · 30% sector / 20% chip caps."
        ).classes("mono-num text-[10px] text-[#8592A6] px-1")


@ui.page("/")
def index_page() -> None:
    """Render the Sentilyze Pure-Python Fluid Fintech Workstation."""
    ui.dark_mode().enable()
    ui.add_head_html(TERMINAL_CSS)
    ui.colors(
        primary="#4C82FB",
        secondary="#94A3B8",
        accent="#4C82FB",
        dark="#090B10",
        positive="#10B981",
        negative="#F43F5E",
        warning="#F59E0B",
    )

    session = get_us_market_session()
    regime = _get_cached("regime", 60.0, load_spy_regime_status)
    telemetry = _get_cached("telemetry", 15.0, get_canary_telemetry)
    manifest = _get_cached("manifest", 120.0, load_manifest_summary)
    bench = _get_cached("bench", 300.0, load_benchmark_summary)
    watchlist_rows = _get_cached(
        "watchlist", 60.0, lambda: _build_watchlist_rows(manifest, bench)
    )
    row_by_ticker = {r["ticker"]: r for r in watchlist_rows}
    alpaca_cache: Dict[str, Any] = {"snap": None}

    state: Dict[str, Any] = {
        "ticker": "NVDA",
        "view": "home",
        "sector_filter": "ALL",
        "query": "",
        "lookback": 180,
        "chart_mode": "area",
        "show_bb": False,
        "show_rsi": False,
        "show_vwap": False,
        "dock_tab": "desk",
        "drawer_tab": "edge",
        "search_ref": None,
        "signal_cache": {},
        "fund_cache": {},
    }

    # --- 1. SLEEK MODERN NAVIGATION BAR (SINGLE CLEAN ROW, NO STACKED BARS) ---
    nav_buttons: Dict[str, Any] = {}
    with ui.header(elevated=False).classes(
        "bg-[#080A0F]/95 backdrop-blur-md border-b border-white/[0.06] px-6 py-3 flex flex-wrap items-center justify-between gap-4"
    ):
        with ui.row().classes("items-center gap-3 flex-nowrap shrink-0"):
            with ui.element("div").classes(
                "w-7 h-7 rounded-lg bg-[#10B981]/15 border border-[#10B981]/30 flex items-center justify-center"
            ):
                ui.icon("show_chart").classes("text-[#10B981] text-[16px]")
            ui.label("Sentilyze").classes(
                "text-[15px] font-semibold tracking-tight text-[#F8FAFC]"
            )
            sess_name = session.get("status", "UNKNOWN")
            sess_time = session.get("time_edt", "")
            sess_color = (
                "text-[#10B981]"
                if sess_name == "REGULAR_MARKET_OPEN"
                else (
                    "text-[#60A5FA]"
                    if sess_name in {"PRE_MARKET", "AFTER_HOURS"}
                    else "text-[#9BA8BC]"
                )
            )
            with ui.row().classes(
                "items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#10141D] border border-white/[0.07] flex-nowrap"
            ):
                ui.label("●").classes(f"mono-num text-[8px] {sess_color} live-dot")
                short_sess = (
                    "OPEN"
                    if sess_name == "REGULAR_MARKET_OPEN"
                    else (
                        "PRE"
                        if sess_name == "PRE_MARKET"
                        else ("AH" if sess_name == "AFTER_HOURS" else "CLOSED")
                    )
                )
                clock_label = ui.label(f"{short_sess} {sess_time}".strip()).classes(
                    f"mono-num text-[10px] font-medium {sess_color} whitespace-nowrap"
                )

                def _tick_clock() -> None:
                    s = get_us_market_session()
                    st_n = s.get("status", "UNKNOWN")
                    sh = (
                        "OPEN"
                        if st_n == "REGULAR_MARKET_OPEN"
                        else (
                            "PRE"
                            if st_n == "PRE_MARKET"
                            else ("AH" if st_n == "AFTER_HOURS" else "CLOSED")
                        )
                    )
                    clock_label.set_text(f"{sh} {s.get('time_edt', '')}".strip())

                ui.timer(30.0, _tick_clock)

        with ui.row().classes("items-center gap-1.5 flex-wrap"):
            for key, label in [
                ("home", "Home"),
                ("terminal", "Markets"),
                ("universe", f"Universe ({len(watchlist_rows)})"),
                ("us_ranker", "US Ranker"),
                ("smart_money", "Smart Money"),
                ("broker", "Execution"),
                ("risk_quant", "Risk"),
                ("brain", "Research"),
            ]:
                btn = ui.button(
                    label, on_click=lambda k=key: switch_view(k), color=None
                ).props("flat dense no-caps")
                nav_buttons[key] = btn

            ui.button(icon="refresh", on_click=lambda: ui.navigate.reload()).props(
                'flat dense round size=sm color=secondary aria-label="Reload dashboard"'
            )

    pulse_tickers = ["SPY", "NVDA", "GLD", "BTC-USD", "ETH-USD", "SOL-USD"]
    pulse_snapshots = [(st_t, load_ticker_snapshot(st_t)) for st_t in pulse_tickers]

    # --- 3. KEYBOARD SHORTCUTS (/ TO SEARCH, ESC TO CLEAR) ---
    watchlist_refresh_cb: Dict[str, Any] = {"fn": None}

    def handle_key(e: Any) -> None:
        if not e.action.keydown:
            return
        tab_keys = {
            "1": "home",
            "2": "terminal",
            "3": "universe",
            "4": "us_ranker",
            "5": "smart_money",
            "6": "broker",
            "7": "risk_quant",
            "8": "brain",
        }
        if e.key == "/" and state["search_ref"] is not None:
            state["search_ref"].run_method("focus")
        elif e.key == "Escape" and state["search_ref"] is not None:
            state["query"] = ""
            state["sector_filter"] = "ALL"
            state["search_ref"].set_value("")
            if watchlist_refresh_cb["fn"] is not None:
                watchlist_refresh_cb["fn"]()
        elif str(e.key) in tab_keys:
            switch_view(tab_keys[str(e.key)])
        elif str(e.key).lower() == "c" and state["view"] == "terminal":
            state["chart_mode"] = "candles" if state["chart_mode"] == "area" else "area"
            render_active_view()

    ui.keyboard(on_key=handle_key)

    # Shared live Alpaca sync callback holder so Home, Workspace, Dock & Execution stay in sync
    home_refresh_cb: Dict[str, Any] = {"fn": None}
    ws_strip_cb: Dict[str, Any] = {"fn": None}
    dock_refresh_cb: Dict[str, Any] = {"fn": None}

    async def sync_alpaca_global() -> None:
        alpaca_cache["snap"] = await run.io_bound(fetch_alpaca_snapshot)
        if home_refresh_cb["fn"] is not None and state["view"] == "home":
            home_refresh_cb["fn"]()
        if ws_strip_cb["fn"] is not None and state["view"] == "terminal":
            ws_strip_cb["fn"]()
        if dock_refresh_cb["fn"] is not None and state["view"] == "terminal":
            dock_refresh_cb["fn"]()
        if state["view"] == "broker":
            render_active_view()

    ui.timer(0.05, sync_alpaca_global, once=True)

    # --- 4. FLUID VIEW CONTAINER ---
    main_views = ui.column().classes("w-full")

    def switch_view(target: str) -> None:
        state["view"] = target
        for k, btn in nav_buttons.items():
            if k == target:
                btn.classes(
                    replace="btn-tactile text-xs font-medium px-3 py-1.5 rounded-full bg-white/[0.10] text-[#F8FAFC] whitespace-nowrap"
                )
            else:
                btn.classes(
                    replace="btn-tactile text-xs font-medium px-3 py-1.5 rounded-full text-[#9BA8BC] hover:text-[#F8FAFC] hover:bg-white/[0.04] whitespace-nowrap"
                )
        render_active_view()

    def _render_home_view() -> None:
        """Spacious modern fintech Bento Overview (Robinhood/Fey-inspired)."""
        home_box = ui.column().classes(
            "w-full max-w-[1380px] mx-auto px-6 py-6 gap-5 animate-enter"
        )

        def _draw_home() -> None:
            home_box.clear()
            snap_live = alpaca_cache.get("snap")
            is_live = bool(snap_live and snap_live.get("connected"))
            rk_data = _load_us_ranker_latest() or {}
            rk_alloc = rk_data.get("target_allocation", {})
            rk_bull = bool(rk_data.get("spy_bull", False))
            rk_top5 = (rk_data.get("top_30") or [])[:5]

            with home_box:
                # Top Bento Row: Hero Portfolio (8 cols) + Market Regime Shield (4 cols)
                with ui.element("div").classes(
                    "w-full grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch"
                ):
                    with ui.column().classes(
                        "lg:col-span-8 bg-[#10141D] border border-white/[0.06] rounded-2xl p-6 justify-between gap-5"
                    ):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-2.5"):
                                ui.label("Portfolio Value").classes(
                                    "text-xs font-medium text-[#9BA8BC]"
                                )
                                ui.label("Alpaca Paper · [REDACTED_ALPACA_ACCOUNT_ID]").classes(
                                    "mono-num text-[10px] text-[#7E8CA0]"
                                )
                            if is_live:
                                _status_badge("LIVE", "live")
                            elif snap_live is None:
                                _status_badge("SYNCING", "info")
                            else:
                                _status_badge("DATA_UNAVAILABLE", "error")

                        if is_live and snap_live is not None:
                            eq = float(snap_live.get("equity") or 0.0)
                            cash = float(snap_live.get("cash") or 0.0)
                            bp = float(snap_live.get("buying_power") or 0.0)
                            pos = snap_live.get("positions", []) or []
                            upl = sum(float(p.get("unrealized_pl", 0.0)) for p in pos)
                            upl_pct = (upl / eq * 100.0) if eq > 0 else 0.0
                            is_up = upl >= 0
                            pill_cls = (
                                "bg-[#10B981]/12 text-[#34D399]"
                                if is_up
                                else "bg-[#F43F5E]/12 text-[#FB7185]"
                            )
                            with ui.column().classes("gap-1.5"):
                                ui.label(f"${eq:,.2f}").classes(
                                    "mono-num text-4xl sm:text-5xl font-semibold tracking-tight text-[#F8FAFC]"
                                )
                                with ui.row().classes("items-center gap-3 flex-wrap"):
                                    ui.label(
                                        f"{_fmt_usd_signed(upl)} ({upl_pct:+.2f}%) unrealized"
                                    ).classes(
                                        f"mono-num text-xs font-medium px-2.5 py-1 rounded-full {pill_cls}"
                                    )
                                    ui.label(f"Cash ${cash:,.2f}").classes(
                                        "mono-num text-xs text-[#9BA8BC]"
                                    )
                                    ui.label(f"Buying Power ${bp:,.2f}").classes(
                                        "mono-num text-xs text-[#7E8CA0]"
                                    )

                            # Smooth Composition Bar + Energy Cap Warning
                            sec_vals: Dict[str, float] = {}
                            for p in pos:
                                sym = str(p.get("symbol", "")).upper()
                                sec = GICS_SECTOR_MAP.get(sym, "OTHER")
                                sec_vals[sec] = sec_vals.get(sec, 0.0) + float(
                                    p.get("market_value", 0.0)
                                )
                            cash_pct = (cash / eq * 100.0) if eq > 0 else 0.0
                            sec_palette = {
                                "ENERGY": "#F59E0B",
                                "INDUSTRIALS": "#4C82FB",
                                "TECH": "#10B981",
                                "HEALTHCARE": "#8B5CF6",
                                "FINANCIALS": "#06B6D4",
                            }
                            overweight = [
                                (k, v / eq * 100.0)
                                for k, v in sec_vals.items()
                                if eq > 0 and (v / eq * 100.0) > 30.0
                            ]
                            with ui.column().classes("w-full gap-2 pt-1"):
                                with ui.element("div").classes(
                                    "w-full h-2.5 rounded-full bg-white/[0.06] overflow-hidden flex gap-0.5"
                                ):
                                    for sk, sv in sorted(
                                        sec_vals.items(), key=lambda x: -x[1]
                                    ):
                                        pct = (sv / eq * 100.0) if eq > 0 else 0.0
                                        col = sec_palette.get(sk, "#64748B")
                                        ui.element("div").classes(
                                            "h-full first:rounded-l-full"
                                        ).style(f"width:{pct:.1f}%;background:{col}")
                                    ui.element("div").classes(
                                        "h-full rounded-r-full bg-[#334155]"
                                    ).style(f"width:{cash_pct:.1f}%")
                                with ui.row().classes(
                                    "w-full items-center justify-between flex-wrap gap-2"
                                ):
                                    with ui.row().classes(
                                        "items-center gap-4 flex-wrap"
                                    ):
                                        for sk, sv in sorted(
                                            sec_vals.items(), key=lambda x: -x[1]
                                        ):
                                            pct = (sv / eq * 100.0) if eq > 0 else 0.0
                                            col = sec_palette.get(sk, "#64748B")
                                            with ui.row().classes(
                                                "items-center gap-1.5"
                                            ):
                                                ui.element("span").classes(
                                                    "w-2 h-2 rounded-full"
                                                ).style(f"background:{col}")
                                                ui.label(
                                                    f"{sk.title()} {pct:.1f}%"
                                                ).classes(
                                                    "mono-num text-[11px] text-[#9BA8BC]"
                                                )
                                        ui.label(f"Cash {cash_pct:.1f}%").classes(
                                            "mono-num text-[11px] text-[#7E8CA0]"
                                        )
                                    if overweight:
                                        ow_name, ow_pct = overweight[0]
                                        _status_badge(
                                            f"{ow_name} {ow_pct:.1f}% > 30% CAP",
                                            "stale",
                                        )
                        else:
                            msg = (
                                "Syncing live Alpaca Paper account…"
                                if snap_live is None
                                else "Live Alpaca Paper connection unavailable."
                            )
                            ui.label(msg).classes(
                                "text-lg font-medium text-[#9BA8BC] py-6"
                            )

                    # Right Regime & Breadth Card
                    _adv = sum(
                        1 for r in watchlist_rows if float(r.get("pct_1d", 0.0)) >= 0
                    )
                    _dec = max(0, len(watchlist_rows) - _adv)
                    _adv_w = round(_adv / max(1, len(watchlist_rows)) * 100.0, 1)
                    with ui.column().classes(
                        "lg:col-span-4 bg-[#10141D] border border-white/[0.06] rounded-2xl p-6 justify-between gap-4"
                    ):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Market Regime").classes(
                                "text-xs font-medium text-[#9BA8BC]"
                            )
                            _status_badge(
                                "BULL" if regime.get("bull") else "DEFENSIVE",
                                "live" if regime.get("bull") else "stale",
                            )
                        with ui.column().classes("gap-1"):
                            ui.label(
                                f"SPY ${regime['close']:,.2f}"
                                if regime.get("available")
                                else "SPY N/A"
                            ).classes("mono-num text-2xl font-semibold text-[#F8FAFC]")
                            ui.label(
                                f"SMA200 ${regime['sma200']:,.2f}"
                                if regime.get("available")
                                else "SMA200 unavailable"
                            ).classes("mono-num text-xs text-[#9BA8BC]")
                        with ui.column().classes(
                            "w-full gap-1.5 pt-2 border-t border-white/[0.06]"
                        ):
                            ui.label("US Ranker Shadow Mix (1K)").classes(
                                "text-[11px] text-[#9BA8BC]"
                            )
                            ui.label(
                                f"SPY {float(rk_alloc.get('SPY', 0.5))*100:.0f}%  ·  "
                                f"Ranker {float(rk_alloc.get('RANKER_T30', 0.0))*100:.0f}%  ·  "
                                f"SGOV {float(rk_alloc.get('SGOV', 0.5))*100:.0f}%"
                            ).classes("mono-num text-xs font-medium text-[#F1F5F9]")
                            ui.label(
                                "OOS 3-seed: +96.11% (SR 1.40 · MDD -12.21%)"
                                if not rk_bull
                                else "Bull regime active — Top-30 sleeve ON"
                            ).classes("mono-num text-[10px] text-[#7E8CA0]")
                        with ui.column().classes(
                            "w-full gap-1.5 pt-2 border-t border-white/[0.06]"
                        ):
                            with ui.row().classes(
                                "w-full items-center justify-between text-[11px]"
                            ):
                                ui.label("Universe Breadth").classes("text-[#9BA8BC]")
                                ui.label(f"{_adv} up · {_dec} down").classes(
                                    "mono-num text-[#F1F5F9]"
                                )
                            with ui.element("div").classes(
                                "w-full h-2 rounded-full bg-[#F43F5E]/60 overflow-hidden"
                            ):
                                ui.element("div").classes(
                                    "h-full bg-[#10B981] rounded-full"
                                ).style(f"width:{_adv_w}%")

                # Live Open Positions Grid (4 clean rounded clickable cards)
                if is_live and snap_live is not None and snap_live.get("positions"):
                    with ui.column().classes("w-full gap-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Open Positions").classes(
                                "text-sm font-semibold text-[#F8FAFC]"
                            )
                            ui.button(
                                "View Execution →",
                                on_click=lambda: switch_view("broker"),
                                color=None,
                            ).props("flat dense no-caps").classes(
                                "text-xs text-[#60A5FA] hover:text-[#93C5FD]"
                            )
                        with ui.element("div").classes(
                            "w-full grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"
                        ):
                            for p in snap_live.get("positions", []):
                                sym = str(p.get("symbol", "")).upper()
                                qty = float(p.get("qty", 0.0))
                                mv = float(p.get("market_value", 0.0))
                                upl = float(p.get("unrealized_pl", 0.0))
                                sec = GICS_SECTOR_MAP.get(sym, "EQUITY")
                                up = upl >= 0
                                p_cls = (
                                    "bg-[#10B981]/12 text-[#34D399]"
                                    if up
                                    else "bg-[#F43F5E]/12 text-[#FB7185]"
                                )
                                with (
                                    ui.column()
                                    .classes(
                                        "bg-[#10141D] border border-white/[0.06] hover:border-white/[0.16] rounded-2xl p-5 gap-3 cursor-pointer btn-tactile"
                                    )
                                    .on(
                                        "click",
                                        lambda _, tk=sym: (
                                            state.__setitem__("ticker", tk),
                                            switch_view("terminal"),
                                        ),
                                    )
                                ):
                                    with ui.row().classes(
                                        "w-full items-center justify-between"
                                    ):
                                        ui.label(sym).classes(
                                            "mono-num text-base font-semibold text-[#F8FAFC]"
                                        )
                                        ui.label(sec).classes(
                                            "mono-num text-[9px] px-2 py-0.5 rounded-full bg-white/[0.06] text-[#9BA8BC]"
                                        )
                                    ui.label(f"${mv:,.2f}").classes(
                                        "mono-num text-xl font-semibold text-[#F8FAFC]"
                                    )
                                    with ui.row().classes(
                                        "w-full items-center justify-between"
                                    ):
                                        ui.label(f"{qty:g} shares").classes(
                                            "mono-num text-[11px] text-[#7E8CA0]"
                                        )
                                        ui.label(_fmt_usd_signed(upl)).classes(
                                            f"mono-num text-[11px] font-medium px-2 py-0.5 rounded-full {p_cls}"
                                        )

                # Market Pulse Bento Cards (6 rounded cards with FIXED sparkline colors)
                with ui.column().classes("w-full gap-3"):
                    ui.label("Market Pulse").classes(
                        "text-sm font-semibold text-[#F8FAFC]"
                    )
                    with ui.element("div").classes(
                        "w-full grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3"
                    ):
                        for st_t, snap in pulse_snapshots:
                            is_pos = snap["pct_1d"] >= 0
                            bg_tint = (
                                "bg-[#10B981]/12 text-[#34D399]"
                                if is_pos
                                else "bg-[#F43F5E]/12 text-[#FB7185]"
                            )
                            with (
                                ui.column()
                                .classes(
                                    "bg-[#10141D] border border-white/[0.06] hover:border-white/[0.16] rounded-2xl p-4 gap-2 cursor-pointer btn-tactile"
                                )
                                .on(
                                    "click",
                                    lambda _, tk=st_t: (
                                        state.__setitem__("ticker", tk),
                                        switch_view("terminal"),
                                    ),
                                )
                            ):
                                with ui.row().classes(
                                    "w-full items-center justify-between"
                                ):
                                    ui.label(st_t).classes(
                                        "mono-num text-xs font-semibold text-[#F8FAFC]"
                                    )
                                    ui.label(f"{snap['pct_1d']:+.2f}%").classes(
                                        f"mono-num text-[10px] font-medium px-1.5 py-0.5 rounded-full {bg_tint}"
                                    )
                                ui.label(f"${snap['close']:,.2f}").classes(
                                    "mono-num text-base font-semibold text-[#F8FAFC]"
                                )
                                if snap.get("spark_svg"):
                                    ui.html(snap["spark_svg"], sanitize=False)

                # Top 5 US Ranker Preview Strip
                if rk_top5:
                    with ui.column().classes(
                        "w-full bg-[#10141D] border border-white/[0.06] rounded-2xl p-5 gap-3"
                    ):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-2.5"):
                                ui.label("US Liquid Ranker — Top 5 Picks").classes(
                                    "text-sm font-semibold text-[#F8FAFC]"
                                )
                                _status_badge("SHADOW ONLY", "info")
                            ui.button(
                                "See all 30 →",
                                on_click=lambda: switch_view("us_ranker"),
                                color=None,
                            ).props("flat dense no-caps").classes(
                                "text-xs text-[#60A5FA] hover:text-[#93C5FD]"
                            )
                        with ui.element("div").classes(
                            "w-full grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3"
                        ):
                            for r in rk_top5:
                                r21 = float(r.get("ret_21d_pct", 0.0))
                                rcol = (
                                    "text-[#34D399]" if r21 >= 0 else "text-[#FB7185]"
                                )
                                with ui.column().classes(
                                    "bg-white/[0.03] border border-white/[0.05] rounded-xl p-3.5 gap-1"
                                ):
                                    with ui.row().classes(
                                        "w-full items-center justify-between"
                                    ):
                                        ui.label(str(r["ticker"])).classes(
                                            "mono-num text-sm font-semibold text-[#F8FAFC]"
                                        )
                                        ui.label(f"{r21:+.1f}%").classes(
                                            f"mono-num text-[11px] font-medium {rcol}"
                                        )
                                    ui.label(
                                        f"${float(r['close']):,.2f} · RSI {float(r['rsi_14']):.0f}"
                                    ).classes("mono-num text-[11px] text-[#9BA8BC]")
                                    ui.label(
                                        f"Score {float(r['score']):.3f} · Sleeve {float(r['sleeve_weight_pct']):.1f}%"
                                    ).classes("mono-num text-[10px] text-[#7E8CA0]")

        home_refresh_cb["fn"] = _draw_home
        _draw_home()

    def render_active_view() -> None:
        main_views.clear()
        with main_views:
            if state["view"] == "home":
                _render_home_view()
            elif state["view"] == "terminal":
                _render_fluid_workspace()
            elif state["view"] == "universe":
                _render_models_view()
            elif state["view"] == "us_ranker":
                _render_us_ranker_view()
            elif state["view"] == "smart_money":
                render_smart_money_view(state["ticker"])
            elif state["view"] == "broker":
                _render_broker_view()
            elif state["view"] == "risk_quant":
                render_risk_quant_view(state["ticker"])
            else:
                _render_agent_brain_view()

    def _render_fluid_workspace() -> None:
        ws_strip_box = ui.row().classes(
            "w-full bg-[#0F131B] border-b border-[#1F2633] px-5 py-1.5 items-center justify-between gap-4 flex-wrap"
        )

        def _render_ws_strip() -> None:
            ws_strip_box.clear()
            snap_live = alpaca_cache.get("snap")
            is_live = bool(snap_live and snap_live.get("connected"))
            if is_live and snap_live is not None:
                eq_txt = f"${float(snap_live.get('equity') or 0.0):,.2f}"
                cash_txt = f"${float(snap_live.get('cash') or 0.0):,.2f}"
                pos_txt = f"{len(snap_live.get('positions', []))}"
                badge_lbl, badge_tone = "LIVE", "live"
            elif snap_live is None:
                eq_txt, cash_txt, pos_txt = "Syncing…", "Syncing…", "…"
                badge_lbl, badge_tone = "SYNCING", "info"
            else:
                eq_txt, cash_txt, pos_txt = "N/A", "N/A", "—"
                badge_lbl, badge_tone = "DATA_UNAVAILABLE", "error"

            with ws_strip_box:
                with ui.row().classes("items-center gap-4 flex-wrap"):
                    _status_badge(badge_lbl, badge_tone)
                    for p_lbl, p_val, p_col in [
                        ("Alpaca Equity", eq_txt, "text-[#F1F5F9]"),
                        ("Cash", cash_txt, "text-[#60A5FA]"),
                        ("Open Pos", pos_txt, "text-[#F1F5F9]"),
                        (
                            "Mode",
                            (
                                "Bull (80% Cap)"
                                if regime.get("bull")
                                else "Adaptive Bear (30% Cap)"
                            ),
                            (
                                "text-[#34D399]"
                                if regime.get("bull")
                                else "text-[#FBBF24]"
                            ),
                        ),
                    ]:
                        with ui.row().classes("items-center gap-1.5"):
                            ui.label(p_lbl).classes("text-[11px] text-[#9BA8BC]")
                            ui.label(p_val).classes(
                                f"mono-num text-[11px] font-semibold {p_col}"
                            )
                # Finviz-style Market Breadth Bar
                _adv_cnt = sum(
                    1 for r in watchlist_rows if float(r.get("pct_1d", 0.0)) >= 0
                )
                _dec_cnt = max(0, len(watchlist_rows) - _adv_cnt)
                _adv_w = round((_adv_cnt / max(1, len(watchlist_rows))) * 100.0, 1)
                with ui.row().classes("items-center gap-2 shrink-0"):
                    ui.label("Breadth").classes(
                        "text-[10px] uppercase tracking-wider text-[#9BA8BC]"
                    )
                    ui.label(f"{_adv_cnt} UP").classes(
                        "mono-num text-[10px] font-semibold text-[#34D399]"
                    )
                    with ui.element("div").classes(
                        "w-20 h-1.5 rounded-full bg-[#F43F5E]/70 overflow-hidden flex"
                    ):
                        ui.element("div").classes("h-full bg-[#10B981]").style(
                            f"width: {_adv_w}%"
                        )
                    ui.label(f"{_dec_cnt} DN").classes(
                        "mono-num text-[10px] font-semibold text-[#FB7185]"
                    )
                ui.label("/ Search · C Candles · 1–7 Views").classes(
                    "mono-num text-[10px] text-[#7E8CA0] hidden md:block"
                )

        ws_strip_cb["fn"] = _render_ws_strip
        _render_ws_strip()

        with ui.element("div").classes(
            "w-full grid grid-cols-1 lg:grid-cols-12 min-h-[760px]"
        ):
            # === LEFT RAIL (2 cols): COMPACT WATCHLIST + SPARKLINES ===
            with ui.element("div").classes(
                "lg:col-span-2 border-r border-[#1F2633] flex flex-col px-2 py-2.5 gap-2"
            ):
                with ui.column().classes("w-full gap-1.5"):
                    search_inp = (
                        ui.input(
                            placeholder="Filter… (/)",
                            value=state["query"],
                        )
                        .props(
                            'dense borderless clearable aria-label="Filter watchlist tickers"'
                        )
                        .classes(
                            "text-xs w-full bg-[#0F131B] border border-[#1F2633] rounded px-2.5 py-0.5"
                        )
                    )
                    state["search_ref"] = search_inp
                    sectors = ["ALL"] + sorted({r["sector"] for r in watchlist_rows})
                    sector_sel = (
                        ui.select(
                            options=sectors,
                            value=state["sector_filter"],
                        )
                        .props("dense borderless options-dense")
                        .classes(
                            "mono-num text-[11px] w-full bg-[#0F131B] border border-[#1F2633] rounded px-2"
                        )
                    )

                list_scroll = ui.scroll_area().classes("w-full h-[650px]")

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
                        if len(filtered) < len(watchlist_rows):
                            with ui.row().classes(
                                "w-full items-center justify-between px-2.5 pb-1.5"
                            ):
                                ui.label(
                                    f"Showing {len(filtered)} of {len(watchlist_rows)}"
                                ).classes("mono-num text-[10px] text-[#94A3B8]")
                                ui.button(
                                    "Reset Filter",
                                    on_click=lambda: (
                                        state.__setitem__("query", ""),
                                        state.__setitem__("sector_filter", "ALL"),
                                        search_inp.set_value(""),
                                        sector_sel.set_value("ALL"),
                                        populate_watchlist(),
                                    ),
                                ).props("flat dense no-caps").classes(
                                    "mono-num text-[10px] text-[#4C82FB] px-1.5"
                                )
                        for r in filtered:
                            is_active = r["ticker"] == state["ticker"]
                            row_cls = (
                                "bg-[#0F131B] border-l-2 border-[#10B981]"
                                if is_active
                                else "hover:bg-[#0F131B]/70 border-l-2 border-transparent"
                            )
                            is_up = r["pct_1d"] >= 0
                            pct_cls = "text-[#10B981]" if is_up else "text-[#F43F5E]"
                            depth_w = min(
                                100, max(8, int(abs(float(r["pct_1d"])) * 18))
                            )
                            depth_bg = (
                                "rgba(0, 192, 118, 0.12)"
                                if is_up
                                else "rgba(242, 54, 69, 0.12)"
                            )
                            with (
                                ui.row()
                                .classes(
                                    f"relative overflow-hidden w-full items-center justify-between flex-nowrap gap-1 px-2 py-1 ruled-row cursor-pointer {row_cls}"
                                )
                                .on("click", lambda t=r["ticker"]: select_ticker(t))
                            ):
                                ui.element("div").classes(
                                    "absolute right-0 top-0 bottom-0 pointer-events-none"
                                ).style(f"width: {depth_w}%; background: {depth_bg};")
                                with ui.column().classes("gap-0 z-10 shrink-0"):
                                    ui.label(r["ticker"]).classes(
                                        "mono-num text-[11px] font-semibold text-[#F1F5F9] leading-tight"
                                    )
                                    ui.label(r["sector"][:8]).classes(
                                        "text-[9px] text-[#7E8CA0] leading-tight"
                                    )
                                with ui.row().classes(
                                    "items-center gap-1 flex-nowrap z-10 shrink-0"
                                ):
                                    ui.html(r["spark_svg"], sanitize=False)
                                    with ui.column().classes("items-end gap-0"):
                                        ui.label(f"${r['close']:,.2f}").classes(
                                            "mono-num text-[11px] font-medium text-[#F1F5F9] leading-tight"
                                        )
                                        ui.label(f"{r['pct_1d']:+.2f}%").classes(
                                            f"mono-num text-[10px] font-semibold leading-tight {pct_cls}"
                                        )

                watchlist_refresh_cb["fn"] = populate_watchlist

                def _on_search_change(e: Any) -> None:
                    val = str(e.value or "")
                    if val == "/":
                        search_inp.set_value("")
                        val = ""
                    state["query"] = val
                    populate_watchlist()

                search_inp.on_value_change(_on_search_change)
                sector_sel.on_value_change(
                    lambda e: (
                        state.__setitem__("sector_filter", e.value),
                        populate_watchlist(),
                    )
                )

            # === CENTER CANVAS (7 cols): HERO + CHART + INDICATORS + BENCHMARK ===
            with ui.element("div").classes(
                "lg:col-span-7 border-r border-[#1F2633] flex flex-col px-5 py-3.5 gap-3"
            ):
                chart_stage = ui.column().classes("w-full gap-2 animate-enter")

                def set_lookback(days: int) -> None:
                    state["lookback"] = days
                    render_center_chart()

                def set_chart_mode(mode: str) -> None:
                    state["chart_mode"] = mode
                    render_center_chart()

                def toggle_indicator(key: str) -> None:
                    state[key] = not state[key]
                    render_center_chart()

                def render_center_chart() -> None:
                    chart_stage.clear()
                    t = state["ticker"]
                    meta = row_by_ticker.get(t, {})
                    pct_val = float(meta.get("pct_1d", 0.0))
                    is_up = pct_val >= 0
                    pill_cls = (
                        "bg-[#10B981]/15 text-[#10B981]"
                        if is_up
                        else "bg-[#F43F5E]/15 text-[#F43F5E]"
                    )
                    with chart_stage:
                        with ui.row().classes(
                            "w-full items-baseline justify-between flex-wrap gap-2"
                        ):
                            with ui.row().classes("items-baseline gap-2.5 flex-wrap"):
                                ui.label(t).classes(
                                    "mono-num text-xl font-bold tracking-tight text-[#F1F5F9]"
                                )
                                ui.label(meta.get("name", t)).classes(
                                    "text-xs font-medium text-[#94A3B8]"
                                )
                                ui.label(meta.get("sector", "")).classes(
                                    "mono-num text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[#1A2130] border border-[#1F2633] text-[#4C82FB]"
                                )
                            with ui.row().classes("items-baseline gap-2.5"):
                                ui.label(f"${meta.get('close', 0.0):,.2f}").classes(
                                    "mono-num text-2xl font-semibold tracking-tight text-[#F1F5F9]"
                                )
                                ui.label(f"{pct_val:+.2f}% today").classes(
                                    f"mono-num text-xs font-semibold px-2 py-0.5 rounded-[3px] {pill_cls}"
                                )

                        # Single TradingView-style horizontal chart toolbar
                        with ui.row().classes(
                            "w-full items-center justify-between border-y border-[#1F2633] bg-[#0F131B] px-2.5 py-1 flex-wrap gap-2"
                        ):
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
                                        "btn-tactile mono-num text-[11px] px-2 py-0.5 rounded-[3px] bg-[#4C82FB]/20 text-[#4C82FB] font-semibold"
                                        if active_tf
                                        else "btn-tactile mono-num text-[11px] px-2 py-0.5 rounded-[3px] text-[#94A3B8] hover:text-[#F1F5F9]"
                                    )
                                    ui.button(
                                        d_lbl,
                                        on_click=lambda d=d_val: set_lookback(d),
                                        color=None,
                                    ).props("flat dense no-caps").classes(tf_cls)

                            with ui.row().classes("items-center gap-1"):
                                for m_key, m_lbl in [
                                    ("area", "Area"),
                                    ("candles", "Candles"),
                                ]:
                                    active_m = state["chart_mode"] == m_key
                                    m_cls = (
                                        "btn-tactile text-[11px] px-2 py-0.5 rounded-[3px] bg-[#1A2130] border border-[#2E3749] text-[#F1F5F9] font-medium"
                                        if active_m
                                        else "btn-tactile text-[11px] px-2 py-0.5 rounded-[3px] text-[#94A3B8] hover:text-[#F1F5F9]"
                                    )
                                    ui.button(
                                        m_lbl,
                                        on_click=lambda m=m_key: set_chart_mode(m),
                                        color=None,
                                    ).props("flat dense no-caps").classes(m_cls)
                                ui.element("span").classes(
                                    "w-[1px] h-3.5 bg-[#1F2633] mx-1 inline-block"
                                )
                                for ind_key, ind_lbl in [
                                    ("show_bb", "BB"),
                                    ("show_vwap", "VWAP"),
                                    ("show_rsi", "RSI"),
                                ]:
                                    active_i = state[ind_key]
                                    i_cls = (
                                        "btn-tactile mono-num text-[11px] px-2 py-0.5 rounded-[3px] bg-[#4C82FB]/20 text-[#4C82FB] font-semibold"
                                        if active_i
                                        else "btn-tactile mono-num text-[11px] px-2 py-0.5 rounded-[3px] text-[#94A3B8] hover:text-[#F1F5F9]"
                                    )
                                    ui.button(
                                        ind_lbl,
                                        on_click=lambda k=ind_key: toggle_indicator(k),
                                        color=None,
                                    ).props("flat dense no-caps").classes(i_cls)

                        # Compact inline telemetry strip (replaces 4 bulky rounded boxes)
                        og_ok = bool(meta.get("overfit_ok", True))
                        og_gap = float(meta.get("overfit_gap", 0.0))
                        with ui.row().classes(
                            "w-full items-center justify-between border-b border-[#1F2633] py-1 px-0.5 flex-wrap gap-3"
                        ):
                            with ui.row().classes("items-center gap-4 flex-wrap"):
                                for k_lbl, k_val, k_col in [
                                    (
                                        "OOF Brier / ECE",
                                        f"{meta.get('brier', 0.0):.4f} / {meta.get('ece', 0.0):.4f}",
                                        "text-[#F1F5F9]",
                                    ),
                                    (
                                        "Overfit Guard",
                                        f"{'PASS' if og_ok else 'FLAG'} ({og_gap:+.3f})",
                                        "text-[#10B981]" if og_ok else "text-[#F43F5E]",
                                    ),
                                    (
                                        "Platt A",
                                        f"{meta.get('slope_a', 0.0):.3f}",
                                        "text-[#4C82FB]",
                                    ),
                                    (
                                        "BT Net PnL / WR",
                                        f"${meta.get('bt_pnl', 0.0):+,.0f} ({meta.get('bt_wr', 0.0):.0f}%)",
                                        (
                                            "text-[#10B981]"
                                            if meta.get("bt_pnl", 0.0) >= 0
                                            else "text-[#F43F5E]"
                                        ),
                                    ),
                                ]:
                                    with ui.row().classes("items-center gap-1.5"):
                                        ui.label(k_lbl).classes(
                                            "text-[11px] text-[#94A3B8]"
                                        )
                                        ui.label(k_val).classes(
                                            f"mono-num text-[11px] font-semibold {k_col}"
                                        )

                            ui.label(
                                f"O ${meta.get('open', 0.0):,.2f} · "
                                f"H ${meta.get('high', 0.0):,.2f} · "
                                f"L ${meta.get('low', 0.0):,.2f} · "
                                f"V {meta.get('volume', 0.0):,.0f} · "
                                f"{meta.get('date', 'N/A')}"
                            ).classes("mono-num text-[10px] text-[#7E8CA0]")

                        e_opts = build_echart_price_options(
                            t,
                            lookback_days=state["lookback"],
                            chart_mode=state["chart_mode"],
                            show_bb=state["show_bb"],
                            show_rsi=state["show_rsi"],
                            show_vwap=state["show_vwap"],
                        )
                        ui.echart(e_opts).classes("w-full h-[455px]")

                        # Hyperliquid-style Interactive Bottom Drawer
                        def _set_drawer(tab_k: str) -> None:
                            state["drawer_tab"] = tab_k
                            render_center_chart()

                        with ui.column().classes(
                            "w-full pt-2 border-t border-[#1F2633] gap-2"
                        ):
                            with ui.row().classes(
                                "w-full items-center justify-between border-b border-[#1F2633]"
                            ):
                                with ui.row().classes("items-center gap-3"):
                                    for dr_k, dr_lbl in [
                                        ("edge", f"{t} Model Telemetry"),
                                        ("bench", "Expansion Benchmark (2022–2026)"),
                                        ("blotter", "Canary Blotter"),
                                    ]:
                                        is_dr = state.get("drawer_tab", "edge") == dr_k
                                        dr_cls = (
                                            "btn-tactile text-[11px] py-1 px-2 rounded-none border-b-2 border-[#4C82FB] text-[#F1F5F9] font-semibold"
                                            if is_dr
                                            else "btn-tactile text-[11px] py-1 px-2 rounded-none border-b-2 border-transparent text-[#94A3B8] hover:text-[#F1F5F9]"
                                        )
                                        ui.button(
                                            dr_lbl,
                                            on_click=lambda k=dr_k: _set_drawer(k),
                                            color=None,
                                        ).props("flat dense no-caps").classes(dr_cls)

                                champ = bench.get("canary_plus_winners", {})
                                ui.label(
                                    f"Bench Champion: +${champ.get('net_pnl', 0.0):,.0f} ({champ.get('total_return_pct', 0.0):+.1f}% · SR {champ.get('sharpe_ratio', 0.0):.2f})"
                                ).classes(
                                    "mono-num text-[10px] text-[#10B981] hidden md:block"
                                )

                            active_dr = state.get("drawer_tab", "edge")
                            if active_dr == "bench":
                                ui.echart(
                                    build_echart_benchmark_options(bench)
                                ).classes("w-full h-[145px]")
                            elif active_dr == "blotter":
                                b_rows = load_canary_trade_blotter()
                                if b_rows:
                                    ui.table(
                                        columns=[
                                            {
                                                "name": "timestamp",
                                                "label": "Time",
                                                "field": "timestamp",
                                                "align": "left",
                                            },
                                            {
                                                "name": "ticker",
                                                "label": "Ticker",
                                                "field": "ticker",
                                                "align": "left",
                                            },
                                            {
                                                "name": "action",
                                                "label": "Side",
                                                "field": "action",
                                                "align": "left",
                                            },
                                            {
                                                "name": "qty",
                                                "label": "Qty",
                                                "field": "qty",
                                            },
                                            {
                                                "name": "price",
                                                "label": "Price",
                                                "field": "price",
                                            },
                                        ],
                                        rows=b_rows[:6],
                                    ).props("dark flat dense").classes(
                                        "w-full bg-transparent"
                                    )
                                else:
                                    ui.label(
                                        "0 executed Canary trades yet · Bear Shield active (cash 100% preserved)"
                                    ).classes(
                                        "mono-num text-[11px] text-[#94A3B8] py-3"
                                    )
                            else:
                                with ui.element("div").classes(
                                    "w-full grid grid-cols-2 sm:grid-cols-4 gap-3 py-1"
                                ):
                                    for d_lbl, d_val, d_col in [
                                        (
                                            "Model SHA-256",
                                            str(meta.get("sha", "N/A")),
                                            "text-[#4C82FB]",
                                        ),
                                        (
                                            "Backtest Win Rate",
                                            f"{float(meta.get('bt_wr', 0.0)):.1f}%",
                                            "text-[#F1F5F9]",
                                        ),
                                        (
                                            "OOF ECE Calibration",
                                            f"{float(meta.get('ece', 0.0)):.4f}",
                                            "text-[#10B981]",
                                        ),
                                        (
                                            "Regime Position Cap",
                                            (
                                                "80% Bull"
                                                if regime.get("bull")
                                                else "30% Adaptive Bear"
                                            ),
                                            "text-[#F59E0B]",
                                        ),
                                    ]:
                                        with ui.row().classes(
                                            "items-center justify-between border-b border-[#1F2633] pb-1"
                                        ):
                                            ui.label(d_lbl).classes(
                                                "text-[11px] text-[#94A3B8]"
                                            )
                                            ui.label(d_val).classes(
                                                f"mono-num text-[11px] font-semibold {d_col}"
                                            )

            # === RIGHT RAIL (3 cols): UNIFIED INTELLIGENCE DOCK ===
            with ui.element("div").classes(
                "lg:col-span-3 flex flex-col px-4 py-4 gap-3"
            ):
                dock_buttons: Dict[str, Any] = {}
                dock_body = ui.column().classes("w-full gap-2 animate-enter")

                with ui.row().classes(
                    "w-full border-b border-[#1F2633] items-center justify-between flex-nowrap"
                ):
                    for d_key, d_lbl in [
                        ("desk", "Desk & Gates"),
                        ("alpha", "Alpha & XAI"),
                        ("news", "Catalysts"),
                    ]:
                        dbtn = ui.button(
                            d_lbl, on_click=lambda k=d_key: switch_dock(k), color=None
                        ).props("flat dense no-caps")
                        dock_buttons[d_key] = dbtn

                def switch_dock(tab_key: str) -> None:
                    state["dock_tab"] = tab_key
                    for k, b in dock_buttons.items():
                        if k == tab_key:
                            b.classes(
                                replace="btn-tactile flex-1 text-[11px] py-1.5 px-2 rounded-none border-b-2 border-[#4C82FB] text-[#F1F5F9] font-semibold whitespace-nowrap"
                            )
                        else:
                            b.classes(
                                replace="btn-tactile flex-1 text-[11px] py-1.5 px-2 rounded-none border-b-2 border-transparent text-[#94A3B8] hover:text-[#F1F5F9] whitespace-nowrap"
                            )
                    render_dock()

                async def sync_live_news() -> None:
                    t = state["ticker"]
                    await run.io_bound(fetch_live_news_sync, t)
                    render_dock()

                async def scan_live_signal() -> None:
                    t = state["ticker"]
                    sig = await run.io_bound(compute_live_ticker_signal, t)
                    state["signal_cache"][t] = sig
                    render_dock()

                async def load_fundamentals_async() -> None:
                    t = state["ticker"]
                    f_data = await run.io_bound(fetch_fundamentals_and_insider, t)
                    state["fund_cache"][t] = f_data
                    render_dock()

                async def refresh_alpaca_cache() -> None:
                    await sync_alpaca_global()

                def render_dock() -> None:
                    dock_body.clear()
                    t = state["ticker"]
                    m = row_by_ticker.get(t, {})
                    with dock_body:
                        if state["dock_tab"] == "desk":
                            snap_live = alpaca_cache.get("snap") or {}
                            is_live = bool(snap_live.get("connected"))
                            if is_live:
                                live_eq = float(snap_live.get("equity") or 0.0)
                                live_cash = float(snap_live.get("cash") or 0.0)
                                live_positions = snap_live.get("positions", []) or []
                                equity_str = f"${live_eq:,.2f}"
                                cash_str = f"${live_cash:,.2f}"
                                live_pos_val = max(0.0, live_eq - live_cash)
                                gross_exp = (
                                    (live_pos_val / live_eq * 100.0)
                                    if live_eq > 0
                                    else 0.0
                                )
                                net_pnl = sum(
                                    float(p.get("unrealized_pl", 0.0))
                                    for p in live_positions
                                )
                                pnl_lbl = "Unrealized P&L"
                                sec_totals: Dict[str, float] = {}
                                for p in live_positions:
                                    sym = str(p.get("symbol", "")).upper()
                                    sec = GICS_SECTOR_MAP.get(sym, "OTHER")
                                    sec_totals[sec] = sec_totals.get(sec, 0.0) + float(
                                        p.get("market_value", 0.0)
                                    )
                                sec_exp = (
                                    {
                                        k: round(v / live_eq * 100.0, 1)
                                        for k, v in sorted(
                                            sec_totals.items(),
                                            key=lambda kv: -kv[1],
                                        )
                                    }
                                    if live_eq > 0
                                    else {}
                                )
                                ledger_hdr = "ALPACA PAPER ([REDACTED_ALPACA_ACCOUNT_ID]) · LIVE"
                            else:
                                equity_str = "Syncing…" if snap_live == {} else "N/A"
                                cash_str = "Syncing…" if snap_live == {} else "N/A"
                                gross_exp = float(
                                    telemetry.get("gross_exposure_pct") or 0.0
                                )
                                net_pnl = float(telemetry.get("net_pnl") or 0.0)
                                pnl_lbl = "Net P&L"
                                sec_exp = telemetry.get("sector_exposures", {})
                                ledger_hdr = "ALPACA PAPER ([REDACTED_ALPACA_ACCOUNT_ID]) · SYNCING"
                            max_dd = float(telemetry.get("max_drawdown_pct") or 0.0)
                            gates = telemetry.get("graduation_gates", {})

                            ui.label(ledger_hdr).classes(
                                "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8] pt-1"
                            )
                            for lbl, val, col in [
                                ("Total Equity", equity_str, "text-[#F1F5F9]"),
                                (
                                    pnl_lbl,
                                    _fmt_usd_signed(net_pnl),
                                    (
                                        "text-[#10B981]"
                                        if net_pnl >= 0
                                        else "text-[#F43F5E]"
                                    ),
                                ),
                                ("Cash Reserve", cash_str, "text-[#4C82FB]"),
                                (
                                    "Gross / Max DD",
                                    f"{gross_exp:.1f}% / {max_dd:.1f}%",
                                    "text-[#F59E0B]",
                                ),
                            ]:
                                with ui.row().classes(
                                    "w-full items-center justify-between py-2 ruled-row"
                                ):
                                    ui.label(lbl).classes("text-xs text-[#94A3B8]")
                                    ui.label(val).classes(
                                        f"mono-num text-xs font-semibold {col}"
                                    )

                            # GICS Sector Exposure Bar
                            ui.label("GICS SECTOR CAP (30% MAX · 20% CHIP)").classes(
                                "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8] pt-2"
                            )
                            if not sec_exp:
                                ui.label("0.0% deployed (All sectors clear)").classes(
                                    "mono-num text-[11px] text-[#94A3B8] py-1"
                                )
                            else:
                                for sec_name, pct in sec_exp.items():
                                    w_pct = min(100, int((float(pct) / 50.0) * 100))
                                    with ui.column().classes("w-full gap-0.5 py-1"):
                                        with ui.row().classes("w-full justify-between"):
                                            ui.label(sec_name).classes(
                                                "mono-num text-[10px] text-[#94A3B8]"
                                            )
                                            ui.label(f"{float(pct):.1f}%").classes(
                                                "mono-num text-[10px] text-[#F1F5F9]"
                                            )
                                        with ui.element("div").classes(
                                            "w-full h-1 rounded-full bg-white/[0.06] overflow-hidden"
                                        ):
                                            ui.element("div").classes(
                                                "h-full bg-[#4C82FB] rounded-full"
                                            ).style(f"width: {w_pct}%")

                            ui.label("120-DAY GRADUATION GATES").classes(
                                "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8] pt-2"
                            )
                            for g_lbl, g_ok in [
                                ("Net P&L > $0", gates.get("net_pnl_positive", False)),
                                (
                                    "Max DD < 13.8%",
                                    gates.get("drawdown_controlled", True),
                                ),
                                (
                                    "Profit Factor >= 1.25",
                                    gates.get("profit_factor_ok", False),
                                ),
                                ("PSR(>0) >= 0.90", gates.get("psr_ok", False)),
                            ]:
                                with ui.row().classes(
                                    "w-full items-center justify-between py-1.5 ruled-row"
                                ):
                                    ui.label(g_lbl).classes("text-xs text-[#94A3B8]")
                                    ui.label("PASS" if g_ok else "WAIT").classes(
                                        "mono-num text-[10px] px-1.5 py-0.5 rounded-[3px] "
                                        + (
                                            "bg-[#10B981]/15 text-[#10B981]"
                                            if g_ok
                                            else "bg-[#F59E0B]/15 text-[#F59E0B]"
                                        )
                                    )

                            snap = alpaca_cache["snap"]
                            with ui.row().classes(
                                "w-full items-center justify-between pt-3"
                            ):
                                ui.label("ALPACA PAPER ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                                    "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8]"
                                )
                                is_conn = bool(snap and snap.get("connected"))
                                ui.label(
                                    "LIVE"
                                    if is_conn
                                    else ("SYNCING" if snap is None else "OFFLINE")
                                ).classes(
                                    "mono-num text-[10px] font-semibold "
                                    + (
                                        "text-[#10B981]"
                                        if is_conn
                                        else "text-[#F59E0B]"
                                    )
                                )
                            if is_conn:
                                ui.label(
                                    f"Eq ${snap['equity']:,.2f}  ·  Cash ${snap['cash']:,.2f}"
                                ).classes("mono-num text-xs text-[#F1F5F9] py-1")
                                for p in snap.get("positions", [])[:4]:
                                    upl = float(p.get("unrealized_pl", 0.0))
                                    ucls = (
                                        "text-[#10B981]"
                                        if upl >= 0
                                        else "text-[#F43F5E]"
                                    )
                                    with ui.row().classes(
                                        "w-full items-center justify-between py-1.5 ruled-row"
                                    ):
                                        ui.label(
                                            f"{p.get('symbol')} · {p.get('qty')} sh"
                                        ).classes(
                                            "mono-num text-xs font-medium text-[#F1F5F9]"
                                        )
                                        ui.label(
                                            f"${float(p.get('market_value', 0.0)):,.2f} ({upl:+.2f})"
                                        ).classes(f"mono-num text-xs {ucls}")

                        elif state["dock_tab"] == "alpha":
                            bt_pnl = float(m.get("bt_pnl", 0.0))
                            pnl_col = (
                                "text-[#10B981]" if bt_pnl >= 0 else "text-[#F43F5E]"
                            )
                            with ui.row().classes(
                                "w-full items-center justify-between pt-1"
                            ):
                                ui.label(f"ALPHA & COMMITTEE — {t}").classes(
                                    "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8]"
                                )
                                with ui.row().classes("items-center gap-1"):
                                    ui.button(
                                        "Fundamentals", on_click=load_fundamentals_async
                                    ).props("flat dense no-caps").classes(
                                        "btn-tactile text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[#4C82FB]/15 text-[#4C82FB]"
                                    )
                                    ui.button(
                                        "Scan Signal", on_click=scan_live_signal
                                    ).props("flat dense no-caps").classes(
                                        "btn-tactile text-[10px] px-2 py-0.5 rounded-[3px] bg-[#10B981]/15 text-[#10B981]"
                                    )

                            fund = state["fund_cache"].get(t)
                            if fund:
                                if not fund.get("available"):
                                    ui.label(fund.get("reason", "")).classes(
                                        "mono-num text-[10px] text-[#94A3B8]"
                                    )
                                else:
                                    p_score = fund.get("piotroski", {}).get(
                                        "f_score", "N/A"
                                    )
                                    z_score = fund.get("altman", {}).get(
                                        "z_score", "N/A"
                                    )
                                    dcf_val = fund.get("dcf", {}).get(
                                        "intrinsic_value", None
                                    )
                                    m_score = fund.get("beneish", {}).get(
                                        "m_score", "N/A"
                                    )
                                    ins_score = fund.get("insider", {}).get(
                                        "conviction_score", "N/A"
                                    )
                                    ui.label("FUNDAMENTALS & INSIDER RADAR").classes(
                                        "mono-num text-[10px] font-semibold tracking-wider text-[#4C82FB] pt-1"
                                    )
                                    for f_lbl, f_val in [
                                        (
                                            "Piotroski F / Altman Z",
                                            f"{p_score} / {z_score}",
                                        ),
                                        (
                                            "DCF Intrinsic Value",
                                            (
                                                f"${float(dcf_val):,.2f}"
                                                if dcf_val
                                                else "N/A"
                                            ),
                                        ),
                                        (
                                            "Beneish M / Form 4 Insider",
                                            f"{m_score} / {ins_score}",
                                        ),
                                    ]:
                                        with ui.row().classes(
                                            "w-full items-center justify-between py-1 ruled-row"
                                        ):
                                            ui.label(f_lbl).classes(
                                                "text-[11px] text-[#94A3B8]"
                                            )
                                            ui.label(str(f_val)).classes(
                                                "mono-num text-[11px] text-[#F1F5F9]"
                                            )

                            sig = state["signal_cache"].get(t)
                            if sig and sig.get("available"):
                                dec = sig["decision"]
                                dec_cls = (
                                    "bg-[#10B981]/15 text-[#10B981]"
                                    if dec == "ADMITTED"
                                    else "bg-[#F59E0B]/15 text-[#F59E0B]"
                                )
                                with ui.row().classes(
                                    "w-full items-center justify-between py-2 ruled-row"
                                ):
                                    ui.label("Live Verdict").classes(
                                        "text-xs text-[#94A3B8]"
                                    )
                                    ui.label(dec).classes(
                                        f"mono-num text-[10px] px-1.5 py-0.5 rounded-[3px] {dec_cls}"
                                    )
                                for s_lbl, s_val in [
                                    (
                                        "Platt P(up) / Eff",
                                        f"{sig['p_up']:.3f} / {sig['p_eff']:.3f}",
                                    ),
                                    (
                                        "E[R] vs 2.5x Hurdle",
                                        f"{sig['expected_return_bps']:.1f} vs {sig['hurdle_bps']:.1f} bps",
                                    ),
                                    (
                                        "VPIN / VWAP Dist",
                                        f"{sig['microstructure']['vpin_proxy']:.2f} / {sig['microstructure']['vwap_dist_pct']:+.2f}%",
                                    ),
                                ]:
                                    with ui.row().classes(
                                        "w-full items-center justify-between py-1.5 ruled-row"
                                    ):
                                        ui.label(s_lbl).classes(
                                            "text-xs text-[#94A3B8]"
                                        )
                                        ui.label(s_val).classes(
                                            "mono-num text-xs text-[#F1F5F9]"
                                        )

                                ui.label("Committee Conviction Radar").classes(
                                    "text-xs font-semibold text-[#F1F5F9] pt-2"
                                )
                                ui.echart(
                                    build_echart_agent_radar_options(
                                        sig.get("votes", {}), sig["p_up"]
                                    )
                                ).classes("w-full h-[210px]")

                                ui.label("TOP XAI FEATURE DRIVERS (GAIN)").classes(
                                    "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8] pt-2"
                                )
                                for feat, pct in sig.get("top_xai", []):
                                    with ui.column().classes("w-full gap-0.5 py-1"):
                                        with ui.row().classes("w-full justify-between"):
                                            ui.label(feat).classes(
                                                "mono-num text-[10px] text-[#F1F5F9]"
                                            )
                                            ui.label(f"{pct:.1f}%").classes(
                                                "mono-num text-[10px] text-[#10B981]"
                                            )
                                        with ui.element("div").classes(
                                            "w-full h-1 rounded-full bg-white/[0.06] overflow-hidden"
                                        ):
                                            ui.element("div").classes(
                                                "h-full bg-[#10B981] rounded-full"
                                            ).style(f"width: {min(100, pct * 3)}%")

                            overfit_ok = bool(m.get("overfit_ok", True))
                            overfit_gap = float(m.get("overfit_gap", 0.0))
                            og_col = (
                                "text-[#10B981]" if overfit_ok else "text-[#F43F5E]"
                            )
                            og_txt = (
                                f"PASS (gap {overfit_gap:+.4f})"
                                if overfit_ok
                                else f"FLAGGED (gap {overfit_gap:+.4f})"
                            )
                            for lbl, val, col in [
                                (
                                    "Overfit Guard",
                                    og_txt,
                                    og_col,
                                ),
                                (
                                    "Trained Through",
                                    str(m.get("train_end", "N/A")),
                                    "text-[#F1F5F9]",
                                ),
                                (
                                    "OOF Brier Score",
                                    f"{m.get('brier', 0.0):.4f}",
                                    "text-[#F1F5F9]",
                                ),
                                (
                                    "Calibration ECE",
                                    f"{m.get('ece', 0.0):.4f}",
                                    "text-[#4C82FB]",
                                ),
                                (
                                    "Platt Slope A",
                                    f"{m.get('slope_a', 0.0):.2f}",
                                    "text-[#F1F5F9]",
                                ),
                                ("Backtest Net P&L", f"${bt_pnl:+,.2f}", pnl_col),
                                (
                                    "Win Rate / Trades",
                                    f"{m.get('bt_wr', 0.0):.1f}% / {m.get('bt_trades', 0)}",
                                    "text-[#F1F5F9]",
                                ),
                            ]:
                                with ui.row().classes(
                                    "w-full items-center justify-between py-2 ruled-row"
                                ):
                                    ui.label(lbl).classes("text-xs text-[#94A3B8]")
                                    ui.label(val).classes(
                                        f"mono-num text-xs font-semibold {col}"
                                    )

                        else:
                            items = load_cached_news(t)
                            with ui.row().classes(
                                "w-full items-center justify-between pt-1"
                            ):
                                ui.label(f"CATALYSTS — {t}").classes(
                                    "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8]"
                                )
                                ui.button("Sync Live", on_click=sync_live_news).props(
                                    "flat dense no-caps"
                                ).classes(
                                    "btn-tactile text-[11px] px-2 py-0.5 rounded-[3px] bg-[#4C82FB]/15 text-[#4C82FB]"
                                )
                            if not items:
                                ui.label("No headlines yet — click Sync Live.").classes(
                                    "text-xs text-[#94A3B8] py-3"
                                )
                            for it in items[:7]:
                                with ui.column().classes(
                                    "w-full gap-0.5 py-2 ruled-row"
                                ):
                                    ui.label(str(it.get("title", ""))).classes(
                                        "text-xs leading-snug text-[#F1F5F9]"
                                    )
                                    pub = str(it.get("publishedAt", ""))[:10]
                                    meta_str = (
                                        f"{it.get('source', '')} · {pub}"
                                        if pub
                                        else str(it.get("source", ""))
                                    )
                                    ui.label(meta_str).classes(
                                        "mono-num text-[10px] text-[#94A3B8]"
                                    )

                def select_ticker(t: str) -> None:
                    state["ticker"] = t
                    populate_watchlist()
                    render_center_chart()
                    render_dock()

                dock_refresh_cb["fn"] = lambda: (
                    render_dock() if state["dock_tab"] == "desk" else None
                )
                populate_watchlist()
                render_center_chart()
                switch_dock("desk")

    def _render_models_view() -> None:
        certified_cnt = sum(1 for r in watchlist_rows if r.get("overfit_ok", True))
        n_eq = sum(1 for r in watchlist_rows if r.get("sector") != "CRYPTO")
        n_cr = len(watchlist_rows) - n_eq
        with ui.column().classes("w-full flex flex-col gap-0 animate-enter"):
            with ui.row().classes(
                "w-full items-center justify-between border-b border-[#1F2633] bg-[#0F131B] px-5 py-2 flex-wrap gap-2"
            ):
                with ui.row().classes("items-center gap-2.5 flex-wrap"):
                    ui.label(
                        f"Certified Production Universe ({len(watchlist_rows)} Models · {n_eq} Equities + {n_cr} Crypto)"
                    ).classes("text-xs font-semibold text-[#F1F5F9]")
                    _status_badge(
                        f"{certified_cnt}/{len(watchlist_rows)} GUARD PASS",
                        "live" if certified_cnt == len(watchlist_rows) else "stale",
                    )
                ui.label("Click any row to open chart & live committee").classes(
                    "mono-num text-[11px] text-[#9BA8BC]"
                )

            # Finviz-style Interactive Treemap (7-stop heatmap) + Top Gainers / Losers
            sector_groups: Dict[str, List[Dict[str, Any]]] = {}
            sector_pcts: Dict[str, List[float]] = {}
            for r in watchlist_rows:
                sec = str(r.get("sector", "OTHER"))
                pct1d = float(r.get("pct_1d", 0.0))
                sector_pcts.setdefault(sec, []).append(pct1d)
                pnl_abs = max(1200.0, abs(float(r.get("bt_pnl", 0.0))))
                if pct1d >= 3.0:
                    tile_col = "#15803D"
                elif pct1d >= 1.5:
                    tile_col = "#166534"
                elif pct1d >= 0.25:
                    tile_col = "#14532D"
                elif pct1d > -0.25:
                    tile_col = "#2E3749"
                elif pct1d > -1.5:
                    tile_col = "#7F1D1D"
                elif pct1d > -3.0:
                    tile_col = "#991B1B"
                else:
                    tile_col = "#B91C1C"
                sector_groups.setdefault(sec, []).append(
                    {
                        "name": f"{r['ticker']}\n{pct1d:+.2f}%",
                        "value": round(pnl_abs, 2),
                        "itemStyle": {
                            "color": tile_col,
                            "borderColor": "#090B10",
                            "borderWidth": 1,
                        },
                    }
                )
            treemap_data = [
                {"name": sec, "children": items}
                for sec, items in sorted(sector_groups.items())
            ]
            sorted_by_1d = sorted(
                watchlist_rows,
                key=lambda x: float(x.get("pct_1d", 0.0)),
                reverse=True,
            )
            top_gainers = sorted_by_1d[:5]
            top_losers = list(reversed(sorted_by_1d[-5:]))

            with ui.element("div").classes(
                "w-full grid grid-cols-1 lg:grid-cols-12 border-b border-[#1F2633]"
            ):
                with ui.column().classes(
                    "lg:col-span-8 bg-[#090B10] border-b lg:border-b-0 lg:border-r border-[#1F2633] p-3 gap-1"
                ):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Universe 1D% Market Map (GICS Sectors)").classes(
                            "text-xs font-semibold text-[#F1F5F9]"
                        )
                        with ui.row().classes("items-center gap-1.5"):
                            for _leg_lbl, _leg_col in [
                                ("-3%", "#B91C1C"),
                                ("-1.5%", "#991B1B"),
                                ("0%", "#2E3749"),
                                ("+1.5%", "#166534"),
                                ("+3%+", "#15803D"),
                            ]:
                                ui.element("span").classes(
                                    "w-2.5 h-2.5 rounded-sm inline-block"
                                ).style(f"background:{_leg_col}")
                                ui.label(_leg_lbl).classes(
                                    "mono-num text-[9px] text-[#94A3B8]"
                                )
                    ui.echart(
                        {
                            "backgroundColor": "transparent",
                            "tooltip": {
                                "backgroundColor": "#0F131B",
                                "borderColor": "#2E3749",
                                "textStyle": {"color": "#F1F5F9", "fontSize": 11},
                            },
                            "series": [
                                {
                                    "type": "treemap",
                                    "left": 2,
                                    "right": 2,
                                    "top": 4,
                                    "bottom": 2,
                                    "roam": False,
                                    "nodeClick": False,
                                    "breadcrumb": {"show": False},
                                    "label": {
                                        "show": True,
                                        "color": "#FFFFFF",
                                        "fontSize": 10,
                                        "fontFamily": "JetBrains Mono",
                                        "textShadowBlur": 2,
                                        "textShadowColor": "#000000",
                                    },
                                    "upperLabel": {
                                        "show": True,
                                        "height": 18,
                                        "color": "#F1F5F9",
                                        "backgroundColor": "#090B10",
                                        "fontSize": 10,
                                        "fontWeight": "bold",
                                    },
                                    "levels": [
                                        {
                                            "itemStyle": {
                                                "borderColor": "#090B10",
                                                "borderWidth": 2,
                                                "gapWidth": 2,
                                            }
                                        }
                                    ],
                                    "data": treemap_data,
                                }
                            ],
                        }
                    ).classes("w-full h-[260px]")

                with ui.column().classes("lg:col-span-4 bg-[#090B10] p-3 gap-2"):
                    ui.label("Top Gainers").classes(
                        "text-[11px] font-semibold uppercase tracking-wider text-[#10B981]"
                    )
                    for g in top_gainers:
                        gt = g["ticker"]
                        with (
                            ui.row()
                            .classes(
                                "w-full items-center justify-between py-0.5 px-1.5 rounded hover:bg-[#1A2130] cursor-pointer ruled-row"
                            )
                            .on(
                                "click",
                                lambda _, tk=gt: (
                                    state.__setitem__("ticker", tk),
                                    switch_view("terminal"),
                                ),
                            )
                        ):
                            ui.label(gt).classes(
                                "mono-num text-[11px] font-semibold text-[#F1F5F9]"
                            )
                            ui.label(f"${float(g['close']):,.2f}").classes(
                                "mono-num text-[11px] text-[#94A3B8]"
                            )
                            ui.label(f"{float(g['pct_1d']):+.2f}%").classes(
                                "mono-num text-[11px] font-semibold text-[#10B981]"
                            )
                    ui.label("Top Losers").classes(
                        "text-[11px] font-semibold uppercase tracking-wider text-[#F43F5E] pt-1"
                    )
                    for l_row in top_losers:
                        lt = l_row["ticker"]
                        with (
                            ui.row()
                            .classes(
                                "w-full items-center justify-between py-0.5 px-1.5 rounded hover:bg-[#1A2130] cursor-pointer ruled-row"
                            )
                            .on(
                                "click",
                                lambda _, tk=lt: (
                                    state.__setitem__("ticker", tk),
                                    switch_view("terminal"),
                                ),
                            )
                        ):
                            ui.label(lt).classes(
                                "mono-num text-[11px] font-semibold text-[#F1F5F9]"
                            )
                            ui.label(f"${float(l_row['close']):,.2f}").classes(
                                "mono-num text-[11px] text-[#94A3B8]"
                            )
                            ui.label(f"{float(l_row['pct_1d']):+.2f}%").classes(
                                "mono-num text-[11px] font-semibold text-[#F43F5E]"
                            )

            # Institutional Sector 1D% Performance Bar + Brier vs BT Return Scatter
            sector_counts: Dict[str, int] = {}
            scatter_pts: List[Dict[str, Any]] = []
            for r in watchlist_rows:
                sec = str(r.get("sector", "OTHER"))
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
                pnl = round(float(r.get("bt_pnl", 0.0)), 2)
                scatter_pts.append(
                    {
                        "name": r["ticker"],
                        "value": [round(float(r.get("brier", 0.25)), 4), pnl],
                        "itemStyle": {
                            "color": "#10B981" if pnl >= 0 else "#F43F5E",
                            "borderColor": "#090B10",
                            "borderWidth": 1,
                        },
                    }
                )
            sector_perf = sorted(
                [
                    (
                        sec,
                        round(sum(vals) / max(1, len(vals)), 2),
                        len(vals),
                    )
                    for sec, vals in sector_pcts.items()
                ],
                key=lambda x: x[1],
            )

            with ui.element("div").classes(
                "w-full grid grid-cols-1 lg:grid-cols-12 border-b border-[#1F2633]"
            ):
                with ui.column().classes(
                    "lg:col-span-5 bg-[#090B10] border-b lg:border-b-0 lg:border-r border-[#1F2633] p-3 gap-1"
                ):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("GICS Sector 1D% Breadth").classes(
                            "text-xs font-semibold text-[#F1F5F9]"
                        )
                        ui.label("Avg 1D% · (Model Count)").classes(
                            "mono-num text-[10px] text-[#94A3B8]"
                        )
                    ui.echart(
                        {
                            "backgroundColor": "transparent",
                            "tooltip": {
                                "trigger": "axis",
                                "axisPointer": {"type": "shadow"},
                                "backgroundColor": "#0F131B",
                                "borderColor": "#2E3749",
                                "textStyle": {"color": "#F1F5F9", "fontSize": 11},
                            },
                            "grid": {"left": 105, "right": 38, "top": 8, "bottom": 18},
                            "xAxis": {
                                "type": "value",
                                "splitLine": {
                                    "lineStyle": {"color": "rgba(255,255,255,0.04)"}
                                },
                                "axisLabel": {
                                    "color": "#94A3B8",
                                    "fontSize": 9,
                                    "formatter": "{value}%",
                                },
                            },
                            "yAxis": {
                                "type": "category",
                                "data": [
                                    f"{sec} ({cnt})" for sec, _, cnt in sector_perf
                                ],
                                "axisLine": {"lineStyle": {"color": "#2E3749"}},
                                "axisLabel": {
                                    "color": "#F1F5F9",
                                    "fontSize": 10,
                                    "fontFamily": "JetBrains Mono",
                                },
                            },
                            "series": [
                                {
                                    "type": "bar",
                                    "barWidth": 11,
                                    "label": {
                                        "show": True,
                                        "position": "right",
                                        "color": "#F1F5F9",
                                        "fontSize": 9,
                                        "fontFamily": "JetBrains Mono",
                                        "formatter": "{c}%",
                                    },
                                    "data": [
                                        {
                                            "value": avg_p,
                                            "itemStyle": {
                                                "color": (
                                                    "#10B981"
                                                    if avg_p >= 0
                                                    else "#F43F5E"
                                                ),
                                                "borderRadius": 2,
                                            },
                                        }
                                        for _, avg_p, _ in sector_perf
                                    ],
                                }
                            ],
                        }
                    ).classes("w-full h-[220px]")

                with ui.column().classes("lg:col-span-7 bg-[#090B10] p-3 gap-1"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("OOF Brier Score vs. Backtest Net P&L ($)").classes(
                            "text-xs font-semibold text-[#F1F5F9]"
                        )
                        ui.label("Dashed = $0 Break-Even").classes(
                            "mono-num text-[10px] text-[#94A3B8]"
                        )
                    ui.echart(
                        {
                            "backgroundColor": "transparent",
                            "tooltip": {
                                "trigger": "item",
                                "backgroundColor": "#0F131B",
                                "borderColor": "#2E3749",
                                "textStyle": {
                                    "color": "#F1F5F9",
                                    "fontSize": 11,
                                    "fontFamily": "JetBrains Mono",
                                },
                            },
                            "grid": {"left": 56, "right": 20, "top": 14, "bottom": 26},
                            "xAxis": {
                                "type": "value",
                                "scale": True,
                                "splitLine": {
                                    "lineStyle": {"color": "rgba(255,255,255,0.04)"}
                                },
                                "axisLabel": {"color": "#94A3B8", "fontSize": 10},
                            },
                            "yAxis": {
                                "type": "value",
                                "splitLine": {
                                    "lineStyle": {"color": "rgba(255,255,255,0.04)"}
                                },
                                "axisLabel": {
                                    "color": "#94A3B8",
                                    "fontSize": 10,
                                    "formatter": "${value}",
                                },
                            },
                            "series": [
                                {
                                    "type": "scatter",
                                    "symbolSize": 9,
                                    "markLine": {
                                        "silent": True,
                                        "symbol": "none",
                                        "label": {
                                            "show": True,
                                            "position": "insideStartTop",
                                            "formatter": "$0 Break-Even",
                                            "color": "#94A3B8",
                                            "fontSize": 10,
                                        },
                                        "lineStyle": {
                                            "color": "#94A3B8",
                                            "type": [4, 4],
                                            "width": 1.5,
                                        },
                                        "data": [{"yAxis": 0}],
                                    },
                                    "data": scatter_pts,
                                }
                            ],
                        }
                    ).classes("w-full h-[220px]")

            u_filter_state: Dict[str, str] = {"guard": "ALL", "q": ""}

            # Filter bar placed ABOVE table (fixes bug where it appeared below pagination)
            with ui.row().classes(
                "w-full items-center justify-between gap-3 px-4 py-2.5 bg-[#10141D] border-b border-white/[0.06] flex-wrap"
            ):
                u_btns: Dict[str, Any] = {}

                def _set_guard(g_val: str) -> None:
                    u_filter_state["guard"] = g_val
                    for gk, gb in u_btns.items():
                        gb.classes(
                            replace=(
                                "btn-tactile mono-num text-[10px] px-2.5 py-1 rounded-full border border-[#4C82FB]/50 bg-[#4C82FB]/15 text-[#F8FAFC]"
                                if gk == g_val
                                else "btn-tactile mono-num text-[10px] px-2.5 py-1 rounded-full border border-white/[0.08] text-[#9BA8BC] hover:text-[#F8FAFC]"
                            )
                        )
                    _render_universe_table()

                with ui.row().classes("items-center gap-1.5"):
                    ui.label("Overfit Guard:").classes("text-[11px] text-[#9BA8BC]")
                    for gk, glbl in [
                        ("ALL", f"ALL ({len(watchlist_rows)})"),
                        ("PASS", f"PASS ({certified_cnt})"),
                        ("FLAG", f"FLAG ({len(watchlist_rows) - certified_cnt})"),
                    ]:
                        u_btns[gk] = ui.button(
                            glbl, on_click=lambda _, v=gk: _set_guard(v), color=None
                        ).props("flat dense no-caps")
                u_search = (
                    ui.input(placeholder="Filter ticker or sector…")
                    .props(
                        'dark dense outlined clearable aria-label="Filter universe models"'
                    )
                    .classes("w-56 mono-num text-xs")
                )
                u_search.on_value_change(
                    lambda e: (
                        u_filter_state.__setitem__("q", str(e.value or "")),
                        _render_universe_table(),
                    )
                )

            u_table_box = ui.column().classes("w-full gap-0")

            def _render_universe_table() -> None:
                u_table_box.clear()
                gq = u_filter_state["q"].strip().upper()
                gf = u_filter_state["guard"]
                filtered = [
                    r
                    for r in watchlist_rows
                    if (
                        gf == "ALL"
                        or (gf == "PASS" and r.get("overfit_ok", True))
                        or (gf == "FLAG" and not r.get("overfit_ok", True))
                    )
                    and (
                        not gq
                        or gq in r["ticker"].upper()
                        or gq in str(r.get("sector", "")).upper()
                    )
                ]
                table_rows = [
                    {
                        "ticker": r["ticker"],
                        "sector": r["sector"],
                        "close": f"${float(r['close']):,.2f}",
                        "pct_1d": f"{float(r['pct_1d']):+.2f}%",
                        "brier": f"{float(r['brier']):.4f}",
                        "ece": f"{float(r['ece']):.4f}",
                        "slope_a": f"{float(r.get('slope_a', 0.0)):.4f}",
                        "overfit_gap": f"{float(r.get('overfit_gap', 0.0)):+.4f}",
                        "guard": "PASS" if r.get("overfit_ok", True) else "FLAG",
                        "train_end": str(r.get("train_end", "N/A")),
                        "bt_pnl": _fmt_usd_signed(float(r["bt_pnl"])),
                        "sha": r["sha"],
                    }
                    for r in filtered
                ]
                with u_table_box:
                    tbl = (
                        ui.table(
                            columns=[
                                {
                                    "name": "ticker",
                                    "label": "Ticker",
                                    "field": "ticker",
                                    "sortable": True,
                                    "align": "left",
                                },
                                {
                                    "name": "sector",
                                    "label": "Sector",
                                    "field": "sector",
                                    "sortable": True,
                                    "align": "left",
                                },
                                {
                                    "name": "close",
                                    "label": "Close",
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
                                    "label": "Platt Slope",
                                    "field": "slope_a",
                                    "sortable": True,
                                },
                                {
                                    "name": "overfit_gap",
                                    "label": "Overfit Gap",
                                    "field": "overfit_gap",
                                    "sortable": True,
                                },
                                {
                                    "name": "guard",
                                    "label": "Guard",
                                    "field": "guard",
                                    "sortable": True,
                                },
                                {
                                    "name": "train_end",
                                    "label": "Trained",
                                    "field": "train_end",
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
                            rows=table_rows,
                            pagination=15,
                        )
                        .props("dark flat bordered dense")
                        .classes("w-full bg-[#10141D]")
                    )
                    tbl.add_slot(
                        "body-cell-pct_1d",
                        "<q-td :props=\"props\"><span :class=\"String(props.value).startsWith('-') ? 'text-[#FB7185]' : 'text-[#34D399]'\">{{ props.value }}</span></q-td>",
                    )
                    tbl.add_slot(
                        "body-cell-bt_pnl",
                        "<q-td :props=\"props\"><span :class=\"String(props.value).startsWith('-') ? 'text-[#FB7185]' : 'text-[#34D399]'\">{{ props.value }}</span></q-td>",
                    )
                    tbl.add_slot(
                        "body-cell-guard",
                        "<q-td :props=\"props\"><span :class=\"props.value === 'PASS' ? 'px-1.5 py-0.5 rounded bg-[#10B981]/12 text-[#34D399] text-[10px]' : 'px-1.5 py-0.5 rounded bg-[#F59E0B]/15 text-[#FBBF24] text-[10px]'\">{{ props.value }}</span></q-td>",
                    )

                    def _on_tbl_click(e: Any) -> None:
                        args = e.args or []
                        if len(args) >= 2 and isinstance(args[1], dict):
                            tk = args[1].get("ticker")
                            if tk:
                                state["ticker"] = tk
                                switch_view("terminal")

                    tbl.on("rowClick", _on_tbl_click)

            _set_guard("ALL")

    def _render_broker_view() -> None:
        with ui.column().classes("w-full flex flex-col gap-0 animate-enter"):
            crypto_snap = load_crypto_pilot_snapshot()
            blotter = load_canary_trade_blotter()
            scan_box_holder: Dict[str, Any] = {"el": None}

            snap_live = alpaca_cache.get("snap") or {}
            is_live = bool(snap_live.get("connected"))
            brk_eq = float(snap_live.get("equity") or 0.0) if is_live else None
            brk_cash = float(snap_live.get("cash") or 0.0) if is_live else None
            brk_hold = max(0.0, (brk_eq or 0.0) - (brk_cash or 0.0)) if is_live else 0.0
            brk_eq_lbl = (
                f"${brk_eq:,.2f}"
                if brk_eq is not None
                else ("Syncing…" if snap_live == {} else "N/A")
            )
            brk_cash_lbl = (
                f"${brk_cash:,.2f}"
                if brk_cash is not None
                else ("Syncing…" if snap_live == {} else "N/A")
            )
            with ui.row().classes(
                "w-full items-center justify-between border-b border-[#1F2633] bg-[#0F131B] px-5 py-2 flex-wrap gap-3"
            ):
                with ui.row().classes("items-center gap-5 flex-wrap"):
                    _status_badge(
                        (
                            "LIVE"
                            if is_live
                            else (
                                "SYNCING"
                                if alpaca_cache.get("snap") is None
                                else "DATA_UNAVAILABLE"
                            )
                        ),
                        (
                            "live"
                            if is_live
                            else (
                                "info" if alpaca_cache.get("snap") is None else "error"
                            )
                        ),
                    )
                    for k_lbl, k_val, k_col in [
                        ("Alpaca Equity", brk_eq_lbl, "text-[#F1F5F9]"),
                        ("Alpaca Cash", brk_cash_lbl, "text-[#60A5FA]"),
                        (
                            "Open Positions",
                            (
                                str(len(snap_live.get("positions", [])))
                                if is_live
                                else "—"
                            ),
                            "text-[#34D399]",
                        ),
                    ]:
                        with ui.row().classes("items-center gap-1.5"):
                            ui.label(k_lbl).classes("text-[11px] text-[#9BA8BC]")
                            ui.label(k_val).classes(
                                f"mono-num text-[11px] font-semibold {k_col}"
                            )
                    with ui.row().classes("items-center gap-1.5"):
                        ui.label("Crypto Pilot").classes("text-[11px] text-[#9BA8BC]")
                        ui.label(
                            f"${float(crypto_snap.get('data', {}).get('cash', 25000.0)):,.2f}"
                        ).classes("mono-num text-[11px] font-semibold text-[#F1F5F9]")
                        _status_badge("PARKED", "neutral")
                    if _is_legacy_canary_stale(telemetry):
                        with ui.row().classes("items-center gap-1.5"):
                            _status_badge("CANARY v4.1 · STALE_LEGACY", "stale")
                ui.label("Alpaca Paper [REDACTED_ALPACA_ACCOUNT_ID] · 24/5 + 24/7 Crypto").classes(
                    "mono-num text-[10px] text-[#7E8CA0] hidden md:block"
                )

            with ui.element("div").classes(
                "w-full grid grid-cols-1 lg:grid-cols-12 border-b border-[#1F2633]"
            ):
                with ui.column().classes(
                    "lg:col-span-8 bg-[#090B10] border-b lg:border-b-0 lg:border-r border-[#1F2633] p-4 gap-2"
                ):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(
                            "Alpaca Live Equity Curve"
                            if is_live
                            else "Canary v4.1 Equity Baseline (Local Snapshot)"
                        ).classes("text-xs font-semibold text-[#F1F5F9]")
                        _status_badge(
                            "LIVE" if is_live else "STALE_LEGACY",
                            "live" if is_live else "stale",
                        )
                    ui.echart(
                        build_echart_equity_options(telemetry, live_snap=snap_live)
                    ).classes("w-full h-[185px]")
                with ui.column().classes("lg:col-span-4 bg-[#090B10] p-4 gap-2"):
                    ui.label("Capital Sleeve Allocation").classes(
                        "text-xs font-semibold text-[#F1F5F9]"
                    )
                    ui.echart(
                        {
                            "backgroundColor": "transparent",
                            "tooltip": {
                                "trigger": "item",
                                "backgroundColor": "#0F131B",
                                "borderColor": "#1F2633",
                                "textStyle": {"color": "#F1F5F9", "fontSize": 11},
                            },
                            "series": [
                                {
                                    "type": "pie",
                                    "radius": ["48%", "74%"],
                                    "label": {"color": "#F1F5F9", "fontSize": 10},
                                    "data": [
                                        {
                                            "name": "Alpaca Cash",
                                            "value": round(float(brk_cash or 0.0), 2),
                                            "itemStyle": {"color": "#10B981"},
                                        },
                                        {
                                            "name": "Alpaca Holdings",
                                            "value": round(float(brk_hold), 2),
                                            "itemStyle": {"color": "#4C82FB"},
                                        },
                                        {
                                            "name": "Crypto Pilot",
                                            "value": round(
                                                float(
                                                    crypto_snap.get("data", {}).get(
                                                        "cash", 25000.0
                                                    )
                                                ),
                                                2,
                                            ),
                                            "itemStyle": {"color": "#6366F1"},
                                        },
                                    ],
                                }
                            ],
                        }
                    ).classes("w-full h-[185px]")

            with ui.column().classes(
                "w-full bg-[#0F131B] border border-[#1F2633] rounded p-4 gap-3"
            ):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Alpaca Paper Execution Desk ([REDACTED_ALPACA_ACCOUNT_ID])").classes(
                        "text-xs font-semibold text-[#F1F5F9]"
                    )
                    ui.button(
                        "Run 45-Asset Scan", on_click=lambda: run_live_36_scan()
                    ).props("flat dense no-caps").classes(
                        "btn-tactile text-xs px-3 py-1 rounded bg-[#10B981]/15 border border-[#10B981]/40 text-[#10B981]"
                    )
                alpaca_box = ui.column().classes("w-full gap-3")

                async def run_live_36_scan() -> None:
                    sb = scan_box_holder["el"]
                    if sb is None:
                        return
                    sb.clear()
                    with sb:
                        ui.label(
                            "Running 40-equity Option B dry-run across live Alpaca bars..."
                        ).classes("mono-num text-xs text-[#4C82FB]")
                    decisions = await run.io_bound(run_canary_dry_run_scan)
                    sb.clear()
                    with sb:
                        ui.label(
                            f"LIVE 40-EQUITY OPTION B SCAN ({len(decisions)} ASSETS)"
                        ).classes(
                            "mono-num text-xs font-semibold tracking-wider text-[#10B981]"
                        )
                        if decisions:
                            ui.table(
                                columns=[
                                    {
                                        "name": "ticker",
                                        "label": "Ticker",
                                        "field": "ticker",
                                        "sortable": True,
                                    },
                                    {
                                        "name": "close",
                                        "label": "Close",
                                        "field": "close",
                                    },
                                    {
                                        "name": "p_eff",
                                        "label": "P_eff",
                                        "field": "p_eff",
                                        "sortable": True,
                                    },
                                    {
                                        "name": "decision",
                                        "label": "Decision",
                                        "field": "decision",
                                        "sortable": True,
                                    },
                                    {
                                        "name": "reason",
                                        "label": "Reason",
                                        "field": "reason",
                                    },
                                ],
                                rows=[
                                    {
                                        "ticker": d.get("ticker", ""),
                                        "close": f"${float(d.get('close', 0.0)):,.2f}",
                                        "p_eff": f"{float(d.get('p_eff', 0.0)):.3f}",
                                        "decision": d.get("decision", ""),
                                        "reason": d.get("reason", ""),
                                    }
                                    for d in decisions
                                ],
                                pagination=12,
                            ).classes("w-full")

            async def load_alpaca_async() -> None:
                alpaca_box.clear()
                with alpaca_box:
                    ui.label("Connecting to Alpaca Paper ([REDACTED_ALPACA_ACCOUNT_ID])...").classes(
                        "mono-num text-xs text-[#94A3B8]"
                    )
                snap = await run.io_bound(fetch_alpaca_snapshot)
                alpaca_box.clear()
                with alpaca_box:
                    if snap.get("connected"):
                        with ui.row().classes(
                            "w-full items-center justify-between py-4 border-y border-white/[0.07]"
                        ):
                            for lbl, val in [
                                ("Account Equity", f"${snap['equity']:,.2f}"),
                                ("Available Cash", f"${snap['cash']:,.2f}"),
                                ("Buying Power", f"${snap['buying_power']:,.2f}"),
                            ]:
                                with ui.column().classes("gap-0.5"):
                                    ui.label(lbl).classes("text-xs text-[#94A3B8]")
                                    ui.label(val).classes(
                                        "mono-num text-2xl font-semibold text-[#10B981]"
                                    )
                        pos = snap.get("positions", [])
                        if pos:
                            fmt_pos = [
                                {
                                    "symbol": str(p.get("symbol", "")),
                                    "qty": f"{float(p.get('qty', 0.0)):g}",
                                    "market_value": f"${float(p.get('market_value', 0.0)):,.2f}",
                                    "unrealized_pl": _fmt_usd_signed(
                                        float(p.get("unrealized_pl", 0.0))
                                    ),
                                }
                                for p in pos
                            ]
                            ui.table(
                                columns=[
                                    {
                                        "name": "symbol",
                                        "label": "Symbol",
                                        "field": "symbol",
                                        "align": "left",
                                    },
                                    {
                                        "name": "qty",
                                        "label": "Qty",
                                        "field": "qty",
                                        "align": "right",
                                    },
                                    {
                                        "name": "market_value",
                                        "label": "Market Value",
                                        "field": "market_value",
                                        "align": "right",
                                    },
                                    {
                                        "name": "unrealized_pl",
                                        "label": "Unrealized P&L",
                                        "field": "unrealized_pl",
                                        "align": "right",
                                    },
                                ],
                                rows=fmt_pos,
                            ).classes("w-full")
                    else:
                        ui.label(snap.get("error", "Disconnected")).classes(
                            "mono-num text-xs text-[#F59E0B]"
                        )

            ui.timer(0.05, load_alpaca_async, once=True)

            scan_box_holder["el"] = ui.column().classes("w-full gap-2")

            with ui.element("div").classes(
                "w-full grid grid-cols-1 lg:grid-cols-12 gap-4"
            ):
                with ui.column().classes(
                    "lg:col-span-5 bg-[#0F131B] border border-[#1F2633] rounded p-4 gap-2"
                ):
                    ui.label("24/7 Crypto Pilot Ledger (5 Assets)").classes(
                        "text-xs font-semibold text-[#F1F5F9]"
                    )
                    if crypto_snap.get("available"):
                        cdata = crypto_snap["data"]
                        ui.label(
                            f"Cash: ${float(cdata.get('cash', 0.0)):,.2f}  ·  "
                            f"Open Positions: {len(cdata.get('open_positions', cdata.get('positions', {})))}"
                        ).classes("mono-num text-xs text-[#4C82FB]")
                    else:
                        ui.label("No crypto pilot ledger initialized yet.").classes(
                            "text-xs text-[#94A3B8]"
                        )

                with ui.column().classes(
                    "lg:col-span-7 bg-[#0F131B] border border-[#1F2633] rounded p-4 gap-2"
                ):
                    ui.label(
                        f"Canary Executed Trade Blotter ({len(blotter)} Trades)"
                    ).classes("text-xs font-semibold text-[#F1F5F9]")
                    if blotter:
                        cols = [
                            {
                                "name": k,
                                "label": k.replace("_", " ").title(),
                                "field": k,
                            }
                            for k in list(blotter[0].keys())[:7]
                        ]
                        ui.table(columns=cols, rows=blotter, pagination=10).classes(
                            "w-full"
                        )
                    else:
                        ui.label(
                            "No Canary trades executed yet (Adaptive Bear / SGOV active)."
                        ).classes("text-xs text-[#94A3B8]")

            # 24/7 Crypto Production Signals + Crisis Stress Test
            stress_box = ui.column().classes(
                "w-full bg-[#0F131B] border border-[#1F2633] rounded p-4 gap-2"
            )
            with stress_box:
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("PORTFOLIO CRISIS STRESS & 24/7 CRYPTO SIGNALS").classes(
                        "mono-num text-xs font-semibold tracking-wider text-[#94A3B8]"
                    )
                    with ui.row().classes("items-center gap-2"):
                        crypto_out = ui.column().classes("w-full gap-1")

                        async def run_crypto_scan() -> None:
                            crypto_out.clear()
                            with crypto_out:
                                ui.label(
                                    "Scanning 24/7 Platt-calibrated crypto models..."
                                ).classes("mono-num text-xs text-[#4C82FB]")
                            sigs = []
                            for ct in CRYPTO_PRODUCTION_TICKERS:
                                sigs.append(
                                    await run.io_bound(compute_live_ticker_signal, ct)
                                )
                            crypto_out.clear()
                            with crypto_out:
                                for s in sigs:
                                    if s.get("available"):
                                        with ui.row().classes(
                                            "w-full items-center justify-between py-1.5 ruled-row"
                                        ):
                                            ui.label(s["ticker"]).classes(
                                                "mono-num text-xs font-semibold text-[#F1F5F9]"
                                            )
                                            ui.label(
                                                f"P(up) {s['p_up']:.3f} · P(eff) {s['p_eff']:.3f} · "
                                                f"E[R] {s['expected_return_bps']:.1f} bps"
                                            ).classes("mono-num text-xs text-[#94A3B8]")
                                            ui.label(s["decision"]).classes(
                                                "mono-num text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[#4C82FB]/15 text-[#4C82FB]"
                                            )

                        async def run_stress_async() -> None:
                            from src.stress_simulator import run_portfolio_stress_test

                            crypto_out.clear()
                            with crypto_out:
                                ui.label(
                                    "Running 400-path Monte Carlo VaR / CVaR & Crisis Replay..."
                                ).classes("mono-num text-xs text-[#4C82FB]")
                            raw_eq = telemetry.get("total_equity")
                            if raw_eq is None or float(raw_eq) <= 0:
                                crypto_out.clear()
                                with crypto_out:
                                    ui.label(
                                        "Live account equity unavailable — refusing to run stress test on a placeholder balance."
                                    ).classes("mono-num text-xs text-[#F59E0B]")
                                return
                            eq = float(raw_eq)
                            s_res = await run.io_bound(run_portfolio_stress_test, eq)
                            crypto_out.clear()
                            with crypto_out:
                                with ui.row().classes(
                                    "w-full items-center justify-between py-2 ruled-row"
                                ):
                                    ui.label(
                                        f"VaR(99%): {s_res.get('var_99_pct', 0.0):.2f}% (${s_res.get('var_99_dollars', 0.0):,.0f})"
                                    ).classes("mono-num text-xs text-[#F59E0B]")
                                    ui.label(
                                        f"CVaR(99%): {s_res.get('cvar_99_expected_shortfall_pct', 0.0):.2f}% (${s_res.get('cvar_99_dollars', 0.0):,.0f})"
                                    ).classes("mono-num text-xs text-[#F43F5E]")
                                    ui.label(
                                        f"Preservation Score: {s_res.get('capital_preservation_score', 0.0)}"
                                    ).classes("mono-num text-xs text-[#10B981]")
                                for sc in s_res.get("historical_crisis_scenarios", []):
                                    with ui.row().classes(
                                        "w-full items-center justify-between py-1 ruled-row"
                                    ):
                                        ui.label(str(sc.get("scenario", ""))).classes(
                                            "text-xs text-[#94A3B8]"
                                        )
                                        ui.label(
                                            str(
                                                sc.get(
                                                    "impact_pct",
                                                    sc.get(
                                                        "portfolio_drawdown_pct", ""
                                                    ),
                                                )
                                            )
                                        ).classes("mono-num text-xs text-[#F1F5F9]")

                        ui.button("Scan 24/7 Crypto", on_click=run_crypto_scan).props(
                            "flat dense no-caps"
                        ).classes(
                            "btn-tactile text-xs px-3 py-1 rounded-full bg-[#4C82FB]/15 text-[#4C82FB]"
                        )
                        ui.button("Run Stress Test", on_click=run_stress_async).props(
                            "flat dense no-caps"
                        ).classes(
                            "btn-tactile text-xs px-3 py-1 rounded-full bg-[#F59E0B]/15 text-[#F59E0B]"
                        )

    def _render_agent_brain_view() -> None:
        brain = _get_cached("agent_brain", 15.0, load_agent_brain_state)
        cb = brain.get("canary_brain", {})
        ex_log = brain.get("execution_log", {})
        mem = brain.get("learning_memory", {})
        c_weights = brain.get("committee_weights", {})
        reddit = brain.get("reddit_signals", {})
        papers = list_research_papers()

        with ui.column().classes("w-full flex flex-col gap-0 animate-enter"):
            with ui.row().classes(
                "w-full items-center justify-between border-b border-[#1F2633] bg-[#0F131B] px-4 py-1.5"
            ):
                ui.label("Autonomous Research & Self-Learning Memory").classes(
                    "text-xs font-semibold text-[#F1F5F9]"
                )
                ui.label(f"{len(papers)} Internal Quant Reports · Live arXiv").classes(
                    "mono-num text-[11px] text-[#94A3B8]"
                )
            with ui.element("div").classes(
                "w-full grid grid-cols-1 lg:grid-cols-12 border-b border-[#1F2633]"
            ):
                # Left 6 cols: Live Canary Brain, News Wire & Learning Memory
                mem_audit = validate_agent_memory_payload(mem, weights=c_weights)
                ex_ts = str(ex_log.get("timestamp", "N/A"))[:10]
                if mem_audit.freshness == "LIVE" and mem_audit.valid:
                    mem_badge_txt = "LIVE · GUARD PASS"
                    mem_badge_tone = "live"
                elif mem_audit.freshness == "STALE_LEGACY":
                    mem_ts = str(mem.get("last_updated", "N/A"))[:10]
                    mem_badge_txt = f"STALE_LEGACY ({mem_ts})"
                    mem_badge_tone = "stale"
                else:
                    mem_badge_txt = f"DATA_UNAVAILABLE ({mem_audit.freshness})"
                    mem_badge_tone = "error"

                with ui.element("div").classes(
                    "lg:col-span-6 flex flex-col gap-4 bg-[#090B10] border-b lg:border-b-0 lg:border-r border-[#1F2633] p-4"
                ):
                    if cb:
                        cb_bar = str(cb.get("latest_bar_date", "N/A"))[:10]
                        cb_stale = True
                        try:
                            cb_dt = datetime.strptime(cb_bar, "%Y-%m-%d").replace(
                                tzinfo=timezone.utc
                            )
                            cb_stale = (datetime.now(timezone.utc) - cb_dt).days > 3
                        except Exception:
                            cb_stale = True
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(
                                "Canary v4.1 Snapshot"
                                if cb_stale
                                else "Canary v4.1 Live Telemetry"
                            ).classes("text-sm font-semibold text-[#F1F5F9]")
                            _status_badge(
                                (
                                    f"STALE_LEGACY ({cb_bar})"
                                    if cb_stale
                                    else f"LIVE · BAR {cb_bar}"
                                ),
                                "stale" if cb_stale else "live",
                            )
                        for c_lbl, c_val in [
                            (
                                "Equity / Cash",
                                f"${float(cb.get('portfolio_equity', 0.0)):,.2f} / ${float(cb.get('cash_balance', 0.0)):,.2f}",
                            ),
                            (
                                "Regime / Gross Exposure",
                                f"{'Bull' if cb.get('spy_bull') else 'Adaptive Bear (30% Cap)'} · {float(cb.get('gross_exposure', 0.0)):.1%}",
                            ),
                            (
                                "Admitted / Buys / Exits",
                                f"{cb.get('admitted_count', 0)} / {len(cb.get('buys', []))} / {len(cb.get('closed_exits', []))}",
                            ),
                        ]:
                            with ui.row().classes(
                                "w-full items-center justify-between py-2 ruled-row"
                            ):
                                ui.label(c_lbl).classes("text-xs text-[#94A3B8]")
                                ui.label(c_val).classes(
                                    "mono-num text-xs font-medium text-[#F1F5F9]"
                                )

                        bz_news = cb.get("benzinga_headlines", []) or []
                        if bz_news:
                            ui.label("Live Benzinga Catalyst Wire").classes(
                                "text-sm font-semibold text-[#F1F5F9] pt-2"
                            )
                            for art in bz_news[:5]:
                                tks = (
                                    ", ".join(art.get("tickers", []) or []) or "MARKET"
                                )
                                with ui.column().classes(
                                    "w-full gap-0.5 py-1.5 ruled-row"
                                ):
                                    ui.label(str(art.get("title", ""))).classes(
                                        "text-xs text-[#F1F5F9]"
                                    )
                                    ui.label(
                                        f"{tks} · sent {float(art.get('sentiment_score', 0.0)):+.2f}"
                                    ).classes("mono-num text-[11px] text-[#94A3B8]")

                    with ui.row().classes("w-full items-center justify-between pt-2"):
                        ui.label("Legacy Autonomous Log").classes(
                            "text-sm font-semibold text-[#F1F5F9]"
                        )
                        ui.label(f"Legacy · {ex_ts}").classes(
                            "mono-num text-[11px] px-2 py-0.5 rounded border border-[#F59E0B]/40 text-[#F59E0B]"
                        )
                    for lbl, val in [
                        (
                            "Last Autonomous Cycle",
                            str(ex_log.get("timestamp", "N/A"))[:19],
                        ),
                        (
                            "Tracked Equity / Cash",
                            f"${float(ex_log.get('portfolio_equity', 0.0)):,.2f} / ${float(ex_log.get('cash_balance', 0.0)):,.2f}",
                        ),
                        (
                            "Buys / TP1 / Stops / Veto Exits",
                            f"{len(ex_log.get('buys', []))} / {len(ex_log.get('take_profits_tp1', []))} / {len(ex_log.get('stop_losses', []))} / {len(ex_log.get('veto_exits', []))}",
                        ),
                        (
                            "Social Shift Verdict",
                            f"{reddit.get('target_ticker', 'N/A')} · {reddit.get('market_shift_verdict', 'N/A')} ({reddit.get('tactical_posture', 'N/A')})",
                        ),
                    ]:
                        with ui.row().classes(
                            "w-full items-center justify-between py-2 ruled-row"
                        ):
                            ui.label(lbl).classes("text-xs text-[#94A3B8]")
                            ui.label(val).classes(
                                "mono-num text-xs font-medium text-[#F1F5F9]"
                            )

                    # Mined Reddit Threads (dict of channel -> list of headlines, or list)
                    raw_threads = reddit.get("sample_mined_threads", {})
                    flat_threads: List[tuple[str, str]] = []
                    if isinstance(raw_threads, dict):
                        for ch_name, ch_items in raw_threads.items():
                            if isinstance(ch_items, list):
                                for item in ch_items[:2]:
                                    txt = (
                                        item.get("title", "")
                                        if isinstance(item, dict)
                                        else str(item)
                                    )
                                    if txt:
                                        flat_threads.append((str(ch_name), txt))
                    elif isinstance(raw_threads, list):
                        for item in raw_threads[:4]:
                            txt = (
                                item.get("title", "")
                                if isinstance(item, dict)
                                else str(item)
                            )
                            if txt:
                                flat_threads.append(("reddit", txt))
                    if flat_threads:
                        ui.label("RECENT MINED SOCIAL CATALYSTS").classes(
                            "mono-num text-[10px] font-semibold tracking-wider text-[#94A3B8] pt-2"
                        )
                        for ch_lbl, th_title in flat_threads[:5]:
                            with ui.column().classes("w-full gap-0.5 py-1.5 ruled-row"):
                                ui.label(th_title).classes("text-xs text-[#F1F5F9]")
                                ui.label(ch_lbl).classes(
                                    "mono-num text-[10px] text-[#94A3B8]"
                                )

                    # Self-Learning Memory & Dynamic Committee Weights
                    with ui.row().classes("w-full items-center justify-between pt-3"):
                        ui.label("SELF-LEARNING MEMORY & ADAPTIVE WEIGHTS").classes(
                            "mono-num text-xs font-semibold tracking-wider text-[#94A3B8]"
                        )
                        _status_badge(mem_badge_txt, mem_badge_tone)
                    for m_lbl, m_val in [
                        (
                            "Learning Cycles Completed",
                            str(mem.get("total_learning_cycles", 0)),
                        ),
                        (
                            "Trades Analyzed / Win Rate",
                            f"{mem.get('total_trades_analyzed', 0)} / {float(mem.get('win_rate_pct', 0.0)):.2f}%",
                        ),
                        (
                            "Adaptive Kelly Multiplier",
                            f"{float(mem.get('adaptive_kelly_multiplier', 1.0)):.3f}x",
                        ),
                    ]:
                        with ui.row().classes(
                            "w-full items-center justify-between py-1.5 ruled-row"
                        ):
                            ui.label(m_lbl).classes("text-xs text-[#94A3B8]")
                            ui.label(m_val).classes(
                                "mono-num text-xs font-semibold text-[#10B981]"
                            )

                    for ag_name, ag_w in c_weights.items():
                        w_val = (
                            float(ag_w)
                            if isinstance(ag_w, (int, float))
                            else (
                                float(ag_w.get("weight", 0.0))
                                if isinstance(ag_w, dict)
                                else 0.0
                            )
                        )
                        with ui.column().classes("w-full gap-0.5 py-1"):
                            with ui.row().classes("w-full justify-between"):
                                ui.label(ag_name).classes("text-xs text-[#F1F5F9]")
                                ui.label(f"{w_val * 100:.1f}%").classes(
                                    "mono-num text-xs text-[#4C82FB]"
                                )
                            with ui.element("div").classes(
                                "w-full h-1 rounded-full bg-white/[0.06] overflow-hidden"
                            ):
                                ui.element("div").classes(
                                    "h-full bg-[#4C82FB] rounded-full"
                                ).style(f"width: {min(100, int(w_val * 100))}%")

                # Right 6 cols: Internal Research Library + Live arXiv Search
                with ui.element("div").classes(
                    "lg:col-span-6 flex flex-col gap-3 bg-[#090B10] p-4"
                ):
                    ui.label(
                        f"QUANT RESEARCH LIBRARY ({len(papers)} INTERNAL REPORTS)"
                    ).classes(
                        "mono-num text-xs font-semibold tracking-wider text-[#94A3B8]"
                    )
                    default_paper = (
                        "run_4_1_production_readiness_signoff.md"
                        if "run_4_1_production_readiness_signoff.md" in papers
                        else (papers[0] if papers else "")
                    )
                    paper_sel = (
                        ui.select(options=papers, value=default_paper)
                        .props("dense outlined")
                        .classes("w-full text-xs")
                    )
                    paper_md = ui.markdown(
                        read_research_paper(default_paper) if default_paper else ""
                    ).classes(
                        "md-viewer w-full h-[310px] overflow-y-auto p-3 bg-[#0F131B] border border-[#1F2633] rounded text-xs"
                    )
                    paper_sel.on_value_change(
                        lambda e: paper_md.set_content(read_research_paper(e.value))
                    )

                    ui.label("LIVE ARXIV QUANTITATIVE RESEARCH SEARCH").classes(
                        "mono-num text-xs font-semibold tracking-wider text-[#94A3B8] pt-2"
                    )
                    arxiv_results = ui.column().classes("w-full gap-2")
                    with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                        arxiv_inp = (
                            ui.input(
                                placeholder="Search arXiv (e.g. conformal prediction trading, meta-labeling)...",
                                value="conformal prediction financial time series",
                            )
                            .props("dense borderless")
                            .classes(
                                "text-xs flex-1 bg-white/[0.04] border border-white/[0.07] rounded-full px-3 py-0.5"
                            )
                        )

                        async def do_arxiv_search(
                            q_override: str | None = None,
                        ) -> None:
                            q_str = (
                                q_override
                                if q_override is not None
                                else (arxiv_inp.value or "")
                            )
                            if q_override is not None:
                                arxiv_inp.set_value(q_override)
                            arxiv_results.clear()
                            with arxiv_results:
                                ui.label("Searching arXiv.org...").classes(
                                    "mono-num text-xs text-[#4C82FB]"
                                )
                            items = await run.io_bound(search_arxiv_papers, q_str, 5)
                            arxiv_results.clear()
                            with arxiv_results:
                                for p_item in items:
                                    with ui.column().classes(
                                        "w-full gap-0.5 py-2 ruled-row"
                                    ):
                                        ui.link(
                                            p_item["title"], p_item["url"], new_tab=True
                                        ).classes(
                                            "text-xs font-semibold text-[#4C82FB] hover:underline"
                                        )
                                        ui.label(
                                            f"{p_item['authors']} · {p_item['published']}"
                                        ).classes("mono-num text-[10px] text-[#94A3B8]")
                                        ui.label(p_item["summary"]).classes(
                                            "text-[11px] text-[#94A3B8]"
                                        )

                        ui.button(
                            "Search arXiv", on_click=lambda: do_arxiv_search()
                        ).props("flat dense no-caps").classes(
                            "btn-tactile text-xs px-3 py-1 rounded-full bg-[#4C82FB]/15 text-[#4C82FB]"
                        )

                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        for topic in [
                            "conformal prediction finance",
                            "meta-labeling purged cross validation",
                            "VPIN order flow toxicity",
                            "multiplicative weights portfolio",
                        ]:
                            ui.button(
                                topic, on_click=lambda t=topic: do_arxiv_search(t)
                            ).props("flat dense no-caps").classes(
                                "btn-tactile mono-num text-[10px] px-1.5 py-0.5 rounded-[3px] bg-white/[0.04] text-[#94A3B8] hover:text-[#F1F5F9]"
                            )

    switch_view("home")

    # --- PERSISTENT BINANCE-STYLE 26PX BOTTOM STATUS DOCK ---
    with ui.element("div").classes(
        "fixed bottom-0 left-0 right-0 h-[26px] bg-[#090B10] border-t border-[#1F2633] "
        "z-40 px-4 flex items-center justify-between select-none"
    ):
        with ui.row().classes("items-center gap-3"):
            with ui.row().classes("items-center gap-1.5"):
                ui.element("span").classes(
                    "w-1.5 h-1.5 rounded-full bg-[#10B981] inline-block"
                )
                ui.label("Stable connection").classes(
                    "mono-num text-[10px] font-medium text-[#10B981]"
                )
            ui.label(f"Universe: {len(watchlist_rows)} Certified Models").classes(
                "mono-num text-[10px] text-[#94A3B8] hidden sm:block"
            )
        with ui.row().classes("items-center gap-3"):
            ui.label("Alpaca Paper [REDACTED_ALPACA_ACCOUNT_ID] · Canary v4.1").classes(
                "mono-num text-[10px] text-[#94A3B8]"
            )
            ui.label("24/5 Equities + 24/7 Crypto").classes(
                "mono-num text-[10px] text-[#7E8CA0] hidden md:block"
            )


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="Sentilyze Quant OS",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8502")),
        reload=False,
        show=False,
        reconnect_timeout=15.0,
    )
