"""
NiceGUI 5-Cockpit Extension Views for Sentilyze (src/ui_nicegui_cockpits.py).

Koyfin / Robinhood Legend inspired modular dark-mode bento layouts with
Apache ECharts visualizations across Smart Money, Portfolio Risk, Backtest
Factsheet, Deep Quant, and Morning Audio Briefing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from nicegui import run, ui


def _kv_row(label: str, value: str, value_cls: str = "text-[#F1F5F9]") -> None:
    with ui.row().classes("w-full items-center justify-between py-2 ruled-row gap-2"):
        ui.label(label).classes("text-xs text-[#94A3B8] shrink-0")
        ui.label(value).classes(
            f"mono-num text-xs font-medium {value_cls} truncate text-right"
        )


def _kpi_card(label: str, value: str, value_cls: str = "text-[#F1F5F9]") -> None:
    with ui.row().classes("items-center gap-1.5 min-w-0"):
        ui.label(label).classes("text-[11px] text-[#94A3B8] shrink-0")
        ui.label(value).classes(
            f"mono-num text-[11px] font-semibold {value_cls} truncate"
        )


def _section_header(title: str, badge: str = "") -> None:
    with ui.row().classes("w-full items-center justify-between pt-0.5 gap-2"):
        ui.label(title).classes("text-xs font-semibold text-[#F1F5F9] truncate")
        if badge:
            ui.label(badge).classes(
                "mono-num text-[10px] px-2 py-0.5 rounded border border-[#1F2633] text-[#94A3B8] shrink-0"
            )


def _build_volatility_corridor_echart(ticker: str) -> Dict[str, Any]:
    """Build a 20-day ATR/Volatility Price Corridor EChart from real raw bars."""
    csv_path = Path(f"data/raw/{ticker}_price_history.csv")
    if not csv_path.exists():
        return {"backgroundColor": "transparent"}
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index().tail(35)
    if df.empty or len(df) < 15:
        return {"backgroundColor": "transparent"}
    close_s = df["Close"].astype(float)
    sma20 = close_s.rolling(20).mean().bfill()
    std20 = close_s.rolling(20).std().bfill()
    dates = [str(x)[:10] for x in df.index]
    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "#10141D",
            "borderColor": "#1F2633",
            "textStyle": {"color": "#F1F5F9", "fontSize": 10},
        },
        "legend": {
            "top": 0,
            "right": 8,
            "textStyle": {"color": "#94A3B8", "fontSize": 10},
        },
        "grid": {"left": 48, "right": 14, "top": 28, "bottom": 22},
        "xAxis": {
            "type": "category",
            "data": dates[-20:],
            "axisLabel": {"color": "#94A3B8", "fontSize": 9},
        },
        "yAxis": {
            "type": "value",
            "scale": True,
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.04)"}},
            "axisLabel": {"color": "#94A3B8", "fontSize": 9, "formatter": "${value}"},
        },
        "series": [
            {
                "name": "Close",
                "type": "line",
                "showSymbol": False,
                "data": [round(float(v), 2) for v in close_s.iloc[-20:]],
                "lineStyle": {"color": "#4C82FB", "width": 2},
            },
            {
                "name": "+1.5σ Upper",
                "type": "line",
                "showSymbol": False,
                "data": [
                    round(float(m + 1.5 * s), 2)
                    for m, s in zip(sma20.iloc[-20:], std20.iloc[-20:])
                ],
                "lineStyle": {"color": "#10B981", "width": 1, "type": "dashed"},
            },
            {
                "name": "-1.5σ Lower",
                "type": "line",
                "showSymbol": False,
                "data": [
                    round(float(m - 1.5 * s), 2)
                    for m, s in zip(sma20.iloc[-20:], std20.iloc[-20:])
                ],
                "lineStyle": {"color": "#F43F5E", "width": 1, "type": "dashed"},
            },
        ],
    }


def render_smart_money_view(selected_ticker: str) -> None:
    """Render Cockpit 2 in a full-bleed 3-column institutional terminal split."""
    with ui.column().classes("w-full flex flex-col gap-0 animate-enter"):
        with ui.row().classes(
            "w-full items-center justify-between border-b border-[#1F2633] bg-[#080A0F] px-4 py-1.5"
        ):
            ui.label(f"Smart Money & Catalysts — {selected_ticker}").classes(
                "text-xs font-semibold text-[#F1F5F9]"
            )
            ui.label("Options GEX · SEC Form 4 · Anomaly Screener · Benzinga").classes(
                "mono-num text-[11px] text-[#94A3B8]"
            )

        kpi_strip = ui.element("div").classes(
            "w-full border-b border-[#1F2633] bg-[#10141D] px-4 py-1.5 flex flex-wrap items-center gap-6"
        )
        with kpi_strip:
            _kpi_card("Active Ticker", selected_ticker, "text-[#4C82FB]")
            _kpi_card("Insider Score", "Loading...", "text-[#F1F5F9]")
            _kpi_card("Insider Signal", "Loading...", "text-[#10B981]")
            _kpi_card("Pre-IPO S-1", "Loading...", "text-[#F1F5F9]")

        with ui.element("div").classes(
            "w-full grid grid-cols-1 lg:grid-cols-12 border-b border-[#1F2633]"
        ):
            # Col 1 (4 cols): Options GEX / Volatility Corridor + SEC Form 4
            with ui.element("div").classes(
                "lg:col-span-4 flex flex-col gap-3 bg-[#080A0F] border-b lg:border-b-0 lg:border-r border-[#1F2633] p-4"
            ):
                _section_header("GEX & Volatility Corridor", selected_ticker)
                gex_box = ui.column().classes("w-full gap-1")
                with gex_box:
                    ui.echart(
                        _build_volatility_corridor_echart(selected_ticker)
                    ).classes("w-full h-[165px]")

                async def _load_gex() -> None:
                    def _run() -> Dict[str, Any]:
                        out: Dict[str, Any] = {}
                        try:
                            from src.options_gex import compute_gamma_exposure_profile

                            out["gex"] = compute_gamma_exposure_profile(
                                selected_ticker, max_expiries=1
                            )
                        except Exception as exc:
                            out["gex_err"] = str(exc)
                        try:
                            from src.regime_allocator import get_current_macro_regime

                            out["regime"] = get_current_macro_regime()
                        except Exception as exc:
                            out["reg_err"] = str(exc)
                        return out

                    res = await run.io_bound(_run)
                    g = res.get("gex", {})
                    reg = res.get("regime", {})
                    gex_box.clear()
                    with gex_box:
                        if isinstance(g, dict) and "call_wall" in g:
                            net_m = float(g.get("total_net_gex_m", 0.0))
                            _kv_row(
                                "Net GEX / Put-Call OI",
                                f"{net_m:+.2f}M / {float(g.get('put_call_oi_ratio', 0.0)):.2f}",
                                "text-[#10B981]" if net_m >= 0 else "text-[#F43F5E]",
                            )
                            _kv_row(
                                "Gamma Regime",
                                str(g.get("market_maker_regime", "N/A")),
                                "text-[#4C82FB]",
                            )
                            ui.echart(
                                {
                                    "backgroundColor": "transparent",
                                    "grid": {
                                        "left": 74,
                                        "right": 44,
                                        "top": 8,
                                        "bottom": 18,
                                    },
                                    "xAxis": {
                                        "type": "value",
                                        "scale": True,
                                        "splitLine": {
                                            "lineStyle": {
                                                "color": "rgba(255,255,255,0.04)"
                                            }
                                        },
                                        "axisLabel": {
                                            "color": "#94A3B8",
                                            "fontSize": 9,
                                            "formatter": "${value}",
                                        },
                                    },
                                    "yAxis": {
                                        "type": "category",
                                        "data": [
                                            "Put Wall",
                                            "Flip",
                                            "Spot",
                                            "Call Wall",
                                        ],
                                        "axisLabel": {
                                            "color": "#F1F5F9",
                                            "fontSize": 10,
                                        },
                                    },
                                    "series": [
                                        {
                                            "type": "bar",
                                            "barWidth": 12,
                                            "data": [
                                                {
                                                    "value": float(
                                                        g.get("put_wall", 0.0)
                                                    ),
                                                    "itemStyle": {"color": "#F43F5E"},
                                                },
                                                {
                                                    "value": float(
                                                        g.get("gamma_flip_line", 0.0)
                                                    ),
                                                    "itemStyle": {"color": "#F59E0B"},
                                                },
                                                {
                                                    "value": float(
                                                        g.get("spot_price", 0.0)
                                                    ),
                                                    "itemStyle": {"color": "#4C82FB"},
                                                },
                                                {
                                                    "value": float(
                                                        g.get("call_wall", 0.0)
                                                    ),
                                                    "itemStyle": {"color": "#10B981"},
                                                },
                                            ],
                                            "label": {
                                                "show": True,
                                                "position": "right",
                                                "color": "#F1F5F9",
                                                "fontSize": 10,
                                                "formatter": "${c}",
                                            },
                                        }
                                    ],
                                }
                            ).classes("w-full h-[155px]")
                        else:
                            ui.label(
                                "Live options chain unavailable after-hours — showing 20D ±1.5σ corridor"
                            ).classes("text-[11px] text-[#94A3B8]")
                            ui.echart(
                                _build_volatility_corridor_echart(selected_ticker)
                            ).classes("w-full h-[155px]")
                        if isinstance(reg, dict) and reg:
                            _kv_row(
                                "HMM Macro Regime",
                                str(reg.get("regime", reg.get("label", "N/A"))),
                                "text-[#4C82FB]",
                            )

                ui.button("Refresh GEX", on_click=_load_gex).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-[11px] px-2.5 py-1 rounded bg-[#181E2C] border border-[#2E3749] text-[#F1F5F9]"
                )

                _section_header("SEC Form 4 & Pre-IPO", selected_ticker)
                insider_box = ui.column().classes("w-full gap-1")

                async def _load_insider_ipo() -> None:
                    def _run() -> Dict[str, Any]:
                        out: Dict[str, Any] = {}
                        try:
                            from src.insider_signals import (
                                calculate_insider_conviction_score,
                            )

                            out["ins"] = calculate_insider_conviction_score(
                                selected_ticker, days_back=90
                            )
                        except Exception as exc:
                            out["ins_err"] = str(exc)
                        try:
                            from src.ipo_radar import get_pre_ipo_pipeline_df

                            df = get_pre_ipo_pipeline_df()
                            out["ipo_count"] = len(df) if df is not None else 0
                        except Exception:
                            out["ipo_count"] = 0
                        return out

                    res = await run.io_bound(_run)
                    ins = res.get("ins", {})
                    raw_sig = (
                        str(ins.get("signal", "NEUTRAL")).replace("_", " ").title()
                        if isinstance(ins, dict)
                        else "N/A"
                    )
                    kpi_strip.clear()
                    with kpi_strip:
                        _kpi_card("Active Ticker", selected_ticker, "text-[#4C82FB]")
                        _kpi_card(
                            "Insider Score",
                            (
                                f"{float(ins.get('score', 0.0)):+.2f}"
                                if isinstance(ins, dict)
                                else "N/A"
                            ),
                            (
                                "text-[#10B981]"
                                if float(ins.get("score", 0.0)) >= 0
                                else "text-[#F43F5E]"
                            ),
                        )
                        _sig_up = raw_sig.upper()
                        _sig_col = (
                            "text-[#10B981]"
                            if any(
                                w in _sig_up for w in ("BUY", "ACCUM", "BULL", "STRONG")
                            )
                            else (
                                "text-[#F43F5E]"
                                if any(w in _sig_up for w in ("SELL", "BEAR", "DIST"))
                                else "text-[#9BA8BC]"
                            )
                        )
                        _kpi_card("Insider Signal", raw_sig, _sig_col)
                        _kpi_card(
                            "Pre-IPO S-1",
                            f"{res.get('ipo_count', 0)} filings",
                            "text-[#F1F5F9]",
                        )

                    insider_box.clear()
                    with insider_box:
                        if isinstance(ins, dict) and ins:
                            _kv_row("Form 4 Signal", raw_sig, _sig_col)
                        _kv_row("Tracked S-1 Filings", f"{res.get('ipo_count', 0)}")

                ui.button("Refresh Insider", on_click=_load_insider_ipo).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-[11px] px-2.5 py-1 rounded bg-[#181E2C] border border-[#2E3749] text-[#F1F5F9]"
                )

            # Col 2 (4 cols): Universe Anomaly Screener
            with ui.element("div").classes(
                "lg:col-span-4 flex flex-col gap-3 bg-[#080A0F] border-b lg:border-b-0 lg:border-r border-[#1F2633] p-4"
            ):
                _section_header("Universe Anomaly Screener", "RVOL")
                anomaly_box = ui.column().classes("w-full gap-1")

                async def _run_screener_only() -> None:
                    def _run() -> List[Dict[str, Any]]:
                        try:
                            from src.screener_engine import run_universe_screener

                            df = run_universe_screener()
                            if df is not None and not df.empty:
                                return df.head(8).to_dict(orient="records")
                        except Exception:
                            pass
                        return []

                    rows = await run.io_bound(_run)
                    anomaly_box.clear()
                    with anomaly_box:
                        if rows:
                            ui.table(
                                columns=[
                                    {
                                        "name": "ticker",
                                        "label": "Ticker",
                                        "field": "ticker",
                                        "align": "left",
                                    },
                                    {"name": "rvol", "label": "RVOL", "field": "rvol"},
                                    {
                                        "name": "signal",
                                        "label": "Signal",
                                        "field": "signal",
                                        "align": "left",
                                    },
                                ],
                                rows=[
                                    {
                                        "ticker": str(
                                            r.get("Ticker", r.get("ticker", "?"))
                                        ),
                                        "rvol": f"{float(r.get('RVOL', r.get('rvol', 1.0))):.2f}x",
                                        "signal": str(
                                            r.get("Signal", r.get("signal", "SCAN"))
                                        ),
                                    }
                                    for r in rows
                                ],
                            ).props("dark flat dense").classes("w-full bg-transparent")
                        else:
                            ui.label("No unusual volume anomalies triggered.").classes(
                                "text-xs text-[#94A3B8]"
                            )

                ui.button("Scan Anomalies", on_click=_run_screener_only).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-[11px] px-2.5 py-1 rounded bg-[#181E2C] border border-[#2E3749] text-[#F1F5F9]"
                )

            # Col 3 (4 cols): Live Benzinga Wire & Sentiment Chart
            with ui.element("div").classes(
                "lg:col-span-4 flex flex-col gap-3 bg-[#080A0F] p-4"
            ):
                _section_header("Live Benzinga Catalyst Wire", "RSS")
                bz_box = ui.column().classes("w-full gap-2")

                async def _run_bz() -> None:
                    def _run() -> List[Dict[str, Any]]:
                        try:
                            from src.benzinga_news_trader import (
                                fetch_top_benzinga_news_wire,
                            )

                            return fetch_top_benzinga_news_wire(limit=8) or []
                        except Exception:
                            return []

                    bz_items = await run.io_bound(_run)
                    bz_box.clear()
                    with bz_box:
                        if bz_items:
                            ui.echart(
                                {
                                    "backgroundColor": "transparent",
                                    "grid": {
                                        "left": 28,
                                        "right": 8,
                                        "top": 8,
                                        "bottom": 18,
                                    },
                                    "xAxis": {
                                        "type": "category",
                                        "data": [
                                            f"H{i+1}" for i in range(len(bz_items[:6]))
                                        ],
                                        "axisLabel": {
                                            "color": "#94A3B8",
                                            "fontSize": 10,
                                        },
                                    },
                                    "yAxis": {
                                        "type": "value",
                                        "min": -1,
                                        "max": 1,
                                        "splitLine": {
                                            "lineStyle": {
                                                "color": "rgba(255,255,255,0.04)"
                                            }
                                        },
                                        "axisLabel": {
                                            "color": "#94A3B8",
                                            "fontSize": 9,
                                        },
                                    },
                                    "series": [
                                        {
                                            "type": "bar",
                                            "barWidth": 16,
                                            "data": [
                                                {
                                                    "value": round(
                                                        float(
                                                            a.get(
                                                                "sentiment_score", 0.0
                                                            )
                                                        ),
                                                        2,
                                                    ),
                                                    "itemStyle": {
                                                        "color": (
                                                            "#10B981"
                                                            if float(
                                                                a.get(
                                                                    "sentiment_score",
                                                                    0.0,
                                                                )
                                                            )
                                                            >= 0
                                                            else "#F43F5E"
                                                        )
                                                    },
                                                }
                                                for a in bz_items[:6]
                                            ],
                                        }
                                    ],
                                }
                            ).classes("w-full h-[115px]")
                            for art in bz_items[:5]:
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
                                    ).classes("mono-num text-[10px] text-[#94A3B8]")
                        else:
                            ui.label("Benzinga wire temporarily unavailable.").classes(
                                "text-xs text-[#94A3B8]"
                            )

                ui.button("Refresh Benzinga", on_click=_run_bz).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-[11px] px-2.5 py-1 rounded bg-[#10B981]/15 border border-[#10B981]/40 text-[#10B981]"
                )
                ui.timer(0.05, _load_gex, once=True)
                ui.timer(0.08, _load_insider_ipo, once=True)
                ui.timer(0.12, _run_bz, once=True)
                ui.timer(0.16, _run_screener_only, once=True)
                ui.timer(0.11, _run_screener_only, once=True)
                ui.timer(0.14, _run_bz, once=True)


def render_risk_quant_view(selected_ticker: str) -> None:
    """Render Cockpits 3, 4 & 5 in a full-bleed institutional terminal split."""
    with ui.column().classes("w-full flex flex-col gap-0 animate-enter"):
        with ui.row().classes(
            "w-full items-center justify-between border-b border-[#1F2633] bg-[#080A0F] px-4 py-1.5"
        ):
            ui.label(
                f"Portfolio Risk, Backtest & Deep Quant — {selected_ticker}"
            ).classes("text-xs font-semibold text-[#F1F5F9]")
            ui.label("WFO Equity · Feature Drivers · Macro · Merton · Audio").classes(
                "mono-num text-[11px] text-[#94A3B8]"
            )

        metrics_path = Path(f"results/{selected_ticker}_metrics.json")
        mdata: Dict[str, Any] = {}
        if metrics_path.exists():
            try:
                mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                mdata = {}

        kpi_strip = ui.element("div").classes(
            "w-full border-b border-[#1F2633] bg-[#10141D] px-4 py-1.5 flex flex-wrap items-center gap-6"
        )
        with kpi_strip:
            _kpi_card(
                "WFO Sharpe",
                f"{float(mdata.get('sharpe_ratio', 0.0)):.2f}",
                "text-[#10B981]",
            )
            _kpi_card(
                "WFO Return",
                f"{float(mdata.get('strategy_return', mdata.get('total_return', 0.0))):.2%}",
                "text-[#4C82FB]",
            )
            _kpi_card("Merton Solvency", "Evaluating...", "text-[#F1F5F9]")
            _kpi_card("Macro Liquidity", "Evaluating...", "text-[#F1F5F9]")

        with ui.element("div").classes(
            "w-full grid grid-cols-1 lg:grid-cols-12 border-b border-[#1F2633]"
        ):
            # Left 7 cols: WFO Equity Curve + Top Feature Importances EChart
            with ui.element("div").classes(
                "lg:col-span-7 flex flex-col gap-4 bg-[#080A0F] border-b lg:border-b-0 lg:border-r border-[#1F2633] p-4"
            ):
                _section_header("Walk-Forward Equity vs. Buy & Hold", selected_ticker)
                port_csv = Path(f"results/{selected_ticker}_portfolio.csv")
                if port_csv.exists():
                    try:
                        pdf = pd.read_csv(port_csv).tail(250)
                        dates = [str(x)[:10] for x in pdf.iloc[:, 0]]
                        strat_col = (
                            "Strategy_Equity"
                            if "Strategy_Equity" in pdf.columns
                            else pdf.columns[1]
                        )
                        bh_col = (
                            "Buy_Hold_Equity"
                            if "Buy_Hold_Equity" in pdf.columns
                            else (pdf.columns[2] if len(pdf.columns) > 2 else strat_col)
                        )
                        ui.echart(
                            {
                                "backgroundColor": "transparent",
                                "tooltip": {
                                    "trigger": "axis",
                                    "backgroundColor": "#10141D",
                                    "borderColor": "#1F2633",
                                    "textStyle": {"color": "#F1F5F9", "fontSize": 11},
                                },
                                "legend": {
                                    "top": 0,
                                    "right": 12,
                                    "textStyle": {"color": "#94A3B8", "fontSize": 10},
                                },
                                "grid": {
                                    "left": 54,
                                    "right": 16,
                                    "top": 32,
                                    "bottom": 22,
                                },
                                "xAxis": {
                                    "type": "category",
                                    "data": dates,
                                    "axisLabel": {"color": "#94A3B8", "fontSize": 10},
                                },
                                "yAxis": {
                                    "type": "value",
                                    "scale": True,
                                    "splitLine": {
                                        "lineStyle": {"color": "rgba(255,255,255,0.04)"}
                                    },
                                    "axisLabel": {"color": "#94A3B8", "fontSize": 10},
                                },
                                "series": [
                                    {
                                        "name": "Strategy",
                                        "type": "line",
                                        "showSymbol": False,
                                        "data": [
                                            round(float(v), 2) for v in pdf[strat_col]
                                        ],
                                        "lineStyle": {"color": "#10B981", "width": 2},
                                    },
                                    {
                                        "name": "Buy & Hold",
                                        "type": "line",
                                        "showSymbol": False,
                                        "data": [
                                            round(float(v), 2) for v in pdf[bh_col]
                                        ],
                                        "lineStyle": {
                                            "color": "#7E8CA0",
                                            "width": 1.5,
                                            "type": "dashed",
                                        },
                                    },
                                ],
                            }
                        ).classes("w-full h-[200px]")
                    except Exception:
                        ui.label(
                            f"DATA_UNAVAILABLE — Could not parse results/{selected_ticker}_portfolio.csv."
                        ).classes(
                            "mono-num text-xs text-[#9BA8BC] py-6 text-center bg-[#0F131B] border border-[#1F2633] rounded-lg"
                        )
                else:
                    ui.label(
                        f"DATA_UNAVAILABLE — Per-ticker WFO equity curve not cached locally for {selected_ticker}. Live portfolio metrics come from Alpaca Paper ([REDACTED_ALPACA_ACCOUNT_ID])."
                    ).classes(
                        "mono-num text-xs text-[#9BA8BC] py-8 px-4 text-center bg-[#0F131B] border border-[#1F2633] rounded-lg"
                    )

                fi_csv = Path(f"results/{selected_ticker}_feature_importances.csv")
                if fi_csv.exists():
                    try:
                        fdf = pd.read_csv(fi_csv).head(8).iloc[::-1]
                        f_col = fdf.columns[0]
                        v_col = fdf.columns[1]
                        _section_header(
                            "Top SHAP / XGBoost Feature Drivers", selected_ticker
                        )
                        ui.echart(
                            {
                                "backgroundColor": "transparent",
                                "grid": {
                                    "left": 125,
                                    "right": 30,
                                    "top": 8,
                                    "bottom": 18,
                                },
                                "xAxis": {
                                    "type": "value",
                                    "splitLine": {
                                        "lineStyle": {"color": "rgba(255,255,255,0.04)"}
                                    },
                                    "axisLabel": {"color": "#94A3B8", "fontSize": 9},
                                },
                                "yAxis": {
                                    "type": "category",
                                    "data": [str(x) for x in fdf[f_col]],
                                    "axisLabel": {"color": "#F1F5F9", "fontSize": 10},
                                },
                                "series": [
                                    {
                                        "type": "bar",
                                        "barWidth": 11,
                                        "data": [
                                            round(float(v), 4) for v in fdf[v_col]
                                        ],
                                        "itemStyle": {
                                            "color": "#4C82FB",
                                            "borderRadius": [0, 3, 3, 0],
                                        },
                                    }
                                ],
                            }
                        ).classes("w-full h-[170px]")
                    except Exception:
                        ui.label(
                            f"DATA_UNAVAILABLE — Could not parse results/{selected_ticker}_portfolio.csv."
                        ).classes(
                            "mono-num text-xs text-[#9BA8BC] py-6 text-center bg-[#0F131B] border border-[#1F2633] rounded-lg"
                        )
                else:
                    ui.label(
                        f"DATA_UNAVAILABLE — Per-ticker WFO equity curve not cached locally for {selected_ticker}. Live portfolio metrics come from Alpaca Paper ([REDACTED_ALPACA_ACCOUNT_ID])."
                    ).classes(
                        "mono-num text-xs text-[#9BA8BC] py-8 px-4 text-center bg-[#0F131B] border border-[#1F2633] rounded-lg"
                    )

            # Right 5 cols: Macro, Merton, Fundamentals & Audio Briefing
            with ui.element("div").classes(
                "lg:col-span-5 flex flex-col gap-4 bg-[#080A0F] p-4"
            ):
                _section_header("Macro Liquidity, Credit & Fundamentals")
                risk_box = ui.column().classes("w-full gap-1")

                async def _load_all_risk() -> None:
                    def _run() -> Dict[str, Any]:
                        out: Dict[str, Any] = {}
                        try:
                            from src.macro_liquidity import (
                                calculate_macro_liquidity_metrics,
                            )

                            out["macro"] = calculate_macro_liquidity_metrics()
                        except Exception:
                            pass
                        try:
                            from src.credit_risk import audit_equity_credit_decoupling

                            out["credit"] = audit_equity_credit_decoupling(
                                selected_ticker
                            )
                        except Exception:
                            pass
                        try:
                            from src.fundamental_valuation import (
                                calculate_altman_z_score,
                                calculate_dcf_fair_value,
                                calculate_piotroski_f_score,
                                fetch_financial_statements,
                            )

                            stmts = fetch_financial_statements(selected_ticker)
                            out["f"] = calculate_piotroski_f_score(stmts)
                            out["z"] = calculate_altman_z_score(stmts)
                            out["dcf"] = calculate_dcf_fair_value(
                                selected_ticker, stmts
                            )
                        except Exception:
                            pass
                        return out

                    res = await run.io_bound(_run)
                    m = res.get("macro", {})
                    c = res.get("credit", {})
                    kpi_strip.clear()
                    with kpi_strip:
                        _kpi_card(
                            "WFO Sharpe",
                            f"{float(mdata.get('sharpe_ratio', 0.0)):.2f}",
                            "text-[#10B981]",
                        )
                        _kpi_card(
                            "WFO Return",
                            f"{float(mdata.get('strategy_return', mdata.get('total_return', 0.0))):.2%}",
                            "text-[#4C82FB]",
                        )
                        _kpi_card(
                            "Merton Solvency",
                            (
                                str(c.get("verdict", c.get("status", "N/A")))
                                if isinstance(c, dict)
                                else "N/A"
                            ),
                            "text-[#10B981]",
                        )
                        _kpi_card(
                            "Macro Liquidity",
                            (
                                str(m.get("regime", m.get("status", "N/A")))
                                .replace("_", " ")
                                .title()
                                if isinstance(m, dict)
                                else "N/A"
                            ),
                            "text-[#4C82FB]",
                        )

                    risk_box.clear()
                    with risk_box:
                        if isinstance(m, dict) and m:
                            _kv_row(
                                "Macro Liquidity",
                                str(m.get("regime", m.get("status", "N/A"))),
                                "text-[#4C82FB]",
                            )
                        if isinstance(c, dict) and c:
                            _kv_row(
                                f"Merton Credit ({selected_ticker})",
                                str(c.get("verdict", c.get("status", "N/A"))),
                            )
                        if "f" in res:
                            _kv_row(
                                "Piotroski F / Altman Z",
                                f"{res['f'].get('f_score', 'N/A')}/9 · {float(res['z'].get('z_score', 0.0)):.2f}",
                            )
                        if "dcf" in res:
                            _kv_row(
                                "DCF Margin of Safety",
                                f"{float(res['dcf'].get('margin_of_safety_pct', 0.0)):+.1f}%",
                            )

                ui.button(
                    "Refresh Macro & Fundamentals", on_click=_load_all_risk
                ).props("flat dense no-caps").classes(
                    "btn-tactile self-start text-[11px] px-2.5 py-1 rounded bg-[#181E2C] border border-[#2E3749] text-[#F1F5F9]"
                )

                _section_header("Morning AI Audio Briefing")
                audio_box = ui.column().classes("w-full gap-2")

                async def _gen_audio() -> None:
                    audio_box.clear()
                    with audio_box:
                        ui.label("Synthesizing audio briefing...").classes(
                            "text-xs text-[#94A3B8]"
                        )

                    def _run() -> str:
                        from src.morning_briefing import (
                            BRIEFING_AUDIO_PATH,
                            generate_morning_briefing_text,
                            synthesize_briefing_audio,
                        )

                        txt = generate_morning_briefing_text()
                        synthesize_briefing_audio(txt)
                        return str(BRIEFING_AUDIO_PATH)

                    audio_path = await run.io_bound(_run)
                    audio_box.clear()
                    with audio_box:
                        if Path(audio_path).exists():
                            ui.audio(audio_path).classes("w-full")
                        else:
                            ui.label("Audio file not generated.").classes(
                                "text-xs text-[#F59E0B]"
                            )

                ui.button("Generate Morning Audio Briefing", on_click=_gen_audio).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-[11px] px-2.5 py-1 rounded bg-[#10B981]/15 border border-[#10B981]/40 text-[#10B981]"
                )
                ui.timer(0.05, _load_all_risk, once=True)
