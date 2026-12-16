"""
NiceGUI 5-Cockpit Extension Views for Sentilyze (src/ui_nicegui_cockpits.py).

Institutional dark-mode Smart Money, Portfolio Risk, Backtest Factsheet,
Deep Quant, and Morning Audio Briefing views powered by Apache ECharts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from nicegui import run, ui


def _kv_row(label: str, value: str, value_cls: str = "text-[#E6EDF3]") -> None:
    with ui.row().classes("w-full items-center justify-between py-2 ruled-row"):
        ui.label(label).classes("text-xs text-[#8B949E]")
        ui.label(value).classes(f"mono-num text-xs font-medium {value_cls}")


def _kpi_card(label: str, value: str, value_cls: str = "text-[#E6EDF3]") -> None:
    with ui.column().classes(
        "bg-[#0F131C] border border-[#1E2430] rounded px-4 py-3 gap-0.5"
    ):
        ui.label(label).classes("text-[11px] text-[#8B949E]")
        ui.label(value).classes(f"mono-num text-base font-semibold {value_cls}")


def _section_header(title: str, badge: str = "") -> None:
    with ui.row().classes("w-full items-center justify-between pt-1"):
        ui.label(title).classes("text-xs font-semibold text-[#E6EDF3]")
        if badge:
            ui.label(badge).classes(
                "mono-num text-[11px] px-2 py-0.5 rounded border border-[#1E2430] text-[#8B949E]"
            )


def render_smart_money_view(selected_ticker: str) -> None:
    """Render Cockpit 2: Options GEX EChart, Insider Radar, Anomaly Screener & Benzinga Wire."""
    with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-5 animate-enter"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"Smart Money & Catalysts — {selected_ticker}").classes(
                "text-base font-semibold text-[#E6EDF3]"
            )
            ui.label("Options GEX · SEC Form 4 · Anomaly Screener · Benzinga").classes(
                "mono-num text-xs text-[#8B949E]"
            )

        kpi_strip = ui.element("div").classes(
            "w-full grid grid-cols-2 lg:grid-cols-4 gap-3"
        )
        with kpi_strip:
            _kpi_card("Spot / Regime", "Loading...", "text-[#38BDF8]")
            _kpi_card("Net GEX ($M)", "Loading...", "text-[#E6EDF3]")
            _kpi_card("Insider Signal", "Loading...", "text-[#10B981]")
            _kpi_card("Pre-IPO S-1", "Loading...", "text-[#E6EDF3]")

        with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-12 gap-5"):
            # Left 6 cols: Options GEX EChart + SEC Form 4
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#0F131C] border border-[#1E2430] rounded p-4"
            ):
                _section_header("Options GEX Levels & Gamma Regime", selected_ticker)
                gex_box = ui.column().classes("w-full gap-1")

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
                            spot = float(g.get("spot_price", 0.0))
                            cw = float(g.get("call_wall", 0.0))
                            pw = float(g.get("put_wall", 0.0))
                            gf = float(g.get("gamma_flip_line", 0.0))
                            _kv_row(
                                "Net GEX / Put-Call OI",
                                f"{net_m:+.2f}M / {float(g.get('put_call_oi_ratio', 0.0)):.2f}",
                                "text-[#10B981]" if net_m >= 0 else "text-[#EF4444]",
                            )
                            _kv_row(
                                "Market Maker Regime",
                                str(g.get("market_maker_regime", "N/A")),
                                "text-[#38BDF8]",
                            )
                            ui.echart(
                                {
                                    "backgroundColor": "transparent",
                                    "tooltip": {
                                        "trigger": "axis",
                                        "backgroundColor": "#0F131C",
                                        "borderColor": "#1E2430",
                                        "textStyle": {
                                            "color": "#E6EDF3",
                                            "fontSize": 11,
                                        },
                                    },
                                    "grid": {
                                        "left": 82,
                                        "right": 48,
                                        "top": 8,
                                        "bottom": 20,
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
                                            "color": "#8B949E",
                                            "fontSize": 10,
                                            "formatter": "${value}",
                                        },
                                    },
                                    "yAxis": {
                                        "type": "category",
                                        "data": [
                                            "Put Wall",
                                            "Gamma Flip",
                                            "Spot",
                                            "Call Wall",
                                        ],
                                        "axisLabel": {
                                            "color": "#E6EDF3",
                                            "fontSize": 10,
                                        },
                                    },
                                    "series": [
                                        {
                                            "type": "bar",
                                            "barWidth": 13,
                                            "data": [
                                                {
                                                    "value": pw,
                                                    "itemStyle": {"color": "#EF4444"},
                                                },
                                                {
                                                    "value": gf,
                                                    "itemStyle": {"color": "#F59E0B"},
                                                },
                                                {
                                                    "value": spot,
                                                    "itemStyle": {"color": "#38BDF8"},
                                                },
                                                {
                                                    "value": cw,
                                                    "itemStyle": {"color": "#10B981"},
                                                },
                                            ],
                                            "label": {
                                                "show": True,
                                                "position": "right",
                                                "color": "#E6EDF3",
                                                "fontSize": 10,
                                                "formatter": "${c}",
                                            },
                                        }
                                    ],
                                }
                            ).classes("w-full h-[150px]")
                        else:
                            ui.label(
                                res.get(
                                    "gex_err",
                                    g.get("status", "Options chain unavailable"),
                                )
                            ).classes("text-xs text-[#8B949E]")
                        if isinstance(reg, dict) and reg:
                            _kv_row(
                                "HMM Macro Regime",
                                str(reg.get("regime", reg.get("label", "N/A"))),
                                "text-[#38BDF8]",
                            )

                ui.button("Refresh Options GEX", on_click=_load_gex).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#171C28] border border-[#2A3242] text-[#E6EDF3]"
                )

                _section_header("SEC Form 4 & Pre-IPO Pipeline", selected_ticker)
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
                    kpi_strip.clear()
                    with kpi_strip:
                        _kpi_card("Active Ticker", selected_ticker, "text-[#38BDF8]")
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
                                else "text-[#EF4444]"
                            ),
                        )
                        _kpi_card(
                            "Insider Signal",
                            (
                                str(ins.get("signal", "NEUTRAL"))
                                if isinstance(ins, dict)
                                else "N/A"
                            ),
                            "text-[#E6EDF3]",
                        )
                        _kpi_card(
                            "Pre-IPO S-1",
                            f"{res.get('ipo_count', 0)} filings",
                            "text-[#E6EDF3]",
                        )

                    insider_box.clear()
                    with insider_box:
                        if isinstance(ins, dict) and ins:
                            _kv_row(
                                "Insider Conviction Score",
                                f"{float(ins.get('score', 0.0)):+.2f}",
                                (
                                    "text-[#10B981]"
                                    if float(ins.get("score", 0.0)) >= 0
                                    else "text-[#EF4444]"
                                ),
                            )
                            _kv_row("Signal", str(ins.get("signal", "NEUTRAL")))
                        _kv_row(
                            "Pre-IPO S-1 Pipeline",
                            f"{res.get('ipo_count', 0)} tracked filings",
                        )

                ui.button("Refresh Insider & S-1", on_click=_load_insider_ipo).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#171C28] border border-[#2A3242] text-[#E6EDF3]"
                )

            # Right 6 cols: Live Anomaly Screener & Benzinga Wire Scan
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#0F131C] border border-[#1E2430] rounded p-4"
            ):
                _section_header("Live Benzinga Wire & Anomaly Screener")
                scan_box = ui.column().classes("w-full gap-2")

                async def _run_screener() -> None:
                    def _run() -> Dict[str, Any]:
                        out: Dict[str, Any] = {}
                        try:
                            from src.screener_engine import run_universe_screener

                            df = run_universe_screener()
                            if df is not None and not df.empty:
                                out["anomalies"] = df.head(6).to_dict(orient="records")
                        except Exception as exc:
                            out["scr_err"] = str(exc)
                        try:
                            from src.benzinga_news_trader import (
                                fetch_top_benzinga_news_wire,
                            )

                            out["bz"] = fetch_top_benzinga_news_wire(limit=8) or []
                        except Exception as exc:
                            out["bz_err"] = str(exc)
                        return out

                    res = await run.io_bound(_run)
                    scan_box.clear()
                    with scan_box:
                        bz_items = res.get("bz", [])
                        if bz_items:
                            ui.echart(
                                {
                                    "backgroundColor": "transparent",
                                    "grid": {
                                        "left": 8,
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
                                            "color": "#8B949E",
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
                                            "color": "#8B949E",
                                            "fontSize": 10,
                                        },
                                    },
                                    "series": [
                                        {
                                            "type": "bar",
                                            "barWidth": 18,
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
                                                            else "#EF4444"
                                                        )
                                                    },
                                                }
                                                for a in bz_items[:6]
                                            ],
                                        }
                                    ],
                                }
                            ).classes("w-full h-[120px]")

                        for row in res.get("anomalies", [])[:4]:
                            _kv_row(
                                f"{row.get('Ticker', row.get('ticker', '?'))}",
                                f"RVOL {float(row.get('RVOL', row.get('rvol', 1.0))):.2f}x · {row.get('Signal', row.get('signal', 'SCAN'))}",
                            )
                        for art in bz_items[:5]:
                            tks = ", ".join(art.get("tickers", []) or []) or "MARKET"
                            with ui.column().classes("w-full gap-0.5 py-1.5 ruled-row"):
                                ui.label(str(art.get("title", ""))).classes(
                                    "text-xs text-[#E6EDF3]"
                                )
                                ui.label(
                                    f"{tks} · sent {float(art.get('sentiment_score', 0.0)):+.2f}"
                                ).classes("mono-num text-[11px] text-[#8B949E]")

                ui.button("Refresh Screener & Benzinga", on_click=_run_screener).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#10B981]/15 border border-[#10B981]/40 text-[#10B981]"
                )
                ui.timer(0.05, _load_gex, once=True)
                ui.timer(0.08, _load_insider_ipo, once=True)
                ui.timer(0.12, _run_screener, once=True)


def render_risk_quant_view(selected_ticker: str) -> None:
    """Render Cockpits 3, 4 & 5: WFO Equity EChart, Macro/Credit, Forensics & Audio."""
    with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-5 animate-enter"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(
                f"Portfolio Risk, Backtest & Deep Quant — {selected_ticker}"
            ).classes("text-base font-semibold text-[#E6EDF3]")
            ui.label(
                "WFO Equity · Macro Liquidity · Merton Credit · Forensics · Audio"
            ).classes("mono-num text-xs text-[#8B949E]")

        metrics_path = Path(f"results/{selected_ticker}_metrics.json")
        mdata: Dict[str, Any] = {}
        if metrics_path.exists():
            try:
                mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                mdata = {}

        kpi_strip = ui.element("div").classes(
            "w-full grid grid-cols-2 lg:grid-cols-4 gap-3"
        )
        with kpi_strip:
            _kpi_card(
                "WFO Sharpe",
                f"{float(mdata.get('sharpe_ratio', 0.0)):.2f}",
                "text-[#10B981]",
            )
            _kpi_card(
                "WFO Strategy Return",
                f"{float(mdata.get('strategy_return', mdata.get('total_return', 0.0))):.2%}",
                "text-[#38BDF8]",
            )
            _kpi_card("Diversity Grade", "Evaluating...", "text-[#E6EDF3]")
            _kpi_card("Macro Liquidity", "Evaluating...", "text-[#E6EDF3]")

        with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-12 gap-5"):
            # Col 1: Macro Liquidity, Merton Credit, Diversity & Audio
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#0F131C] border border-[#1E2430] rounded p-4"
            ):
                _section_header("Macro Liquidity, Credit & Diversity")
                risk_box = ui.column().classes("w-full gap-1")

                async def _load_risk() -> None:
                    def _run() -> Dict[str, Any]:
                        out: Dict[str, Any] = {}
                        try:
                            from src.macro_liquidity import (
                                calculate_macro_liquidity_metrics,
                            )

                            out["macro"] = calculate_macro_liquidity_metrics()
                        except Exception as exc:
                            out["macro_err"] = str(exc)
                        try:
                            from src.credit_risk import audit_equity_credit_decoupling

                            out["credit"] = audit_equity_credit_decoupling(
                                selected_ticker
                            )
                        except Exception as exc:
                            out["credit_err"] = str(exc)
                        try:
                            from src.portfolio_diversity import (
                                calculate_portfolio_diversity_grade,
                            )

                            out["div"] = calculate_portfolio_diversity_grade()
                        except Exception as exc:
                            out["div_err"] = str(exc)
                        return out

                    res = await run.io_bound(_run)
                    m = res.get("macro", {})
                    c = res.get("credit", {})
                    d = res.get("div", {})

                    kpi_strip.clear()
                    with kpi_strip:
                        _kpi_card(
                            "WFO Sharpe",
                            f"{float(mdata.get('sharpe_ratio', 0.0)):.2f}",
                            "text-[#10B981]",
                        )
                        _kpi_card(
                            "WFO Strategy Return",
                            f"{float(mdata.get('strategy_return', mdata.get('total_return', 0.0))):.2%}",
                            "text-[#38BDF8]",
                        )
                        _kpi_card(
                            "Diversity Grade",
                            (
                                str(d.get("grade", "N/A"))
                                if isinstance(d, dict)
                                else "N/A"
                            ),
                            "text-[#10B981]",
                        )
                        _kpi_card(
                            "Macro Liquidity",
                            (
                                str(m.get("regime", m.get("status", "N/A")))
                                if isinstance(m, dict)
                                else "N/A"
                            ),
                            "text-[#38BDF8]",
                        )

                    risk_box.clear()
                    with risk_box:
                        if isinstance(m, dict) and m:
                            _kv_row(
                                "Macro Liquidity Regime",
                                str(m.get("regime", m.get("status", "N/A"))),
                                "text-[#38BDF8]",
                            )
                        if isinstance(c, dict) and c:
                            _kv_row(
                                f"Merton Solvency ({selected_ticker})",
                                str(c.get("verdict", c.get("status", "N/A"))),
                            )
                        if isinstance(d, dict) and d:
                            _kv_row(
                                "Portfolio Diversity Grade",
                                f"{d.get('grade', 'N/A')} (N_eff={float(d.get('n_eff', 0.0)):.2f})",
                                "text-[#10B981]",
                            )

                ui.button("Refresh Risk & Macro", on_click=_load_risk).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#171C28] border border-[#2A3242] text-[#E6EDF3]"
                )

                _section_header("Morning AI Audio Briefing")
                audio_box = ui.column().classes("w-full gap-2")

                async def _gen_audio() -> None:
                    audio_box.clear()
                    with audio_box:
                        ui.label(
                            "Synthesizing institutional audio briefing..."
                        ).classes("text-xs text-[#8B949E]")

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
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#171C28] border border-[#2A3242] text-[#E6EDF3]"
                )

            # Col 2: WFO Backtest Equity EChart + GNN + Forensics
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#0F131C] border border-[#1E2430] rounded p-4"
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
                                    "backgroundColor": "#0F131C",
                                    "borderColor": "#1E2430",
                                    "textStyle": {"color": "#E6EDF3", "fontSize": 11},
                                },
                                "legend": {
                                    "top": 0,
                                    "textStyle": {"color": "#8B949E", "fontSize": 10},
                                },
                                "grid": {
                                    "left": 54,
                                    "right": 16,
                                    "top": 24,
                                    "bottom": 22,
                                },
                                "xAxis": {
                                    "type": "category",
                                    "data": dates,
                                    "axisLabel": {"color": "#8B949E", "fontSize": 10},
                                },
                                "yAxis": {
                                    "type": "value",
                                    "scale": True,
                                    "splitLine": {
                                        "lineStyle": {"color": "rgba(255,255,255,0.04)"}
                                    },
                                    "axisLabel": {"color": "#8B949E", "fontSize": 10},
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
                                            "color": "#64748B",
                                            "width": 1.5,
                                            "type": "dashed",
                                        },
                                    },
                                ],
                            }
                        ).classes("w-full h-[185px]")
                    except Exception:
                        pass

                quant_box = ui.column().classes("w-full gap-1")

                async def _load_deep_quant() -> None:
                    def _run() -> Dict[str, Any]:
                        out: Dict[str, Any] = {}
                        try:
                            from src.gnn_supply_chain import (
                                analyze_supply_chain_spillover,
                            )

                            out["gnn"] = analyze_supply_chain_spillover(selected_ticker)
                        except Exception as exc:
                            out["gnn_err"] = str(exc)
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
                        except Exception as exc:
                            out["val_err"] = str(exc)
                        return out

                    res = await run.io_bound(_run)
                    quant_box.clear()
                    with quant_box:
                        gnn = res.get("gnn", {})
                        if isinstance(gnn, dict) and gnn:
                            _kv_row(
                                "GNN Supply Chain Risk",
                                str(
                                    gnn.get("spillover_risk", gnn.get("status", "N/A"))
                                ),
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
                    "Refresh Deep Quant & Forensics", on_click=_load_deep_quant
                ).props("flat dense no-caps").classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#10B981]/15 border border-[#10B981]/40 text-[#10B981]"
                )
                ui.timer(0.05, _load_risk, once=True)
                ui.timer(0.10, _load_deep_quant, once=True)
