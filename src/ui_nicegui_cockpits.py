"""
NiceGUI 5-Cockpit Extension Views for Sentilyze (src/ui_nicegui_cockpits.py).

Ports the full Smart Money, Portfolio Risk, Deep Quant, Backtest Factsheet,
and Morning Audio Briefing modules into the flat institutional NiceGUI shell.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from nicegui import run, ui


def _kv_row(label: str, value: str, value_cls: str = "text-[#E6EDF3]") -> None:
    with ui.row().classes("w-full items-center justify-between py-2 ruled-row"):
        ui.label(label).classes("text-xs text-[#8B949E]")
        ui.label(value).classes(f"mono-num text-xs font-medium {value_cls}")


def _section_header(title: str, badge: str = "") -> None:
    with ui.row().classes("w-full items-center justify-between pt-1"):
        ui.label(title).classes("text-sm font-semibold text-[#E6EDF3]")
        if badge:
            ui.label(badge).classes(
                "mono-num text-[11px] px-2 py-0.5 rounded border border-[#1E2430] text-[#8B949E]"
            )


def render_smart_money_view(selected_ticker: str) -> None:
    """Render Cockpit 2: Anomaly Screener, Options GEX, Benzinga Wire, Insider Radar, Pre-IPO."""
    with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-6 animate-enter"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"Smart Money & Catalysts — {selected_ticker}").classes(
                "text-base font-semibold text-[#E6EDF3]"
            )
            ui.label("Live Screener · Options GEX · Benzinga · SEC Form 4").classes(
                "mono-num text-xs text-[#8B949E]"
            )

        with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-12 gap-6"):
            # Left 6 cols: Options GEX, Insider Radar, Pre-IPO
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#12161F] border border-[#1E2430] rounded p-4"
            ):
                _section_header("Options GEX & Macro Regime", selected_ticker)
                gex_box = ui.column().classes("w-full gap-1")

                async def _load_gex() -> None:
                    gex_box.clear()
                    with gex_box:
                        ui.label("Computing gamma exposure & regime...").classes(
                            "text-xs text-[#8B949E]"
                        )

                    def _run() -> Dict[str, Any]:
                        out: Dict[str, Any] = {}
                        try:
                            from src.options_gex import compute_gamma_exposure_profile

                            out["gex"] = compute_gamma_exposure_profile(selected_ticker)
                        except Exception as exc:
                            out["gex_err"] = str(exc)
                        try:
                            from src.regime_allocator import get_current_macro_regime

                            out["regime"] = get_current_macro_regime()
                        except Exception as exc:
                            out["reg_err"] = str(exc)
                        return out

                    res = await run.io_bound(_run)
                    gex_box.clear()
                    with gex_box:
                        g = res.get("gex", {})
                        if isinstance(g, dict) and g:
                            _kv_row(
                                "Net Gamma Exposure",
                                f"{float(g.get('net_gex', 0.0)):,.0f}",
                            )
                            _kv_row(
                                "Gamma Flip / Call Wall",
                                f"${float(g.get('gamma_flip', 0.0)):,.2f} / ${float(g.get('call_wall', 0.0)):,.2f}",
                            )
                            _kv_row(
                                "Put Wall / Max Pain",
                                f"${float(g.get('put_wall', 0.0)):,.2f} / ${float(g.get('max_pain', 0.0)):,.2f}",
                            )
                            ui.echart(
                                {
                                    "backgroundColor": "transparent",
                                    "grid": {
                                        "left": 70,
                                        "right": 24,
                                        "top": 10,
                                        "bottom": 20,
                                    },
                                    "xAxis": {
                                        "type": "value",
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
                                            "Max Pain",
                                            "Gamma Flip",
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
                                            "barWidth": 12,
                                            "data": [
                                                {
                                                    "value": round(
                                                        float(g.get("put_wall", 0.0)), 2
                                                    ),
                                                    "itemStyle": {"color": "#EF4444"},
                                                },
                                                {
                                                    "value": round(
                                                        float(g.get("max_pain", 0.0)), 2
                                                    ),
                                                    "itemStyle": {"color": "#F59E0B"},
                                                },
                                                {
                                                    "value": round(
                                                        float(g.get("gamma_flip", 0.0)),
                                                        2,
                                                    ),
                                                    "itemStyle": {"color": "#38BDF8"},
                                                },
                                                {
                                                    "value": round(
                                                        float(g.get("call_wall", 0.0)),
                                                        2,
                                                    ),
                                                    "itemStyle": {"color": "#10B981"},
                                                },
                                            ],
                                        }
                                    ],
                                }
                            ).classes("w-full h-[145px]")
                        else:
                            ui.label(res.get("gex_err", "GEX unavailable")).classes(
                                "text-xs text-[#8B949E]"
                            )
                        reg = res.get("regime", {})
                        if isinstance(reg, dict) and reg:
                            _kv_row(
                                "HMM Macro Regime",
                                str(reg.get("regime", reg.get("label", "N/A"))),
                                "text-[#38BDF8]",
                            )

                ui.button("Load Options GEX & Regime", on_click=_load_gex).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#171C28] border border-[#2A3242] text-[#E6EDF3]"
                )

                _section_header("SEC Form 4 & Pre-IPO Pipeline", selected_ticker)
                insider_box = ui.column().classes("w-full gap-1")

                async def _load_insider_ipo() -> None:
                    insider_box.clear()
                    with insider_box:
                        ui.label("Querying SEC Form 4 & S-1 pipeline...").classes(
                            "text-xs text-[#8B949E]"
                        )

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
                    insider_box.clear()
                    with insider_box:
                        ins = res.get("ins", {})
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

                ui.button("Load Insider & S-1 Radar", on_click=_load_insider_ipo).props(
                    "flat dense no-caps"
                ).classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#171C28] border border-[#2A3242] text-[#E6EDF3]"
                )

            # Right 6 cols: Live Anomaly Screener & Benzinga Wire Scan
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#12161F] border border-[#1E2430] rounded p-4"
            ):
                _section_header("Anomaly Screener & Benzinga Catalyst Scan")
                scan_box = ui.column().classes("w-full gap-1")

                async def _run_screener() -> None:
                    scan_box.clear()
                    with scan_box:
                        ui.label(
                            "Scanning universe anomalies & Benzinga wire..."
                        ).classes("text-xs text-[#8B949E]")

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

                            out["bz"] = fetch_top_benzinga_news_wire(limit=6) or []
                        except Exception as exc:
                            out["bz_err"] = str(exc)
                        return out

                    res = await run.io_bound(_run)
                    scan_box.clear()
                    with scan_box:
                        for row in res.get("anomalies", [])[:5]:
                            _kv_row(
                                f"{row.get('Ticker', row.get('ticker', '?'))}",
                                f"RVOL {float(row.get('RVOL', row.get('rvol', 1.0))):.2f}x · {row.get('Signal', row.get('signal', 'SCAN'))}",
                            )
                        for art in res.get("bz", [])[:5]:
                            tks = ", ".join(art.get("tickers", []) or []) or "MARKET"
                            with ui.column().classes("w-full gap-0.5 py-1.5 ruled-row"):
                                ui.label(str(art.get("title", ""))).classes(
                                    "text-xs text-[#E6EDF3]"
                                )
                                ui.label(
                                    f"{tks} · sent {float(art.get('sentiment_score', 0.0)):+.2f}"
                                ).classes("mono-num text-[11px] text-[#8B949E]")

                ui.button(
                    "Run Live Screener & Benzinga Scan", on_click=_run_screener
                ).props("flat dense no-caps").classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#10B981]/15 border border-[#10B981]/40 text-[#10B981]"
                )
                ui.timer(0.05, _load_gex, once=True)
                ui.timer(0.08, _load_insider_ipo, once=True)
                ui.timer(0.12, _run_screener, once=True)


def render_risk_quant_view(selected_ticker: str) -> None:
    """Render Cockpits 3, 4 & 5: HRP/Macro/Credit, Backtest Factsheet, Stat-Arb, Forensics, Audio."""
    with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-6 animate-enter"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(
                f"Portfolio Risk, Backtest & Deep Quant — {selected_ticker}"
            ).classes("text-base font-semibold text-[#E6EDF3]")
            ui.label("HRP · Macro Liquidity · Stat-Arb · Forensics · Audio").classes(
                "mono-num text-xs text-[#8B949E]"
            )

        with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-12 gap-6"):
            # Col 1: Macro Liquidity, Merton Credit, HRP & Diversity
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#12161F] border border-[#1E2430] rounded p-4"
            ):
                _section_header("Macro Liquidity, Credit & HRP Allocation")
                risk_box = ui.column().classes("w-full gap-1")

                async def _load_risk() -> None:
                    risk_box.clear()
                    with risk_box:
                        ui.label(
                            "Computing macro liquidity, Merton credit & diversity..."
                        ).classes("text-xs text-[#8B949E]")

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
                    risk_box.clear()
                    with risk_box:
                        m = res.get("macro", {})
                        if isinstance(m, dict) and m:
                            _kv_row(
                                "Macro Liquidity Regime",
                                str(m.get("regime", m.get("status", "N/A"))),
                                "text-[#38BDF8]",
                            )
                        c = res.get("credit", {})
                        if isinstance(c, dict) and c:
                            _kv_row(
                                f"Merton Solvency ({selected_ticker})",
                                str(c.get("verdict", c.get("status", "N/A"))),
                            )
                        d = res.get("div", {})
                        if isinstance(d, dict) and d:
                            _kv_row(
                                "Portfolio Diversity Grade",
                                f"{d.get('grade', 'N/A')} (N_eff={float(d.get('n_eff', 0.0)):.2f})",
                                "text-[#10B981]",
                            )

                ui.button("Run Risk & Macro Audit", on_click=_load_risk).props(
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

            # Col 2: WFO Backtest Metrics, GNN Supply Chain, Pairs Stat-Arb, Forensics
            with ui.element("div").classes(
                "lg:col-span-6 flex flex-col gap-4 bg-[#12161F] border border-[#1E2430] rounded p-4"
            ):
                _section_header("Backtest Factsheet, GNN & Forensics", selected_ticker)
                quant_box = ui.column().classes("w-full gap-1")

                metrics_path = Path(f"results/{selected_ticker}_metrics.json")
                if metrics_path.exists():
                    try:
                        mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
                        _kv_row(
                            "WFO Strategy Return",
                            f"{float(mdata.get('strategy_return', mdata.get('total_return', 0.0))):.2%}",
                            "text-[#10B981]",
                        )
                        _kv_row(
                            "WFO Sharpe / Max DD",
                            f"{float(mdata.get('sharpe_ratio', 0.0)):.2f} / {float(mdata.get('max_drawdown', 0.0)):.2%}",
                        )
                    except Exception:
                        pass

                async def _load_deep_quant() -> None:
                    quant_box.clear()
                    with quant_box:
                        ui.label("Running GNN spillover, DCF & Stat-Arb...").classes(
                            "text-xs text-[#8B949E]"
                        )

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
                    "Run Deep Quant & Forensics", on_click=_load_deep_quant
                ).props("flat dense no-caps").classes(
                    "btn-tactile self-start text-xs px-3 py-1 rounded bg-[#10B981]/15 border border-[#10B981]/40 text-[#10B981]"
                )
                ui.timer(0.05, _load_risk, once=True)
                ui.timer(0.10, _load_deep_quant, once=True)
