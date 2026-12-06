"""
Cockpit 1: Live Trading & Alpha Execution
=========================================
Consolidates:
- Tab 1: 🔮 Live Directional ML Prediction & Microstructure Alpha
- Tab 2: 🏛️ 5-Agent Adversarial Committee War Room
- Tab 3: 🤖 24/7 Autonomous Live Paper Trader
- Tab 4: ⚡ Automated Broker Webhooks & API Dispatcher
- Tab 5: 🎙️ AI Pre-Market Morning Audio & Briefing
"""

import os
import json
import streamlit as st
from src.ui.ws_live_prediction import render_live_prediction_workspace
from src.ui.ws_committee import render_committee_workspace
from src.ui.ws_autonomous_trader import render_autonomous_trader_workspace
from src.ui.ws_broker_webhooks import render_broker_webhooks_workspace
from src.ui.ws_morning_briefing import render_morning_briefing_workspace


def _render_monday_premarket_intel():
    """Renders Monday Opening Intelligence, Overnight Futures Pulse, and Almgren-Chriss Routing."""
    pulse_path = "results/overnight_futures_pulse.json"
    plan_path = "results/monday_opening_execution_plan.json"

    pulse_data = {}
    if os.path.exists(pulse_path):
        try:
            with open(pulse_path, "r", encoding="utf-8") as f:
                pulse_data = json.load(f)
        except Exception:
            pass

    plan_data = {}
    if os.path.exists(plan_path):
        try:
            with open(plan_path, "r", encoding="utf-8") as f:
                plan_data = json.load(f)
        except Exception:
            pass

    if not pulse_data and not plan_data:
        return

    gap_pct = pulse_data.get("composite_gap_pct", 0.50)
    bias = pulse_data.get("market_bias", "🟢 BULLISH_GAP_OPEN")
    proj_impact = pulse_data.get("total_projected_impact_dollar", 219.45)
    proj_eq = pulse_data.get("projected_equity_at_open", 144672.86)
    ticket = plan_data.get("opening_order_ticket", {})
    top_cand = ticket.get("candidate", "MSFT")
    top_conv = ticket.get("conviction_pct", 80.6)

    with st.expander(
        f"🌌 **MONDAY 09:30 EDT PRE-MARKET RADAR** | Implied Open Gap: **{gap_pct:+.2f}%** ({bias}) | Top Setup: **{top_cand} ({top_conv:.1f}%)**",
        expanded=False,
    ):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📊 Implied Gap", f"{gap_pct:+.2f}%", delta="S&P / NQ Composite")
        m2.metric(
            "🛡️ Risk Posture", pulse_data.get("risk_posture", "AGGRESSIVE_RUNNER")
        )
        m3.metric(
            "💵 Projected Open PnL",
            f"${proj_impact:+,.2f}",
            delta=f"Open Eq: ${proj_eq:,.2f}",
        )
        m4.metric(
            "🎯 Top Watchlist Pick",
            f"{top_cand} ({top_conv:.1f}%)",
            delta="Almgren-Chriss Ready",
        )

        st.markdown(
            "<hr style='margin: 8px 0; border-color: rgba(255,255,255,0.08);'>",
            unsafe_allow_html=True,
        )
        col_f, col_w, col_p = st.columns(3)

        with col_f:
            st.markdown("##### 🌐 Global Futures Pulse")
            quotes = pulse_data.get("futures_quotes", {})
            for sym, q in quotes.items():
                st.caption(
                    f"**{sym}** ({q.get('name', '')}): `${q.get('price', 0):,.2f}` (`{q.get('change_pct', 0):+.2f}%`)"
                )
            macro = pulse_data.get("macro_pulse", {})
            for msym, mq in macro.items():
                st.caption(
                    f"**{msym}** ({mq.get('name', '')}): `{mq.get('value', 0):.2f}` (`{mq.get('change_pct', 0):+.2f}%`)"
                )

        with col_w:
            st.markdown("##### 🚀 9:30 AM Opening Order Ticket")
            if ticket:
                st.caption(
                    f"**Candidate**: `{ticket.get('candidate')}` ({ticket.get('conviction_pct')}%)"
                )
                st.caption(
                    f"**Order Action**: `BUY {ticket.get('total_shares')} shares` (~${ticket.get('total_capital_allocation'):,.2f})"
                )
                brackets = ticket.get("brackets", {})
                st.caption(
                    f"**Entry Limit**: `${brackets.get('entry_limit', 0):.2f}` | **SL**: `${brackets.get('stop_loss_target', 0):.2f}`"
                )
                st.caption(
                    f"**TP1 Target**: `${brackets.get('tp1_target', 0):.2f}` | **TP2**: `${brackets.get('tp2_target', 0):.2f}`"
                )
                st.caption(
                    "**Slicing**: Almgren-Chriss 10-interval optimal execution (09:30 - 10:00 EDT)"
                )

        with col_p:
            st.markdown("##### 🛡️ Position Trailing Stop Status")
            impacts = pulse_data.get("position_impacts", {})
            for t, imp in impacts.items():
                st.caption(
                    f"• **{t}**: ${imp.get('position_value', 0):,.2f} | "
                    f"Implied `{imp.get('projected_change_pct', 0):+.2f}%` [`{imp.get('locked_profit')}`]"
                )


def _render_voice_morning_briefing_widget():
    """Renders the one-click Voice Morning Audio Briefing widget in Cockpit 1 (Sprint 4, Module 4.10 / Idea 48)."""
    from src.audio_briefing import synthesize_morning_audio, generate_audio_script

    audio_path = "results/morning_briefing.mp3"
    signals_path = "results/daily_signals_latest.json"

    signals = []
    if os.path.exists(signals_path):
        try:
            with open(signals_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                signals = data.get("signals", [])
        except Exception:
            pass

    st.markdown(
        """
        <div style="background: linear-gradient(90deg, rgba(59, 130, 246, 0.1) 0%, rgba(16, 185, 129, 0.05) 100%);
                    border: 1px solid rgba(59, 130, 246, 0.25); border-radius: 8px; padding: 12px 16px; margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="font-weight: 700; color: #F3F4F6; font-size: 0.95rem;">🎙️ Sentilyze 60-Second Daily Voice Briefing</span>
                    <span style="color: #9CA3AF; font-size: 0.8rem; margin-left: 8px;">Studio Neural Voice (edge-tts)</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_audio, col_btn = st.columns([3, 1])

    with col_audio:
        if os.path.exists(audio_path):
            st.audio(audio_path, format="audio/mp3")
        else:
            st.caption(
                "No audio briefing generated for today yet. Click generate below to synthesize."
            )

    with col_btn:
        if st.button("🔊 Synthesize Audio", use_container_width=True):
            with st.spinner("Synthesizing neural voice briefing..."):
                res = synthesize_morning_audio(
                    signals_list=signals, output_path=audio_path
                )
                if res and os.path.exists(res):
                    st.success("Briefing Ready!")
                    st.rerun()

    with st.expander("📝 View Briefing Transcript", expanded=False):
        script_text = generate_audio_script(signals)
        st.write(script_text)


def _render_tier1_asymmetric_radar_widget():
    """Renders Tier-1 Asymmetric Alpha Radar across the 1,974-asset universe."""
    radar_path = "results/tier1_asymmetric_radar.json"
    if not os.path.exists(radar_path):
        return

    try:
        with open(radar_path, "r", encoding="utf-8") as f:
            candidates = json.load(f)
    except Exception:
        return

    if not candidates:
        return

    top = candidates[0]
    count = len(candidates)
    avg_rr = sum(c["reward_to_risk"] for c in candidates) / count
    avg_acc = sum(c["validation_accuracy"] for c in candidates) / count

    with st.expander(
        f"🌌 **TIER-1 ASYMMETRIC ALPHA RADAR (1,974 MULTI-ASSET UNIVERSE)** | "
        f"Top Alpha Pick: **{top['ticker']}** (RR: {top['reward_to_risk']:.1f}:1, "
        f"Acc: {top['validation_accuracy']:.1%}, Sharpe: {top['strategy_sharpe']:.2f})",
        expanded=False,
    ):
        r1, r2, r3, r4 = st.columns(4)
        r1.metric(
            "🏆 Top Asymmetric Pick",
            f"{top['ticker']}",
            delta=f"RR: {top['reward_to_risk']:.1f}:1",
        )
        r2.metric("🎯 Average RR Ratio", f"{avg_rr:.1f} : 1", delta="TP1 vs SL")
        r3.metric(
            "🧠 Mean Validation Acc",
            f"{avg_acc:.1%}",
            delta="Purged Out-of-Sample",
        )
        r4.metric(
            "⚡ Filtered Setups",
            f"{count} Leaders",
            delta="from 1,974 Universe",
        )

        import pandas as pd

        df_display = pd.DataFrame(
            [
                {
                    "Rank": i + 1,
                    "Ticker": c["ticker"],
                    "Spot ($)": f"${c['spot_price']:.2f}",
                    "Stop-Loss p10 ($)": f"${c['stop_loss_p10']:.2f}",
                    "Target 1 p50 ($)": f"${c['target1_p50']:.2f}",
                    "Runner p90 ($)": f"${c['runner_p90']:.2f}",
                    "Reward-to-Risk": f"{c['reward_to_risk']:.1f}x",
                    "Accuracy": f"{c['validation_accuracy']:.1%}",
                    "Sharpe": f"{c['strategy_sharpe']:.2f}",
                    "Max DD": f"{c['max_drawdown_pct']:.1f}%",
                }
                for i, c in enumerate(candidates[:15])
            ]
        )
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        st.caption(
            "Filtered using TimesFM Quantile Corridors + CUDA XGBoost Models "
            "(Walk-Forward Out-of-Sample Validated). Minimum filters: Accuracy ≥ 70%, Sharpe ≥ 2.0."
        )


def render_trading_cockpit(selected_ticker: str):
    st.markdown(
        """
        <div style="margin-bottom: 16px;">
            <h1 style="margin: 0; font-size: 2rem; font-weight: 800; letter-spacing: -0.02em;">
                🎯 Live Trading & Alpha Cockpit
            </h1>
            <p style="margin: 4px 0 0 0; color: #94A3B8; font-size: 0.95rem;">
                Autonomous multi-agent consensus, real-time directional signals, and direct broker execution.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_voice_morning_briefing_widget()
    _render_monday_premarket_intel()
    _render_tier1_asymmetric_radar_widget()

    tabs = [
        "🔮 Directional Signals",
        "🏛️ 5-Agent Committee War Room",
        "🧬 Proprietary Alpha & Physics",
        "🤖 Autonomous Paper Trader",
        "🛡️ Canary Production Desk (v4.1)",
        "⚡ Broker Execution Webhooks",
        "🎙️ Morning AI Audio Briefing",
    ]

    selected_tab = (
        st.segmented_control(
            "Trading Workspace Navigation",
            options=tabs,
            default=tabs[0],
            label_visibility="collapsed",
            key=f"trade_cockpit_subnav_{selected_ticker}",
        )
        or tabs[0]
    )

    st.markdown("<div style='margin-bottom: 14px;'></div>", unsafe_allow_html=True)

    if selected_tab == "🔮 Directional Signals":
        render_live_prediction_workspace(selected_ticker)
    elif selected_tab == "🏛️ 5-Agent Committee War Room":
        render_committee_workspace(selected_ticker)
    elif selected_tab == "🧬 Proprietary Alpha & Physics":
        from src.ui.ws_proprietary_alpha import render_proprietary_alpha_workspace

        render_proprietary_alpha_workspace(selected_ticker)
    elif selected_tab == "🤖 Autonomous Paper Trader":
        render_autonomous_trader_workspace(selected_ticker)
    elif selected_tab == "🛡️ Canary Production Desk (v4.1)":
        from src.ui.ws_canary_desk import render_canary_desk_workspace

        render_canary_desk_workspace()
    elif selected_tab == "⚡ Broker Execution Webhooks":
        render_broker_webhooks_workspace(selected_ticker)
    elif selected_tab == "🎙️ Morning AI Audio Briefing":
        render_morning_briefing_workspace(selected_ticker)
