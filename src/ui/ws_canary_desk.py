"""
Canary Production Desk (v4.1) Streamlit Workspace (src/ui/ws_canary_desk.py).

Displays isolated Canary paper trading state from `results/canary_paper_portfolio.json`
and `results/canary_executed_trades.csv`, including open positions with Stop-Loss,
Breakeven Ratchet status, Take-Profit levels, GICS Sector Exposure, and the
4 Real-Money Graduation Gates over the 120-day forward window.
"""

import pandas as pd
import streamlit as st
from src.canary_trader import get_canary_telemetry


def render_canary_desk_workspace():
    """Render the Canary Production Desk (v4.1) telemetry panel."""
    st.markdown("### 🛡️ Canary Production Desk (v4.1)")
    st.caption(
        "Isolated $70,000.00 forward Canary paper portfolio executing certified Run 4.1 gates "
        "(SPY 200 SMA, Platt Sigmoid calibration, 2.5x cost hurdle, 50% GICS sector cap, 80% gross leverage)."
    )

    telemetry = get_canary_telemetry()
    if telemetry.get("status") != "ACTIVE":
        st.warning(
            "Canary ledger not initialized yet. Run `python scripts/run_canary_paper_session.py --execute-paper`."
        )
        return

    # 1. Top Portfolio KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    cum_pnl = telemetry["cumulative_net_pnl"]
    c1.metric(
        "💰 Total Equity",
        f"${telemetry['total_equity']:,.2f}",
        delta=f"${cum_pnl:+,.2f}",
    )
    c2.metric("💵 Available Cash", f"${telemetry['cash']:,.2f}")
    c3.metric("📦 Holdings Value", f"${telemetry['holdings_value']:,.2f}")
    c4.metric(
        "⚖️ Gross Exposure",
        f"{telemetry['gross_exposure']:.2%}",
        delta="Ceiling: 80.00%",
    )
    c5.metric(
        "📈 Net Realized P&L",
        f"${telemetry['net_realized_pnl']:,.2f}",
        delta=f"{telemetry['closed_trades_count']} closed",
    )

    st.markdown("---")

    # 2. 4 Real-Money Graduation Gates (120-Day Forward Window)
    st.markdown("#### 🎓 Real-Money Graduation Gates (120-Day Forward Window)")
    gates = telemetry["graduation_gates"]
    g1, g2, g3, g4 = st.columns(4)

    pnl_gate = gates["cumulative_net_pnl"]
    g1.metric(
        f"{'🟢' if pnl_gate['passed'] else '🟡'} 1. Cumulative Net P&L",
        f"${pnl_gate['value']:,.2f}",
        delta=f"Target: {pnl_gate['target']}",
    )

    dd_gate = gates["max_drawdown"]
    g2.metric(
        f"{'🟢' if dd_gate['passed'] else '🔴'} 2. Max Drawdown",
        f"{dd_gate['value']:.2%}",
        delta=f"Target: {dd_gate['target']}",
    )

    pf_gate = gates["profit_factor"]
    g3.metric(
        f"{'🟢' if pf_gate['passed'] else '🟡'} 3. Profit Factor",
        f"{pf_gate['value']:.2f}",
        delta=f"Target: {pf_gate['target']}",
    )

    psr_gate = gates["forward_psr"]
    g4.metric(
        f"{'🟢' if psr_gate['passed'] else '🟡'} 4. Forward PSR(>0)",
        f"{psr_gate['value']:.2%}",
        delta=f"Target: {psr_gate['target']}",
    )

    st.markdown("---")

    # 3. Open Positions & GICS Sector Concentration
    col_pos, col_sec = st.columns([2.2, 1.0])

    with col_pos:
        st.markdown("#### 📊 Open Canary Positions & Protective Stops")
        positions = telemetry["open_positions"]
        if positions:
            df_pos = pd.DataFrame(positions)
            df_pos["Breakeven Ratchet"] = df_pos["breakeven_locked"].apply(
                lambda x: "🟢 LOCKED (+1.0x ATR)" if x else "🟡 ARMED"
            )
            display_df = df_pos[
                [
                    "ticker",
                    "sector",
                    "shares",
                    "entry_price",
                    "current_price",
                    "unrealized_pnl",
                    "trailing_stop_price",
                    "Breakeven Ratchet",
                    "take_profit_price",
                ]
            ].rename(
                columns={
                    "ticker": "Ticker",
                    "sector": "Sector",
                    "shares": "Shares",
                    "entry_price": "Entry ($)",
                    "current_price": "Current ($)",
                    "unrealized_pnl": "Unrealized P&L ($)",
                    "trailing_stop_price": "Stop-Loss ($)",
                    "take_profit_price": "Take-Profit ($)",
                }
            )
            st.dataframe(
                display_df.style.format(
                    {
                        "Entry ($)": "${:,.2f}",
                        "Current ($)": "${:,.2f}",
                        "Unrealized P&L ($)": "${:+,.2f}",
                        "Stop-Loss ($)": "${:,.2f}",
                        "Take-Profit ($)": "${:,.2f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No open Canary positions currently held.")

    with col_sec:
        st.markdown("#### 🏛️ GICS Sector Exposure (50% Cap)")
        sec_exp = telemetry["sector_exposure"]
        if sec_exp:
            sec_rows = [
                {
                    "Sector": sec,
                    "Value ($)": info["value"],
                    "Weight": f"{info['pct']:.2%}",
                    "Cap Status": "🟢 OK" if info["within_cap"] else "🔴 BREACH",
                }
                for sec, info in sec_exp.items()
            ]
            st.dataframe(
                pd.DataFrame(sec_rows), use_container_width=True, hide_index=True
            )
        else:
            st.info("0.00% deployed across all GICS sectors.")

    # 4. Closed Trades Expander
    with st.expander(
        f"📜 Canary Closed Trade Blotter ({telemetry['closed_trades_count']} trades)",
        expanded=False,
    ):
        if telemetry["closed_trades"]:
            st.dataframe(
                pd.DataFrame(telemetry["closed_trades"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No closed Canary trades recorded yet.")
