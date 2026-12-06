"""
Hardened Shared Portfolio Engine Comparison Runner (scripts/run_hardened_baseline_comparison.py).

Executes the Run 3.1 verification gate comparing:
1. Run 2 Shared Engine Baseline (Unfiltered, 0.58 threshold, 2.0x TP)
2. Hardened Shared Baseline (Run 2 Engine + Cost Hurdle + SPY 200 Gate + Sector Cap + Leverage Ceiling)

Across the canonical 1,175-day dataset (2022-01-03 to 2026-09-09) on the 7 mega-cap assets:
NVDA, AAPL, MSFT, GOOGL, META, AMZN, TSLA starting at $70,000 initial capital.
"""

import json
import math
import os
import sys
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shared_portfolio_engine import SharedPortfolioEngine, SharedPortfolioResult

UNIVERSE_TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA"]
START_DATE = "2022-01-03"
END_DATE = "2026-09-09"
INITIAL_CAPITAL = 70000.0


def compute_rolling_corwin_schultz(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Calculate rolling Corwin-Schultz (2012) 2-day high-low half-spread estimator.

    Args:
        high: Array of bar high prices.
        low: Array of bar low prices.

    Returns:
        Array of estimated half-spread fractions (clipped to [0.0001, 0.01]).
    """
    n = len(high)
    half_spreads = np.full(n, 0.00046)  # Default 4.6 bps
    c = 3.0 - 2.0 * math.sqrt(2.0)

    for i in range(1, n):
        h0, h1 = high[i - 1], high[i]
        l0, l1 = low[i - 1], low[i]
        if (
            l0 <= 0
            or l1 <= 0
            or math.isnan(h0)
            or math.isnan(h1)
            or math.isnan(l0)
            or math.isnan(l1)
        ):
            continue

        beta = (math.log(max(h1, 1e-6) / max(l1, 1e-6))) ** 2 + (
            math.log(max(h0, 1e-6) / max(l0, 1e-6))
        ) ** 2
        gamma = (math.log(max(h1, h0) / min(l1, l0))) ** 2
        alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / c - math.sqrt(gamma / c)

        if alpha > 0 and not math.isnan(alpha):
            spread = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
            half_spreads[i] = float(np.clip(spread / 2.0, 0.0001, 0.01))

    return half_spreads


def load_canonical_data() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Load canonical OHLCV, indicator, and signal data for the 7 assets and SPY.

    Returns:
        Tuple of (universe_dict, spy_df).
    """
    universe_data: Dict[str, pd.DataFrame] = {}

    for ticker in UNIVERSE_TICKERS:
        raw_path = f"data/raw/{ticker}_price_history.csv"
        port_path = f"results/{ticker}_portfolio.csv"

        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Missing raw price history: {raw_path}")
        if not os.path.exists(port_path):
            raise FileNotFoundError(f"Missing portfolio results: {port_path}")

        raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        port_df = pd.read_csv(port_path, index_col=0, parse_dates=True)

        # Slice to canonical window
        df_sub = port_df.loc[START_DATE:END_DATE].copy()
        raw_sub = raw_df.loc[df_sub.index]

        # Ensure High and Low are present
        if "High" in raw_sub.columns and "Low" in raw_sub.columns:
            df_sub["High"] = raw_sub["High"]
            df_sub["Low"] = raw_sub["Low"]
        else:
            df_sub["High"] = df_sub["Close"]
            df_sub["Low"] = df_sub["Close"]

        # Ensure ATR is present
        if "atr" in df_sub.columns:
            df_sub["atr14"] = df_sub["atr"]
        elif "atr14" not in df_sub.columns:
            df_sub["atr14"] = df_sub["Close"] * 0.02

        # Compute rolling Corwin-Schultz half-spread
        hs = compute_rolling_corwin_schultz(df_sub["High"].values, df_sub["Low"].values)
        df_sub["half_spread_cs"] = hs

        universe_data[ticker] = df_sub

    # Load SPY for Macro Regime Gate
    spy_path = "data/raw/SPY_price_history.csv"
    if not os.path.exists(spy_path):
        raise FileNotFoundError(f"Missing SPY price history: {spy_path}")

    spy_raw = pd.read_csv(spy_path, index_col=0, parse_dates=True)
    # Ensure sufficient lookback for 200 SMA
    spy_df = spy_raw.loc["2021-01-01":END_DATE].copy()
    spy_df["sma200"] = spy_df["Close"].rolling(window=200, min_periods=1).mean()

    return universe_data, spy_df


def extract_period_metrics(
    daily_df: pd.DataFrame, start: str, end: str
) -> Dict[str, float]:
    """Calculate returns and max drawdown for a specific date subset."""
    sub = daily_df.loc[start:end]
    if sub.empty:
        return {
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "start_equity": 0.0,
            "end_equity": 0.0,
        }

    start_eq = float(sub["total_equity"].iloc[0])
    end_eq = float(sub["total_equity"].iloc[-1])
    ret_pct = (end_eq - start_eq) / max(start_eq, 1.0)

    running_max = sub["total_equity"].cummax()
    dds = (sub["total_equity"] - running_max) / running_max
    max_dd = float(dds.min())

    return {
        "start_equity": start_eq,
        "end_equity": end_eq,
        "return_pct": ret_pct,
        "max_drawdown_pct": max_dd,
    }


def serialize_result(res: SharedPortfolioResult) -> Dict[str, Any]:
    """Serialize SharedPortfolioResult into JSON-compatible dictionary."""
    return {
        "initial_capital": res.initial_capital,
        "final_equity": round(res.final_equity, 2),
        "total_net_pnl": round(res.total_net_pnl, 2),
        "total_return": round(res.total_return, 4),
        "annualized_return": round(res.annualized_return, 4),
        "max_drawdown": round(res.max_drawdown, 4),
        "sharpe_ratio": round(res.sharpe_ratio, 4),
        "sortino_ratio": round(res.sortino_ratio, 4),
        "calmar_ratio": round(res.calmar_ratio, 4),
        "total_trades": res.total_trades,
        "closed_trades": res.closed_trades,
        "terminal_open_trades": res.terminal_open_trades,
        "win_rate": round(res.win_rate, 4),
        "gross_realized_pnl": round(res.gross_realized_pnl, 2),
        "net_realized_pnl": round(res.net_realized_pnl, 2),
        "terminal_gross_unrealized": round(res.terminal_gross_unrealized, 2),
        "terminal_entry_costs": round(res.terminal_entry_costs, 2),
        "terminal_net_unrealized": round(res.terminal_net_unrealized, 2),
        "total_transaction_costs": round(res.total_transaction_costs, 2),
        "itemized_frictions": {
            k: round(v, 2) for k, v in res.itemized_frictions.items()
        },
        "diagnostic_counts": res.diagnostic_counts,
        "per_ticker_stats": res.per_ticker_stats,
    }


def main():
    """Execute benchmark comparison and generate reporting outputs."""
    print("=" * 80)
    print("SENTILYZE RUN 3.1: SHARED PORTFOLIO BENCHMARK VERIFICATION")
    print("=" * 80)

    universe_data, spy_df = load_canonical_data()
    print(f"Loaded {len(universe_data)} universe assets across 1,175 trading days.")

    # -------------------------------------------------------------------------
    # 1. Run 2 Shared Engine Baseline (Unfiltered, 0.58 threshold, 2.0x TP)
    # -------------------------------------------------------------------------
    print("\nExecuting Configuration 1: Run 2 Shared Engine Baseline...")
    engine_baseline = SharedPortfolioEngine(
        initial_capital=INITIAL_CAPITAL,
        prob_threshold=0.58,
        take_profit_atr_mult=2.0,
        max_tech_sector_pct=1.0,
        max_gross_leverage=1.0,
        use_cost_filter=False,
        use_macro_regime_gate=False,
    )
    res_baseline = engine_baseline.run_simulation(universe_data, spy_data=spy_df)

    # -------------------------------------------------------------------------
    # 2. Hardened Shared Baseline (Cost Hurdle + Macro Gate + Sector Cap + Leverage Cap)
    # -------------------------------------------------------------------------
    print("Executing Configuration 2: Hardened Shared Baseline (Run 3.1)...")
    engine_hardened = SharedPortfolioEngine(
        initial_capital=INITIAL_CAPITAL,
        prob_threshold=0.58,
        take_profit_atr_mult=2.0,
        max_tech_sector_pct=0.50,
        max_gross_leverage=0.80,
        use_cost_filter=True,
        cost_filter_hurdle=2.5,
        use_macro_regime_gate=True,
    )
    res_hardened = engine_hardened.run_simulation(universe_data, spy_data=spy_df)

    # -------------------------------------------------------------------------
    # 2022 Drawdown Sub-Period Analysis (2022-01-03 to 2022-12-30)
    # -------------------------------------------------------------------------
    base_2022 = extract_period_metrics(
        res_baseline.daily_equity_history, "2022-01-03", "2022-12-30"
    )
    hard_2022 = extract_period_metrics(
        res_hardened.daily_equity_history, "2022-01-03", "2022-12-30"
    )

    # -------------------------------------------------------------------------
    # Display Head-to-Head Comparison Table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 85)
    print(
        f"{'Metric':<32} | {'Run 2 Baseline':<20} | {'Hardened Baseline':<20} | {'Delta':<10}"
    )
    print("-" * 85)
    metrics_to_show = [
        (
            "Initial Capital",
            f"${res_baseline.initial_capital:,.2f}",
            f"${res_hardened.initial_capital:,.2f}",
            "$0.00",
        ),
        (
            "Final Equity",
            f"${res_baseline.final_equity:,.2f}",
            f"${res_hardened.final_equity:,.2f}",
            f"${res_hardened.final_equity - res_baseline.final_equity:+,.2f}",
        ),
        (
            "Net P&L",
            f"${res_baseline.total_net_pnl:,.2f}",
            f"${res_hardened.total_net_pnl:,.2f}",
            f"${res_hardened.total_net_pnl - res_baseline.total_net_pnl:+,.2f}",
        ),
        (
            "Total Return",
            f"{res_baseline.total_return:.2%}",
            f"{res_hardened.total_return:.2%}",
            f"{(res_hardened.total_return - res_baseline.total_return):+.2%}",
        ),
        (
            "Annualized Return",
            f"{res_baseline.annualized_return:.2%}",
            f"{res_hardened.annualized_return:.2%}",
            f"{(res_hardened.annualized_return - res_baseline.annualized_return):+.2%}",
        ),
        (
            "Max Drawdown",
            f"{res_baseline.max_drawdown:.2%}",
            f"{res_hardened.max_drawdown:.2%}",
            f"{(res_hardened.max_drawdown - res_baseline.max_drawdown):+.2%}",
        ),
        (
            "Sharpe Ratio",
            f"{res_baseline.sharpe_ratio:.2f}",
            f"{res_hardened.sharpe_ratio:.2f}",
            f"{(res_hardened.sharpe_ratio - res_baseline.sharpe_ratio):+.2f}",
        ),
        (
            "Sortino Ratio",
            f"{res_baseline.sortino_ratio:.2f}",
            f"{res_hardened.sortino_ratio:.2f}",
            f"{(res_hardened.sortino_ratio - res_baseline.sortino_ratio):+.2f}",
        ),
        (
            "Calmar Ratio",
            f"{res_baseline.calmar_ratio:.2f}",
            f"{res_hardened.calmar_ratio:.2f}",
            f"{(res_hardened.calmar_ratio - res_baseline.calmar_ratio):+.2f}",
        ),
        (
            "Total Trades",
            f"{res_baseline.total_trades}",
            f"{res_hardened.total_trades}",
            f"{res_hardened.total_trades - res_baseline.total_trades:+d}",
        ),
        (
            "Closed Trades",
            f"{res_baseline.closed_trades}",
            f"{res_hardened.closed_trades}",
            f"{res_hardened.closed_trades - res_baseline.closed_trades:+d}",
        ),
        (
            "Terminal Open Trades",
            f"{res_baseline.terminal_open_trades}",
            f"{res_hardened.terminal_open_trades}",
            f"{res_hardened.terminal_open_trades - res_baseline.terminal_open_trades:+d}",
        ),
        (
            "Win Rate",
            f"{res_baseline.win_rate:.2%}",
            f"{res_hardened.win_rate:.2%}",
            f"{(res_hardened.win_rate - res_baseline.win_rate):+.2%}",
        ),
        (
            "Total Transaction Costs",
            f"${res_baseline.total_transaction_costs:,.2f}",
            f"${res_hardened.total_transaction_costs:,.2f}",
            f"${res_hardened.total_transaction_costs - res_baseline.total_transaction_costs:+,.2f}",
        ),
        (
            "2022 Cal Year Return",
            f"{base_2022['return_pct']:.2%}",
            f"{hard_2022['return_pct']:.2%}",
            f"{(hard_2022['return_pct'] - base_2022['return_pct']):+.2%}",
        ),
        (
            "2022 Max Drawdown",
            f"{base_2022['max_drawdown_pct']:.2%}",
            f"{hard_2022['max_drawdown_pct']:.2%}",
            f"{(hard_2022['max_drawdown_pct'] - base_2022['max_drawdown_pct']):+.2%}",
        ),
    ]
    for label, base_v, hard_v, delta_v in metrics_to_show:
        print(f"{label:<32} | {base_v:<20} | {hard_v:<20} | {delta_v:<10}")
    print("=" * 85)

    print("\n--- Diagnostic Gate Suppressions (Hardened Baseline) ---")
    for reason, count in res_hardened.diagnostic_counts.items():
        print(f"  • {reason:<28}: {count}")

    # -------------------------------------------------------------------------
    # Penny-Level Accounting Verification Check
    # -------------------------------------------------------------------------
    base_leakage = abs(
        res_baseline.final_equity
        - (res_baseline.initial_capital + res_baseline.total_net_pnl)
    )
    hard_leakage = abs(
        res_hardened.final_equity
        - (res_hardened.initial_capital + res_hardened.total_net_pnl)
    )
    print("\nAccounting Invariant Check:")
    print(
        f"  • Run 2 Baseline Cash Leakage: ${base_leakage:.6f} {'[PASS]' if base_leakage < 1e-4 else '[FAIL]'}"
    )
    print(
        f"  • Hardened Baseline Cash Leakage: ${hard_leakage:.6f} {'[PASS]' if hard_leakage < 1e-4 else '[FAIL]'}"
    )

    # -------------------------------------------------------------------------
    # Persist JSON Artifact
    # -------------------------------------------------------------------------
    comparison_payload = {
        "benchmark_metadata": {
            "window": f"{START_DATE} to {END_DATE}",
            "trading_days": 1175,
            "universe": UNIVERSE_TICKERS,
            "initial_capital": INITIAL_CAPITAL,
            "risk_fraction_per_trade": 0.02,
            "cost_filter_hurdle": 2.5,
            "macro_regime_filter": "SPY Close > SPY SMA200",
            "sector_exposure_cap": 0.50,
            "leverage_ceiling": 0.80,
        },
        "run_2_baseline": serialize_result(res_baseline),
        "hardened_baseline": serialize_result(res_hardened),
        "period_analysis_2022": {
            "run_2_baseline": base_2022,
            "hardened_baseline": hard_2022,
        },
    }

    out_json_path = "results/hardened_baseline_comparison.json"
    with open(out_json_path, "w") as f:
        json.dump(comparison_payload, f, indent=2)
    print(f"\nSaved comparison JSON artifact: {out_json_path}")

    # Persist Daily Equity Series
    curves_df = pd.DataFrame(
        {
            "baseline_equity": res_baseline.daily_equity_history["total_equity"],
            "hardened_equity": res_hardened.daily_equity_history["total_equity"],
            "baseline_drawdown": res_baseline.daily_equity_history["drawdown_pct"],
            "hardened_drawdown": res_hardened.daily_equity_history["drawdown_pct"],
        }
    )
    out_equity_path = "results/hardened_baseline_equity.csv"
    curves_df.to_csv(out_equity_path)
    print(f"Saved daily equity curves: {out_equity_path}")


if __name__ == "__main__":
    main()
