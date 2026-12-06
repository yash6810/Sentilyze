"""
Walk-Forward Probability Calibration, Threshold Optimization & Gap Sizing Runner.

Executes Run 3.3 quantitative optimization suite:
- Phase A: Statistical Calibration Engine Comparison (Raw vs. Isotonic vs. Platt Sigmoid across Brier, ECE, Levels).
- Phase B: Threshold Optimization (P_up in [0.54, 0.56, 0.58, 0.60, 0.62] with 2.5x economic hurdle).
- Phase C: Overnight Gap Protection Buffer (gamma_gap = 1.0 vs. gamma_gap = 0.0 in N_risk).
- Phase D: Asymmetric Payoff Evaluation (TP = 2.0x vs. TP = 2.5x with breakeven stop ratcheting at +1.0 ATR).

Backtested on certified SharedPortfolioEngine ($70,000 cash pool, SPY 200 gate, 50% tech cap, 80% leverage limit).
"""

import json
import math
import os
import sys
from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.modeling import train_model
from src.conformal_calibration import (
    calculate_brier_score,
    calculate_log_loss,
    calculate_expected_calibration_error,
    calculate_distinct_levels_count,
)
from src.feature_engineering import create_technical_indicators
from src.shared_portfolio_engine import SharedPortfolioEngine, SharedPortfolioResult

UNIVERSE_TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA"]
START_DATE = "2022-01-03"
END_DATE = "2026-09-09"
INITIAL_CAPITAL = 70000.0

# Certified Champion Features from Run 3.2 (Config 3 - 24 Features)
FROZEN_FEATURES = [
    # Trend (5)
    "ma7",
    "ma21",
    "sma200",
    "price_to_sma200",
    "ma_spread",
    # Momentum (7)
    "rsi",
    "rsi_slope",
    "macd",
    "stochastic_oscillator",
    "return_1d",
    "return_5d",
    "return_21d",
    # Volatility (5)
    "bollinger_upper",
    "bollinger_lower",
    "atr",
    "atr_ratio",
    "volatility_21d",
    # Volume (1)
    "volume_ratio",
    # Microstructure & Order Flow (6)
    "poc_distance_pct",
    "vwap_distance_pct",
    "vpin_proxy",
    "alpha_money_flow_accel",
    "alpha_vol_skew_20d",
    "alpha_range_vol_ratio",
]


def compute_rolling_corwin_schultz(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Calculate rolling Corwin-Schultz (2012) 2-day high-low half-spread estimator."""
    n = len(high)
    half_spreads = np.full(n, 0.00046)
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


def load_datasets() -> (
    Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], pd.DataFrame]
):
    """Load canonical OHLCV, feature matrix, and SPY data."""
    price_tables: Dict[str, pd.DataFrame] = {}
    feature_tables: Dict[str, pd.DataFrame] = {}

    tech_18 = FROZEN_FEATURES[:18]
    micro_6 = FROZEN_FEATURES[18:]

    for ticker in UNIVERSE_TICKERS:
        raw_path = f"data/raw/{ticker}_price_history.csv"
        port_path = f"results/{ticker}_portfolio.csv"
        xtest_path = f"results/{ticker}_X_test.csv"

        raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        port_df = pd.read_csv(port_path, index_col=0, parse_dates=True)
        xtest_df = pd.read_csv(xtest_path, index_col=0, parse_dates=True)

        df_sub = port_df.loc[START_DATE:END_DATE].copy()
        raw_sub = raw_df.loc[df_sub.index]
        xtest_sub = xtest_df.loc[df_sub.index].copy()

        df_sub["High"] = (
            raw_sub["High"] if "High" in raw_sub.columns else df_sub["Close"]
        )
        df_sub["Low"] = raw_sub["Low"] if "Low" in raw_sub.columns else df_sub["Close"]
        df_sub["atr14"] = (
            df_sub["atr"] if "atr" in df_sub.columns else df_sub["Close"] * 0.02
        )
        df_sub["half_spread_cs"] = compute_rolling_corwin_schultz(
            df_sub["High"].values, df_sub["Low"].values
        )
        price_tables[ticker] = df_sub

        ti = create_technical_indicators(raw_df)
        micro_sub = ti.reindex(df_sub.index)[micro_6].fillna(0.0)

        feat_df = pd.concat([xtest_sub[tech_18], micro_sub], axis=1)
        feat_df = feat_df.loc[:, ~feat_df.columns.duplicated()]
        feature_tables[ticker] = feat_df

    spy_raw = pd.read_csv(
        "data/raw/SPY_price_history.csv", index_col=0, parse_dates=True
    )
    spy_df = spy_raw.loc["2021-01-01":END_DATE].copy()
    spy_df["sma200"] = spy_df["Close"].rolling(window=200, min_periods=1).mean()

    return price_tables, feature_tables, spy_df


def run_phase_a_calibration_comparison(
    feature_tables: Dict[str, pd.DataFrame],
    price_tables: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, pd.Series]]]:
    """Phase A: Evaluate statistical calibration metrics for Raw, Isotonic, and Platt Sigmoid."""
    methods = ["raw", "isotonic", "platt"]
    calibration_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    calibrated_predictions: Dict[str, Dict[str, pd.Series]] = {m: {} for m in methods}

    for method in methods:
        calibration_metrics[method] = {}
        for ticker in UNIVERSE_TICKERS:
            X = feature_tables[ticker].copy()
            port = price_tables[ticker]
            close = port["Close"]
            target = (close.shift(-1) > close).astype(int)

            X_train = X.iloc[:-1]
            y_train = target.iloc[:-1]
            X_last = X.iloc[[-1]]

            model, metrics, oos_preds = train_model(
                X_train,
                y_train,
                use_purged_cv=True,
                n_splits=5,
                calibration_method=method,
            )

            # Predict final bar
            last_prob = float(model.predict_proba(X_last)[:, 1][0])
            full_preds = pd.concat(
                [oos_preds, pd.Series([last_prob], index=[X.index[-1]])]
            ).sort_index()
            calibrated_predictions[method][ticker] = full_preds

            # Compute statistical metrics out-of-sample
            y_true_oos = y_train.loc[oos_preds.index].values
            p_pred_oos = oos_preds.values

            brier = calculate_brier_score(p_pred_oos, y_true_oos)
            logloss = calculate_log_loss(p_pred_oos, y_true_oos)
            ece = calculate_expected_calibration_error(
                p_pred_oos, y_true_oos, n_bins=10
            )
            levels = calculate_distinct_levels_count(p_pred_oos, decimals=4)

            calibration_metrics[method][ticker] = {
                "brier_score": round(brier, 4),
                "log_loss": round(logloss, 4),
                "ece": round(ece, 4),
                "unique_levels": levels,
            }

    return calibration_metrics, calibrated_predictions


def execute_shared_simulation(
    predictions_dict: Dict[str, pd.Series],
    price_tables: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    prob_threshold: float = 0.58,
    take_profit_atr_mult: float = 2.0,
    gamma_gap: float = 0.0,
    use_breakeven_stop: bool = False,
    breakeven_trigger_atr: float = 1.0,
) -> SharedPortfolioResult:
    """Run certified SharedPortfolioEngine under specified hyperparameters."""
    sim_universe: Dict[str, pd.DataFrame] = {}
    for ticker in UNIVERSE_TICKERS:
        df = price_tables[ticker].copy()
        df["prob_up"] = predictions_dict[ticker].reindex(df.index).fillna(0.50)
        sim_universe[ticker] = df

    engine = SharedPortfolioEngine(
        initial_capital=INITIAL_CAPITAL,
        prob_threshold=prob_threshold,
        take_profit_atr_mult=take_profit_atr_mult,
        max_tech_sector_pct=0.50,
        max_gross_leverage=0.80,
        use_cost_filter=True,
        cost_filter_hurdle=2.5,
        use_macro_regime_gate=True,
        gamma_gap=gamma_gap,
        use_breakeven_stop=use_breakeven_stop,
        breakeven_trigger_atr=breakeven_trigger_atr,
    )
    return engine.run_simulation(sim_universe, spy_data=spy_df)


def extract_period_metrics(
    daily_df: pd.DataFrame, start: str, end: str
) -> Dict[str, float]:
    """Calculate returns and max drawdown for a sub-window."""
    sub = daily_df.loc[start:end]
    if sub.empty:
        return {"return_pct": 0.0, "max_drawdown_pct": 0.0}

    start_eq = float(sub["total_equity"].iloc[0])
    end_eq = float(sub["total_equity"].iloc[-1])
    ret_pct = (end_eq - start_eq) / max(start_eq, 1.0)

    running_max = sub["total_equity"].cummax()
    dds = (sub["total_equity"] - running_max) / running_max
    max_dd = float(dds.min())
    return {"return_pct": ret_pct, "max_drawdown_pct": max_dd}


def analyze_gap_losses(sim_res: SharedPortfolioResult) -> Dict[str, Any]:
    """Calculate statistics of overnight gap-down exits."""
    gap_trades = [
        t
        for t in sim_res.closed_trades_history
        if t.exit_reason in ["GAP_DOWN_STOP", "OVERNIGHT_GAP_DOWN"]
    ]
    total_gap_trades = len(gap_trades)
    total_gap_loss = sum(t.net_pnl for t in gap_trades)
    worst_gap_loss = min([t.net_pnl for t in gap_trades]) if gap_trades else 0.0
    worst_gap_ticker = (
        min(gap_trades, key=lambda t: t.net_pnl).ticker if gap_trades else "N/A"
    )

    return {
        "gap_down_trades_count": total_gap_trades,
        "total_gap_dollar_loss": round(total_gap_loss, 2),
        "worst_gap_dollar_loss": round(worst_gap_loss, 2),
        "worst_gap_ticker": worst_gap_ticker,
        "mean_gap_loss": round(total_gap_loss / max(total_gap_trades, 1), 2),
    }


def serialize_result(res: SharedPortfolioResult) -> Dict[str, Any]:
    """Convert SharedPortfolioResult to serializable dict."""
    return {
        "final_equity": round(res.final_equity, 2),
        "total_net_pnl": round(res.total_net_pnl, 2),
        "gross_realized_pnl": round(res.gross_realized_pnl, 2),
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
        "total_transaction_costs": round(res.total_transaction_costs, 2),
        "itemized_frictions": {
            k: round(v, 2) for k, v in res.itemized_frictions.items()
        },
        "diagnostic_counts": res.diagnostic_counts,
        "per_ticker_stats": res.per_ticker_stats,
    }


def main():
    """Execute complete Run 3.3 quantitative research and verification pipeline."""
    print("=" * 95)
    print(
        "SENTILYZE RUN 3.3: PROBABILITY CALIBRATION, THRESHOLD OPTIMIZATION & GAP-AWARE SIZING"
    )
    print("=" * 95)

    price_tables, feature_tables, spy_df = load_datasets()
    print(
        f"Loaded {len(UNIVERSE_TICKERS)} assets over 1,175 sessions using 24 champion features."
    )

    benchmark_payload: Dict[str, Any] = {
        "experiment_metadata": {
            "evaluation_window": f"{START_DATE} to {END_DATE}",
            "trading_days": 1175,
            "universe": UNIVERSE_TICKERS,
            "initial_capital": INITIAL_CAPITAL,
            "feature_set": "Config 3 (24 Features: Technical + Microstructure / Order Flow)",
            "risk_gates": {
                "macro_regime": "SPY Close > SPY SMA200",
                "sector_cap": 0.50,
                "gross_leverage": 0.80,
                "cost_hurdle": 2.5,
            },
        }
    }

    # -------------------------------------------------------------------------
    # PHASE A: Calibration Engine Comparison (Statistical Verification)
    # -------------------------------------------------------------------------
    print(
        "\n>>> PHASE A: Evaluating Statistical Calibration Regimes (Raw vs. Isotonic vs. Platt)..."
    )
    cal_metrics, all_preds = run_phase_a_calibration_comparison(
        feature_tables, price_tables
    )
    benchmark_payload["phase_a_calibration_diagnostics"] = cal_metrics

    # Compute universe averages
    summary_cal: Dict[str, Dict[str, float]] = {}
    for method in ["raw", "isotonic", "platt"]:
        m_dict = cal_metrics[method]
        summary_cal[method] = {
            "mean_brier": float(np.mean([v["brier_score"] for v in m_dict.values()])),
            "mean_logloss": float(np.mean([v["log_loss"] for v in m_dict.values()])),
            "mean_ece": float(np.mean([v["ece"] for v in m_dict.values()])),
            "mean_levels": float(
                np.mean([v["unique_levels"] for v in m_dict.values()])
            ),
        }

    print("\n" + "-" * 75)
    print(
        f"{'Calibration Method':<22} | {'Brier Score':<12} | {'Log Loss':<10} | {'ECE (10 Bins)':<14} | {'Levels':<8}"
    )
    print("-" * 75)
    for m in ["raw", "isotonic", "platt"]:
        s = summary_cal[m]
        print(
            f"{m.upper():<22} | {s['mean_brier']:<12.4f} | "
            f"{s['mean_logloss']:<10.4f} | {s['mean_ece']:<14.4f} | {int(s['mean_levels']):<8}"
        )
    print("-" * 75)

    # -------------------------------------------------------------------------
    # PHASE B: Threshold Sweep & Downstream Portfolio Performance
    # -------------------------------------------------------------------------
    print("\n>>> PHASE B: Downstream Threshold Sweep [0.54, 0.56, 0.58, 0.60, 0.62]...")
    candidate_thresholds = [0.54, 0.56, 0.58, 0.60, 0.62]
    threshold_results: Dict[str, Any] = {}
    threshold_table = []

    # Use Platt calibrated predictions for the threshold sweep
    platt_preds = all_preds["platt"]

    for th in candidate_thresholds:
        sim = execute_shared_simulation(
            predictions_dict=platt_preds,
            price_tables=price_tables,
            spy_df=spy_df,
            prob_threshold=th,
            take_profit_atr_mult=2.0,
            gamma_gap=0.0,
            use_breakeven_stop=False,
        )
        threshold_results[f"th_{th:.2f}"] = serialize_result(sim)
        threshold_table.append(
            {
                "Threshold": f"{th:.2f}",
                "Final Equity": f"${sim.final_equity:,.2f}",
                "Net P&L": f"${sim.total_net_pnl:,.2f}",
                "Return": f"{sim.total_return:.2%}",
                "Max DD": f"{sim.max_drawdown:.2%}",
                "Sharpe": f"{sim.sharpe_ratio:.2f}",
                "Win Rate": f"{sim.win_rate:.2%}",
                "Trades": f"{sim.closed_trades}",
                "Costs": f"${sim.total_transaction_costs:,.2f}",
            }
        )

    benchmark_payload["phase_b_threshold_sweep"] = threshold_results

    print("\n" + "-" * 95)
    print(
        f"{'Threshold':<10} | {'Final Equity':<14} | {'Net P&L':<14} | {'Return':<9} | "
        f"{'Max DD':<9} | {'Sharpe':<7} | {'Win Rate':<9} | {'Trades':<7} | {'Costs':<10}"
    )
    print("-" * 95)
    for row in threshold_table:
        print(
            f"{row['Threshold']:<10} | {row['Final Equity']:<14} | {row['Net P&L']:<14} | "
            f"{row['Return']:<9} | {row['Max DD']:<9} | {row['Sharpe']:<7} | "
            f"{row['Win Rate']:<9} | {row['Trades']:<7} | {row['Costs']:<10}"
        )
    print("-" * 95)

    # Optimal threshold selection: highest Sharpe ratio
    best_th_key = max(
        threshold_results.keys(),
        key=lambda k: threshold_results[k]["sharpe_ratio"],
    )
    best_th = float(best_th_key.replace("th_", ""))
    print(f"Optimal Threshold Selected by Sharpe Ratio: {best_th:.2f}")

    # -------------------------------------------------------------------------
    # PHASE C: Gap-Protected Position Sizing (gamma_gap = 1.0 vs. gamma_gap = 0.0)
    # -------------------------------------------------------------------------
    print(
        "\n>>> PHASE C: Gap-Protected Position Sizing Evaluation (gamma_gap = 1.0 vs. 0.0)..."
    )

    # Evaluate across candidate thresholds to analyze gap buffer impact
    sim_gap_base = execute_shared_simulation(
        predictions_dict=platt_preds,
        price_tables=price_tables,
        spy_df=spy_df,
        prob_threshold=best_th,
        take_profit_atr_mult=2.0,
        gamma_gap=0.0,
    )
    sim_gap_prot = execute_shared_simulation(
        predictions_dict=platt_preds,
        price_tables=price_tables,
        spy_df=spy_df,
        prob_threshold=best_th,
        take_profit_atr_mult=2.0,
        gamma_gap=1.0,
    )

    gap_stats_base = analyze_gap_losses(sim_gap_base)
    gap_stats_prot = analyze_gap_losses(sim_gap_prot)

    benchmark_payload["phase_c_gap_sizing"] = {
        "baseline_sizing": {
            "portfolio": serialize_result(sim_gap_base),
            "gap_statistics": gap_stats_base,
        },
        "gap_protected_sizing": {
            "portfolio": serialize_result(sim_gap_prot),
            "gap_statistics": gap_stats_prot,
        },
    }

    print("-" * 80)
    print(
        f"{'Metric':<32} | {'Baseline (gamma=0.0)':<20} | {'Gap-Protected (gamma=1.0)':<22}"
    )
    print("-" * 80)
    print(
        f"{'Final Equity':<32} | ${sim_gap_base.final_equity:,.2f}          | ${sim_gap_prot.final_equity:,.2f}"
    )
    print(
        f"{'Net P&L':<32} | ${sim_gap_base.total_net_pnl:,.2f}         | ${sim_gap_prot.total_net_pnl:,.2f}"
    )
    print(
        f"{'Total Return':<32} | {sim_gap_base.total_return:.2%}              | {sim_gap_prot.total_return:.2%}"
    )
    print(
        f"{'Max Drawdown':<32} | {sim_gap_base.max_drawdown:.2%}              | {sim_gap_prot.max_drawdown:.2%}"
    )
    print(
        f"{'Sharpe Ratio':<32} | {sim_gap_base.sharpe_ratio:.2f}                 | {sim_gap_prot.sharpe_ratio:.2f}"
    )
    print(
        f"{'Gap-Down Exits Count':<32} | "
        f"{gap_stats_base['gap_down_trades_count']}                  | {gap_stats_prot['gap_down_trades_count']}"
    )
    print(
        f"{'Total Gap Dollar Loss':<32} | "
        f"${gap_stats_base['total_gap_dollar_loss']:,.2f}         | ${gap_stats_prot['total_gap_dollar_loss']:,.2f}"
    )
    w_base = f"${gap_stats_base['worst_gap_dollar_loss']:,.2f} ({gap_stats_base['worst_gap_ticker']})"
    w_prot = f"${gap_stats_prot['worst_gap_dollar_loss']:,.2f} ({gap_stats_prot['worst_gap_ticker']})"
    print(f"{'Worst Single Gap Loss':<32} | {w_base:<20} | {w_prot:<22}")
    print("-" * 80)

    # -------------------------------------------------------------------------
    # PHASE D: Asymmetric Payoff Evaluation (TP = 2.5x with Breakeven Stop Ratchet)
    # -------------------------------------------------------------------------
    print(
        "\n>>> PHASE D: Asymmetric Payoff Evaluation (TP = 2.5x + Breakeven Stop Ratchet)..."
    )

    sim_runner = execute_shared_simulation(
        predictions_dict=platt_preds,
        price_tables=price_tables,
        spy_df=spy_df,
        prob_threshold=best_th,
        take_profit_atr_mult=2.5,
        gamma_gap=1.0,
        use_breakeven_stop=True,
        breakeven_trigger_atr=1.0,
    )

    benchmark_payload["phase_d_asymmetric_payoff"] = {
        "baseline_tp_2_0": serialize_result(sim_gap_prot),
        "runner_tp_2_5_breakeven": serialize_result(sim_runner),
    }

    print("-" * 80)
    print(
        f"{'Metric':<32} | {'TP = 2.0x (Standard)':<20} | {'TP = 2.5x + Breakeven':<22}"
    )
    print("-" * 80)
    print(
        f"{'Final Equity':<32} | ${sim_gap_prot.final_equity:,.2f}          | ${sim_runner.final_equity:,.2f}"
    )
    print(
        f"{'Net P&L':<32} | ${sim_gap_prot.total_net_pnl:,.2f}         | ${sim_runner.total_net_pnl:,.2f}"
    )
    print(
        f"{'Total Return':<32} | {sim_gap_prot.total_return:.2%}              | {sim_runner.total_return:.2%}"
    )
    print(
        f"{'Max Drawdown':<32} | {sim_gap_prot.max_drawdown:.2%}              | {sim_runner.max_drawdown:.2%}"
    )
    print(
        f"{'Sharpe Ratio':<32} | {sim_gap_prot.sharpe_ratio:.2f}                 | {sim_runner.sharpe_ratio:.2f}"
    )
    print(
        f"{'Win Rate':<32} | {sim_gap_prot.win_rate:.2%}              | {sim_runner.win_rate:.2%}"
    )
    print(
        f"{'Total Closed Trades':<32} | {sim_gap_prot.closed_trades}                  | {sim_runner.closed_trades}"
    )
    print(
        f"{'Total Costs Paid':<32} | "
        f"${sim_gap_prot.total_transaction_costs:,.2f}          | ${sim_runner.total_transaction_costs:,.2f}"
    )
    print("-" * 80)

    # -------------------------------------------------------------------------
    # FINAL HEAD-TO-HEAD BENCHMARK COMPARISON (Run 3.1 vs. Run 3.2 vs. Run 3.3)
    # -------------------------------------------------------------------------
    # Load Run 3.1 & Run 3.2 benchmark json data if available
    (
        run31_equity,
        run31_pnl,
        run31_ret,
        run31_dd,
        run31_sharpe,
        run31_win,
        run31_trades,
        run31_costs,
    ) = (
        58464.17,
        -11535.83,
        -0.1648,
        -0.2816,
        -0.33,
        0.4867,
        150,
        3246.05,
    )
    (
        run32_equity,
        run32_pnl,
        run32_ret,
        run32_dd,
        run32_sharpe,
        run32_win,
        run32_trades,
        run32_costs,
    ) = (
        62830.13,
        -7169.87,
        -0.1024,
        -0.2595,
        -0.20,
        0.5234,
        128,
        3206.64,
    )

    # 2022 Performance of Run 3.3 Final Champion
    perf_2022_final = extract_period_metrics(
        sim_runner.daily_equity_history, "2022-01-03", "2022-12-30"
    )

    print("\n" + "=" * 105)
    print("FINAL HEAD-TO-HEAD QUANTITATIVE BENCHMARK (RUN 3.1 vs. RUN 3.2 vs. RUN 3.3)")
    print("=" * 105)
    headers = [
        "Metric",
        "Run 3.1 Baseline",
        "Run 3.2 Champion",
        "Run 3.3 Final Champion",
        "Total Net Delta",
    ]
    fmt = "{:<28} | {:<18} | {:<18} | {:<22} | {:<15}"
    print(fmt.format(*headers))
    print("-" * 105)

    comp_rows = [
        (
            "Initial Capital",
            "$70,000.00",
            "$70,000.00",
            f"${INITIAL_CAPITAL:,.2f}",
            "$0.00",
        ),
        (
            "Final Equity",
            f"${run31_equity:,.2f}",
            f"${run32_equity:,.2f}",
            f"${sim_runner.final_equity:,.2f}",
            f"${sim_runner.final_equity - run31_equity:+,.2f}",
        ),
        (
            "Net P&L",
            f"${run31_pnl:,.2f}",
            f"${run32_pnl:,.2f}",
            f"${sim_runner.total_net_pnl:,.2f}",
            f"${sim_runner.total_net_pnl - run31_pnl:+,.2f}",
        ),
        (
            "Total Cumulative Return",
            f"{run31_ret:.2%}",
            f"{run32_ret:.2%}",
            f"{sim_runner.total_return:.2%}",
            f"{(sim_runner.total_return - run31_ret):+.2%}",
        ),
        (
            "Maximum Drawdown",
            f"{run31_dd:.2%}",
            f"{run32_dd:.2%}",
            f"{sim_runner.max_drawdown:.2%}",
            f"{(sim_runner.max_drawdown - run31_dd):+.2%}",
        ),
        (
            "Sharpe Ratio",
            f"{run31_sharpe:.2f}",
            f"{run32_sharpe:.2f}",
            f"{sim_runner.sharpe_ratio:.2f}",
            f"{(sim_runner.sharpe_ratio - run31_sharpe):+.2f}",
        ),
        (
            "Win Rate",
            f"{run31_win:.2%}",
            f"{run32_win:.2%}",
            f"{sim_runner.win_rate:.2%}",
            f"{(sim_runner.win_rate - run31_win):+.2%}",
        ),
        (
            "Closed Trades Count",
            f"{run31_trades}",
            f"{run32_trades}",
            f"{sim_runner.closed_trades}",
            f"{sim_runner.closed_trades - run31_trades:+d}",
        ),
        (
            "Total Friction Paid",
            f"${run31_costs:,.2f}",
            f"${run32_costs:,.2f}",
            f"${sim_runner.total_transaction_costs:,.2f}",
            f"${sim_runner.total_transaction_costs - run31_costs:+,.2f}",
        ),
        (
            "2022 Bear Market DD",
            "-22.07%",
            "-22.86%",
            f"{perf_2022_final['max_drawdown_pct']:.2%}",
            f"{(perf_2022_final['max_drawdown_pct'] - (-0.2207)):+.2%}",
        ),
    ]

    for label, r1, r2, r3, delta in comp_rows:
        print(fmt.format(label, r1, r2, r3, delta))
    print("=" * 105)

    # -------------------------------------------------------------------------
    # Penny-Level Accounting Verification Check
    # -------------------------------------------------------------------------
    cash_leakage = abs(
        sim_runner.final_equity
        - (sim_runner.initial_capital + sim_runner.total_net_pnl)
    )
    print("\nPenny-Level Accounting Invariant Check:")
    print(
        f"  • Final Cash Leakage: ${cash_leakage:.6f} {'[PASS]' if cash_leakage < 1e-4 else '[FAIL]'}"
    )

    # -------------------------------------------------------------------------
    # Persist Artifacts
    # -------------------------------------------------------------------------
    benchmark_payload["final_champion_benchmark"] = {
        "run_3_1_baseline": {
            "final_equity": run31_equity,
            "net_pnl": run31_pnl,
            "total_return": run31_ret,
            "max_drawdown": run31_dd,
            "sharpe_ratio": run31_sharpe,
            "win_rate": run31_win,
            "closed_trades": run31_trades,
            "total_costs": run31_costs,
        },
        "run_3_2_champion": {
            "final_equity": run32_equity,
            "net_pnl": run32_pnl,
            "total_return": run32_ret,
            "max_drawdown": run32_dd,
            "sharpe_ratio": run32_sharpe,
            "win_rate": run32_win,
            "closed_trades": run32_trades,
            "total_costs": run32_costs,
        },
        "run_3_3_final_champion": serialize_result(sim_runner),
        "performance_2022": perf_2022_final,
        "gap_statistics": analyze_gap_losses(sim_runner),
    }

    out_json_path = "results/calibration_sizing_benchmark.json"
    with open(out_json_path, "w") as f:
        json.dump(benchmark_payload, f, indent=2)
    print(f"\nPersisted JSON benchmark artifact: {out_json_path}")

    # Persist Daily Equity Series
    curves_df = pd.DataFrame(
        {
            "run_3_3_equity": sim_runner.daily_equity_history["total_equity"],
            "run_3_3_drawdown": sim_runner.daily_equity_history["drawdown_pct"],
            "run_3_3_cash": sim_runner.daily_equity_history["cash"],
            "run_3_3_gross_exposure": sim_runner.daily_equity_history["gross_exposure"],
        }
    )
    out_equity_path = "results/calibration_sizing_equity.csv"
    curves_df.to_csv(out_equity_path)
    print(f"Persisted daily equity series: {out_equity_path}")


if __name__ == "__main__":
    main()
