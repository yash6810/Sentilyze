"""
Standardized Multi-Agent Committee Attribution & Hedge Algorithm Experiment Runner (Run 3.4).

Evaluates 4 Committee Architectures across 7 Benchmark Equities (1,175 Days, $70,000 Capital):
1. Config A: Quantitative Base Model Only (Run 3.3 Champion alone).
2. Config B: Base Model + Technical Alpha & Price Scout (Momentum & Breakout Confirmation).
3. Config C: Base Model + Full 4-Agent Committee (Static Weights: 0.35 / 0.25 / 0.20 / 0.20).
4. Config D: Base Model + Dynamic Hedge Algorithm Committee (Multiplicative Weights Update).

Outputs:
- results/committee_attribution_benchmark.json (Itemized metrics, weight trajectories, attribution)
- results/committee_attribution_equity.csv (Daily equity curves across all 4 configs)
- docs/research/run_3_4_committee_attribution.md (Forensic research deliverable)
"""

import json
import math
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from src.agent_committee import (
    HedgeWeightCalibrator,
    convene_trading_committee,
    evaluate_specialist_convictions,
)
from src.feature_engineering import create_technical_indicators
from src.modeling import train_model
from src.shared_portfolio_engine import (
    SharedPortfolioEngine,
    SharedPortfolioResult,
)

# Canonical Configuration Constants
UNIVERSE_TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA"]
START_DATE = "2022-01-03"
END_DATE = "2026-09-09"
INITIAL_CAPITAL = 70000.0

FROZEN_FEATURES = [
    # 18 Pure Technical Features
    "ma7",
    "ma21",
    "sma200",
    "price_to_sma200",
    "ma_spread",
    "rsi",
    "rsi_slope",
    "macd",
    "stochastic_oscillator",
    "return_1d",
    "return_5d",
    "return_21d",
    "bollinger_upper",
    "bollinger_lower",
    "atr",
    "atr_ratio",
    "volatility_21d",
    "volume_ratio",
    # 6 Microstructure / Order Flow Features
    "poc_distance_pct",
    "vwap_distance_pct",
    "vpin_proxy",
    "alpha_money_flow_accel",
    "alpha_vol_skew_20d",
    "alpha_range_vol_ratio",
]


def compute_rolling_corwin_schultz(
    highs: np.ndarray, lows: np.ndarray, window: int = 14
) -> np.ndarray:
    """Calculate rolling 14-day Corwin-Schultz (2012) bid-ask half-spread estimate."""
    n = len(highs)
    half_spreads = np.full(n, 0.0005, dtype=np.float64)
    c = 3.0 - 2.0 * math.sqrt(2.0)

    for i in range(1, n):
        h0, l0 = highs[i - 1], lows[i - 1]
        h1, l1 = highs[i], lows[i]

        beta = (math.log(max(h1, 1e-6) / max(l1, 1e-6))) ** 2 + (
            math.log(max(h0, 1e-6) / max(l0, 1e-6))
        ) ** 2
        gamma = (math.log(max(h1, h0) / min(l1, l0))) ** 2
        alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / c - math.sqrt(gamma / c)

        if alpha > 0 and not math.isnan(alpha):
            spread = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
            half_spreads[i] = float(np.clip(spread / 2.0, 0.0001, 0.01))

    return half_spreads


def load_datasets() -> Tuple[
    Dict[str, pd.DataFrame],
    Dict[str, pd.DataFrame],
    Dict[str, pd.Series],
    pd.DataFrame,
]:
    """Load canonical OHLCV, feature matrix, sentiment scores, and SPY data."""
    price_tables: Dict[str, pd.DataFrame] = {}
    feature_tables: Dict[str, pd.DataFrame] = {}
    sentiment_series: Dict[str, pd.Series] = {}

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

        # Extract sentiment score
        if "mean_sentiment_score" in xtest_sub.columns:
            sentiment_series[ticker] = xtest_sub["mean_sentiment_score"].fillna(0.0)
        else:
            sentiment_series[ticker] = pd.Series(0.0, index=df_sub.index)

    spy_raw = pd.read_csv(
        "data/raw/SPY_price_history.csv", index_col=0, parse_dates=True
    )
    spy_df = spy_raw.loc["2021-01-01":END_DATE].copy()
    spy_df["sma200"] = spy_df["Close"].rolling(window=200, min_periods=1).mean()

    return price_tables, feature_tables, sentiment_series, spy_df


def train_platt_base_models(
    feature_tables: Dict[str, pd.DataFrame],
    price_tables: Dict[str, pd.DataFrame],
) -> Dict[str, pd.Series]:
    """Train 24-feature XGBoost with 5-fold CPCV and Platt Sigmoid calibration."""
    base_predictions: Dict[str, pd.Series] = {}

    for ticker in UNIVERSE_TICKERS:
        X = feature_tables[ticker].copy()
        port = price_tables[ticker]
        close = port["Close"]
        target = (close.shift(-1) > close).astype(int)

        X_train = X.iloc[:-1]
        y_train = target.iloc[:-1]
        X_last = X.iloc[[-1]]

        model, _, oos_preds = train_model(
            X_train,
            y_train,
            use_purged_cv=True,
            n_splits=5,
            calibration_method="platt",
        )

        last_prob = float(model.predict_proba(X_last)[:, 1][0])
        full_preds = pd.concat(
            [oos_preds, pd.Series([last_prob], index=[X.index[-1]])]
        ).sort_index()

        base_predictions[ticker] = full_preds

    return base_predictions


def execute_shared_simulation(
    predictions_dict: Dict[str, pd.Series],
    price_tables: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    prob_threshold: float = 0.62,
    take_profit_atr_mult: float = 2.5,
    gamma_gap: float = 1.0,
    use_breakeven_stop: bool = True,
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


def benchmark_deliberation_latency(
    n_iterations: int = 1000,
) -> Dict[str, float]:
    """Verify average execution latency is <50 ms over n_iterations."""
    latencies: List[float] = []
    cal = HedgeWeightCalibrator()

    # Warm-up 10 iterations
    for _ in range(10):
        convene_trading_committee(
            ticker="NVDA",
            spot_price=120.0,
            vix_level=16.0,
            fast_mode=True,
            calibrator=cal,
            rsi_14=48.0,
            sma_200=100.0,
            return_5d_pct=2.5,
            volume_ratio=1.3,
            range_pos=0.70,
            sentiment_score=0.25,
        )

    for _ in range(n_iterations):
        t0 = time.perf_counter()
        convene_trading_committee(
            ticker="NVDA",
            spot_price=120.0,
            vix_level=16.0,
            fast_mode=True,
            calibrator=cal,
            rsi_14=48.0,
            sma_200=100.0,
            return_5d_pct=2.5,
            volume_ratio=1.3,
            range_pos=0.70,
            sentiment_score=0.25,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

    arr = np.array(latencies)
    return {
        "mean_latency_ms": round(float(np.mean(arr)), 4),
        "median_latency_ms": round(float(np.median(arr)), 4),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_latency_ms": round(float(np.percentile(arr, 99)), 4),
        "max_latency_ms": round(float(np.max(arr)), 4),
        "total_deliberations": n_iterations,
        "is_under_50ms_threshold": bool(np.mean(arr) < 50.0),
    }


def main():
    """Execute complete Run 3.4 Multi-Agent Committee Attribution Experiments."""
    print("=" * 105)
    print(
        "SENTILYZE RUN 3.4: MULTI-AGENT COMMITTEE ATTRIBUTION & DYNAMIC HEDGE WEIGHTING"
    )
    print("=" * 105)

    price_tables, feature_tables, sentiment_series, spy_df = load_datasets()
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
            "calibrator": "Platt Sigmoid",
            "threshold": 0.62,
            "risk_gates": {
                "macro_regime": "SPY Close > SPY SMA200",
                "sector_cap": 0.50,
                "gross_leverage": 0.80,
                "cost_hurdle": 2.5,
                "gap_protection_gamma": 1.0,
                "take_profit_mult": 2.5,
                "breakeven_stop_ratchet": 1.0,
            },
        }
    }

    # -------------------------------------------------------------------------
    # Train Base Quantitative Models
    # -------------------------------------------------------------------------
    print(
        "\n>>> Training Base Quantitative Models with 5-Fold CPCV & Platt Sigmoid Calibration..."
    )
    base_preds = train_platt_base_models(feature_tables, price_tables)
    print("Base quantitative models trained across all 7 assets.")

    # -------------------------------------------------------------------------
    # Compute Daily Specialist Convictions Across All Assets
    # -------------------------------------------------------------------------
    print("\n>>> Computing In-Memory Deterministic Specialist Convictions...")
    dates_list = list(price_tables["NVDA"].index)
    n_days = len(dates_list)

    # Specialist conviction matrices: {ticker: {agent: Series}}
    specialist_convs: Dict[str, Dict[str, pd.Series]] = {
        t: {} for t in UNIVERSE_TICKERS
    }

    for ticker in UNIVERSE_TICKERS:
        df_p = price_tables[ticker]
        df_f = feature_tables[ticker]
        s_sent = sentiment_series[ticker]

        c_tech = []
        c_scout = []
        c_sent = []
        c_forensic = []

        for d in dates_list:
            spot = float(df_p.loc[d, "Close"])
            rsi = float(df_f.loc[d, "rsi"]) if "rsi" in df_f.columns else 50.0
            sma = float(df_f.loc[d, "sma200"]) if "sma200" in df_f.columns else spot
            ret5 = (
                float(df_f.loc[d, "return_5d"]) * 100.0
                if "return_5d" in df_f.columns
                else 0.0
            )
            vr = (
                float(df_f.loc[d, "volume_ratio"])
                if "volume_ratio" in df_f.columns
                else 1.0
            )
            hi = float(df_p.loc[d, "High"])
            lo = float(df_p.loc[d, "Low"])
            rpos = (spot - lo) / max(hi - lo, 1e-4)
            sent = float(s_sent.loc[d])

            convs = evaluate_specialist_convictions(
                ticker=ticker,
                spot_price=spot,
                rsi_14=rsi,
                sma_200=sma,
                return_5d_pct=ret5,
                volume_ratio=vr,
                range_pos=rpos,
                sentiment_score=sent,
            )
            c_tech.append(convs["technical"])
            c_scout.append(convs["scout"])
            c_sent.append(convs["sentiment"])
            c_forensic.append(convs["forensic"])

        specialist_convs[ticker]["technical"] = pd.Series(c_tech, index=dates_list)
        specialist_convs[ticker]["scout"] = pd.Series(c_scout, index=dates_list)
        specialist_convs[ticker]["sentiment"] = pd.Series(c_sent, index=dates_list)
        specialist_convs[ticker]["forensic"] = pd.Series(c_forensic, index=dates_list)

    # -------------------------------------------------------------------------
    # CONFIG A: Quantitative Base Model Only
    # -------------------------------------------------------------------------
    print("\n>>> Simulating Config A: Quantitative Base Model Only...")
    sim_a = execute_shared_simulation(
        predictions_dict=base_preds,
        price_tables=price_tables,
        spy_df=spy_df,
        prob_threshold=0.62,
    )

    # -------------------------------------------------------------------------
    # CONFIG B: Base Model + Technical Alpha & Price Scout
    # -------------------------------------------------------------------------
    print("\n>>> Simulating Config B: Base Model + Technical Alpha & Price Scout...")
    preds_b: Dict[str, pd.Series] = {}
    w_tech_b = 0.35 / (0.35 + 0.20)  # ~0.6364
    w_scout_b = 0.20 / (0.35 + 0.20)  # ~0.3636

    for ticker in UNIVERSE_TICKERS:
        v_comm_b = (
            w_tech_b * specialist_convs[ticker]["technical"]
            + w_scout_b * specialist_convs[ticker]["scout"]
        )
        p_eff_b = 0.50 * base_preds[ticker] + 0.50 * v_comm_b
        preds_b[ticker] = p_eff_b

    sim_b = execute_shared_simulation(
        predictions_dict=preds_b,
        price_tables=price_tables,
        spy_df=spy_df,
        prob_threshold=0.62,
    )

    # -------------------------------------------------------------------------
    # CONFIG C: Base Model + Full 4-Agent Committee (Static Weights)
    # -------------------------------------------------------------------------
    print(
        "\n>>> Simulating Config C: Base Model + Full 4-Agent Committee (Static Weights)..."
    )
    preds_c: Dict[str, pd.Series] = {}
    w_c = {"technical": 0.35, "sentiment": 0.25, "forensic": 0.20, "scout": 0.20}

    for ticker in UNIVERSE_TICKERS:
        v_comm_c = (
            w_c["technical"] * specialist_convs[ticker]["technical"]
            + w_c["sentiment"] * specialist_convs[ticker]["sentiment"]
            + w_c["forensic"] * specialist_convs[ticker]["forensic"]
            + w_c["scout"] * specialist_convs[ticker]["scout"]
        )
        p_eff_c = 0.50 * base_preds[ticker] + 0.50 * v_comm_c
        preds_c[ticker] = p_eff_c

    sim_c = execute_shared_simulation(
        predictions_dict=preds_c,
        price_tables=price_tables,
        spy_df=spy_df,
        prob_threshold=0.62,
    )

    # -------------------------------------------------------------------------
    # CONFIG D: Base Model + Dynamic Hedge Algorithm Committee
    # -------------------------------------------------------------------------
    print(
        "\n>>> Simulating Config D: Base Model + Dynamic Hedge Algorithm Committee..."
    )
    hedge_calibrator = HedgeWeightCalibrator(
        initial_weights={
            "technical": 0.35,
            "sentiment": 0.25,
            "forensic": 0.20,
            "scout": 0.20,
        },
        eta=0.15,
        w_min=0.05,
    )

    daily_weights_trajectory: List[Dict[str, Any]] = []
    preds_d: Dict[str, pd.Series] = {
        t: pd.Series(index=dates_list, dtype=np.float64) for t in UNIVERSE_TICKERS
    }

    # Step through 1,175 trading days in strict causal time order
    for idx, d in enumerate(dates_list):
        current_w = hedge_calibrator.get_normalized_weights()

        daily_weights_trajectory.append(
            {
                "date": str(d)[:10],
                "day_index": idx,
                "weights": dict(current_w),
            }
        )

        # 1. Deliberate and formulate composite probability for each ticker
        day_convictions: Dict[str, Dict[str, float]] = {}
        for ticker in UNIVERSE_TICKERS:
            v_t = specialist_convs[ticker]["technical"].loc[d]
            v_s = specialist_convs[ticker]["sentiment"].loc[d]
            v_f = specialist_convs[ticker]["forensic"].loc[d]
            v_sc = specialist_convs[ticker]["scout"].loc[d]

            conv_dict = {
                "technical": v_t,
                "sentiment": v_s,
                "forensic": v_f,
                "scout": v_sc,
            }
            day_convictions[ticker] = conv_dict

            v_comm_d = hedge_calibrator.compute_consensus(conv_dict)
            p_base_d = float(base_preds[ticker].loc[d])
            p_eff_d = 0.50 * p_base_d + 0.50 * v_comm_d
            preds_d[ticker].loc[d] = p_eff_d

        # 2. Evaluate realized outcome for day t once closed
        # Outcome y = 1 if Close[t+1] > Close[t]
        if idx < n_days - 1:
            next_d = dates_list[idx + 1]
            candidate_tickers = [
                t for t in UNIVERSE_TICKERS if base_preds[t].loc[d] >= 0.50
            ]
            if not candidate_tickers:
                candidate_tickers = UNIVERSE_TICKERS

            for t in candidate_tickers:
                outcome_t = (
                    1
                    if price_tables[t].loc[next_d, "Close"]
                    > price_tables[t].loc[d, "Close"]
                    else 0
                )
                hedge_calibrator.update(
                    convictions=day_convictions[t],
                    outcome=outcome_t,
                    date=str(d)[:10],
                    ticker=t,
                )

    sim_d = execute_shared_simulation(
        predictions_dict=preds_d,
        price_tables=price_tables,
        spy_df=spy_df,
        prob_threshold=0.62,
    )

    # -------------------------------------------------------------------------
    # PHASE C: Synchronous Deliberation Latency Benchmark
    # -------------------------------------------------------------------------
    print(
        "\n>>> PHASE C: Benchmarking Synchronous Deliberation Latency (1,000 Deliberations)..."
    )
    latency_report = benchmark_deliberation_latency(n_iterations=1000)
    print("Latency Results (1,000 Iterations):")
    print(f"  • Mean Latency:   {latency_report['mean_latency_ms']:.4f} ms")
    print(f"  • Median Latency: {latency_report['median_latency_ms']:.4f} ms")
    print(f"  • P95 Latency:    {latency_report['p95_latency_ms']:.4f} ms")
    print(f"  • P99 Latency:    {latency_report['p99_latency_ms']:.4f} ms")
    print(f"  • Max Latency:    {latency_report['max_latency_ms']:.4f} ms")
    print(
        f"  • Under 50 ms Gate: {'[PASS]' if latency_report['is_under_50ms_threshold'] else '[FAIL]'}"
    )

    # -------------------------------------------------------------------------
    # Individual Agent Specialist Value Attribution
    # -------------------------------------------------------------------------
    # Compute Brier Loss and forecasting accuracy for each specialist across all 1,174 out-of-sample days
    specialist_eval_metrics: Dict[str, Any] = {}
    for agent in ["technical", "sentiment", "forensic", "scout"]:
        brier_losses = []
        accuracies = []
        for ticker in UNIVERSE_TICKERS:
            c_series = specialist_convs[ticker][agent].iloc[:-1]
            close = price_tables[ticker]["Close"]
            target = (close.shift(-1) > close).iloc[:-1].values
            p_vals = c_series.values

            loss = float(np.mean((p_vals - target) ** 2))
            acc = float(np.mean((p_vals >= 0.50) == target))
            brier_losses.append(loss)
            accuracies.append(acc)

        specialist_eval_metrics[agent] = {
            "mean_brier_loss": round(float(np.mean(brier_losses)), 4),
            "mean_directional_accuracy": round(float(np.mean(accuracies)), 4),
            "initial_weight": 0.25 if agent != "technical" else 0.35,
            "final_hedge_weight": round(
                float(hedge_calibrator.get_normalized_weights()[agent]), 4
            ),
        }

    # -------------------------------------------------------------------------
    # Head-to-Head Comparative Summary Table
    # -------------------------------------------------------------------------
    final_weights = hedge_calibrator.get_normalized_weights()

    print("\n" + "=" * 110)
    print("RUN 3.4 AGENT COMMITTEE ATTRIBUTION & DYNAMIC WEIGHTING BENCHMARK")
    print("=" * 110)

    hdr = (
        f"{'Metric':<26} | {'Config A: Base Only':<20} | {'Config B: Tech+Scout':<21} | "
        f"{'Config C: Static 4-Agent':<23} | {'Config D: Dynamic Hedge':<23}"
    )
    print(hdr)
    print("-" * 110)

    comp_rows = [
        (
            "Final Equity",
            f"${sim_a.final_equity:,.2f}",
            f"${sim_b.final_equity:,.2f}",
            f"${sim_c.final_equity:,.2f}",
            f"${sim_d.final_equity:,.2f}",
        ),
        (
            "Net Realized P&L",
            f"${sim_a.total_net_pnl:,.2f}",
            f"${sim_b.total_net_pnl:,.2f}",
            f"${sim_c.total_net_pnl:,.2f}",
            f"${sim_d.total_net_pnl:,.2f}",
        ),
        (
            "Gross Realized P&L",
            f"${sim_a.gross_realized_pnl:,.2f}",
            f"${sim_b.gross_realized_pnl:,.2f}",
            f"${sim_c.gross_realized_pnl:,.2f}",
            f"${sim_d.gross_realized_pnl:,.2f}",
        ),
        (
            "Total Return",
            f"{sim_a.total_return:.2%}",
            f"{sim_b.total_return:.2%}",
            f"{sim_c.total_return:.2%}",
            f"{sim_d.total_return:.2%}",
        ),
        (
            "Max Drawdown",
            f"{sim_a.max_drawdown:.2%}",
            f"{sim_b.max_drawdown:.2%}",
            f"{sim_c.max_drawdown:.2%}",
            f"{sim_d.max_drawdown:.2%}",
        ),
        (
            "Sharpe Ratio",
            f"{sim_a.sharpe_ratio:.2f}",
            f"{sim_b.sharpe_ratio:.2f}",
            f"{sim_c.sharpe_ratio:.2f}",
            f"{sim_d.sharpe_ratio:.2f}",
        ),
        (
            "Sortino Ratio",
            f"{sim_a.sortino_ratio:.2f}",
            f"{sim_b.sortino_ratio:.2f}",
            f"{sim_c.sortino_ratio:.2f}",
            f"{sim_d.sortino_ratio:.2f}",
        ),
        (
            "Win Rate",
            f"{sim_a.win_rate:.2%}",
            f"{sim_b.win_rate:.2%}",
            f"{sim_c.win_rate:.2%}",
            f"{sim_d.win_rate:.2%}",
        ),
        (
            "Total Closed Trades",
            f"{sim_a.closed_trades}",
            f"{sim_b.closed_trades}",
            f"{sim_c.closed_trades}",
            f"{sim_d.closed_trades}",
        ),
        (
            "Total Friction Costs",
            f"${sim_a.total_transaction_costs:,.2f}",
            f"${sim_b.total_transaction_costs:,.2f}",
            f"${sim_c.total_transaction_costs:,.2f}",
            f"${sim_d.total_transaction_costs:,.2f}",
        ),
    ]

    for label, ca, cb, cc, cd in comp_rows:
        print(f"{label:<26} | {ca:<20} | {cb:<21} | {cc:<23} | {cd:<23}")
    print("=" * 110)

    # -------------------------------------------------------------------------
    # Specialist Value Attribution Table
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("INDIVIDUAL AGENT FORECASTING VALUE ATTRIBUTION & WEIGHT EVOLUTION")
    print("-" * 85)
    print(
        f"{'Specialist Agent':<25} | {'Mean Brier Loss':<16} | {'Directional Acc':<16} | "
        f"{'Initial Weight':<15} | {'Final Hedge Weight':<18}"
    )
    print("-" * 85)
    for agent, m in specialist_eval_metrics.items():
        print(
            f"{agent.capitalize():<25} | {m['mean_brier_loss']:<16.4f} | {m['mean_directional_accuracy']:<16.2%} | "
            f"{m['initial_weight']:<15.2%} | {m['final_hedge_weight']:<18.2%}"
        )
    print("-" * 85)

    # -------------------------------------------------------------------------
    # Penny-Level Accounting Verification Check
    # -------------------------------------------------------------------------
    leakage_a = abs(sim_a.final_equity - (INITIAL_CAPITAL + sim_a.total_net_pnl))
    leakage_b = abs(sim_b.final_equity - (INITIAL_CAPITAL + sim_b.total_net_pnl))
    leakage_c = abs(sim_c.final_equity - (INITIAL_CAPITAL + sim_c.total_net_pnl))
    leakage_d = abs(sim_d.final_equity - (INITIAL_CAPITAL + sim_d.total_net_pnl))

    print("\nPenny-Level Accounting Invariant Verification:")
    print(
        f"  • Config A Leakage: ${leakage_a:.6f} {'[PASS]' if leakage_a < 1e-4 else '[FAIL]'}"
    )
    print(
        f"  • Config B Leakage: ${leakage_b:.6f} {'[PASS]' if leakage_b < 1e-4 else '[FAIL]'}"
    )
    print(
        f"  • Config C Leakage: ${leakage_c:.6f} {'[PASS]' if leakage_c < 1e-4 else '[FAIL]'}"
    )
    print(
        f"  • Config D Leakage: ${leakage_d:.6f} {'[PASS]' if leakage_d < 1e-4 else '[FAIL]'}"
    )

    # -------------------------------------------------------------------------
    # Persist JSON Artifact
    # -------------------------------------------------------------------------
    benchmark_payload["comparative_configurations"] = {
        "config_a_base_only": serialize_result(sim_a),
        "config_b_tech_scout": serialize_result(sim_b),
        "config_c_static_committee": serialize_result(sim_c),
        "config_d_dynamic_hedge": serialize_result(sim_d),
    }
    benchmark_payload["specialist_value_attribution"] = specialist_eval_metrics
    benchmark_payload["final_hedge_weights"] = final_weights
    benchmark_payload["daily_weights_trajectory"] = (
        daily_weights_trajectory  # Full 1,175-day weight evolution
    )
    benchmark_payload["deliberation_latency_benchmark"] = latency_report
    benchmark_payload["accounting_invariants"] = {
        "config_a_leakage": round(leakage_a, 6),
        "config_b_leakage": round(leakage_b, 6),
        "config_c_leakage": round(leakage_c, 6),
        "config_d_leakage": round(leakage_d, 6),
        "all_pass": bool(max(leakage_a, leakage_b, leakage_c, leakage_d) < 1e-4),
    }

    out_json_path = "results/committee_attribution_benchmark.json"
    with open(out_json_path, "w") as f:
        json.dump(benchmark_payload, f, indent=2)
    print(f"\nPersisted JSON benchmark artifact: {out_json_path}")

    # -------------------------------------------------------------------------
    # Persist Daily Equity Series CSV
    # -------------------------------------------------------------------------
    curves_df = pd.DataFrame(
        {
            "equity_config_a": sim_a.daily_equity_history["total_equity"],
            "equity_config_b": sim_b.daily_equity_history["total_equity"],
            "equity_config_c": sim_c.daily_equity_history["total_equity"],
            "equity_config_d": sim_d.daily_equity_history["total_equity"],
            "drawdown_config_a": sim_a.daily_equity_history["drawdown_pct"],
            "drawdown_config_b": sim_b.daily_equity_history["drawdown_pct"],
            "drawdown_config_c": sim_c.daily_equity_history["drawdown_pct"],
            "drawdown_config_d": sim_d.daily_equity_history["drawdown_pct"],
        }
    )
    out_equity_path = "results/committee_attribution_equity.csv"
    curves_df.to_csv(out_equity_path)
    print(f"Persisted daily equity series: {out_equity_path}")


if __name__ == "__main__":
    main()
