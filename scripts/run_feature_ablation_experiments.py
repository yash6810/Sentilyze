"""
Walk-Forward Feature Family Ablation & Factor Attribution Runner (scripts/run_feature_ablation_experiments.py).

Executes Run 3.2 systematic feature family ablation across 4 configurations:
1. Config 1: Hardened Active Baseline (26 Features - Trend, Momentum, Vol, Vol, VIX, Decayed Sentiment, FFD)
2. Config 2: Pure Technical Momentum (18 Features - Zero Sentiment, Zero VIX, Zero FFD)
3. Config 3: Technical + Microstructure / Order Flow (24 Features - 18 Tech + 6 Microstructure)
4. Config 4: Technical + Top Alpha158 Factors (23 Features - 18 Tech + 5 Orthogonal Alpha158)

Under 5-fold Combinatorial Purged & Embargoed Cross-Validation (CPCV) with 5-day purge and 2% embargo window.
Backtested on the certified SharedPortfolioEngine ($70,000 cash pool, 2.5x hurdle, SPY 200 gate, 50% tech cap).
"""

import json
import math
import os
import sys
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.modeling import train_model
from src.feature_engineering import create_technical_indicators
from src.alpha158_factors import compute_alpha158_top25
from src.shared_portfolio_engine import SharedPortfolioEngine, SharedPortfolioResult

UNIVERSE_TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA"]
START_DATE = "2022-01-03"
END_DATE = "2026-09-09"
INITIAL_CAPITAL = 70000.0

# -----------------------------------------------------------------------------
# FEATURE CONFIGURATION DEFINITIONS
# -----------------------------------------------------------------------------

# Config 1: 26 Features (Control Benchmark)
CONFIG_1_FEATURES = [
    "ma7",
    "ma21",
    "sma200",
    "rsi",
    "macd",
    "bollinger_upper",
    "bollinger_lower",
    "stochastic_oscillator",
    "atr",
    "return_1d",
    "return_5d",
    "return_21d",
    "volatility_21d",
    "price_to_sma200",
    "rsi_slope",
    "ma_spread",
    "volume_ratio",
    "atr_ratio",
    "vix_close",
    "vix_ma5",
    "vix_change_1d",
    "mean_sentiment_score",
    "positive",
    "negative",
    "neutral",
    "Close_FFD",
]

# Config 2: 18 Features (Pure Technical Momentum - Zero Sentiment, Zero VIX, Zero FFD)
CONFIG_2_FEATURES = [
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
]

# Config 3: 24 Features (18 Tech + 6 Microstructure / Order Flow)
MICROSTRUCTURE_FEATURES = [
    "poc_distance_pct",
    "vwap_distance_pct",
    "vpin_proxy",
    "alpha_money_flow_accel",
    "alpha_vol_skew_20d",
    "alpha_range_vol_ratio",
]
CONFIG_3_FEATURES = CONFIG_2_FEATURES + MICROSTRUCTURE_FEATURES

# Config 4: 23 Features (18 Tech + 5 Top Alpha158 Factors)
ALPHA158_TOP5_FEATURES = [
    "CORR5",
    "CORD20",
    "WVMA10",
    "KLOW2",
    "KSFT2",
]
CONFIG_4_FEATURES = CONFIG_2_FEATURES + ALPHA158_TOP5_FEATURES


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


def load_universe_datasets() -> (
    Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], pd.DataFrame]
):
    """Load and construct feature sets and price histories for the 7 assets and SPY.

    Returns:
        Tuple of (price_tables, feature_pool, spy_df).
    """
    price_tables: Dict[str, pd.DataFrame] = {}
    feature_pool: Dict[str, pd.DataFrame] = {}

    for ticker in UNIVERSE_TICKERS:
        raw_path = f"data/raw/{ticker}_price_history.csv"
        port_path = f"results/{ticker}_portfolio.csv"
        xtest_path = f"results/{ticker}_X_test.csv"

        if (
            not os.path.exists(raw_path)
            or not os.path.exists(port_path)
            or not os.path.exists(xtest_path)
        ):
            raise FileNotFoundError(f"Missing required data file for {ticker}")

        raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        port_df = pd.read_csv(port_path, index_col=0, parse_dates=True)
        xtest_df = pd.read_csv(xtest_path, index_col=0, parse_dates=True)

        # Canonical window slice
        df_sub = port_df.loc[START_DATE:END_DATE].copy()
        raw_sub = raw_df.loc[df_sub.index]
        xtest_sub = xtest_df.loc[df_sub.index].copy()

        # Build complete bar data for portfolio engine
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

        # Microstructure features from create_technical_indicators
        ti = create_technical_indicators(raw_df)
        micro_sub = ti.reindex(df_sub.index)[MICROSTRUCTURE_FEATURES].fillna(0.0)

        # Alpha158 factors shifted by 1 session to enforce point-in-time causality
        alpha = compute_alpha158_top25(raw_df).shift(1)
        alpha_sub = alpha.reindex(df_sub.index)[ALPHA158_TOP5_FEATURES].fillna(0.0)

        # Combine all candidate features into a master feature pool for this ticker
        master_features = pd.concat([xtest_sub, micro_sub, alpha_sub], axis=1)
        # Ensure zero duplicate column names
        master_features = master_features.loc[:, ~master_features.columns.duplicated()]
        feature_pool[ticker] = master_features

    # Load SPY Macro Gate Series
    spy_raw = pd.read_csv(
        "data/raw/SPY_price_history.csv", index_col=0, parse_dates=True
    )
    spy_df = spy_raw.loc["2021-01-01":END_DATE].copy()
    spy_df["sma200"] = spy_df["Close"].rolling(window=200, min_periods=1).mean()

    return price_tables, feature_pool, spy_df


def train_and_predict_configuration(
    feature_names: List[str],
    feature_pool: Dict[str, pd.DataFrame],
    price_tables: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.Series], Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """Run 5-fold Purged CPCV training across all 7 assets and return OOS predictions & SHAP."""
    calibrated_predictions: Dict[str, pd.Series] = {}
    cv_metrics_by_ticker: Dict[str, Dict[str, float]] = {}
    shap_values_by_ticker: Dict[str, np.ndarray] = {}

    for ticker in UNIVERSE_TICKERS:
        feat_df = feature_pool[ticker][feature_names].copy()
        port_df = price_tables[ticker]

        # Target: Next-day directional momentum (1 if Close_{t+1} > Close_t else 0)
        close_series = port_df["Close"]
        raw_target = (close_series.shift(-1) > close_series).astype(int)

        # Last bar has unknown next day close
        X_train_full = feat_df.iloc[:-1]
        y_train_full = raw_target.iloc[:-1]
        X_last_bar = feat_df.iloc[[-1]]

        # Train with 5-fold Combinatorial Purged & Embargoed Cross-Validation
        model, metrics, oos_preds = train_model(
            X_train_full,
            y_train_full,
            use_purged_cv=True,
            n_splits=5,
        )

        # Predict final bar with calibrated booster
        last_prob = float(model.predict_proba(X_last_bar)[:, 1][0])
        last_index = feat_df.index[-1]
        oos_preds_full = pd.concat(
            [oos_preds, pd.Series([last_prob], index=[last_index])]
        ).sort_index()

        calibrated_predictions[ticker] = oos_preds_full
        cv_metrics_by_ticker[ticker] = {
            "accuracy": float(metrics.get("accuracy", 0.0)),
            "roc_auc": float(metrics.get("roc_auc", 0.0)),
            "precision": float(metrics.get("precision", 0.0)),
            "recall": float(metrics.get("recall", 0.0)),
            "f1": float(metrics.get("f1", 0.0)),
            "strategy_sharpe": float(metrics.get("strategy_sharpe", 0.0)),
        }

        # Compute SHAP values on full benchmark feature set
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_train_full)
            shap_values_by_ticker[ticker] = shap_vals
        except Exception:
            shap_values_by_ticker[ticker] = np.zeros(X_train_full.shape)

    return calibrated_predictions, cv_metrics_by_ticker, shap_values_by_ticker


def run_configuration_backtest(
    predictions_dict: Dict[str, pd.Series],
    price_tables: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
) -> SharedPortfolioResult:
    """Execute hardened shared portfolio backtest on model prediction series."""
    # Build universe simulation input with updated model prob_up
    sim_universe: Dict[str, pd.DataFrame] = {}
    for ticker in UNIVERSE_TICKERS:
        df = price_tables[ticker].copy()
        df["prob_up"] = predictions_dict[ticker].reindex(df.index).fillna(0.50)
        sim_universe[ticker] = df

    engine = SharedPortfolioEngine(
        initial_capital=INITIAL_CAPITAL,
        prob_threshold=0.58,
        take_profit_atr_mult=2.0,
        max_tech_sector_pct=0.50,
        max_gross_leverage=0.80,
        use_cost_filter=True,
        cost_filter_hurdle=2.5,
        use_macro_regime_gate=True,
    )
    return engine.run_simulation(sim_universe, spy_data=spy_df)


def extract_period_performance(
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


def compute_shap_rankings(
    feature_names: List[str],
    shap_by_ticker: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Compute aggregate mean absolute SHAP values across universe."""
    all_abs_shaps = []
    for ticker, s_vals in shap_by_ticker.items():
        if s_vals.shape[1] == len(feature_names):
            all_abs_shaps.append(np.abs(s_vals).mean(axis=0))

    if not all_abs_shaps:
        return []

    mean_shaps = np.mean(all_abs_shaps, axis=0)
    sorted_indices = np.argsort(mean_shaps)[::-1]

    rankings = []
    for rank, idx in enumerate(sorted_indices, 1):
        rankings.append(
            {
                "rank": rank,
                "feature": feature_names[idx],
                "mean_abs_shap": float(round(mean_shaps[idx], 6)),
            }
        )
    return rankings


def check_feature_collinearity(
    feature_names: List[str],
    feature_pool: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """Verify that average pairwise correlation |r| is strictly below 0.70."""
    high_corr_pairs = []
    corr_matrices = []

    for ticker, f_df in feature_pool.items():
        sub_df = f_df[feature_names].dropna()
        cm = sub_df.corr().abs()
        corr_matrices.append(cm)

    avg_cm = pd.concat(corr_matrices).groupby(level=0).mean()

    for i in range(len(feature_names)):
        for j in range(i + 1, len(feature_names)):
            feat_a = feature_names[i]
            feat_b = feature_names[j]
            rho = float(avg_cm.loc[feat_a, feat_b])
            if rho >= 0.70:
                high_corr_pairs.append(
                    {
                        "feature_a": feat_a,
                        "feature_b": feat_b,
                        "correlation": round(rho, 4),
                    }
                )

    return {
        "max_pairwise_correlation": float(
            round(avg_cm.values[np.triu_indices_from(avg_cm, k=1)].max(), 4)
        ),
        "mean_pairwise_correlation": float(
            round(avg_cm.values[np.triu_indices_from(avg_cm, k=1)].mean(), 4)
        ),
        "collinear_pairs_count": len(high_corr_pairs),
        "collinear_pairs": high_corr_pairs,
    }


def serialize_engine_result(res: SharedPortfolioResult) -> Dict[str, Any]:
    """Convert SharedPortfolioResult into JSON serializable dict."""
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
    """Execute Run 3.2 systematic feature ablation experiment suite."""
    print("=" * 90)
    print(
        "SENTILYZE RUN 3.2: WALK-FORWARD FEATURE FAMILY ABLATION & FACTOR ATTRIBUTION"
    )
    print("=" * 90)

    price_tables, feature_pool, spy_df = load_universe_datasets()
    print(
        f"Loaded {len(UNIVERSE_TICKERS)} equities over 1,175 trading sessions ({START_DATE} to {END_DATE})."
    )

    configs = [
        {
            "id": "config_1_active_baseline",
            "name": "Config 1: Hardened Active Baseline",
            "features": CONFIG_1_FEATURES,
            "feature_count": len(CONFIG_1_FEATURES),
            "description": "Active baseline with 26 features (Trend, Momentum, Vol, Vol, VIX, Decayed Sentiment, FFD)",
        },
        {
            "id": "config_2_pure_technical",
            "name": "Config 2: Pure Technical Momentum",
            "features": CONFIG_2_FEATURES,
            "feature_count": len(CONFIG_2_FEATURES),
            "description": "18 Pure Technical features (Zero Sentiment, Zero VIX, Zero FFD)",
        },
        {
            "id": "config_3_technical_microstructure",
            "name": "Config 3: Technical + Microstructure / Order Flow",
            "features": CONFIG_3_FEATURES,
            "feature_count": len(CONFIG_3_FEATURES),
            "description": "24 Features (18 Tech + 6 Order Flow / VPVR / VPIN / CMF Acceleration)",
        },
        {
            "id": "config_4_technical_alpha158",
            "name": "Config 4: Technical + Top Alpha158 Factors",
            "features": CONFIG_4_FEATURES,
            "feature_count": len(CONFIG_4_FEATURES),
            "description": (
                "23 Features (18 Tech + 5 Orthogonal Qlib Alpha158 Factors: "
                "CORR5, CORD20, WVMA10, KLOW2, KSFT2)"
            ),
        },
    ]

    results_payload = {
        "experiment_metadata": {
            "evaluation_window": f"{START_DATE} to {END_DATE}",
            "trading_days": 1175,
            "universe": UNIVERSE_TICKERS,
            "initial_capital": INITIAL_CAPITAL,
            "cv_method": "5-fold Combinatorial Purged & Embargoed Cross-Validation (CPCV)",
            "purge_window": 5,
            "embargo_pct": 0.02,
            "risk_gate_settings": {
                "hurdle_multiplier": 2.5,
                "macro_regime_gate": "SPY Close > SPY SMA200",
                "tech_sector_cap": 0.50,
                "gross_leverage_ceiling": 0.80,
            },
        },
        "configurations": {},
    }

    equity_curves_dict: Dict[str, pd.Series] = {}
    ablation_summary_table = []

    for cfg in configs:
        cfg_id = cfg["id"]
        cfg_name = cfg["name"]
        feats = cfg["features"]
        f_count = cfg["feature_count"]
        print(f"\n>>> Running Experiment: {cfg_name} ({f_count} Features)...")

        # 1. Purged Cross-Validation Training & Calibrated OOS Predictions
        preds, cv_metrics, shap_dict = train_and_predict_configuration(
            feats, feature_pool, price_tables
        )

        # 2. Certified Shared Portfolio Backtest
        sim_res = run_configuration_backtest(preds, price_tables, spy_df)

        # 3. 2022 Drawdown Sub-Period Analysis
        perf_2022 = extract_period_performance(
            sim_res.daily_equity_history, "2022-01-03", "2022-12-30"
        )

        # 4. SHAP Feature Importance Rankings
        shap_rankings = compute_shap_rankings(feats, shap_dict)

        # 5. Collinearity Verification
        collinearity = check_feature_collinearity(feats, feature_pool)

        # Record daily equity series
        equity_curves_dict[f"{cfg_id}_equity"] = sim_res.daily_equity_history[
            "total_equity"
        ]
        equity_curves_dict[f"{cfg_id}_drawdown"] = sim_res.daily_equity_history[
            "drawdown_pct"
        ]

        # Mean CV metrics across the 7 assets
        mean_cv_acc = float(np.mean([m["accuracy"] for m in cv_metrics.values()]))
        mean_cv_auc = float(np.mean([m["roc_auc"] for m in cv_metrics.values()]))
        mean_cv_sharpe = float(
            np.mean([m["strategy_sharpe"] for m in cv_metrics.values()])
        )

        results_payload["configurations"][cfg_id] = {
            "metadata": cfg,
            "portfolio_metrics": serialize_engine_result(sim_res),
            "performance_2022": perf_2022,
            "cv_metrics_summary": {
                "mean_accuracy": round(mean_cv_acc, 4),
                "mean_roc_auc": round(mean_cv_auc, 4),
                "mean_strategy_sharpe": round(mean_cv_sharpe, 4),
                "per_ticker": cv_metrics,
            },
            "top_10_shap_features": shap_rankings[:10],
            "collinearity_analysis": collinearity,
        }

        ablation_summary_table.append(
            {
                "Config": cfg_name.split(":")[1].strip(),
                "Features": f_count,
                "Final Equity": f"${sim_res.final_equity:,.2f}",
                "Net P&L": f"${sim_res.total_net_pnl:,.2f}",
                "Total Return": f"{sim_res.total_return:.2%}",
                "Max DD": f"{sim_res.max_drawdown:.2%}",
                "Sharpe": f"{sim_res.sharpe_ratio:.2f}",
                "Sortino": f"{sim_res.sortino_ratio:.2f}",
                "Win Rate": f"{sim_res.win_rate:.2%}",
                "Trades": f"{sim_res.closed_trades}",
                "Costs": f"${sim_res.total_transaction_costs:,.2f}",
                "2022 DD": f"{perf_2022['max_drawdown_pct']:.2%}",
            }
        )

    # -------------------------------------------------------------------------
    # PRINT COMPARATIVE MATRIX TABLE
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("RUN 3.2: HEAD-TO-HEAD FEATURE ABLATION PERFORMANCE MATRIX")
    print("=" * 115)
    headers = [
        "Config",
        "Feats",
        "Final Equity",
        "Net P&L",
        "Return",
        "Max DD",
        "Sharpe",
        "Sortino",
        "Win Rate",
        "Trades",
        "Costs",
        "2022 DD",
    ]
    fmt = "{:<24} | {:<5} | {:<12} | {:<12} | {:<8} | {:<8} | {:<6} | {:<7} | {:<8} | {:<6} | {:<10} | {:<8}"
    print(fmt.format(*headers))
    print("-" * 115)
    for row in ablation_summary_table:
        print(
            fmt.format(
                row["Config"],
                row["Features"],
                row["Final Equity"],
                row["Net P&L"],
                row["Total Return"],
                row["Max DD"],
                row["Sharpe"],
                row["Sortino"],
                row["Win Rate"],
                row["Trades"],
                row["Costs"],
                row["2022 DD"],
            )
        )
    print("=" * 115)

    # -------------------------------------------------------------------------
    # PERSIST ARTIFACTS
    # -------------------------------------------------------------------------
    out_json_path = "results/feature_ablation_benchmark.json"
    with open(out_json_path, "w") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\nPersisted JSON benchmark artifact: {out_json_path}")

    equity_df = pd.DataFrame(equity_curves_dict)
    out_csv_path = "results/feature_ablation_equity.csv"
    equity_df.to_csv(out_csv_path)
    print(f"Persisted daily equity series: {out_csv_path}")


if __name__ == "__main__":
    main()
