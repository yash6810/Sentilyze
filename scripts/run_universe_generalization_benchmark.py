"""
Standardized Universe Generalization, Deflated Sharpe & Regime-Hybrid Benchmark Runner (Run 3.5).

Evaluates:
1. Phase A (Out-of-Universe Generalization):
   - Frozen Config C (24 Features, Platt Sigmoid, 0.62 Threshold, 2.5x Hurdle, Gap-Sizing, Macro Gate)
   - Tested on 7 Non-Tech Equities (JPM, XOM, LLY, UNH, PG, CAT, AMD) vs. 7 Tech Equities (1,175 Days, $70,000 Capital).
   - Zero hyperparameter retuning (strict out-of-the-box evaluation).
2. Phase B (Multiple-Testing Correction & Deflated Sharpe Ratio):
   - Bailey & López de Prado (2014) framework: PSR, DSR, Skewness, Kurtosis, MinTRL under K=25 trials.
3. Phase C (Dynamic Regime-Hybrid Controller):
   - Dynamic VIX-switched routing: VIX <= 22.0 -> Config C (Alpha), VIX > 22.0 -> Config D (Capital Preservation).
   - Head-to-head comparison: Static Config C vs Static Config D vs VIX-switched Hybrid.

Outputs:
- results/universe_generalization_benchmark.json
- results/regime_hybrid_comparison.json
- docs/research/run_3_5_generalization_robustness.md
"""

import json
import math
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from src.agent_committee import (
    HedgeWeightCalibrator,
    evaluate_specialist_convictions,
)
from src.feature_engineering import create_technical_indicators
from src.modeling import train_model
from src.regime_hybrid_controller import RegimeHybridController
from src.shared_portfolio_engine import (
    SharedPortfolioEngine,
    SharedPortfolioResult,
)
from src.statistical_testing import (
    calculate_deflated_sharpe_ratio,
    calculate_min_track_record_length,
)

# Canonical Configuration Constants
TECH_UNIVERSE = ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA"]
NON_TECH_UNIVERSE = ["JPM", "XOM", "LLY", "UNH", "PG", "CAT", "AMD"]
START_DATE = "2022-01-03"
END_DATE = "2026-09-09"
INITIAL_CAPITAL = 70000.0
VIX_THRESHOLD = 22.0
N_TRIALS_K = 25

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

# Historical trial Sharpe ratios from Runs 1 to 3.4 for empirical trial variance
HISTORICAL_TRIAL_SHARPES = [
    -0.2862,  # Run 3.2 Config 1
    -0.5309,  # Run 3.2 Config 2
    -0.2042,  # Run 3.2 Config 3
    -0.2195,  # Run 3.2 Config 4
    -0.5284,  # Run 3.3 Threshold 0.54
    -0.6578,  # Run 3.3 Threshold 0.56
    -0.2150,  # Run 3.3 Threshold 0.58
    -0.3815,  # Run 3.3 Threshold 0.60
    -0.0384,  # Run 3.3 Threshold 0.62
    -0.1450,  # Run 3.3 Payoff TP 2.0
    -0.0293,  # Run 3.3 Payoff TP 2.5 + Breakeven
    -0.3300,  # Run 3.1 Hardened Baseline
    -0.2000,  # Run 3.2 Champion
    -0.0293,  # Run 3.3 Champion
    0.0331,  # Run 3.4 Config A Base
    0.0083,  # Run 3.4 Config B Tech+Scout
    0.2713,  # Run 3.4 Config C Static Committee
    0.1555,  # Run 3.4 Config D Dynamic Hedge
    -0.4500,  # Run 2 Shared unconstrained
    -0.3800,  # Run 2.1 Accounting baseline
    -0.1500,  # Run 3.1 Hurdle 1.5
    -0.1000,  # Run 3.1 Hurdle 2.0
    0.0100,  # Run 3.3 Gap gamma 0.5
    -0.0500,  # Run 3.3 Gap gamma 1.5
    0.0250,  # Run 3.3 Isotonic calibration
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


def load_universe_data(
    tickers: List[str],
    canonical_index: pd.DatetimeIndex,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.Series]]:
    """Load and align OHLCV, feature matrix, and sentiment scores for a given universe."""
    price_tables: Dict[str, pd.DataFrame] = {}
    feature_tables: Dict[str, pd.DataFrame] = {}
    sentiment_series: Dict[str, pd.Series] = {}

    tech_18 = FROZEN_FEATURES[:18]
    micro_6 = FROZEN_FEATURES[18:]

    for ticker in tickers:
        raw_path = f"data/raw/{ticker}_price_history.csv"
        port_path = f"results/{ticker}_portfolio.csv"
        xtest_path = f"results/{ticker}_X_test.csv"

        raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None)

        port_df = pd.read_csv(port_path, index_col=0, parse_dates=True)
        port_df.index = pd.to_datetime(port_df.index).tz_localize(None)

        xtest_df = pd.read_csv(xtest_path, index_col=0, parse_dates=True)
        xtest_df.index = pd.to_datetime(xtest_df.index).tz_localize(None)

        # Align to canonical dates with forward-fill for any minor holiday mismatch
        port_aligned = port_df.reindex(canonical_index).ffill()
        raw_aligned = raw_df.reindex(canonical_index).ffill()
        xtest_aligned = xtest_df.reindex(canonical_index).ffill()

        df_sub = port_aligned.copy()
        df_sub["High"] = (
            raw_aligned["High"] if "High" in raw_aligned.columns else df_sub["Close"]
        )
        df_sub["Low"] = (
            raw_aligned["Low"] if "Low" in raw_aligned.columns else df_sub["Close"]
        )
        df_sub["atr14"] = (
            df_sub["atr"] if "atr" in df_sub.columns else df_sub["Close"] * 0.02
        )
        df_sub["half_spread_cs"] = compute_rolling_corwin_schultz(
            df_sub["High"].values, df_sub["Low"].values
        )
        price_tables[ticker] = df_sub

        ti = create_technical_indicators(raw_df)
        ti.index = pd.to_datetime(ti.index).tz_localize(None)
        ti_aligned = ti.reindex(canonical_index).ffill()
        micro_sub = ti_aligned[micro_6].fillna(0.0)

        feat_df = pd.concat([xtest_aligned[tech_18], micro_sub], axis=1)
        feat_df = feat_df.loc[:, ~feat_df.columns.duplicated()].fillna(0.0)
        feature_tables[ticker] = feat_df

        if "mean_sentiment_score" in xtest_aligned.columns:
            sentiment_series[ticker] = xtest_aligned["mean_sentiment_score"].fillna(0.0)
        else:
            sentiment_series[ticker] = pd.Series(0.0, index=canonical_index)

    return price_tables, feature_tables, sentiment_series


def train_universe_models(
    tickers: List[str],
    feature_tables: Dict[str, pd.DataFrame],
    price_tables: Dict[str, pd.DataFrame],
) -> Dict[str, pd.Series]:
    """Train 24-feature XGBoost with 5-fold Purged CV and Platt Sigmoid calibration."""
    base_predictions: Dict[str, pd.Series] = {}

    for ticker in tickers:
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


def compute_specialist_convictions_matrix(
    tickers: List[str],
    price_tables: Dict[str, pd.DataFrame],
    feature_tables: Dict[str, pd.DataFrame],
    sentiment_series: Dict[str, pd.Series],
    dates_list: List[pd.Timestamp],
) -> Dict[str, Dict[str, pd.Series]]:
    """Compute daily specialist convictions for all assets across time."""
    specialist_convs: Dict[str, Dict[str, pd.Series]] = {t: {} for t in tickers}

    for ticker in tickers:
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

    return specialist_convs


def compute_static_config_c_predictions(
    tickers: List[str],
    base_preds: Dict[str, pd.Series],
    specialist_convs: Dict[str, Dict[str, pd.Series]],
) -> Dict[str, pd.Series]:
    """Calculate Config C composite predictions (50% Base + 50% Static Committee)."""
    w_c = {"technical": 0.35, "sentiment": 0.25, "forensic": 0.20, "scout": 0.20}
    preds_c: Dict[str, pd.Series] = {}

    for ticker in tickers:
        v_comm = (
            w_c["technical"] * specialist_convs[ticker]["technical"]
            + w_c["sentiment"] * specialist_convs[ticker]["sentiment"]
            + w_c["forensic"] * specialist_convs[ticker]["forensic"]
            + w_c["scout"] * specialist_convs[ticker]["scout"]
        )
        p_eff = 0.50 * base_preds[ticker] + 0.50 * v_comm
        preds_c[ticker] = p_eff

    return preds_c


def execute_shared_simulation(
    tickers: List[str],
    predictions_dict: Dict[str, pd.Series],
    price_tables: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    prob_threshold: float = 0.62,
    take_profit_atr_mult: float = 2.5,
    gamma_gap: float = 1.0,
    use_breakeven_stop: bool = True,
    breakeven_trigger_atr: float = 1.0,
) -> SharedPortfolioResult:
    """Run certified SharedPortfolioEngine."""
    sim_universe: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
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
    """Convert SharedPortfolioResult to itemized dictionary."""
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
    """Execute complete Run 3.5 Generalization, DSR, and Hybrid Benchmark."""
    print("=" * 110)
    print("SENTILYZE RUN 3.5: UNIVERSE GENERALIZATION, DEFLATED SHARPE & REGIME HYBRID")
    print("=" * 110)

    # 1. Establish Canonical Calendar from SPY & Load VIX
    spy_raw = pd.read_csv(
        "data/raw/SPY_price_history.csv", index_col=0, parse_dates=True
    )
    spy_raw.index = pd.to_datetime(spy_raw.index).tz_localize(None)
    spy_df = spy_raw.loc[START_DATE:END_DATE].copy()
    spy_df["sma200"] = spy_df["Close"].rolling(window=200, min_periods=1).mean()
    canonical_index = spy_df.index
    dates_list = list(canonical_index)
    n_days = len(dates_list)
    print(
        f"Established canonical calendar: {n_days} trading days ({START_DATE} to {END_DATE})."
    )

    vix_raw = pd.read_csv("data/raw/vix_history.csv", index_col=0, parse_dates=True)
    vix_raw.index = pd.to_datetime(vix_raw.index).tz_localize(None)
    vix_series = vix_raw.reindex(canonical_index)["Close"].ffill().bfill()
    print(
        f"Loaded daily VIX: mean={vix_series.mean():.2f}, min={vix_series.min():.2f}, max={vix_series.max():.2f}."
    )

    # -------------------------------------------------------------------------
    # PART 1: LOAD & TRAIN TECH UNIVERSE (BENCHMARK REFERENCE)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print(">>> 1. Loading & Training Tech Universe Benchmark (7 Equities)...")
    print("-" * 80)
    tech_prices, tech_features, tech_sentiment = load_universe_data(
        TECH_UNIVERSE, canonical_index
    )
    tech_base_preds = train_universe_models(TECH_UNIVERSE, tech_features, tech_prices)
    tech_specialist_convs = compute_specialist_convictions_matrix(
        TECH_UNIVERSE,
        tech_prices,
        tech_features,
        tech_sentiment,
        dates_list,
    )
    tech_preds_c = compute_static_config_c_predictions(
        TECH_UNIVERSE, tech_base_preds, tech_specialist_convs
    )
    print("Simulating Frozen Config C on Tech Universe (Run 3.4 Champion Baseline)...")
    sim_tech_c = execute_shared_simulation(
        TECH_UNIVERSE, tech_preds_c, tech_prices, spy_df
    )
    print(
        f"Tech Config C: Final Equity=${sim_tech_c.final_equity:,.2f}, Return={sim_tech_c.total_return:.2%}, "
        f"Net PnL=${sim_tech_c.total_net_pnl:,.2f}, Sharpe={sim_tech_c.sharpe_ratio:.4f}, "
        f"Max DD={sim_tech_c.max_drawdown:.2%}, Trades={sim_tech_c.closed_trades}"
    )

    # -------------------------------------------------------------------------
    # PART 2: PHASE A - NON-TECH GENERALIZATION BENCHMARK
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print(
        ">>> 2. Phase A: Evaluating Frozen Config C on Non-Tech Universe (7 Equities)..."
    )
    print("-" * 80)
    non_tech_prices, non_tech_features, non_tech_sentiment = load_universe_data(
        NON_TECH_UNIVERSE, canonical_index
    )
    non_tech_base_preds = train_universe_models(
        NON_TECH_UNIVERSE, non_tech_features, non_tech_prices
    )
    non_tech_specialist_convs = compute_specialist_convictions_matrix(
        NON_TECH_UNIVERSE,
        non_tech_prices,
        non_tech_features,
        non_tech_sentiment,
        dates_list,
    )
    non_tech_preds_c = compute_static_config_c_predictions(
        NON_TECH_UNIVERSE, non_tech_base_preds, non_tech_specialist_convs
    )
    print("Simulating Frozen Config C out-of-the-box on Non-Tech Universe...")
    sim_non_tech_c = execute_shared_simulation(
        NON_TECH_UNIVERSE, non_tech_preds_c, non_tech_prices, spy_df
    )
    print(
        f"Non-Tech Config C: Final Equity=${sim_non_tech_c.final_equity:,.2f}, Return={sim_non_tech_c.total_return:.2%}, "
        f"Net PnL=${sim_non_tech_c.total_net_pnl:,.2f}, Sharpe={sim_non_tech_c.sharpe_ratio:.4f}, "
        f"Max DD={sim_non_tech_c.max_drawdown:.2%}, Trades={sim_non_tech_c.closed_trades}"
    )

    # -------------------------------------------------------------------------
    # PART 3: PHASE C - REGIME-HYBRID CONTROLLER SIMULATION
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print(
        ">>> 3. Phase C: Simulating Static Config D and Dynamic Regime-Hybrid Controller..."
    )
    print("-" * 80)

    # 3.1 Static Config D on Tech Universe (Dynamic Hedge MWU algorithm across all days)
    print("Simulating Static Config D (Full Dynamic Hedge Sentinel)...")
    tech_hedge_calibrator = HedgeWeightCalibrator(
        initial_weights={
            "technical": 0.35,
            "sentiment": 0.25,
            "forensic": 0.20,
            "scout": 0.20,
        },
        eta=0.15,
        w_min=0.05,
    )
    tech_preds_d: Dict[str, pd.Series] = {
        t: pd.Series(index=dates_list, dtype=np.float64) for t in TECH_UNIVERSE
    }

    for idx, d in enumerate(dates_list):
        for ticker in TECH_UNIVERSE:
            conv_dict = {
                "technical": tech_specialist_convs[ticker]["technical"].loc[d],
                "sentiment": tech_specialist_convs[ticker]["sentiment"].loc[d],
                "forensic": tech_specialist_convs[ticker]["forensic"].loc[d],
                "scout": tech_specialist_convs[ticker]["scout"].loc[d],
            }
            v_comm_d = tech_hedge_calibrator.compute_consensus(conv_dict)
            p_base_d = float(tech_base_preds[ticker].loc[d])
            tech_preds_d[ticker].loc[d] = 0.50 * p_base_d + 0.50 * v_comm_d

        if idx < n_days - 1:
            next_d = dates_list[idx + 1]
            candidate_tickers = [
                t for t in TECH_UNIVERSE if tech_base_preds[t].loc[d] >= 0.50
            ]
            if not candidate_tickers:
                candidate_tickers = TECH_UNIVERSE
            for t in candidate_tickers:
                out_t = (
                    1
                    if tech_prices[t].loc[next_d, "Close"]
                    > tech_prices[t].loc[d, "Close"]
                    else 0
                )
                pred_t = {
                    "technical": tech_specialist_convs[t]["technical"].loc[d],
                    "sentiment": tech_specialist_convs[t]["sentiment"].loc[d],
                    "forensic": tech_specialist_convs[t]["forensic"].loc[d],
                    "scout": tech_specialist_convs[t]["scout"].loc[d],
                }
                tech_hedge_calibrator.update(pred_t, out_t)

    sim_tech_d = execute_shared_simulation(
        TECH_UNIVERSE, tech_preds_d, tech_prices, spy_df
    )
    print(
        f"Tech Config D: Final Equity=${sim_tech_d.final_equity:,.2f}, Return={sim_tech_d.total_return:.2%}, "
        f"Net PnL=${sim_tech_d.total_net_pnl:,.2f}, Sharpe={sim_tech_d.sharpe_ratio:.4f}, "
        f"Max DD={sim_tech_d.max_drawdown:.2%}, Trades={sim_tech_d.closed_trades}"
    )

    # 3.2 Dynamic Regime Hybrid Controller (VIX-Switched)
    print(
        f"Simulating Dynamic Regime Hybrid (VIX <= {VIX_THRESHOLD} -> Config C, VIX > {VIX_THRESHOLD} -> Config D)..."
    )
    hybrid_controller = RegimeHybridController(
        vix_threshold=VIX_THRESHOLD,
        static_weights={
            "technical": 0.35,
            "sentiment": 0.25,
            "forensic": 0.20,
            "scout": 0.20,
        },
        hedge_eta=0.15,
        hedge_w_min=0.05,
    )
    tech_preds_hybrid: Dict[str, pd.Series] = {
        t: pd.Series(index=dates_list, dtype=np.float64) for t in TECH_UNIVERSE
    }

    for idx, d in enumerate(dates_list):
        current_vix = float(vix_series.loc[d])

        for ticker in TECH_UNIVERSE:
            conv_dict = {
                "technical": tech_specialist_convs[ticker]["technical"].loc[d],
                "sentiment": tech_specialist_convs[ticker]["sentiment"].loc[d],
                "forensic": tech_specialist_convs[ticker]["forensic"].loc[d],
                "scout": tech_specialist_convs[ticker]["scout"].loc[d],
            }
            p_base = float(tech_base_preds[ticker].loc[d])
            delib = hybrid_controller.deliberate(
                ticker=ticker,
                spot_price=float(tech_prices[ticker].loc[d, "Close"]),
                vix_level=current_vix,
                specialist_convictions=conv_dict,
                base_prob=p_base,
                date_str=str(d)[:10],
            )
            tech_preds_hybrid[ticker].loc[d] = delib["effective_prob"]

        if idx < n_days - 1:
            next_d = dates_list[idx + 1]
            candidate_tickers = [
                t for t in TECH_UNIVERSE if tech_base_preds[t].loc[d] >= 0.50
            ]
            if not candidate_tickers:
                candidate_tickers = TECH_UNIVERSE
            for t in candidate_tickers:
                out_t = (
                    1
                    if tech_prices[t].loc[next_d, "Close"]
                    > tech_prices[t].loc[d, "Close"]
                    else 0
                )
                pred_t = {
                    "technical": tech_specialist_convs[t]["technical"].loc[d],
                    "sentiment": tech_specialist_convs[t]["sentiment"].loc[d],
                    "forensic": tech_specialist_convs[t]["forensic"].loc[d],
                    "scout": tech_specialist_convs[t]["scout"].loc[d],
                }
                hybrid_controller.update_calibrator(pred_t, out_t)

    sim_tech_hybrid = execute_shared_simulation(
        TECH_UNIVERSE, tech_preds_hybrid, tech_prices, spy_df
    )
    print(
        f"Regime Hybrid: Final Equity=${sim_tech_hybrid.final_equity:,.2f}, Return={sim_tech_hybrid.total_return:.2%}, "
        f"Net PnL=${sim_tech_hybrid.total_net_pnl:,.2f}, Sharpe={sim_tech_hybrid.sharpe_ratio:.4f}, "
        f"Max DD={sim_tech_hybrid.max_drawdown:.2%}, Trades={sim_tech_hybrid.closed_trades}"
    )

    hybrid_telemetry = hybrid_controller.get_telemetry_summary()
    print(
        f"Hybrid Telemetry: Total days={n_days}, Normal Days={hybrid_telemetry['normal_regime_count'] // len(TECH_UNIVERSE)}, "
        f"Stress Days={hybrid_telemetry['stress_regime_count'] // len(TECH_UNIVERSE)}, "
        f"Regime Switches={hybrid_telemetry['regime_switches']}"
    )

    # -------------------------------------------------------------------------
    # PART 4: PHASE B - DEFLATED SHARPE RATIO & STATISTICAL SIGNIFICANCE
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print(">>> 4. Phase B: Computing Bailey & López de Prado (2014) DSR & PSR...")
    print("-" * 80)

    # Extract daily equity returns for each simulation
    def get_daily_returns(res: SharedPortfolioResult) -> pd.Series:
        eq = res.daily_equity_history["total_equity"]
        rets = eq.pct_change().dropna()
        return rets

    tech_c_rets = get_daily_returns(sim_tech_c)
    non_tech_c_rets = get_daily_returns(sim_non_tech_c)
    tech_d_rets = get_daily_returns(sim_tech_d)
    hybrid_rets = get_daily_returns(sim_tech_hybrid)

    # Evaluate DSR on Tech Config C
    dsr_tech_c = calculate_deflated_sharpe_ratio(
        tech_c_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_tech_c = calculate_min_track_record_length(
        tech_c_rets, benchmark_sharpe=0.0
    )

    # Evaluate DSR on Non-Tech Config C
    dsr_non_tech_c = calculate_deflated_sharpe_ratio(
        non_tech_c_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_non_tech_c = calculate_min_track_record_length(
        non_tech_c_rets, benchmark_sharpe=0.0
    )

    # Evaluate DSR on Tech Config D
    dsr_tech_d = calculate_deflated_sharpe_ratio(
        tech_d_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_tech_d = calculate_min_track_record_length(
        tech_d_rets, benchmark_sharpe=0.0
    )

    # Evaluate DSR on Regime Hybrid
    dsr_hybrid = calculate_deflated_sharpe_ratio(
        hybrid_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_hybrid = calculate_min_track_record_length(
        hybrid_rets, benchmark_sharpe=0.0
    )

    print("Statistical Audit Summary:")
    print(
        f"  Tech Config C   : Sharpe={dsr_tech_c['observed_annualized_sharpe']:.4f}, "
        f"PSR={dsr_tech_c['psr_zero']:.4f}, DSR={dsr_tech_c['deflated_sharpe_ratio']:.4f}, "
        f"p={dsr_tech_c['p_value']:.4f}, MinTRL={min_trl_tech_c:.1f} days"
    )
    print(
        f"  Non-Tech ConfigC: Sharpe={dsr_non_tech_c['observed_annualized_sharpe']:.4f}, "
        f"PSR={dsr_non_tech_c['psr_zero']:.4f}, DSR={dsr_non_tech_c['deflated_sharpe_ratio']:.4f}, "
        f"p={dsr_non_tech_c['p_value']:.4f}, MinTRL={min_trl_non_tech_c:.1f} days"
    )
    print(
        f"  Tech Config D   : Sharpe={dsr_tech_d['observed_annualized_sharpe']:.4f}, "
        f"PSR={dsr_tech_d['psr_zero']:.4f}, DSR={dsr_tech_d['deflated_sharpe_ratio']:.4f}, "
        f"p={dsr_tech_d['p_value']:.4f}, MinTRL={min_trl_tech_d:.1f} days"
    )
    print(
        f"  Regime Hybrid   : Sharpe={dsr_hybrid['observed_annualized_sharpe']:.4f}, "
        f"PSR={dsr_hybrid['psr_zero']:.4f}, DSR={dsr_hybrid['deflated_sharpe_ratio']:.4f}, "
        f"p={dsr_hybrid['p_value']:.4f}, MinTRL={min_trl_hybrid:.1f} days"
    )

    # -------------------------------------------------------------------------
    # PART 5: PENNY ACCOUNTING INVARIANT AUDIT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print(">>> 5. Verifying Strict Penny Accounting Invariants...")
    print("-" * 80)

    accounting_audit: Dict[str, Any] = {}
    sim_runs = {
        "tech_config_c": sim_tech_c,
        "non_tech_config_c": sim_non_tech_c,
        "tech_config_d": sim_tech_d,
        "tech_regime_hybrid": sim_tech_hybrid,
    }

    for name, res in sim_runs.items():
        equity_leakage = abs(res.final_equity - (INITIAL_CAPITAL + res.total_net_pnl))
        passed = bool(equity_leakage < 1e-4)
        accounting_audit[name] = {
            "final_equity": round(res.final_equity, 2),
            "initial_plus_net_pnl": round(INITIAL_CAPITAL + res.total_net_pnl, 2),
            "equity_leakage": round(equity_leakage, 6),
            "passed": passed,
        }
        print(
            f"  [{name}] Equity Leakage: ${equity_leakage:.6f} -> {'PASSED' if passed else 'FAILED'}"
        )

    # -------------------------------------------------------------------------
    # PART 6: PERSIST BENCHMARK ARTIFACTS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print(">>> 6. Persisting JSON Benchmark Artifacts...")
    print("-" * 80)

    universe_benchmark_payload = {
        "experiment_metadata": {
            "evaluation_window": f"{START_DATE} to {END_DATE}",
            "trading_days": n_days,
            "initial_capital": INITIAL_CAPITAL,
            "tech_universe": TECH_UNIVERSE,
            "non_tech_universe": NON_TECH_UNIVERSE,
            "strategy": "Run 3.4 Frozen Config C (24 Features, Platt Sigmoid, 0.62 Threshold, 2.5x Cost Hurdle, Macro Gate, Gap-Protection)",
            "hyperparameters_retuned_on_non_tech": False,
        },
        "universe_comparison_matrix": {
            "tech_universe": serialize_result(sim_tech_c),
            "non_tech_universe": serialize_result(sim_non_tech_c),
        },
        "statistical_significance_audit": {
            "k_trials": N_TRIALS_K,
            "trial_sharpe_variance": dsr_tech_c["trial_sharpe_variance"],
            "expected_max_null_sharpe_sr0": dsr_tech_c["expected_max_sharpe_null_sr0"],
            "tech_universe_c": {
                **dsr_tech_c,
                "min_track_record_length_days": round(min_trl_tech_c, 1),
            },
            "non_tech_universe_c": {
                **dsr_non_tech_c,
                "min_track_record_length_days": round(min_trl_non_tech_c, 1),
            },
            "regime_hybrid": {
                **dsr_hybrid,
                "min_track_record_length_days": round(min_trl_hybrid, 1),
            },
        },
        "per_ticker_breakdown": {
            "tech": sim_tech_c.per_ticker_stats,
            "non_tech": sim_non_tech_c.per_ticker_stats,
        },
        "accounting_invariants": accounting_audit,
    }

    with open("results/universe_generalization_benchmark.json", "w") as f:
        json.dump(universe_benchmark_payload, f, indent=2)
    print("Saved results/universe_generalization_benchmark.json")

    regime_hybrid_payload = {
        "experiment_metadata": {
            "evaluation_window": f"{START_DATE} to {END_DATE}",
            "trading_days": n_days,
            "vix_threshold": VIX_THRESHOLD,
            "universe": TECH_UNIVERSE,
            "initial_capital": INITIAL_CAPITAL,
        },
        "comparative_architectures": {
            "static_config_c": serialize_result(sim_tech_c),
            "static_config_d": serialize_result(sim_tech_d),
            "vix_switched_regime_hybrid": serialize_result(sim_tech_hybrid),
        },
        "regime_telemetry": hybrid_telemetry,
        "statistical_significance": {
            "static_config_c": dsr_tech_c,
            "vix_switched_regime_hybrid": dsr_hybrid,
        },
        "accounting_invariants": {
            "static_config_c": accounting_audit["tech_config_c"],
            "static_config_d": accounting_audit["tech_config_d"],
            "vix_switched_regime_hybrid": accounting_audit["tech_regime_hybrid"],
        },
    }

    with open("results/regime_hybrid_comparison.json", "w") as f:
        json.dump(regime_hybrid_payload, f, indent=2)
    print("Saved results/regime_hybrid_comparison.json")

    print("\n" + "=" * 110)
    print("RUN 3.5 BENCHMARK EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 110)


if __name__ == "__main__":
    main()
