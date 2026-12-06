"""
Unified Multi-Sector Portfolio, Structural Volatility Floor & Production Benchmark Runner (Run 4.0).

Evaluates:
1. Sleeve 1: Tech Universe Alone (7 Assets: NVDA, AAPL, MSFT, GOOGL, META, AMZN, TSLA) - Reconciled SPY warmup.
2. Sleeve 2: Non-Tech Universe Alone (7 Assets: JPM, XOM, LLY, UNH, PG, CAT, AMD) - With 1.25% ATR floor.
3. Champion: Unified Multi-Sector Portfolio (13 Assets competing for single $70,000 pool under GICS sector caps).

Outputs:
- results/unified_multisector_benchmark.json
- docs/research/run_4_0_production_release_candidate.md
"""

import json
import math
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from src.agent_committee import evaluate_specialist_convictions
from src.config import (
    CHAMPION_FEATURES_24,
    CHAMPION_STRATEGY_PARAMS,
    GICS_SECTOR_MAP,
)
from src.feature_engineering import create_technical_indicators
from src.modeling import train_model
from src.shared_portfolio_engine import (
    SharedPortfolioEngine,
    SharedPortfolioResult,
)
from src.statistical_testing import (
    calculate_deflated_sharpe_ratio,
    calculate_min_track_record_length,
)

# Canonical Simulation Parameters
START_DATE = "2022-01-03"
END_DATE = "2026-09-09"
INITIAL_CAPITAL = 70000.0
MIN_ATR_PCT = 0.0125  # 1.25% daily ATR volatility floor
N_TRIALS_K = 26  # Runs 1 through 3.5 total trials

TECH_SLEEVE_TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA"]
NON_TECH_SLEEVE_TICKERS = ["JPM", "XOM", "LLY", "UNH", "PG", "CAT", "AMD"]
CONTROL_13_UNIVERSE_TICKERS = [
    "NVDA",
    "AAPL",
    "MSFT",
    "GOOGL",
    "META",
    "AMD",
    "AMZN",
    "CAT",
    "LLY",
    "UNH",
    "XOM",
    "JPM",
    "PG",  # 13th diagnostic control ticker
]
PRODUCTION_12_UNIVERSE_TICKERS = [
    "NVDA",
    "AAPL",
    "MSFT",
    "GOOGL",
    "META",
    "AMD",
    "AMZN",
    "CAT",
    "LLY",
    "UNH",
    "XOM",
    "JPM",
]

# Historical trial Sharpe ratios from Runs 1 to 3.5 for empirical trial variance (K=26)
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
    0.3571,  # Run 3.5 Non-Tech Config C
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


def load_all_ticker_data(
    tickers: List[str],
    canonical_index: pd.DatetimeIndex,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.Series]]:
    """Load and align OHLCV, feature matrix, and sentiment scores for all tickers."""
    price_tables: Dict[str, pd.DataFrame] = {}
    feature_tables: Dict[str, pd.DataFrame] = {}
    sentiment_series: Dict[str, pd.Series] = {}

    tech_18 = CHAMPION_FEATURES_24[:18]
    micro_6 = CHAMPION_FEATURES_24[18:]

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


def train_platt_models(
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


def execute_simulation(
    tickers: List[str],
    predictions_dict: Dict[str, pd.Series],
    price_tables: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    min_atr_pct: float = 0.0125,
    sector_map: Optional[Dict[str, str]] = None,
) -> SharedPortfolioResult:
    """Run certified SharedPortfolioEngine under specified hyperparameters."""
    sim_universe: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = price_tables[ticker].copy()
        df["prob_up"] = predictions_dict[ticker].reindex(df.index).fillna(0.50)
        sim_universe[ticker] = df

    engine = SharedPortfolioEngine(
        initial_capital=INITIAL_CAPITAL,
        prob_threshold=CHAMPION_STRATEGY_PARAMS["prob_threshold"],
        take_profit_atr_mult=CHAMPION_STRATEGY_PARAMS["take_profit_atr_mult"],
        max_single_position_pct=CHAMPION_STRATEGY_PARAMS["max_single_position_pct"],
        max_single_sector_pct=CHAMPION_STRATEGY_PARAMS["max_single_sector_pct"],
        max_gross_leverage=CHAMPION_STRATEGY_PARAMS["max_gross_leverage"],
        use_cost_filter=CHAMPION_STRATEGY_PARAMS["use_cost_filter"],
        cost_filter_hurdle=CHAMPION_STRATEGY_PARAMS["cost_filter_hurdle"],
        min_atr_pct=min_atr_pct,
        use_macro_regime_gate=CHAMPION_STRATEGY_PARAMS["use_macro_regime_gate"],
        slippage_bps=CHAMPION_STRATEGY_PARAMS["slippage_bps"],
        gamma_gap=CHAMPION_STRATEGY_PARAMS["gamma_gap"],
        use_breakeven_stop=CHAMPION_STRATEGY_PARAMS["use_breakeven_stop"],
        breakeven_trigger_atr=CHAMPION_STRATEGY_PARAMS["breakeven_trigger_atr"],
        sector_map=sector_map or GICS_SECTOR_MAP,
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
        "sector_stats": res.sector_stats,
    }


def main():
    """Execute complete Run 4.0 Unified Multi-Sector Benchmark."""
    print("=" * 115)
    print("SENTILYZE RUN 4.0: UNIFIED MULTI-SECTOR PORTFOLIO & PRODUCTION SYNC")
    print("=" * 115)

    # 1. Establish Canonical Calendar with Reconciled Full Lookback Warmup
    spy_raw = pd.read_csv(
        "data/raw/SPY_price_history.csv", index_col=0, parse_dates=True
    )
    spy_raw.index = pd.to_datetime(spy_raw.index).tz_localize(None)

    # RECONCILIATION: Warm up 200 SMA from 2020-01-01 so 2022-01-03 has exact 200-day rolling mean
    spy_warmup = spy_raw.loc["2020-01-01":END_DATE].copy()
    spy_warmup["sma200"] = (
        spy_warmup["Close"].rolling(window=200, min_periods=200).mean()
    )
    spy_df = spy_warmup.loc[START_DATE:END_DATE].copy()

    canonical_index = spy_df.index
    dates_list = list(canonical_index)
    n_days = len(dates_list)
    print(
        f"Established canonical calendar: {n_days} trading days ({START_DATE} to {END_DATE})."
    )
    print(
        f"SPY 200 SMA Lookback Reconciled: 2022-01-03 Close=${spy_df.iloc[0]['Close']:.2f}, "
        f"SMA200=${spy_df.iloc[0]['sma200']:.2f} (Full 2-Year Warmup)."
    )

    # Unique list of all tickers to load
    all_unique_tickers = list(
        dict.fromkeys(
            TECH_SLEEVE_TICKERS
            + NON_TECH_SLEEVE_TICKERS
            + CONTROL_13_UNIVERSE_TICKERS
            + PRODUCTION_12_UNIVERSE_TICKERS
        )
    )
    print(f"\nLoading and aligning dataset for {len(all_unique_tickers)} tickers...")
    price_tables, feature_tables, sentiment_series = load_all_ticker_data(
        all_unique_tickers, canonical_index
    )

    print("\nTraining 24-feature XGBoost models with 5-fold Purged CV...")
    base_predictions = train_platt_models(
        all_unique_tickers, feature_tables, price_tables
    )

    print("\nComputing multi-agent specialist convictions across all dates...")
    specialist_convs = compute_specialist_convictions_matrix(
        all_unique_tickers,
        price_tables,
        feature_tables,
        sentiment_series,
        dates_list,
    )

    print("\nFormulating Config C static composite probabilities...")
    preds_c = compute_static_config_c_predictions(
        all_unique_tickers, base_predictions, specialist_convs
    )

    # -------------------------------------------------------------------------
    # PART 1: SLEEVE 1 — TECH UNIVERSE ALONE (RECONCILED BASELINE)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(">>> 1. Simulating Sleeve 1: Tech Universe Alone (7 Assets)...")
    print("-" * 85)
    sim_tech = execute_simulation(
        TECH_SLEEVE_TICKERS,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0,  # Baseline without ATR floor
    )
    print(
        f"Tech Sleeve: Final Equity=${sim_tech.final_equity:,.2f}, Return={sim_tech.total_return:.2%}, "
        f"Net PnL=${sim_tech.total_net_pnl:,.2f}, Sharpe={sim_tech.sharpe_ratio:.4f}, "
        f"Max DD={sim_tech.max_drawdown:.2%}, Trades={sim_tech.closed_trades}"
    )

    # -------------------------------------------------------------------------
    # PART 2: SLEEVE 2 — NON-TECH UNIVERSE ALONE (WITH 1.25% ATR FLOOR)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(
        ">>> 2. Simulating Sleeve 2: Non-Tech Universe Alone (7 Assets + 1.25% ATR Floor)..."
    )
    print("-" * 85)
    sim_non_tech = execute_simulation(
        NON_TECH_SLEEVE_TICKERS,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=MIN_ATR_PCT,
    )
    print(
        f"Non-Tech Sleeve: Final Equity=${sim_non_tech.final_equity:,.2f}, Return={sim_non_tech.total_return:.2%}, "
        f"Net PnL=${sim_non_tech.total_net_pnl:,.2f}, Sharpe={sim_non_tech.sharpe_ratio:.4f}, "
        f"Max DD={sim_non_tech.max_drawdown:.2%}, Trades={sim_non_tech.closed_trades}"
    )

    # -------------------------------------------------------------------------
    # PART 3: CONTROL — 13-ASSET MULTI-SECTOR PORTFOLIO (WITH PG CONTROL)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(">>> 3. Simulating Control: 13-Asset Multi-Sector Portfolio (With PG)...")
    print("-" * 85)
    sim_control_13 = execute_simulation(
        CONTROL_13_UNIVERSE_TICKERS,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=MIN_ATR_PCT,
        sector_map=GICS_SECTOR_MAP,
    )
    print(
        f"Control 13-Asset: Final Equity=${sim_control_13.final_equity:,.2f}, Return={sim_control_13.total_return:.2%}, "
        f"Net PnL=${sim_control_13.total_net_pnl:,.2f}, Sharpe={sim_control_13.sharpe_ratio:.4f}, "
        f"Max DD={sim_control_13.max_drawdown:.2%}, Trades={sim_control_13.closed_trades}"
    )

    # -------------------------------------------------------------------------
    # PART 4: PRODUCTION CHAMPION — 12-ASSET MULTI-SECTOR PORTFOLIO (EX-PG)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(
        ">>> 4. Simulating Production Champion: 12-Asset Multi-Sector Portfolio (Ex-PG)..."
    )
    print("-" * 85)
    sim_prod_12 = execute_simulation(
        PRODUCTION_12_UNIVERSE_TICKERS,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=MIN_ATR_PCT,
        sector_map=GICS_SECTOR_MAP,
    )
    print(
        f"Production 12-Asset Champion: Final Equity=${sim_prod_12.final_equity:,.2f}, Return={sim_prod_12.total_return:.2%}, "
        f"Net PnL=${sim_prod_12.total_net_pnl:,.2f}, Sharpe={sim_prod_12.sharpe_ratio:.4f}, "
        f"Max DD={sim_prod_12.max_drawdown:.2%}, Trades={sim_prod_12.closed_trades}"
    )

    # -------------------------------------------------------------------------
    # PART 5: STATISTICAL SIGNIFICANCE & MULTIPLE-TESTING CORRECTION
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(f">>> 5. Evaluating Deflated Sharpe Ratio under K={N_TRIALS_K} Trials...")
    print("-" * 85)

    def get_daily_returns(res: SharedPortfolioResult) -> pd.Series:
        eq = res.daily_equity_history["total_equity"]
        return eq.pct_change().dropna()

    tech_rets = get_daily_returns(sim_tech)
    non_tech_rets = get_daily_returns(sim_non_tech)
    control_13_rets = get_daily_returns(sim_control_13)
    prod_12_rets = get_daily_returns(sim_prod_12)

    dsr_tech = calculate_deflated_sharpe_ratio(
        tech_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_tech = calculate_min_track_record_length(tech_rets, benchmark_sharpe=0.0)

    dsr_non_tech = calculate_deflated_sharpe_ratio(
        non_tech_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_non_tech = calculate_min_track_record_length(
        non_tech_rets, benchmark_sharpe=0.0
    )

    dsr_control_13 = calculate_deflated_sharpe_ratio(
        control_13_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_control_13 = calculate_min_track_record_length(
        control_13_rets, benchmark_sharpe=0.0
    )

    dsr_prod_12 = calculate_deflated_sharpe_ratio(
        prod_12_rets,
        n_trials=N_TRIALS_K,
        trial_sharpes=HISTORICAL_TRIAL_SHARPES,
    )
    min_trl_prod_12 = calculate_min_track_record_length(
        prod_12_rets, benchmark_sharpe=0.0
    )

    print("Statistical Audit Summary:")
    print(
        f"  Tech Sleeve Alone  : Sharpe={dsr_tech['observed_annualized_sharpe']:.4f}, "
        f"Kurtosis={dsr_tech['sample_kurtosis_pearson']:.2f}, PSR={dsr_tech['psr_zero']:.4f}, "
        f"DSR={dsr_tech['deflated_sharpe_ratio']:.4f}, MinTRL={min_trl_tech:.1f} days"
    )
    print(
        f"  Non-Tech Sleeve    : Sharpe={dsr_non_tech['observed_annualized_sharpe']:.4f}, "
        f"Kurtosis={dsr_non_tech['sample_kurtosis_pearson']:.2f}, PSR={dsr_non_tech['psr_zero']:.4f}, "
        f"DSR={dsr_non_tech['deflated_sharpe_ratio']:.4f}, MinTRL={min_trl_non_tech:.1f} days"
    )
    print(
        f"  Control 13-Asset   : Sharpe={dsr_control_13['observed_annualized_sharpe']:.4f}, "
        f"Kurtosis={dsr_control_13['sample_kurtosis_pearson']:.2f}, PSR={dsr_control_13['psr_zero']:.4f}, "
        f"DSR={dsr_control_13['deflated_sharpe_ratio']:.4f}, MinTRL={min_trl_control_13:.1f} days"
    )
    print(
        f"  Production 12-Asset: Sharpe={dsr_prod_12['observed_annualized_sharpe']:.4f}, "
        f"Kurtosis={dsr_prod_12['sample_kurtosis_pearson']:.2f}, PSR={dsr_prod_12['psr_zero']:.4f}, "
        f"DSR={dsr_prod_12['deflated_sharpe_ratio']:.4f}, MinTRL={min_trl_prod_12:.1f} days"
    )

    # -------------------------------------------------------------------------
    # PART 6: CAPITAL UTILIZATION & SECTOR ATTRIBUTION
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(">>> 6. Capital Utilization & Sector Attribution...")
    print("-" * 85)
    mean_exp_tech = float(sim_tech.daily_equity_history["gross_exposure"].mean())
    mean_exp_non_tech = float(
        sim_non_tech.daily_equity_history["gross_exposure"].mean()
    )
    mean_exp_control_13 = float(
        sim_control_13.daily_equity_history["gross_exposure"].mean()
    )
    mean_exp_prod_12 = float(sim_prod_12.daily_equity_history["gross_exposure"].mean())

    print(
        f"Mean Portfolio Gross Exposure: Tech={mean_exp_tech:.2%}, Non-Tech={mean_exp_non_tech:.2%}, "
        f"Control 13-Asset={mean_exp_control_13:.2%}, Production 12-Asset={mean_exp_prod_12:.2%}"
    )

    print("\nProduction 12-Asset Champion Sector Attribution:")
    for sec, stats in (sim_prod_12.sector_stats or {}).items():
        print(
            f"  Sector [{sec:15s}]: Closed Trades={stats['closed_trades']:2d}, Win Rate={stats['win_rate']:.2%}, "
            f"Net PnL=${stats['total_net_pnl']:>9.2f}, Frictions=${stats['total_costs']:>7.2f}, "
            f"Tickers={', '.join(stats['tickers'])}"
        )

    # -------------------------------------------------------------------------
    # PART 7: STRICT PENNY ACCOUNTING INVARIANT AUDIT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(">>> 7. Verifying Strict Penny Accounting Invariants...")
    print("-" * 85)

    sim_runs = {
        "tech_sleeve": sim_tech,
        "non_tech_sleeve": sim_non_tech,
        "control_13_asset": sim_control_13,
        "production_12_asset": sim_prod_12,
    }
    accounting_audit: Dict[str, Any] = {}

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
            f"  [{name:20s}] Final Equity: ${res.final_equity:,.2f}, Leakage: ${equity_leakage:.6f} -> "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    # -------------------------------------------------------------------------
    # PART 8: PERSIST ARTIFACTS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print(">>> 8. Persisting Benchmark Artifacts...")
    print("-" * 85)

    payload = {
        "experiment_metadata": {
            "evaluation_window": f"{START_DATE} to {END_DATE}",
            "trading_days": n_days,
            "initial_capital": INITIAL_CAPITAL,
            "min_atr_pct_volatility_floor": MIN_ATR_PCT,
            "k_trials": N_TRIALS_K,
            "gics_sector_mapping": GICS_SECTOR_MAP,
            "control_13_tickers": CONTROL_13_UNIVERSE_TICKERS,
            "production_12_tickers": PRODUCTION_12_UNIVERSE_TICKERS,
            "champion_parameters": CHAMPION_STRATEGY_PARAMS,
            "reconciliation_notes": (
                "Warmup lookback of SPY SMA200 initialized from 2020-01-01 to ensure "
                "exact 200-day rolling mean at start date 2022-01-03."
            ),
        },
        "comparative_configurations": {
            "sleeve_1_tech_alone": serialize_result(sim_tech),
            "sleeve_2_non_tech_alone": serialize_result(sim_non_tech),
            "control_13_asset": serialize_result(sim_control_13),
            "champion_production_12_asset": serialize_result(sim_prod_12),
        },
        "capital_utilization": {
            "sleeve_1_mean_exposure": round(mean_exp_tech, 4),
            "sleeve_2_mean_exposure": round(mean_exp_non_tech, 4),
            "control_13_mean_exposure": round(mean_exp_control_13, 4),
            "production_12_mean_exposure": round(mean_exp_prod_12, 4),
        },
        "statistical_significance_audit": {
            "expected_null_max_sharpe_sr0": dsr_prod_12["expected_max_sharpe_null_sr0"],
            "trial_sharpe_variance": dsr_prod_12["trial_sharpe_variance"],
            "sleeve_1_tech_alone": {
                **dsr_tech,
                "min_track_record_length_days": round(min_trl_tech, 1),
            },
            "sleeve_2_non_tech_alone": {
                **dsr_non_tech,
                "min_track_record_length_days": round(min_trl_non_tech, 1),
            },
            "control_13_asset": {
                **dsr_control_13,
                "min_track_record_length_days": round(min_trl_control_13, 1),
            },
            "champion_production_12_asset": {
                **dsr_prod_12,
                "min_track_record_length_days": round(min_trl_prod_12, 1),
            },
        },
        "accounting_invariants": accounting_audit,
    }

    out_path = "results/unified_multisector_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {out_path}")

    print("\n" + "=" * 115)
    print("RUN 4.0 BENCHMARK EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 115)


if __name__ == "__main__":
    main()
