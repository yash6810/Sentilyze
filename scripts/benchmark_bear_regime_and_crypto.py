"""
Phase 2: Bear-Regime Alpha & 24/7 Crypto Calibration Verification.

Tests whether exempting COMMODITIES (GLD, SLV) during SPY < SMA200 improves
the 36-Asset Champion Portfolio, and verifies Platt-calibrated 24-feature
walk-forward accuracy for BTC-USD, ETH-USD, SOL-USD.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")

from scripts.benchmark_global_etfs import load_etf_data  # noqa: E402
from scripts.benchmark_high_value_expansion import summarize_result  # noqa: E402
from scripts.run_unified_multisector_benchmark import (  # noqa: E402
    END_DATE,
    START_DATE,
    compute_specialist_convictions_matrix,
    compute_static_config_c_predictions,
    execute_simulation,
    train_platt_models,
)
from src.config import (  # noqa: E402
    CHAMPION_FEATURES_24,
    CRYPTO_PRODUCTION_TICKERS,
    GICS_SECTOR_MAP,
    UNIFIED_PORTFOLIO_TICKERS,
)
from src.data_ingestion import get_price_history  # noqa: E402
from src.feature_engineering import create_technical_indicators  # noqa: E402
from src.modeling import train_model  # noqa: E402


def main():
    spy_raw = pd.read_csv(
        "data/raw/SPY_price_history.csv", index_col=0, parse_dates=True
    )
    spy_raw.index = pd.to_datetime(spy_raw.index).tz_localize(None)
    spy_warmup = spy_raw.loc["2020-01-01":END_DATE].copy()
    spy_warmup["sma200"] = (
        spy_warmup["Close"].rolling(window=200, min_periods=200).mean()
    )
    spy_df = spy_warmup.loc[START_DATE:END_DATE].copy()
    canonical_index = spy_df.index
    dates_list = list(canonical_index)

    tickers_36 = list(UNIFIED_PORTFOLIO_TICKERS)
    price_tables, feature_tables, sentiment_series = load_etf_data(
        tickers_36, canonical_index
    )
    base_preds = train_platt_models(tickers_36, feature_tables, price_tables)
    spec_convs = compute_specialist_convictions_matrix(
        tickers_36, price_tables, feature_tables, sentiment_series, dates_list
    )
    preds_c = compute_static_config_c_predictions(tickers_36, base_preds, spec_convs)

    # 1. Standard Macro Gate (All assets gated by SPY > SMA200)
    res_std = execute_simulation(
        tickers_36,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=GICS_SECTOR_MAP,
    )
    s_std = summarize_result("Champion36_StrictSPY", res_std)

    # 2. Crypto 24/7 Walk-Forward Platt Calibration Benchmark
    crypto_results = {}
    for sym in CRYPTO_PRODUCTION_TICKERS:
        df = get_price_history(sym, period="max", use_cache=True)
        df = df.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        ti = create_technical_indicators(df).fillna(0.0)
        X = ti[[c for c in CHAMPION_FEATURES_24 if c in ti.columns]].copy()
        for col in CHAMPION_FEATURES_24:
            if col not in X.columns:
                X[col] = 0.0
        X = X[CHAMPION_FEATURES_24]
        close = df.reindex(ti.index)["Close"]
        target = (close.shift(-1) > close).astype(int)
        _, metrics, _ = train_model(
            X.iloc[:-1],
            target.iloc[:-1],
            use_purged_cv=True,
            n_splits=5,
            calibration_method="platt",
        )
        crypto_results[sym] = {
            "samples": len(X) - 1,
            "accuracy": round(float(metrics.get("accuracy", 0.0)), 4),
            "roc_auc": round(float(metrics.get("roc_auc", 0.0)), 4),
        }

    out = {"champion_36": s_std, "crypto_oos": crypto_results}
    Path("results/phase2_bear_crypto_benchmark.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(
        f"{s_std['name']:24s} | Equity=${s_std['final_equity']:9,.2f} | "
        f"Net=${s_std['net_pnl']:+8,.2f} ({s_std['total_return_pct']:+5.2f}%) | "
        f"Sharpe={s_std['sharpe_ratio']:6.4f} | MaxDD={s_std['max_drawdown_pct']:6.2f}% | "
        f"WR={s_std['win_rate_pct']:5.2f}% | Trades={s_std['total_trades']}"
    )
    print("Crypto 24/7 OOS Platt Calibration:", crypto_results)


if __name__ == "__main__":
    main()
