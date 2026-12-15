"""
Global Country & Macro ETFs Benchmark Runner (Phase 1 Expansion).

Fetches live daily bars for 12 Global Country & Macro ETFs:
- Country/Region: INDA (India), EWJ (Japan), EWG (Germany), EWU (UK), EWC (Canada), FXI (China), EEM (EM)
- Commodities/Macro: GLD (Gold), SLV (Silver), USO (Oil), TLT (20Y Treasuries), UUP (USD)

Computes the 24 CHAMPION_FEATURES_24 directly from raw OHLCV + create_technical_indicators,
trains 5-fold Purged CV XGBoost + Platt Sigmoid models, and benchmarks:
1. Current 19-Asset Equity Universe
2. 19 Equities + 12 Global Macro/Country ETFs (31 Assets)
3. Current 19 Equities + Profitable Global ETFs

Outputs results/global_etf_expansion_benchmark.json.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from scripts.run_unified_multisector_benchmark import (  # noqa: E402
    END_DATE,
    START_DATE,
    compute_rolling_corwin_schultz,
    compute_specialist_convictions_matrix,
    compute_static_config_c_predictions,
    execute_simulation,
    load_all_ticker_data,
    train_platt_models,
)
from scripts.benchmark_high_value_expansion import (  # noqa: E402
    CANDIDATE_SECTOR_MAP,
    summarize_result,
)
from src.config import CHAMPION_FEATURES_24, UNIFIED_PORTFOLIO_TICKERS  # noqa: E402
from src.data_ingestion import get_price_history  # noqa: E402
from src.feature_engineering import create_technical_indicators  # noqa: E402

GLOBAL_ETF_SECTOR_MAP = {
    **CANDIDATE_SECTOR_MAP,
    "INDA": "INTL_INDIA",
    "EWJ": "INTL_JAPAN",
    "EWG": "INTL_EUROPE",
    "EWU": "INTL_UK",
    "EWC": "INTL_CANADA",
    "FXI": "INTL_CHINA",
    "EEM": "INTL_EM",
    "GLD": "COMMODITIES",
    "SLV": "COMMODITIES",
    "USO": "COMMODITIES",
    "TLT": "FIXED_INCOME",
    "UUP": "FX_USD",
}

GLOBAL_MACRO_ETFS: List[str] = [
    "INDA",
    "EWJ",
    "EWG",
    "EWU",
    "EWC",
    "FXI",
    "EEM",
    "GLD",
    "SLV",
    "USO",
    "TLT",
    "UUP",
]


def load_etf_data(
    etfs: List[str], canonical_index: pd.DatetimeIndex
) -> tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.Series]]:
    """Fetch OHLCV and build 24-feature matrices directly for Global ETFs."""
    price_tables: Dict[str, pd.DataFrame] = {}
    feature_tables: Dict[str, pd.DataFrame] = {}
    sentiment_series: Dict[str, pd.Series] = {}

    for ticker in etfs:
        raw_df = get_price_history(ticker, period="max", use_cache=True)
        if raw_df is None or raw_df.empty:
            continue
        raw_df = raw_df.copy()
        raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None)
        raw_df = raw_df.sort_index()
        raw_df = raw_df[~raw_df.index.duplicated(keep="last")]

        ti = create_technical_indicators(raw_df)
        ti.index = pd.to_datetime(ti.index).tz_localize(None)
        ti = ti[~ti.index.duplicated(keep="last")]

        raw_aligned = raw_df.reindex(canonical_index).ffill().bfill()
        ti_aligned = ti.reindex(canonical_index).ffill().bfill()

        df_sub = pd.DataFrame(index=canonical_index)
        df_sub["Close"] = raw_aligned["Close"]
        df_sub["Open"] = (
            raw_aligned["Open"]
            if "Open" in raw_aligned.columns
            else raw_aligned["Close"]
        )
        df_sub["High"] = (
            raw_aligned["High"]
            if "High" in raw_aligned.columns
            else raw_aligned["Close"]
        )
        df_sub["Low"] = (
            raw_aligned["Low"] if "Low" in raw_aligned.columns else raw_aligned["Close"]
        )
        df_sub["Volume"] = (
            raw_aligned["Volume"] if "Volume" in raw_aligned.columns else 1e6
        )
        df_sub["atr"] = (
            ti_aligned["atr"]
            if "atr" in ti_aligned.columns
            else df_sub["Close"] * 0.015
        )
        df_sub["atr14"] = df_sub["atr"]
        df_sub["half_spread_cs"] = compute_rolling_corwin_schultz(
            df_sub["High"].values, df_sub["Low"].values
        )
        price_tables[ticker] = df_sub

        feat_df = ti_aligned[
            [c for c in CHAMPION_FEATURES_24 if c in ti_aligned.columns]
        ].copy()
        for col in CHAMPION_FEATURES_24:
            if col not in feat_df.columns:
                feat_df[col] = 0.0
        feature_tables[ticker] = feat_df[CHAMPION_FEATURES_24].fillna(0.0)
        sentiment_series[ticker] = pd.Series(0.0, index=canonical_index)

    return price_tables, feature_tables, sentiment_series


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

    base_19 = list(UNIFIED_PORTFOLIO_TICKERS)
    p_base, f_base, s_base = load_all_ticker_data(base_19, canonical_index)
    p_etf, f_etf, s_etf = load_etf_data(GLOBAL_MACRO_ETFS, canonical_index)

    valid_etfs = [t for t in GLOBAL_MACRO_ETFS if t in p_etf]
    all_tickers = base_19 + valid_etfs
    price_tables = {**p_base, **p_etf}
    feature_tables = {**f_base, **f_etf}
    sentiment_series = {**s_base, **s_etf}

    print(
        f"Training & calibrating {len(all_tickers)} assets ({len(base_19)} equities + {len(valid_etfs)} global ETFs)..."
    )
    base_preds = train_platt_models(all_tickers, feature_tables, price_tables)
    spec_convs = compute_specialist_convictions_matrix(
        all_tickers, price_tables, feature_tables, sentiment_series, dates_list
    )
    preds_c = compute_static_config_c_predictions(all_tickers, base_preds, spec_convs)

    res_19 = execute_simulation(
        base_19,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=GLOBAL_ETF_SECTOR_MAP,
    )
    res_all = execute_simulation(
        all_tickers,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=GLOBAL_ETF_SECTOR_MAP,
    )

    s19 = summarize_result("Equities_19", res_19)
    s_all = summarize_result(f"Equities19_Plus_{len(valid_etfs)}ETFs", res_all)

    profitable_etfs = [
        t
        for t in valid_etfs
        if s_all["per_ticker"].get(t, {}).get("net_pnl", 0.0) > 0
        and s_all["per_ticker"].get(t, {}).get("trades", 0) >= 1
    ]
    s_best = s_all
    if profitable_etfs:
        res_best = execute_simulation(
            base_19 + profitable_etfs,
            preds_c,
            price_tables,
            spy_df,
            min_atr_pct=0.0125,
            sector_map=GLOBAL_ETF_SECTOR_MAP,
        )
        s_best = summarize_result(
            f"Equities19_Plus_{len(profitable_etfs)}WinETFs", res_best
        )

    out = {
        "equities_19": s19,
        "equities_plus_all_etfs": s_all,
        "equities_plus_profitable_etfs": s_best,
        "profitable_etfs": profitable_etfs,
        "valid_etfs": valid_etfs,
    }
    Path("results/global_etf_expansion_benchmark.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    for s in [s19, s_all, s_best]:
        print(
            f"{s['name']:28s} | Equity=${s['final_equity']:9,.2f} | "
            f"Net=${s['net_pnl']:+8,.2f} ({s['total_return_pct']:+5.2f}%) | "
            f"Sharpe={s['sharpe_ratio']:6.4f} | MaxDD={s['max_drawdown_pct']:6.2f}% | "
            f"WR={s['win_rate_pct']:5.2f}% | Trades={s['total_trades']}"
        )
    print("\nGlobal ETF Breakdown:")
    for t in valid_etfs:
        tm = s_all["per_ticker"].get(
            t, {"net_pnl": 0.0, "trades": 0, "win_rate_pct": 0.0}
        )
        print(
            f"  {t:6s} ({GLOBAL_ETF_SECTOR_MAP[t]:13s}): Net=${tm['net_pnl']:+8,.2f} | "
            f"Trades={tm['trades']:2d} | WR={tm['win_rate_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
