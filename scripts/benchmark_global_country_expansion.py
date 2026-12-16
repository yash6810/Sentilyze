"""
Global Country ETFs & Top US/Global Leaders Expansion Benchmark inside SharedPortfolioEngine.

Benchmarks 20 candidates (10 International Country ETFs + 10 Current Top US/Global Leaders)
alongside the 36-asset UNIFIED_PORTFOLIO_TICKERS universe over 2022-01-03 to 2026-09-09
($70,000 capital, 5-fold Purged CV, Platt Sigmoid, CostAwareTradeFilter, SPY SMA200,
gamma_gap=1.0, 50% sector cap, 80% gross leverage).

Outputs results/global_country_expansion_benchmark.json.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

sys.path.insert(0, ".")

from scripts.benchmark_global_etfs import (  # noqa: E402
    GLOBAL_ETF_SECTOR_MAP,
    load_etf_data,
)
from scripts.benchmark_high_value_expansion import summarize_result  # noqa: E402
from scripts.run_unified_multisector_benchmark import (  # noqa: E402
    END_DATE,
    START_DATE,
    compute_specialist_convictions_matrix,
    compute_static_config_c_predictions,
    execute_simulation,
    train_platt_models,
)
from src.config import GICS_SECTOR_MAP, UNIFIED_PORTFOLIO_TICKERS  # noqa: E402

EXPANSION_SECTOR_MAP: Dict[str, str] = {
    **GLOBAL_ETF_SECTOR_MAP,
    **GICS_SECTOR_MAP,
    # International Country ETFs
    "EWJ": "INTL_JAPAN",
    "EWZ": "INTL_BRAZIL",
    "INDA": "INTL_INDIA",
    "FXI": "INTL_CHINA",
    "EWG": "INTL_EUROPE",
    "EWU": "INTL_UK",
    "EWY": "INTL_KOREA",
    "EWT": "INTL_TAIWAN",
    "EWA": "INTL_AUSTRALIA",
    "EWC": "INTL_CANADA",
    # Current Top US/Global Leaders
    "ORCL": "TECH",
    "PLTR": "TECH",
    "NFLX": "COMM_SERVICES",
    "CRWD": "TECH",
    "GE": "INDUSTRIALS",
    "TSM": "TECH",
    "ASML": "TECH",
    "HWM": "INDUSTRIALS",
    "VRT": "INDUSTRIALS",
    "VST": "UTILITIES",
}

INTL_COUNTRY_ETFS: List[str] = [
    "EWJ",
    "EWZ",
    "INDA",
    "FXI",
    "EWG",
    "EWU",
    "EWY",
    "EWT",
    "EWA",
    "EWC",
]

GLOBAL_LEADERS: List[str] = [
    "ORCL",
    "PLTR",
    "NFLX",
    "CRWD",
    "GE",
    "TSM",
    "ASML",
    "HWM",
    "VRT",
    "VST",
]

EXPANSION_CANDIDATES: List[str] = INTL_COUNTRY_ETFS + GLOBAL_LEADERS


def main() -> None:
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

    base_36 = list(UNIFIED_PORTFOLIO_TICKERS)
    all_candidates = base_36 + [t for t in EXPANSION_CANDIDATES if t not in base_36]
    print(f"Fetching & aligning {len(all_candidates)} assets...")
    price_tables, feature_tables, sentiment_series = load_etf_data(
        all_candidates, canonical_index
    )
    valid_tickers = [t for t in all_candidates if t in price_tables]
    valid_new = [
        t for t in EXPANSION_CANDIDATES if t in price_tables and t not in base_36
    ]

    print(f"Training & calibrating {len(valid_tickers)} assets...")
    base_preds = train_platt_models(valid_tickers, feature_tables, price_tables)
    spec_convs = compute_specialist_convictions_matrix(
        valid_tickers, price_tables, feature_tables, sentiment_series, dates_list
    )
    preds_c = compute_static_config_c_predictions(valid_tickers, base_preds, spec_convs)

    res_36 = execute_simulation(
        base_36,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=EXPANSION_SECTOR_MAP,
    )
    res_all = execute_simulation(
        valid_tickers,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=EXPANSION_SECTOR_MAP,
    )

    s36 = summarize_result("Baseline_36", res_36)
    s_all = summarize_result(f"All_{len(valid_tickers)}", res_all)

    winners = [
        t for t in valid_new if s_all["per_ticker"].get(t, {}).get("net_pnl", 0.0) > 0
    ]
    s_best = s36
    if winners:
        res_best = execute_simulation(
            base_36 + winners,
            preds_c,
            price_tables,
            spy_df,
            min_atr_pct=0.0125,
            sector_map=EXPANSION_SECTOR_MAP,
        )
        s_best = summarize_result("Baseline_36_Plus_Winners", res_best)

    out = {
        "baseline_36": s36,
        "all_candidates": s_all,
        "baseline_36_plus_winners": s_best,
        "winning_additions": winners,
        "candidate_breakdown": {t: s_all["per_ticker"].get(t, {}) for t in valid_new},
    }
    Path("results/global_country_expansion_benchmark.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    for s in [s36, s_all, s_best]:
        print(
            f"{s['name']:26s} | Equity=${s['final_equity']:9,.2f} | "
            f"Net=${s['net_pnl']:+8,.2f} ({s['total_return_pct']:+5.2f}%) | "
            f"Sharpe={s['sharpe_ratio']:6.4f} | MaxDD={s['max_drawdown_pct']:6.2f}% | "
            f"WR={s['win_rate_pct']:5.2f}% | Trades={s['total_trades']}"
        )
    print("\nWinning New Additions (net_pnl > 0):")
    for t in winners:
        tm = s_all["per_ticker"][t]
        print(
            f"  {t:6s} ({EXPANSION_SECTOR_MAP[t]:14s}): Net=${tm['net_pnl']:+8,.2f} | "
            f"Trades={tm['trades']:2d} | WR={tm['win_rate_pct']:5.1f}%"
        )
    print("\nNon-Winning / Zero-Trade Candidates:")
    for t in valid_new:
        if t not in winners:
            tm = s_all["per_ticker"].get(
                t, {"net_pnl": 0.0, "trades": 0, "win_rate_pct": 0.0}
            )
            print(
                f"  {t:6s} ({EXPANSION_SECTOR_MAP[t]:14s}): Net=${tm.get('net_pnl', 0.0):+8,.2f} | "
                f"Trades={tm.get('trades', 0):2d} | WR={tm.get('win_rate_pct', 0.0):5.1f}%"
            )


if __name__ == "__main__":
    main()
