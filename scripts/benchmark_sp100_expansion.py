"""
Phase 1: S&P 100 & Sector-Leader Expansion Benchmark inside SharedPortfolioEngine.

Benchmarks 30 liquid sector leaders alongside the 22-asset Canary universe
over 2022-01-03 to 2026-09-09 ($70,000 capital, 5-fold Purged CV, Platt Sigmoid,
CostAwareTradeFilter, SPY SMA200, gamma_gap=1.0, 50% sector cap, 80% gross leverage).

Outputs results/sp100_expansion_benchmark.json.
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
from src.config import UNIFIED_PORTFOLIO_TICKERS  # noqa: E402

SP100_SECTOR_MAP: Dict[str, str] = {
    **GLOBAL_ETF_SECTOR_MAP,
    "PANW": "TECH",
    "CRWD": "TECH",
    "ANET": "TECH",
    "KLAC": "TECH",
    "LRCX": "TECH",
    "AMAT": "TECH",
    "MU": "TECH",
    "ASML": "TECH",
    "NOW": "TECH",
    "INTU": "TECH",
    "INTC": "TECH",
    "ABBV": "HEALTHCARE",
    "MRK": "HEALTHCARE",
    "TMO": "HEALTHCARE",
    "BAC": "FINANCIALS",
    "MS": "FINANCIALS",
    "BLK": "FINANCIALS",
    "RTX": "INDUSTRIALS",
    "LMT": "INDUSTRIALS",
    "ETN": "INDUSTRIALS",
    "GE": "INDUSTRIALS",
    "UNP": "INDUSTRIALS",
    "CVX": "ENERGY",
    "COP": "ENERGY",
    "WMT": "STAPLES",
    "HD": "CONSUMER_DISC",
    "LOW": "CONSUMER_DISC",
    "DIS": "COMM_SERVICES",
    "NEE": "UTILITIES",
    "LIN": "MATERIALS",
}

SP100_CANDIDATES: List[str] = [
    "PANW",
    "CRWD",
    "ANET",
    "KLAC",
    "LRCX",
    "AMAT",
    "MU",
    "ASML",
    "NOW",
    "INTU",
    "INTC",
    "ABBV",
    "MRK",
    "TMO",
    "BAC",
    "MS",
    "BLK",
    "RTX",
    "LMT",
    "ETN",
    "GE",
    "UNP",
    "CVX",
    "COP",
    "WMT",
    "HD",
    "LOW",
    "DIS",
    "NEE",
    "LIN",
]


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

    base_22 = list(UNIFIED_PORTFOLIO_TICKERS)
    all_candidates = base_22 + [t for t in SP100_CANDIDATES if t not in base_22]
    print(f"Fetching & aligning {len(all_candidates)} assets...")
    price_tables, feature_tables, sentiment_series = load_etf_data(
        all_candidates, canonical_index
    )
    valid_tickers = [t for t in all_candidates if t in price_tables]
    valid_new = [t for t in SP100_CANDIDATES if t in price_tables and t not in base_22]

    print(f"Training & calibrating {len(valid_tickers)} assets...")
    base_preds = train_platt_models(valid_tickers, feature_tables, price_tables)
    spec_convs = compute_specialist_convictions_matrix(
        valid_tickers, price_tables, feature_tables, sentiment_series, dates_list
    )
    preds_c = compute_static_config_c_predictions(valid_tickers, base_preds, spec_convs)

    res_22 = execute_simulation(
        base_22,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=SP100_SECTOR_MAP,
    )
    res_all = execute_simulation(
        valid_tickers,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=SP100_SECTOR_MAP,
    )

    s22 = summarize_result("Baseline_22", res_22)
    s_all = summarize_result(f"All_{len(valid_tickers)}", res_all)

    winners = [
        t
        for t in valid_new
        if s_all["per_ticker"].get(t, {}).get("net_pnl", 0.0) > 0
        and s_all["per_ticker"].get(t, {}).get("trades", 0) >= 2
    ]
    s_best = s22
    if winners:
        res_best = execute_simulation(
            base_22 + winners,
            preds_c,
            price_tables,
            spy_df,
            min_atr_pct=0.0125,
            sector_map=SP100_SECTOR_MAP,
        )
        s_best = summarize_result(f"Canary22_Plus_{len(winners)}Winners", res_best)

    out = {
        "baseline_22": s22,
        "all_candidates": s_all,
        "canary_plus_winners": s_best,
        "winning_additions": winners,
    }
    Path("results/sp100_expansion_benchmark.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    for s in [s22, s_all, s_best]:
        print(
            f"{s['name']:26s} | Equity=${s['final_equity']:9,.2f} | "
            f"Net=${s['net_pnl']:+8,.2f} ({s['total_return_pct']:+5.2f}%) | "
            f"Sharpe={s['sharpe_ratio']:6.4f} | MaxDD={s['max_drawdown_pct']:6.2f}% | "
            f"WR={s['win_rate_pct']:5.2f}% | Trades={s['total_trades']}"
        )
    print("\nWinning New S&P 100 Additions:")
    for t in winners:
        tm = s_all["per_ticker"][t]
        print(
            f"  {t:6s} ({SP100_SECTOR_MAP[t]:13s}): Net=${tm['net_pnl']:+8,.2f} | "
            f"Trades={tm['trades']:2d} | WR={tm['win_rate_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
