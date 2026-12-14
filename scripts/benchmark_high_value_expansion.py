"""
High-Value Liquid Universe Screening & SharedPortfolioEngine Benchmark.

Compares:
1. Baseline 12-Asset Production Portfolio (Run 4.1)
2. Expanded 28-Asset High-Value Liquid Universe (12 + 16 top liquid/high-Sharpe candidates)
3. Pruned High-Value Champions (only net-profitable tickers from the 28-asset pool)

Outputs results/high_value_universe_benchmark.json.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")

from scripts.run_unified_multisector_benchmark import (  # noqa: E402
    END_DATE,
    PRODUCTION_12_UNIVERSE_TICKERS,
    START_DATE,
    compute_specialist_convictions_matrix,
    compute_static_config_c_predictions,
    execute_simulation,
    load_all_ticker_data,
    train_platt_models,
)

CANDIDATE_SECTOR_MAP = {
    "NVDA": "TECH",
    "AAPL": "TECH",
    "MSFT": "TECH",
    "GOOGL": "TECH",
    "META": "TECH",
    "AMD": "TECH",
    "SHOP": "TECH",
    "ORCL": "TECH",
    "MSTR": "TECH",
    "AVGO": "TECH",
    "PLTR": "TECH",
    "CRM": "TECH",
    "ASX": "TECH",
    "AMZN": "CONSUMER_DISC",
    "TSLA": "CONSUMER_DISC",
    "NFLX": "COMM_SERVICES",
    "CAT": "INDUSTRIALS",
    "BA": "INDUSTRIALS",
    "LLY": "HEALTHCARE",
    "UNH": "HEALTHCARE",
    "BBIO": "HEALTHCARE",
    "XOM": "ENERGY",
    "LEU": "ENERGY",
    "JPM": "FINANCIALS",
    "GS": "FINANCIALS",
    "V": "FINANCIALS",
    "MA": "FINANCIALS",
    "COST": "STAPLES",
}

EXPANSION_ADDITIONS = [
    "SHOP",
    "ORCL",
    "BA",
    "COST",
    "MSTR",
    "TSLA",
    "AVGO",
    "GS",
    "PLTR",
    "NFLX",
    "CRM",
    "V",
    "MA",
    "LEU",
    "ASX",
    "BBIO",
]


def summarize_result(name: str, res) -> dict:
    """Extract clean summary metrics from SharedPortfolioResult."""
    return {
        "name": name,
        "final_equity": round(float(res.final_equity), 2),
        "net_pnl": round(float(res.total_net_pnl), 2),
        "total_return_pct": round(float(res.total_return) * 100.0, 2),
        "max_drawdown_pct": round(float(res.max_drawdown) * 100.0, 2),
        "sharpe_ratio": round(float(res.sharpe_ratio), 4),
        "sortino_ratio": round(float(res.sortino_ratio), 4),
        "win_rate_pct": round(float(res.win_rate) * 100.0, 2),
        "total_trades": int(res.closed_trades),
        "total_friction": round(float(res.total_transaction_costs), 2),
        "per_ticker": {
            t: {
                "net_pnl": round(
                    float(
                        tm.get(
                            "realized_net",
                            tm.get("gross_realized", 0.0) - tm.get("closed_costs", 0.0),
                        )
                    ),
                    2,
                ),
                "trades": int(tm.get("closed_trades", 0)),
                "win_rate_pct": round(float(tm.get("win_rate", 0.0)) * 100.0, 2),
            }
            for t, tm in sorted(
                res.per_ticker_stats.items(),
                key=lambda kv: kv[1].get(
                    "realized_net",
                    kv[1].get("gross_realized", 0.0) - kv[1].get("closed_costs", 0.0),
                ),
                reverse=True,
            )
        },
    }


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

    expanded_28 = list(
        dict.fromkeys(PRODUCTION_12_UNIVERSE_TICKERS + EXPANSION_ADDITIONS)
    )
    print(f"Loading data for {len(expanded_28)} high-value liquid tickers...")
    price_tables, feature_tables, sentiment_series = load_all_ticker_data(
        expanded_28, canonical_index
    )

    print("Training 24-feature XGBoost + Platt Sigmoid (5-fold CPCV)...")
    base_predictions = train_platt_models(expanded_28, feature_tables, price_tables)
    specialist_convs = compute_specialist_convictions_matrix(
        expanded_28, price_tables, feature_tables, sentiment_series, dates_list
    )
    preds_c = compute_static_config_c_predictions(
        expanded_28, base_predictions, specialist_convs
    )

    res_12 = execute_simulation(
        PRODUCTION_12_UNIVERSE_TICKERS,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=CANDIDATE_SECTOR_MAP,
    )
    res_28 = execute_simulation(
        expanded_28,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=CANDIDATE_SECTOR_MAP,
    )

    s12 = summarize_result("Baseline_12", res_12)
    s28 = summarize_result("Expanded_28", res_28)

    # Pruned High-Value Champions: keep Baseline_12 profitable + profitable additions
    profitable_28 = [
        t
        for t, tm in s28["per_ticker"].items()
        if tm["net_pnl"] > 0 and tm["trades"] >= 3
    ]
    res_pruned = None
    s_pruned = None
    if len(profitable_28) >= 6:
        res_pruned = execute_simulation(
            profitable_28,
            preds_c,
            price_tables,
            spy_df,
            min_atr_pct=0.0125,
            sector_map=CANDIDATE_SECTOR_MAP,
        )
        s_pruned = summarize_result(
            f"Pruned_HighValue_{len(profitable_28)}", res_pruned
        )

    # Also test Baseline_12 + profitable additions only
    profitable_additions = [
        t
        for t in EXPANSION_ADDITIONS
        if s28["per_ticker"].get(t, {}).get("net_pnl", 0.0) > 0
    ]
    core_plus = list(
        dict.fromkeys(PRODUCTION_12_UNIVERSE_TICKERS + profitable_additions)
    )
    res_core_plus = execute_simulation(
        core_plus,
        preds_c,
        price_tables,
        spy_df,
        min_atr_pct=0.0125,
        sector_map=CANDIDATE_SECTOR_MAP,
    )
    s_core_plus = summarize_result(
        f"Core12_Plus_{len(profitable_additions)}", res_core_plus
    )

    out = {
        "baseline_12": s12,
        "expanded_28": s28,
        "pruned_high_value": s_pruned,
        "core12_plus_profitable": s_core_plus,
        "profitable_additions": profitable_additions,
        "profitable_28_tickers": profitable_28,
    }
    Path("results/high_value_universe_benchmark.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    for s in [s12, s28, s_pruned, s_core_plus]:
        if s:
            print(
                f"{s['name']:24s} | Equity=${s['final_equity']:9,.2f} | "
                f"Net=${s['net_pnl']:+8,.2f} ({s['total_return_pct']:+5.2f}%) | "
                f"Sharpe={s['sharpe_ratio']:6.4f} | MaxDD={s['max_drawdown_pct']:6.2f}% | "
                f"WR={s['win_rate_pct']:5.2f}% | Trades={s['total_trades']}"
            )
    print("\nTop 28-Asset Contributors:")
    for t, tm in s28["per_ticker"].items():
        print(
            f"  {t:6s} ({CANDIDATE_SECTOR_MAP.get(t, '?'):13s}): "
            f"Net=${tm['net_pnl']:+8,.2f} | Trades={tm['trades']:2d} | WR={tm['win_rate_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
