# Sentilyze Forward Execution Scorecard

**Audit Inception Date**: `2026-11-02`  
**As Of Date**: `2026-12-27` (`55 days / 7.9 weeks elapsed`)  
**Last Alpaca Data Point Used**: `UNKNOWN`  
**Audit Status**: **`IN PROGRESS`**  
**Status Detail**: Evaluation active: 55 days / 7.9 weeks elapsed (7.9/8.0 weeks elapsed). Minimum 8 weeks required.

## Performance Comparison

| Metric | Alpaca Paper Portfolio | SPY Benchmark (Adjusted) | Spread / Delta |
| :--- | :---: | :---: | :---: |
| **Starting Equity** | **$100,000.00** | **$100,000.00** | $0.00 |
| **Current Equity** | **$100,000.00** | **$98,742.64** | $1,257.36 |
| **Net Total Return** | **+0.00%** | **-1.26%** | **+1.26%** |
| **Maximum Drawdown** | **0.00%** | **-10.20%** | +10.20% |
| **Closed Forward Trades** | **0** (min 30 required) | Buy & Hold | — |
| **Average Invested Exposure** | **0.00%** (min 25% required) | 100.0% | — |

## Strict Evaluation Gate Rules

1. **Evaluation Horizon**: Minimum 8 full weeks (56 calendar days) forward from `2026-11-02`.
2. **Minimum Trade Activity**: At least 30 closed round-trip orders executed on Alpaca paper markets.
3. **Alpha Outperformance**: Alpaca net return must strictly exceed SPY adjusted total return.
4. **Capital Utilization**: Average daily invested exposure (`position_cost / equity`) must be at least 25.0% to reject cash-hiding survivorship.

## 📦 Open Alpaca Positions Telemetry

- **Total Open Positions on Alpaca**: **0**
- **Oldest Open Alpaca Position Age**: **0 days**
- **Local-Ledger Positions NOT on Alpaca (Phantoms)**: **0** (None)

*(No active open positions on Alpaca account — 100% liquid cash reserves)*

## 🎯 Bracket Order Leg Exits (Alpaca Brokerage)

Breakdown of all filled sell orders executed by Alpaca exchange-side bracket orders:

| Exit Mechanism | Leg Order Type | Orders Closed | Distribution |
| :--- | :---: | :---: | :---: |
| **Take-Profit Leg** | `limit` sell | **0** | 0.0% |
| **Stop-Loss Leg** | `stop` / `stop_limit` sell | **0** | 0.0% |
| **Discretionary / Other** | `market` sell | **0** | 0.0% |
| **Total Realized Exits** | — | **0** | 100.0% |

*Generated automatically by `scripts/weekly_scorecard.py` on 2026-12-27.*