# Sentilyze Forward Execution Scorecard

**Audit Inception Date**: `2026-11-02`  
**As Of Date**: `2026-12-20` (`48 days / 6.9 weeks elapsed`)  
**Last Alpaca Data Point Used**: `UNKNOWN`  
**Audit Status**: **`IN PROGRESS`**  
**Status Detail**: Evaluation active: 48 days / 6.9 weeks elapsed (6.9/8.0 weeks elapsed). Minimum 8 weeks required.

## Performance Comparison

| Metric | Alpaca Paper Portfolio | SPY Benchmark (Adjusted) | Spread / Delta |
| :--- | :---: | :---: | :---: |
| **Starting Equity** | **$100,000.00** | **$100,000.00** | $0.00 |
| **Current Equity** | **$100,000.00** | **$100,000.00** | $0.00 |
| **Net Total Return** | **+0.00%** | **+0.00%** | **+0.00%** |
| **Maximum Drawdown** | **0.00%** | **0.00%** | +0.00% |
| **Closed Forward Trades** | **0** (min 30 required) | Buy & Hold | — |
| **Average Invested Exposure** | **0.00%** (min 25% required) | 100.0% | — |

## Strict Evaluation Gate Rules

1. **Evaluation Horizon**: Minimum 8 full weeks (56 calendar days) forward from `2026-11-02`.
2. **Minimum Trade Activity**: At least 30 closed round-trip orders executed on Alpaca paper markets.
3. **Alpha Outperformance**: Alpaca net return must strictly exceed SPY adjusted total return.
4. **Capital Utilization**: Average daily invested exposure (`position_cost / equity`) must be at least 25.0% to reject cash-hiding survivorship.

## 📦 Open Alpaca Positions Telemetry

- **Total Open Positions on Alpaca**: **1**
- **Oldest Open Alpaca Position Age**: **0 days**
- **Local-Ledger Positions NOT on Alpaca (Phantoms)**: **0** (None)

| Symbol | Open Quantity | Entry Date | Position Age | Avg Entry Price |
| :--- | :---: | :---: | :---: | :---: |
| `SGOV` | 811.0 | `UNKNOWN` | UNKNOWN | $100.56 |

## 🎯 Bracket Order Leg Exits (Alpaca Brokerage)

Breakdown of all filled sell orders executed by Alpaca exchange-side bracket orders:

| Exit Mechanism | Leg Order Type | Orders Closed | Distribution |
| :--- | :---: | :---: | :---: |
| **Take-Profit Leg** | `limit` sell | **0** | 0.0% |
| **Stop-Loss Leg** | `stop` / `stop_limit` sell | **0** | 0.0% |
| **Discretionary / Other** | `market` sell | **0** | 0.0% |
| **Total Realized Exits** | — | **0** | 100.0% |

*Generated automatically by `scripts/weekly_scorecard.py` on 2026-12-20.*