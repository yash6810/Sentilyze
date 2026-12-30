# Sentilyze Forward Execution Scorecard

**Audit Inception Date**: `2026-11-02`  
**As Of Date**: `2026-12-30` (`58 days / 8.3 weeks elapsed`)  
**Last Alpaca Data Point Used**: `UNKNOWN`  
**Audit Status**: **`FAIL`**  
**Status Detail**: Failed audit gates: Insufficient trade count (1/30 trades)

## Performance Comparison

| Metric | Alpaca Paper Portfolio | SPY Benchmark (Adjusted) | Spread / Delta |
| :--- | :---: | :---: | :---: |
| **Starting Equity** | **$100,000.00** | **$100,000.00** | $0.00 |
| **Current Equity** | **$99,979.28** | **$98,214.40** | $1,764.88 |
| **Net Total Return** | **-0.02%** | **-1.79%** | **+1.76%** |
| **Maximum Drawdown** | **-0.23%** | **-10.20%** | +9.97% |
| **Closed Forward Trades** | **1** (min 30 required) | Buy & Hold | — |
| **Average Invested Exposure** | **54.94%** (min 25% required) | 100.0% | — |

## Strict Evaluation Gate Rules

1. **Evaluation Horizon**: Minimum 8 full weeks (56 calendar days) forward from `2026-11-02`.
2. **Minimum Trade Activity**: At least 30 closed round-trip orders executed on Alpaca paper markets.
3. **Alpha Outperformance**: Alpaca net return must strictly exceed SPY adjusted total return.
4. **Capital Utilization**: Average daily invested exposure (`position_cost / equity`) must be at least 25.0% to reject cash-hiding survivorship.

## 📦 Open Alpaca Positions Telemetry

- **Total Open Positions on Alpaca**: **4**
- **Oldest Open Alpaca Position Age**: **90 days**
- **Local-Ledger Positions NOT on Alpaca (Phantoms)**: **3** (`CHD, FERG, HWM`)

| Symbol | Open Quantity | Entry Date | Position Age | Avg Entry Price |
| :--- | :---: | :---: | :---: | :---: |
| `AAPL` | 12.0 | `2026-10-01` | 90 days | $345.70 |
| `CVX` | 83.0 | `2026-12-28` | 2 days | $211.02 |
| `RTX` | 82.0 | `2026-12-28` | 2 days | $212.89 |
| `XOM` | 105.0 | `2026-12-28` | 2 days | $161.01 |

## 🎯 Bracket Order Leg Exits (Alpaca Brokerage)

Breakdown of all filled sell orders executed by Alpaca exchange-side bracket orders:

| Exit Mechanism | Leg Order Type | Orders Closed | Distribution |
| :--- | :---: | :---: | :---: |
| **Take-Profit Leg** | `limit` sell | **17** | 77.3% |
| **Stop-Loss Leg** | `stop` / `stop_limit` sell | **3** | 13.6% |
| **Discretionary / Other** | `market` sell | **2** | 9.1% |
| **Total Realized Exits** | — | **22** | 100.0% |

*Generated automatically by `scripts/weekly_scorecard.py` on 2026-12-30.*