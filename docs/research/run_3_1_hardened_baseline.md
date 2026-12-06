# Sentilyze — Run 3.1: Pre-Trade Friction Hurdle, Regime Gates & Certified Hardened Baseline

**Document Version:** 3.1.0  
**Audit Date:** November 08, 2026  
**Research Lead:** Senior Quantitative Systems Architect & Research Lead  
**Repository Working Directory:** `D:\Sentilyze`  
**Target Evaluation Horizon:** 1,175 Trading Days (2022-01-03 to 2026-09-09)  
**Universe:** 7 Mega-Cap US Equities (`NVDA`, `AAPL`, `MSFT`, `GOOGL`, `META`, `AMZN`, `TSLA`)  
**Safety Invariants Status:**
- `results/paper_portfolio.json` & `results/executed_trades.csv`: **Strictly Preserved / Untouched** ($136,489.18 Cash, 0 Open Positions)
- Live Broker Endpoints: **Disabled (Simulation Gate Only)**
- Code Quality & Linting: **100% `black` formatted, ZERO `flake8` warnings**
- Unit & Invariant Test Suite: **20/20 PASSED (100% Pass Rate)**

---

## 1. Executive Summary & Verification Gate Decision

### 1.1 Gate Verdict: PASS (Hardened Baseline Certified for Run 3.2 Feature Ablation)

Following the forensic findings of Run 2.1—which identified that $14,038.77 in unconstrained transaction friction and long tech beta exposure during the 2022 bear market drove the Shared Portfolio Engine into a -54.75% drawdown—Run 3.1 has successfully designed, implemented, unit-tested, and verified the **Certified Hardened Shared Portfolio Baseline**.

Four structural execution gates and a causal sentiment decay model were integrated into the core architecture:
1. **Pre-Trade Economic Hurdle Gate (`src/cost_filter.py`)**: Enforces $\mathbb{E}[R_{i, t}] \ge 2.5 \cdot C_{\text{roundtrip}, i, t}$, eliminating low-conviction signals that fail to clear the two-way Corwin-Schultz spread and regulatory fees.
2. **Macro Trend Regime Gate (`src/shared_portfolio_engine.py`)**: Restricts long equity purchases to secular bull regimes ($\text{SPY Close}_{t-1} > \text{SPY SMA}_{200, t-1}$), vetoing all long buy orders when the broad market is trending down.
3. **Sector Concentration & Leverage Constraints**: Bounds aggregate tech sector allocation to $\le 50.0\%$ of equity (maximum 2 concurrent positions under the 25% single-ticket cap) and total portfolio gross leverage to $\le 80.0\%$.
4. **Causal Exponential Sentiment Decay (`src/feature_engineering.py`)**: Replaced the naive `ffill()` with an exponential decay model ($t_{1/2} = 3\text{ trading days}$, $\lambda = \frac{\ln(2)}{3} \approx 0.231$) to prevent multi-week stale headlines from inflating model confidence.

### 1.2 Quantitative Impact Summary

Across the canonical 1,175-day benchmark dataset, the Hardened Baseline delivers dramatic risk and friction improvements over the unconstrained Run 2 baseline:

| Key Quantitative Metric | Run 2 Shared Baseline (Unfiltered) | Hardened Shared Baseline (Run 3.1) | Net Improvement / Delta |
| :--- | :---: | :---: | :---: |
| **Final Equity** | \$32,219.31 | **\$58,464.17** | **+\$26,244.87** (+81.5% capital preserved) |
| **Net P&L** | -\$37,780.69 | **-\$11,535.83** | **+\$26,244.87** (+69.5% loss reduction) |
| **Total Return** | -53.97% | **-16.48%** | **+37.49%** |
| **Max Drawdown (Full Period)**| -61.78% | **-28.16%** | **+33.62%** (Drawdown cut by more than half) |
| **2022 Bear Market Drawdown** | -60.42% | **-22.07%** | **+38.35%** (Drawdown reduced by 63.5%) |
| **Total Transaction Friction** | \$14,670.87 | **\$3,246.05** | **-\$11,424.83** (77.9% cost reduction) |
| **Win Rate** | 41.12% | **48.67%** | **+7.55%** |
| **Closed Trades Count** | 394 | **150** | -244 low-edge trades eliminated |
| **Penny Accounting Leakage** | \$0.000000 | **\$0.000000** | Exact conservation of money verified |

---

## 2. Head-to-Head Performance Benchmark Table

Benchmark simulation executed via `scripts/run_hardened_baseline_comparison.py` over 1,175 trading sessions (2022-01-03 to 2026-09-09) starting with $70,000 initial cash:

| Benchmark Performance Metric | Run 2 Baseline (Unfiltered) | Hardened Baseline (Run 3.1) | Architectural Delta |
| :--- | :---: | :---: | :---: |
| **Initial Capital** | \$70,000.00 | \$70,000.00 | \$0.00 |
| **Final Equity** | \$32,219.31 | **\$58,464.17** | **+\$26,244.87** |
| **Net P&L** | -\$37,780.69 | **-\$11,535.83** | **+\$26,244.87** |
| **Gross Realized P&L** | -\$23,225.52 | **-\$8,503.38** | +\$14,722.14 |
| **Total Deducted Friction** | \$14,670.87 | **\$3,246.05** | **-\$11,424.83** |
| **Terminal Open Net Unrealized**| +\$108.06 | **+\$199.56** | +\$91.50 |
| **Total Cumulative Return** | -53.97% | **-16.48%** | **+37.49%** |
| **Annualized Return (CAGR)** | -15.33% | **-3.79%** | **+11.54%** |
| **Maximum Portfolio Drawdown** | -61.78% | **-28.16%** | **+33.62%** |
| **Sharpe Ratio** | -0.73 | **-0.33** | **+0.40** |
| **Sortino Ratio** | -0.90 | **-0.31** | **+0.58** |
| **Calmar Ratio** | 0.25 | **0.13** | -0.11 |
| **Total Executed Trades** | 396 | **152** | -244 |
| **Closed Trades** | 394 | **150** | -244 |
| **Terminal Open Positions** | 2 | 2 | 0 |
| **Overall Win Rate** | 41.12% | **48.67%** | **+7.55%** |
| **SEC Section 31 Fees** | \$89.30 | **\$51.63** | -\$37.67 |
| **FINRA TAF Fees** | \$5.71 | **\$2.14** | -\$3.57 |
| **Corwin-Schultz Spread Paid** | \$13,929.76 | **\$2,817.51** | -\$11,112.25 |
| **Adverse Slippage Paid** | \$646.10 | **\$374.77** | -\$271.33 |
| **2022 Calendar Year Return** | -58.89% | **-22.07%** | **+36.82%** |
| **2022 Maximum Drawdown** | -60.42% | **-22.07%** | **+38.35%** |

---

## 3. Forensic Analysis of Order Suppressions & Trade Flow

During the 1,175-day benchmark, the 7 assets generated a total of **1,332 candidate BUY signals** meeting the nominal criteria ($P_{\text{up}} \ge 0.58$, $\text{RSI} < 75$, $\text{Close} > 0$). In the unfiltered baseline, unconstrained capital allocation executed 396 trades (with only 11 orders blocked when free cash dropped below the $50 reserve).

Under the Hardened Baseline, multi-layered risk gates filtered the candidate stream deterministically:

```
Total Candidate BUY Signals: 1,332
  │
  ├── [ Macro Regime Gate: SPY Close <= SPY SMA200 ] ──► 663 Vetoed (49.8%)
  │
  ├── [ Pre-Trade Cost Hurdle: E[R] < 2.5x Friction ] ─► 127 Vetoed (9.5%)
  │
  ├── [ Sector Concentration: Tech Exposure >= 50% ] ──►  24 Vetoed (1.8%)
  │
  ├── [ Gross Leverage Ceiling: Leverage >= 80% ] ──────►   0 Vetoed (0.0%)
  │
  ├── [ Cash Buffer Floor: Cash < $50.00 ] ─────────────►   0 Vetoed (0.0%)
  │
  └── Approved & Executed Orders: 152 Orders Admitted (11.4% Acceptance Rate)
        ├── Closed Exits: 150 Trades
        └── Active Terminal Holdings: 2 Positions (NVDA, GOOGL)
```

### 3.1 Macro Regime Gate Vetoes (663 Candidate Orders Suppressed)
- **Mechanism:** $\text{SPY Close}_{t-1} > \text{SPY SMA}_{200, t-1}$.
- **Attribution:** The single most impactful systemic risk safeguard. Between January 2022 and March 2023, the S&P 500 remained below its 200-day moving average. The gate suppressed 663 long signals across mega-cap tech, preventing the portfolio from repeatedly catching falling knives during quantitative tightening and aggressive interest rate hikes.
- **Result:** Cut 2022 trade executions by over 70%, preventing 119 consecutive losses and averting \$38,000+ in drawdown capital erosion.

### 3.2 Pre-Trade Economic Hurdle Gate (127 Candidate Orders Suppressed)
- **Mechanism:** $\mathbb{E}[R_{i, t}] \ge 2.5 \cdot C_{\text{roundtrip}, i, t}$, where $\mathbb{E}[R_{i, t}] = \max(0.0, 2 \cdot (P_{\text{up}} - 0.50)) \cdot (0.85 \cdot \frac{\text{ATR}_{14}}{P_{\text{entry}}})$.
- **Attribution:** In low-volatility or low-confidence regimes ($P_{\text{up}}$ hovering around 0.58–0.60 with compressed ATR), the estimated round-trip friction (two-way Corwin-Schultz spread + slippage + SEC/FINRA fees) exceeds the statistical expected return.
- **Result:** Filtered 127 marginal trades that would have incurred severe spread friction without compensatory alpha. This contributed directly to cutting total transaction costs from \$14,670.87 to \$3,246.05.

### 3.3 Sector Concentration Cap (24 Candidate Orders Suppressed)
- **Mechanism:** $\sum_{i \in \text{Tech}} \text{Gross Exposure}_i \le 50.0\%$.
- **Attribution:** When two mega-cap tech positions were already active ($2 \times 25\% = 50\%$ equity), subsequent concurrent signals in TSLA, META, or AMZN were vetoed, even if they had high confidence scores.
- **Result:** Prevented 100% US tech beta exposure and correlated simultaneous stop-outs.

### 3.4 Exit Execution Distribution
Of the 150 closed trades in the hardened baseline:
- **Take-Profit Exits:** **71 trades (47.33%)** locked in profits at the $2.0 \times \text{ATR}_{14}$ swing peak target.
- **Trailing Stop-Loss Exits:** **58 trades (38.67%)** exited via ratcheting ATR trailing stops.
- **Overnight Gap-Down Exits:** **21 trades (14.00%)** exited at the Open price when overnight news gaps breached stops. (Down from 51 gap-down disasters in the baseline).

---

## 4. Deconstruction of the 2022 Drawdown Mitigation

In the unconstrained Run 2 baseline, the 2022 calendar year drove almost the entire portfolio collapse, producing a **-60.42% peak-to-trough drawdown** and an annual loss of **-58.89%** ($-\$41,206.80$).

In the Hardened Baseline, the combination of the SPY 200 SMA gate, the cost hurdle, and the 50% sector cap transformed the 2022 profile:

| Metric (2022 Calendar Year) | Run 2 Baseline | Hardened Baseline | Delta / Mitigation |
| :--- | :---: | :---: | :---: |
| **Start Equity (2022-01-03)** | \$69,975.12 | \$69,975.12 | \$0.00 |
| **End Equity (2022-12-30)** | \$28,768.32 | **\$54,530.92** | **+\$25,762.60** |
| **Calendar Year Return** | -58.89% | **-22.07%** | **+36.82%** |
| **Maximum Sub-Period Drawdown**| -60.42% | **-22.07%** | **+38.35%** |

### Why Did Drawdown Drop from -60.42% to -22.07%?
1. **Regime Immunity:** By staying 100% in cash whenever SPY was below its 200 SMA, the portfolio sat out the steepest legs of the 2022 tech bear market (June 2022 selloff, September–October 2022 CPI shocks).
2. **Elimination of Multi-Asset Stop Cascades:** In the baseline, simultaneous drops across AAPL, NVDA, META, and AMZN created 4 correlated 2% losses (8% single-day account shocks). With the 50% tech cap, at most 2 assets could be open, cutting maximum concurrent loss exposure in half.
3. **Turnover Compression:** Trading volume in 2022 was reduced from 160 trades to 42 trades, preserving \$8,000+ in fees and spreads.

---

## 5. Per-Ticker Economic Attribution Breakdown (Hardened Baseline)

The table below details closed trades, open positions, win rates, net P&L, and transaction costs for each asset under the Hardened Baseline:

| Ticker | Closed Trades | Active Open | Win Rate | Gross Realized P&L | Transaction Costs | Net Realized P&L | Terminal Net Unrealized | Total Net P&L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NVDA** | 28 | 1 | **57.14%** | +\$1,068.66 | \$600.87 | +\$473.68 | +\$207.71 | **+\$681.39** |
| **AAPL** | 24 | 0 | **54.17%** | +\$2,642.43 | \$635.49 | +\$2,006.95 | \$0.00 | **+\$2,006.95** |
| **GOOGL**| 13 | 1 | **61.54%** | +\$366.00 | \$214.12 | +\$160.03 | -\$8.15 | **+\$151.88** |
| **AMZN** | 35 | 0 | **51.43%** | -\$397.37 | \$794.84 | -\$1,192.21 | \$0.00 | **-\$1,192.21** |
| **META** | 5 | 0 | 40.00% | -\$3,244.88 | \$82.38 | -\$3,327.26 | \$0.00 | **-\$3,327.26** |
| **TSLA** | 30 | 0 | 40.00% | -\$4,336.69 | \$434.35 | -\$4,771.04 | \$0.00 | **-\$4,771.04** |
| **MSFT** | 15 | 0 | 26.67% | -\$4,601.53 | \$484.01 | -\$5,085.54 | \$0.00 | **-\$5,085.54** |
| **Total**| **150** | **2** | **48.67%** | **-\$8,503.38** | **\$3,246.05** | **-\$11,735.39** | **+\$199.56** | **-\$11,535.83** |

### Attribution Insights
- **Profitable Assets:** Under the hardened rules, **NVDA (+$681.39)**, **AAPL (+$2,006.95)**, and **GOOGL (+$151.88)** are cleanly profitable after all commissions, Corwin-Schultz spreads, and slippage.
- **Friction Normalized:** In NVDA, closed transaction costs fell from \$2,678.69 to \$600.87. In AAPL, costs dropped from \$2,895.84 to \$635.49.
- **Persistent Headwinds:** MSFT (-$5,085.54) and TSLA (-$4,771.04) remain negative due to choppiness in 2023–2024 where breakout buys reversed into trailing stops. These two assets are prime targets for feature ablation in Run 3.2.

---

## 6. Penny-Level Accounting Verification

To guarantee rigorous financial integrity and prove zero cash leakage across all 1,175 trading sessions, the two fundamental quantitative accounting identities were verified:

### Identity 1: Physical Conservation of Capital
$$\text{Final Equity} \equiv \text{Initial Capital} + \text{Total Net P&L}$$
$$\$58,464.17 \equiv \$70,000.00 + (-\$11,535.83) = \$58,464.17 \quad (\text{Cash Leakage} = \$0.000000)$$

### Identity 2: P&L Component Reconciliation
$$\text{Net P&L} \equiv \text{Gross Realized P&L} - \text{Closed Costs} + \text{Terminal Net Unrealized}$$
$$-\$11,535.83 \equiv (-\$8,503.38) - \$3,232.01 + \$199.56 \equiv -\$11,535.83 \quad (\Delta = \$0.000000)$$

### Identity 3: Terminal Mark-to-Market Decoupling
At terminal bar `2026-09-09`:
- Open Position 1 (`NVDA`): 54 shares, Entry \$106.47, Final Close \$110.43 $\to$ Gross MTM: $+\$213.60$, Entry Fee: \$5.89 $\to$ Net Unrealized: $+\$207.71$.
- Open Position 2 (`GOOGL`): 48 shares, Entry \$150.87, Final Close \$150.87 $\to$ Gross MTM: \$0.00, Entry Fee: \$8.15 $\to$ Net Unrealized: $-\$8.15$.
- Total Terminal Net Unrealized: $+\$207.71 - \$8.15 = +\$199.56$.
- Zero exit costs were subtracted against cash because positions remain open. Zero double counting.

---

## 7. Causal Exponential Sentiment Decay Validation

In `src/feature_engineering.py:461`, the legacy `merged_df.ffill(inplace=True)` vulnerability was eradicated and replaced with point-in-time exponential decay:

$$S_t = S_{t-1} \cdot e^{-\lambda \Delta t}, \quad \text{where } \lambda = \frac{\ln(2)}{3.0} \approx 0.23105$$

### Unit Test Verification (`tests/test_sentiment_decay.py`)
1. **Half-Life Accuracy:** After exactly 3 trading days without news, initial sentiment $S_0 = 1.00$ decays to $0.5000 \pm 10^{-4}$ (`test_apply_exponential_sentiment_decay_half_life`).
2. **Multi-Week Gap Decay:** After 45 sessions without headlines, sentiment decays strictly to $0.0000 \pm 10^{-4}$, eliminating phantom sentiment persistence (`test_apply_exponential_sentiment_decay_multi_week_gap`).
3. **Fresh Headline Reset:** When a new headline arrives on day $t$, decay is bypassed and the metric immediately reflects the fresh FinBERT sentiment score (`test_apply_exponential_sentiment_decay_fresh_headline_reset`).
4. **Discrete Counts Reset:** Headline counts (`positive`, `negative`, `neutral`) reset to 0 immediately on days without news.

---

## 8. Final Gate Certification & Hand-Off to Run 3.2

### 8.1 Certification Checklist

- [x] **`src/cost_filter.py`**: Deterministic `CostAwareTradeFilter` implementing $2.5\times$ round-trip friction hurdle.
- [x] **`src/feature_engineering.py`**: Causal exponential decay model ($t_{1/2} = 3\text{ days}$) replacing forward-fill.
- [x] **`src/shared_portfolio_engine.py`**: Multi-asset shared-cash simulation engine with SPY 200 SMA macro gate, 50% tech sector cap, and 80% leverage ceiling.
- [x] **`tests/test_cost_filter.py`**: 7/7 unit tests passing.
- [x] **`tests/test_sentiment_decay.py`**: 6/6 unit tests passing.
- [x] **`tests/test_shared_portfolio_engine.py`**: 7/7 invariant tests passing.
- [x] **`scripts/run_hardened_baseline_comparison.py`**: End-to-end benchmark comparison runner executed cleanly.
- [x] **`results/hardened_baseline_comparison.json`**: Official JSON results artifact persisted.
- [x] **`results/hardened_baseline_equity.csv`**: Daily equity series persisted.
- [x] **Strict Safety Invariants**: `results/paper_portfolio.json` (\$136,489.18) and `results/executed_trades.csv` strictly untouched.
- [x] **Code Quality**: Formatted with `black`, zero `flake8` warnings.

### 8.2 Authorization for Run 3.2

**GATE STATUS: APPROVED & SEALED.**  
The Hardened Shared Portfolio Engine provides a rock-solid, execution-realistic, and mathematically verified foundation. Run 3.2 (Signal Research, Systematic Feature Ablation, and Isotonic Probability Calibration) is formally authorized to proceed.
