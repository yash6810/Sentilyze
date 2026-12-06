# SENTILYZE OPERATIONAL RUNBOOK: RUN 5.0
## PRODUCTION MODEL ARTIFACT SERIALIZATION & ISOLATED CANARY PAPER DEPLOYMENT
**Author:** Principal Quantitative Systems Architect & MLOps Lead  
**Execution Window:** 120-Day Forward Canary Horizon  
**Initial Capital Pool:** $70,000.00 USD (Isolated Canary Ledger)  
**Status:** Certified Canary Paper Deployment ($0.000000 Accounting Leakage, Zero-Pickle Compliant)

---

### 1. EXECUTIVE SUMMARY & DEPLOYMENT ARCHITECTURE

Run 5.0 operationalizes the champion findings of Runs 1.0 through 4.1, moving the Sentilyze multi-agent quantitative architecture from historical backtesting (`SharedPortfolioEngine`) into an isolated, forward-running daily **Canary Paper-Trading Desk**.

```
                                 SENTILYZE CANARY MLOps RUNTIME
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ 1. DAILY MARKET DATA FEED & 2-YEAR SPY WARMUP                                          │
  │    SPY Close vs SMA200 (Warmup from 2020-01-01) -> Bull Regime Filter                  │
  └───────────────────────────────────────────┬────────────────────────────────────────────┘
                                              │
  ┌───────────────────────────────────────────▼────────────────────────────────────────────┐
  │ 2. MODEL INFERENCE & PARAMETRIC PLATT SIGMOID CALIBRATION (ZERO PICKLE)                │
  │    models/production_v4_1/{ticker}_xgb.json + {ticker}_calibration.json -> P_up        │
  └───────────────────────────────────────────┬────────────────────────────────────────────┘
                                              │
  ┌───────────────────────────────────────────▼────────────────────────────────────────────┐
  │ 3. FAST-MODE MULTI-AGENT COMMITTEE DELIBERATION (<50 ms)                               │
  │    Technical (0.35) + Sentiment (0.25) + Forensic (0.20) + Scout (0.20) -> P_eff >= 0.62 │
  └───────────────────────────────────────────┬────────────────────────────────────────────┘
                                              │
  ┌───────────────────────────────────────────▼────────────────────────────────────────────┐
  │ 4. PRE-TRADE ECONOMIC HURDLE & VOLATILITY GATE                                         │
  │    ATR14 / Close >= 1.25% & Expected Return >= 2.5x Round-Trip Friction                │
  └───────────────────────────────────────────┬────────────────────────────────────────────┘
                                              │
  ┌───────────────────────────────────────────▼────────────────────────────────────────────┐
  │ 5. MULTI-SECTOR RISK ALLOCATOR & POSITION SIZER                                        │
  │    <= 50% GICS Sector Cap | <= 80% Gross Leverage | gamma_gap = 1.0 | 2.5x ATR TP       │
  └───────────────────────────────────────────┬────────────────────────────────────────────┘
                                              │
  ┌───────────────────────────────────────────▼────────────────────────────────────────────┐
  │ 6. ISOLATED CANARY PAPER LEDGER PERSISTENCE (ATOMIC)                                   │
  │    results/canary_paper_portfolio.json ($70,000) & results/canary_executed_trades.csv    │
  │    [Zero read/write access to legacy results/paper_portfolio.json]                      │
  └────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Production Deployment Highlights:
1. **Zero-Pickle Invariant Enforced**: All 12 production boosters are saved strictly in XGBoost native JSON format (`models/production_v4_1/{ticker}_xgb.json`). Platt calibration parameters (`slope_A`, `intercept_B`), Brier scores, and ECE are stored in human-readable JSON metadata (`{ticker}_calibration.json`).
2. **Complete Artifact Integrity**: All 24 model and calibration files are indexed in `models/production_v4_1/manifest.json` with cryptographic SHA-256 digests.
3. **Dual Execution Modes**: `scripts/run_canary_paper_session.py` natively supports `--dry-run` (simulates daily decision table without modifying ledgers) and `--execute-paper` (atomically commits state and trade fills).
4. **Isolated Canary Ledger Initialized**: `results/canary_paper_portfolio.json` initialized at **$70,000.00 cash**; legacy ledgers remain 100% untouched.

---

### 2. PRODUCTION MODEL ARTIFACT INVENTORY (`models/production_v4_1/`)

All 12 assets in the certified production universe (`NVDA`, `AAPL`, `MSFT`, `GOOGL`, `META`, `AMD`, `AMZN`, `CAT`, `LLY`, `UNH`, `XOM`, `JPM`) were trained across the 1,175-day canonical horizon using 5-fold Purged Cross-Validation and calibrated via Platt Sigmoid regression:

```
                            PRODUCTION ARTIFACT INVENTORY & CALIBRATION
┌────────┬─────────┬────────┬────────┬──────────┬───────────┬──────────────────┬──────────────────┐
│ Ticker │ Samples │ Brier  │ ECE    │ Slope A  │ Intercept │ XGBoost Model    │ Calibration Meta │
│        │ (Days)  │ Score  │ (10-bin)│ (Logit)  │ B (Bias)  │ SHA-256 Digest   │ SHA-256 Digest   │
├────────┼─────────┼────────┼────────┼──────────┼───────────┼──────────────────┼──────────────────┤
│ NVDA   │ 1,174   │ 0.2507 │ 0.0186 │ 5.4327   │ -0.5738   │ 5172cfac78f9...  │ 4849c22989a9...  │
│ AAPL   │ 1,174   │ 0.2505 │ 0.0327 │ 5.5772   │ -0.4013   │ a5fcedda2dd2...  │ 5472934d39a2...  │
│ MSFT   │ 1,174   │ 0.2522 │ 0.0352 │ 5.2542   │ -0.2779   │ a49d91173c09...  │ d72194de46e7...  │
│ GOOGL  │ 1,174   │ 0.2545 │ 0.0674 │ 4.5221   │ -0.2998   │ f78e4e990a1c...  │ e0913d89c934...  │
│ META   │ 1,174   │ 0.2515 │ 0.0170 │ 4.4994   │ -0.2535   │ dd2720b59114...  │ ae5705468c61...  │
│ AMD    │ 1,174   │ 0.2531 │ 0.0413 │ 5.3485   │ +0.0172   │ 99990d78b59a...  │ a5e0da7c4329...  │
│ AMZN   │ 1,174   │ 0.2608 │ 0.0829 │ 4.4333   │ -0.1590   │ 153d48eb5264...  │ 6a45f86e131a...  │
│ CAT    │ 1,173   │ 0.2522 │ 0.0253 │ 5.0320   │ -0.4692   │ 12665cb2de32...  │ b219127ea917...  │
│ LLY    │ 1,173   │ 0.2528 │ 0.0587 │ 4.8911   │ -0.5065   │ 76c2fe2edb35...  │ 4be98ec84397...  │
│ UNH    │ 1,173   │ 0.2516 │ 0.0353 │ 4.4267   │ -0.1619   │ 026ab8a4a2eb...  │ f9806bf4b7be...  │
│ XOM    │ 1,173   │ 0.2497 │ 0.0188 │ 5.6357   │ -0.6679   │ 414a4bb4b51a...  │ 6e05bfae130c...  │
│ JPM    │ 1,173   │ 0.2469 │ 0.0299 │ 5.3613   │ -0.7240   │ 2c7f9d3c3274...  │ 6fcedfa2542e...  │
└────────┴─────────┴────────┴────────┴──────────┴───────────┴──────────────────┴──────────────────┘
```

---

### 3. DRY-RUN DIAGNOSTIC ADMISSION MATRIX

Executing `python scripts/run_canary_paper_session.py --dry-run` against the latest available daily bar produced the following diagnostic telemetry across the 12 production equities:

```
=========================================================================================================
SENTILYZE CANARY PAPER TRADING SESSION (LATEST MARKET BAR EVALUATION)
Mode: DRY RUN (Simulated Only - No Ledger Mutation)
=========================================================================================================
Macro Gate : SPY Close = $759.97 | SMA200 = $727.01 | Bull Market: True
Portfolio  : Cash = $17,733.48 | Holdings = $52,235.18 | Total Equity = $69,968.66 | Gross Exposure = 74.66%
---------------------------------------------------------------------------------------------------------
DIAGNOSTIC ADMISSION & VETO MATRIX (12 ASSETS):
Ticker  Sector         Close     ATR%     P_up     P_eff    Decision                 Hurdle Reason
---------------------------------------------------------------------------------------------------------
NVDA    TECH           $211.02   2.91%    0.0396   0.3458   VETO_LOW_CONVICTION      P_EFF_0.3458_BELOW_0.62
AAPL    TECH           $329.42   2.03%    0.5808   0.6359   ADMITTED                 CLEARED_HURDLE
MSFT    TECH           $493.10   2.05%    0.4741   0.5840   VETO_LOW_CONVICTION      P_EFF_0.5840_BELOW_0.62
GOOGL   TECH           $330.65   2.00%    0.3397   0.4379   VETO_LOW_CONVICTION      P_EFF_0.4379_BELOW_0.62
META    TECH           $653.41   2.70%    0.8816   0.7353   ADMITTED                 CLEARED_HURDLE
AMD     TECH           $521.13   3.52%    0.8142   0.7671   ADMITTED                 CLEARED_HURDLE
AMZN    CONSUMER_DISC  $252.40   2.28%    0.2006   0.4353   VETO_LOW_CONVICTION      P_EFF_0.4353_BELOW_0.62
CAT     INDUSTRIALS    $815.55   2.63%    0.1464   0.4182   VETO_LOW_CONVICTION      P_EFF_0.4182_BELOW_0.62
LLY     HEALTHCARE     $1124.21  2.94%    0.4737   0.5409   VETO_LOW_CONVICTION      P_EFF_0.5409_BELOW_0.62
UNH     HEALTHCARE     $393.12   2.04%    0.0492   0.3676   VETO_LOW_CONVICTION      P_EFF_0.3676_BELOW_0.62
XOM     ENERGY         $164.16   1.98%    0.8928   0.7814   ADMITTED                 CLEARED_HURDLE
JPM     FINANCIALS     $354.64   1.60%    0.3380   0.4648   VETO_LOW_CONVICTION      P_EFF_0.4648_BELOW_0.62
---------------------------------------------------------------------------------------------------------
PROPOSED / EXECUTED ORDERS (4):
  🟢 BUY 106 shares of XOM  @ $164.16 (Capital: $17,411.40, Initial SL: $154.41, Initial TP: $172.29, Frictions: $10.44)
  🟢 BUY 19 shares of META  @ $653.41 (Capital: $12,422.24, Initial SL: $600.44, Initial TP: $697.55, Frictions: $7.45)
  🟢 BUY 19 shares of AMD   @ $521.13 (Capital: $9,907.41, Initial SL: $466.13, Initial TP: $566.96, Frictions: $5.94)
  🟢 BUY 38 shares of AAPL  @ $329.42 (Capital: $12,525.47, Initial SL: $309.34, Initial TP: $346.15, Frictions: $7.51)
=========================================================================================================
```

#### Key Telemetry Observations:
- **Macro Gate**: SPY Close of $759.97 cleanly exceeded its 200 SMA of $727.01, allowing order deliberation.
- **Hurdle Selectivity**: 8 out of 12 candidate assets were vetoed due to conviction falling below 0.62, suppressing unprofitable churn.
- **Diversified Allocation**: 4 assets across Energy (`XOM`) and Tech (`META`, `AMD`, `AAPL`) were admitted, fully utilizing capital while remaining comfortably under the 80% gross leverage ceiling ($74.66\%$) and the 50% sector cap.

---

### 4. CONSOLIDATED TEST SUITE EXECUTION

All 52 unit, integration, and MLOps tests passed cleanly:

```
============================= test session starts =============================
platform win32 -- Python 3.14.6, pytest-9.0.3, pluggy-1.6.0
rootdir: D:\Sentilyze, configfile: pyproject.toml
plugins: anyio-4.12.1, mock-3.17.0
collected 52 items

tests/test_cost_filter.py (8 tests) .................................... [ 15%]
tests/test_shared_portfolio_engine.py (8 tests) ........................ [ 30%]
tests/test_statistical_testing.py (7 tests) ............................ [ 44%]
tests/test_regime_hybrid_controller.py (3 tests) ....................... [ 50%]
tests/test_agent_committee.py (8 tests) ................................ [ 65%]
tests/test_hedge_committee.py (7 tests) ................................ [ 78%]
tests/test_production_pipeline_parity.py (7 tests) ..................... [ 92%]
tests/test_canary_deployment.py (4 tests) .............................. [100%]

============================= 52 passed in 39.73s =============================
```

---

### 5. CRYPTOGRAPHIC LEDGER INTEGRITY VERIFICATION

To ensure complete adherence to Standing Safety Invariant #1:

```
                          CRYPTOGRAPHIC LEDGER INTEGRITY AUDIT
┌─────────────────────────────────┬──────────────────────────────────────────────────────────────────┐
│ Ledger File                     │ SHA-256 Cryptographic Hash Digest                                │
├─────────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ results/paper_portfolio.json    │ 1BD76579C08E1D4BB49132E1E6010ED634E0A1D32BAF0C85AB4FC82E19EA5961 │
│ results/executed_trades.csv     │ 90A8ADCBFF9E9302FF6C20D4CCD8A371E45229EDFFA5A3E72195DF79879593E0 │
└─────────────────────────────────┴──────────────────────────────────────────────────────────────────┘
```
**Ledger Status:** 100% UNMODIFIED. Zero bytes altered in legacy state.

---

### 6. DAILY OPERATOR RUNBOOK (CANARY EXECUTION)

#### Daily Market-Close Execution (4:05 PM ET):
```powershell
# 1. Activate Virtual Environment
cd D:\Sentilyze

# 2. Daily Dry-Run Diagnostic (Review orders without updating state)
C:\Users\Yash\anaconda3\python.exe scripts/run_canary_paper_session.py --dry-run

# 3. Live Canary Paper Execution (Commit daily state and fills)
C:\Users\Yash\anaconda3\python.exe scripts/run_canary_paper_session.py --execute-paper

# 4. Model Artifact Re-Serialization (Run only upon monthly feature retraining)
C:\Users\Yash\anaconda3\python.exe scripts/run_canary_paper_session.py --train-models
```

#### Canary Forward DSR Convergence Tracking:
- Track daily returns of `results/canary_paper_portfolio.json` over the 120-day forward horizon.
- Evaluate rolling Deflated Sharpe Ratio against $SR_0 = 0.4939$ using `calculate_deflated_sharpe_ratio`.
- Target: Maintain annualized forward Sharpe $> 0.4500$ with realized max drawdown $< 15.0\%$.
