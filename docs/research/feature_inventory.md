# Sentilyze — Forensic Feature Inventory & Architectural Map

**Document Version:** 1.0.0  
**Audit Date:** October 29, 2026  
**Repository:** `D:\Sentilyze`  
**Active Git Branch:** `fix/risk-based-position-sizing`  
**HEAD Commit:** `aeb8782948673089b4a85203e79c2f035d0c0622`  
**Auditor:** Quantitative Systems Architect & Research Lead  
**Scope:** Forensic, code-grounded inspection of all core analytical, execution, data, and risk components.

---

## 1. Executive Overview

This inventory categorizes the capabilities across `D:\Sentilyze` into explicit operational states based on empirical evidence from source code, unit test coverage, and execution call graphs:

1. **Implemented and Actively Used**: Production-integrated, actively executed in daily trading/backtesting loops, verified by passing unit/regression tests.
2. **Implemented but Disconnected**: High-fidelity algorithmic modules residing in `src/` that pass unit tests, but are bypassed by the primary training (`train.py`), backtesting (`src/backtesting.py`), or trading (`src/autonomous_trader.py`) pipelines.
3. **Partially Implemented**: Working prototypes or isolated components lacking complete end-to-end integration or runtime stability.
4. **Implemented but Insufficiently Tested**: Code exists in the execution path but lacks rigorous boundary, stress, or parity test suites.
5. **Missing**: Architectural capabilities required for institutional daily-bar multi-asset research that have no implementation in the repository.
6. **Deprecated or Unsafe**: Legacy modules exhibiting look-ahead bias, unbounded risk, or security anti-patterns.
7. **Present in Documentation but Absent from Code**: Features advertised in `GEMINI.md`, `README.md`, or previous reports that do not exist or operate differently in reality.

---

## 2. Forensic Component Audit (Required Investigation Targets)

| Target Module | Operational Category | Primary Seam & Function | Evidence & Code Invariant |
|---|---|---|---|
| `src/portfolio.py` | **Partially Implemented** | `build_unified_portfolio` (L206-L320) | Combines single-ticker equity curves post-hoc via weighted linear combination. Lacks shared cash simulation during execution. |
| `src/portfolio_optimizer.py` | **Implemented and Actively Used** | `PortfolioOptimizer.optimize_hrp` (L154-L215) | Computes Hierarchical Risk Parity (HRP) and risk parity weights; integrated with Smart Money Cockpit. |
| `src/conformal_calibration.py` | **Implemented and Actively Used** | `ConformalCalibrator` (L18-L70) | Non-parametric monotonic `IsotonicRegression` with empirical non-conformity quantiles. Causes discrete step quantization. |
| `src/modeling.py` | **Implemented and Actively Used** | `train_model` (L25-L245) | CPCV 5-split time-series training, calibrated predictions, native JSON model serialization (`models/*_model.json`). |
| `src/config.py` | **Implemented and Actively Used** | `FEATURES` (L11-L38), `XGB_MODEL_PARAMS` | Declares 26 multi-timeframe and NLP features actually fed into `train.py`. |
| `src/backtesting.py` | **Implemented and Actively Used** | `run_backtest` (L100-L550) | Dual-mode backtester (`legacy` vs `risk_constrained`), pre-entry ATR stops, adverse gap execution, decoupled terminal accounting. |
| `src/cost_model.py` | **Implemented and Actively Used** | `calculate_execution_cost` (L260-L380) | Effective-dated SEC §31 fees, FINRA TAF schedules, Corwin-Schultz (2012) dynamic half-spreads, adverse slippage. |
| `src/agent_committee.py` | **Implemented and Actively Used** | `convene_trading_committee` (L800-L1050) | 5-agent deliberation council: Tech Alpha, Sentiment Catalyst, Forensic Auditor, Price Scout, Chief Risk Officer (CRO). |
| `src/autonomous_trader.py` | **Implemented and Actively Used** | `AutonomousTradingEngine` (L100-L650) | Daily lifecycle: Morning Briefings, Opening Range Breakout (ORB), 2-stage TP scaling, master kill switches. |
| `src/paper_broker.py` | **Implemented and Actively Used** | `PaperBroker` (L130-L520) | Local high-fidelity simulated ledger with atomic file writes to `results/paper_portfolio.json` and `results/executed_trades.csv`. |
| `src/alpaca_broker.py` | **Implemented and Actively Used** | `AlpacaBroker` (L50-L320) | REST API v2 integration submitting bracket orders with stop-loss and take-profit legs. Covered by mock test suite. |
| `src/hmm_regime.py` | **Implemented and Actively Used** | `GaussianHMMRegimeDetector` (L13-L120) | 3-state Gaussian HMM (Bull, Bear, Volatile) classifying market regime from returns and rolling volatility. |
| `src/regime_allocator.py` | **Implemented and Actively Used** | `MetaRegimeAllocator` (L59-L300) | Dynamic leverage and asset allocation scaling across macro and volatility regimes. |
| `src/attribution_analysis.py` | **Implemented and Actively Used** | `run_attribution_decomposition` (L30-L255) | Brinson-Fachler style portfolio attribution decomposing returns into market beta, sector allocation, and selection alpha. |
| `src/factor_attribution.py` | **Implemented and Actively Used** | `FactorAttributionEngine` (L78-L380) | Regresses portfolio returns against technical and sentiment factor pillars to compute marginal information ratio. |
| `src/sec_crawler.py` | **Implemented and Actively Used** | `SECCatalystCrawler` (L38-L240) | Mines Form 8-K filings directly from SEC EDGAR REST API (Items 1.01, 2.02, 5.02, 7.01) with institutional User-Agent. |
| `src/sec_form4_crawler.py` | **Implemented and Actively Used** | `SECForm4InsiderCrawler` (L55-L240) | Tracks open-market insider buying (Code 'P'), cluster purchases, and computes 0-100 Insider Conviction Index. |
| `src/stress_tester.py` | **Implemented and Actively Used** | `run_full_crisis_simulation_suite` (L133-L220) | Historical crisis replays (2008 Lehman collapse, 2020 COVID shock, 2022 Tech Bear market) testing portfolio drawdown. |
| `src/adwin_detector.py` | **Implemented and Actively Used** | `ADWINDetector` (L14-L90) | Streaming concept drift detector monitoring sub-window mean shifts without parameter assumptions. |
| `src/cusum_detector.py` | **Implemented and Actively Used** | `CUSUMDetector` (L12-L80) | Cumulative Sum control chart detecting structural breaks in cumulative return distributions. |
| `src/page_hinkley.py` | **Implemented and Actively Used** | `PageHinkleyDetector` (L12-L75) | Sequential analysis change detector flagging subtle drift in prediction confidence. |
| `src/continuous_learner.py` | **Implemented and Actively Used** | `ContinuousLearner` (L55-L120) | Walk-forward retraining coordinator triggered by ADWIN/CUSUM drift events. |

---

## 3. Disconnected Quantitative Modules ("The Wide Island Problem")

Forensic inspection reveals over 30 advanced quantitative research modules residing in `src/` that pass unit tests but are **completely disconnected** from `train.py`, `src/backtesting.py`, and `src/autonomous_trader.py`:

1. **`src/alpha158_factors.py`**:
   - *Status*: Implemented but Disconnected.
   - *Description*: Vectorized implementation of Microsoft Qlib Alpha158 Top 25 orthogonal alpha factors (e.g., `CORR5`, `CORD20`, `WVMA10`, `KLOW2`, `KSFT2`).
   - *Root Cause*: `src/config.py::FEATURES` limits training to its own 26 hardcoded features, leaving these 25 orthogonal factors unused in model fitting.
2. **`src/fractional_diff.py`**:
   - *Status*: Partially Connected (`Close_FFD` is computed in `feature_engineering.py`), but optimal $d$ search (`find_optimal_d`) is bypassed.
   - *Description*: Fixed-width window fractional differentiation (Marcos Lopez de Prado 2018) preserving long memory while establishing ADF stationarity.
3. **`src/vpin_toxicity.py`**:
   - *Status*: Implemented but Disconnected.
   - *Description*: Volume-Synchronized Probability of Toxicity (Easley, Lopez de Prado & O'Hara 2012) using Bulk Volume Classification (BVC) across equal-volume buckets.
   - *Root Cause*: VPIN threshold is calculated in isolation and displayed on the UI, but does not veto trades in `src/backtesting.py`.
4. **`src/hurst_exponent.py`**:
   - *Status*: Implemented but Disconnected.
   - *Description*: Vectorized Rescaled Range (R/S) Hurst Exponent estimating long-term memory ($H > 0.55$ trending vs $H < 0.45$ mean-reverting).
   - *Root Cause*: Used in experimental scripts but omitted from the active trade admission logic.
5. **`src/kalman_statarb_engine.py`**:
   - *Status*: Implemented but Disconnected.
   - *Description*: Online 2-state Kalman Filter for dynamic hedge ratios and Ornstein-Uhlenbeck spread mean-reversion.
   - *Root Cause*: Completely isolated from directional momentum models.
6. **`src/grossman_zhou.py`**:
   - *Status*: Implemented but Disconnected.
   - *Description*: Closed-form drawdown-constrained portfolio allocation (Grossman & Zhou 1993) investing a Merton fraction of surplus above a stochastic floor.
   - *Root Cause*: Bypassed by the fixed 2% risk budget in `src/position_sizing.py`.
7. **`src/almgren_chriss_execution.py`**:
   - *Status*: Implemented but Disconnected.
   - *Description*: Hyperbolic optimal execution trajectory minimizing market impact shortfall (Almgren & Chriss 2000).
   - *Root Cause*: `market_impact_enabled` defaults to `false` in `cost_model.py` because Sentilyze operates on daily bars for liquid large-cap equities.
8. **`src/portfolio_monte_carlo.py`**:
   - *Status*: Implemented but Disconnected from Backtest Runner.
   - *Description*: Vectorized 10,000-path Monte Carlo path simulator for 1-week VaR and CVaR @ 99%.
   - *Root Cause*: Runs standalone against `results/paper_portfolio.json`, but is not automatically executed by `scripts/run_phase8_benchmark.py`.
9. **`src/deep_learning_model.py`**:
   - *Status*: Implemented but Disconnected.
   - *Description*: PyTorch DLinear + Temporal Convolutional Network (TCN) architecture.
   - *Root Cause*: Production inference is 100% powered by XGBoost native JSON models to meet lightweight CPU/Streamlit Cloud constraints.

---

## 4. Feature Pipeline & Model Input Truth

### 4.1 Features Reaching the XGBoost Model
Inspection of `train.py` (L43-L46) and `src/config.py` (L11-L38) confirms that exactly **26 features** are ingested during model training:

```python
FEATURES = [
    # 1. Trend & Moving Averages
    "ma7", "ma21", "sma200", "price_to_sma200", "ma_spread",
    # 2. Oscillators & Momentum
    "rsi", "rsi_slope", "macd", "stochastic_oscillator",
    "return_1d", "return_5d", "return_21d",
    # 3. Volatility & Bands
    "bollinger_upper", "bollinger_lower", "atr", "atr_ratio", "volatility_21d",
    # 4. Volume
    "volume_ratio",
    # 5. Macro Regime (VIX)
    "vix_close", "vix_ma5", "vix_change_1d",
    # 6. NLP News Sentiment
    "mean_sentiment_score", "positive", "negative", "neutral",
    # 7. Memory Stationarity
    "Close_FFD"
]
```

*Note on earlier reports*: Earlier preliminary reports suggested only 6 features were used (`RSI`, `MACD`, etc.). That was an outdated assumption. The current active configuration utilizes all 26 features above.

### 4.2 Probability Calibration Mechanism
- **Model**: `sklearn.isotonic.IsotonicRegression` inside `ConformalCalibrator` (`src/conformal_calibration.py:25`).
- **Input**: Out-of-fold predictions from a 5-split Purged Group Time-Series Split.
- **Empirical Flaw**: Isotonic regression fits a piecewise constant monotonic step function. On small out-of-fold validation sets (~80 samples per split), this results in severe probability quantization.
- **Evidence**: `results/NVDA_predictions.csv` contains only **83 unique probability levels** across 2,514 days. Level `0.571429` (4/7) appears 475 times, and `0.575000` (23/40) appears 394 times.

---

## 5. Documentation vs. Code Discrepancies

1. **Synthetic Data Fallback**:
   - *Documentation (`GEMINI.md`, Section 6)*: "Dummy data fallback. The `data_ingestion.py` module generates dummy news when NewsAPI fails, ensuring the app always works..."
   - *Code Reality (`src/data_ingestion.py:554-581`)*: The live cascade explicitly enforces `NO SYNTHETIC GENERATION`. When APIs fail, an empty DataFrame with `attrs["news_available"] = False` is returned. Synthetic headlines cannot poison live trading decisions.
2. **Unified Portfolio Engine**:
   - *Documentation*: Advertises a unified multi-asset portfolio.
   - *Code Reality (`src/portfolio.py`)*: The engine merges independent single-ticker backtests post-hoc. There is no concurrent simulation loop where 7 assets draw from a single shared cash account.
3. **Cost-Aware Trade Filter**:
   - *Documentation / Assumptions*: Assumed trades are filtered by execution friction.
   - *Code Reality (`src/backtesting.py:470-475`)*: Trades are triggered strictly by `prob_up >= threshold and current_rsi < 75`. Transaction costs are deducted after execution; no pre-trade hurdle gate exists.

---

## 6. Recommendations for Architecture Hardening

1. **Retain & Connect Top Alpha158 Factors**: Ingest 5 top-performing, low-correlation factors from `src/alpha158_factors.py` (`CORR5`, `CORD20`, `WVMA10`, `KLOW2`, `KSFT2`) into `src/config.py::FEATURES`.
2. **Upgrade Probability Calibration**: Replace or augment `IsotonicRegression` with regularized logistic sigmoid (Platt Scaling) in `src/conformal_calibration.py` to restore continuous probability variance.
3. **Build Shared-Cash Backtest Engine**: Replace post-hoc curve aggregation in `src/portfolio.py` with an event-driven or vectorized multi-asset backtester enforcing shared cash and sector exposure constraints.
4. **Implement Pre-Trade Friction Hurdle**: Reject candidate signals in `src/backtesting.py` where expected alpha does not exceed round-trip transaction costs.
