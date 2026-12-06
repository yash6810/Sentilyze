# Sentilyze — Feature Ablation Plan & Factor Research Protocol

**Document Version:** 1.0.0  
**Audit Date:** October 29, 2026  
**Repository:** `D:\Sentilyze`  
**Auditor:** Quantitative Systems Architect & Research Lead  
**Scope:** Systematic factor-level ablation protocol to eliminate redundant predictors, prevent multicollinearity, and measure after-cost incremental alpha.

---

## 1. Executive Summary

Empirical findings from `results/committee_ablation_study.json` demonstrated that adding unweighted FinBERT news sentiment to technical momentum resulted in a significant performance drag across mega-cap equities (e.g. NVDA Sharpe dropped from 0.19 to 0.08, AAPL Sharpe dropped from 0.91 to -0.42). 

Furthermore, code inspection revealed that **17 engineered alpha features** in `src/feature_engineering.py` (e.g., volume profile PoC distance, Chaikin momentum acceleration, VPIN toxicity proxy, rolling VWAP bands) are completely excluded from `src/config.py::FEATURES`, consuming CPU compute without ever reaching the XGBoost model.

This protocol establishes a principled, walk-forward feature ablation workflow designed to find the **minimal, robust, non-redundant feature vector** that maximizes out-of-sample risk-adjusted return after full transaction costs.

---

## 2. Inventory of Current vs. Available Feature Families

```
+---------------------------------------------------------------------------------------------------------+
|                                      FULL FEATURE UNIVERSE                                              |
+------------------------------------+------------------------------------+-------------------------------+
| Active in config.py (26 Features)  | Engineered but Excluded (17 Feats) | Disconnected Alpha158 (25)    |
+------------------------------------+------------------------------------+-------------------------------+
| • ma7, ma21, sma200, price_sma200  | • alpha_vol_skew_20d               | • KMID (Body / Open)          |
| • ma_spread, rsi, rsi_slope        | • alpha_range_vol_ratio            | • KLEN (High - Low / Open)    |
| • macd, stochastic_oscillator      | • alpha_money_flow_accel           | • KMID2 (Body / Range)        |
| • return_1d, return_5d, return_21d | • alpha_trend_residual             | • KUP (Upper Shadow / Open)   |
| • volatility_21d, atr, atr_ratio   | • poc_distance_pct                 | • KUP2 (Upper Shadow / Range) |
| • bollinger_upper, bollinger_lower | • is_above_poc, in_value_area      | • KLOW (Lower Shadow / Open)  |
| • volume_ratio                     | • vpin_proxy                       | • KLOW2 (Lower Shadow / Range)|
| • vix_close, vix_ma5, vix_change1d | • vwap_20, vwap_distance_pct       | • KSFT (Midpoint Skew / Open) |
| • mean_sentiment_score, positive   | • vwap_upper_band, vwap_lower_band | • KSFT2 (CLV Location Value)  |
| • negative, neutral                | • is_above_vwap                    | • CORR5 (5d Price-Vol Corr)   |
| • Close_FFD (Fractional Diff)      | • sentiment_dispersion             | • CORR20 (20d Price-Vol Corr) |
|                                    | • catalyst_intensity               | • CORD5 (5d Ret-VolChg Corr)  |
|                                    | • sentiment_shock_z                | • CORD20 (20d Ret-VolChg Corr)|
|                                    | • asymmetric_negative_shock        | • WVMA10 (Vol-Weighted Vol)   |
+------------------------------------+------------------------------------+-------------------------------+
```

---

## 3. The 6 Standardized Ablation Experiment Configurations

To determine the true empirical contribution of each feature family, we evaluate six distinct model configurations across identical out-of-fold walk-forward splits:

### Config 1: Active Production Baseline (26 Features)
* **Features**: The existing baseline defined in `src/config.py::FEATURES`.
* **Objective**: Measure the current deployed model's performance benchmark.

### Config 2: Pure Technical Momentum (18 Features)
* **Features**: Moving averages (`ma7`, `ma21`, `sma200`, `price_to_sma200`, `ma_spread`), Momentum/Oscillators (`rsi`, `rsi_slope`, `macd`, `stochastic_oscillator`, `return_1d`, `return_5d`, `return_21d`), Volatility (`atr`, `atr_ratio`, `volatility_21d`, `bollinger_upper`, `bollinger_lower`), Volume (`volume_ratio`).
* **Excluded**: All sentiment scores, VIX macro features, and fractional differentiation.
* **Objective**: Test whether eliminating sentiment eliminates out-of-sample alpha drag.

### Config 3: Technical + Decayed Sentiment (22 Features)
* **Features**: Config 2 + Exponentially Decayed Sentiment ($t_{1/2} = 3\text{d}$) + Sentiment Dispersion + Asymmetric Negative Shock.
* **Excluded**: Static raw sentiment scores, VIX.
* **Objective**: Test whether recency-weighted sentiment acts as a valid risk filter rather than noise.

### Config 4: Technical + Microstructure / Order Flow (24 Features)
* **Features**: Config 2 + Chaikin Acceleration (`alpha_money_flow_accel`) + VWAP Distance (`vwap_distance_pct`) + VPIN Proxy (`vpin_proxy`) + Alpha158 Top 3 (`CORR5`, `CORD20`, `WVMA10`).
* **Excluded**: All NLP news sentiment.
* **Objective**: Test whether volume-microstructure interaction generates uncorrelated predictive power.

### Config 5: Technical + Macro Regime Features (21 Features)
* **Features**: Config 2 + VIX Level (`vix_close`) + VIX 5-Day Trend (`vix_ma5`) + VIX Daily Spike (`vix_change_1d`).
* **Objective**: Test whether broad market volatility regimes filter out false breakout signals.

### Config 6: Pruned Optimal Composite (Champion Candidate, ~12–15 Features)
* **Features**: Selected via Maximum Relevance Minimum Redundancy (mRMR) and SHAP feature importance from Configs 2–5.
* **Constraint**: Pairwise feature correlation $|r| < 0.65$; Deflated Sharpe Ratio $p < 0.05$.

---

## 4. Evaluation Methodology & Leakage Prevention

1. **Walk-Forward Cross-Validation**:
   - 5-Fold Combinatorial Purged & Embargoed Cross-Validation (CPCV).
   - 5-day purge window after train splits; 2% embargo window after test splits to eliminate serial autocorrelation leakage.
2. **Standardized Execution Assumptions**:
   - Every configuration runs through the identical `src/backtesting.py::run_backtest(mode="risk_constrained")`.
   - Full institutional costs applied: SEC §31 + FINRA TAF + Corwin-Schultz (2012) dynamic spread + 1.0 bps adverse slippage.
   - Terminal positions marked to market with decoupled accounting.
3. **Objective Acceptance Criteria (Hurdle Rate)**:
   - **Out-of-Sample Sharpe Ratio**: Must improve by at least $\Delta \text{Sharpe} \ge +0.15$ over the 26-feature baseline.
   - **Maximum Drawdown**: Must not increase by more than $2.0\%$ relative to the baseline.
   - **Turnover & Friction**: Transaction costs must not exceed $25\%$ of gross trading P&L.
   - **Win Rate & Profit Factor**: Profit factor must exceed $1.20$.

---

## 5. Experiment Runner Design

A reproducible CLI script (`scripts/run_feature_ablation_experiments.py`) will orchestrate the matrix evaluation:

```python
"""
Conceptual Interface:
python scripts/run_feature_ablation_experiments.py \
    --tickers NVDA,AAPL,MSFT,GOOGL,META,AMZN,TSLA \
    --start-date 2022-01-03 \
    --end-date 2026-09-09 \
    --configs 1,2,3,4,5,6 \
    --output results/feature_ablation_benchmark.json
"""
```

The output will automatically persist comparative metric tables, SHAP feature rankings, and significance test results directly into `results/` for dashboard inspection.
