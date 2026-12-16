# Sentilyze Unified System Architecture & Empirical Research Report

**Date:** 2026-12-16  
**Scope:** Empirical benchmark audit (`results/`, `docs/research/`), real-data regularized Purged-CV experiment, 5-Cockpit Streamlit → NiceGUI replacement blueprint, and unified Canary v4.1 + 5-Agent + CRO architecture.

---

## 1. Empirical Findings: What Works vs. What Failed (Real Market Data Only)

### A. Proven Winners (Shared-Cash OOS Backtests, $70,000 Initial Capital, Full Frictions)
- **36-Asset Multi-Sector Universe (`results/global_country_expansion_benchmark.json`, `results/phase2_bear_crypto_benchmark.json`):**
  - `baseline_36`: Sharpe **1.059**, Sortino **1.3452**, Net PnL **+$55,220.48 (+78.89%)**, Max DD **-19.04%**.
  - `champion_36`: Sharpe **1.0015**, Sortino **1.29**, Net PnL **+$50,267.21 (+71.81%)**, Max DD **-15.42%**.
- **CRO Risk Engine (`results/committee_ablation_study.json`):** Removing CRO (`minus_cro`) collapsed `MSFT` return to **-28.40%** (Sharpe `-0.56`, Max DD `-46.27%`) and increased churn (`NVDA` trades jumped from 52 to 89, return fell to `-12.05%`).
- **Best Training Paradigms (`results/training_paradigm_tournament.json`):**
  - **#1 Conformal Calibrated Uncertainty:** Avg Sharpe **0.58**, Avg Win Rate **56.1%**.
  - **#2 Cross-Asset Pooled Multi-Task:** Avg Sharpe **0.58**, Avg Win Rate **53.0%**.
  - **#3 Regime Mixture of Experts (MoE):** Avg Sharpe **0.55**, Avg Win Rate **53.3%**.
- **Best Risk / Calibration Stack (`docs/research/`):** `CHAMPION_FEATURES_24` (18 technical + 6 microstructure) + Platt Sigmoid calibration + `CostAwareTradeFilter` (`min_atr_pct=1.25%`, `2.5x` friction hurdle) + Grossman-Zhou 15% drawdown floor + Busseti-Boyd Half-Kelly.

### B. Proven Failures (Do Not Use in Live Trading Hot Path)
- **Hard VIX-Threshold Switching (`VIX > 22.0`):** Whipsawed 66 times and degraded Sharpe from `0.4000` to `0.1718` (`results/regime_hybrid_comparison.json`).
- **Isotonic Calibration:** Collapsed probabilities into step plateaus and degraded Brier (`0.2746` vs `0.2531` Platt).
- **Pure Technicals / Alpha158 without Microstructure:** Lost **-22.61%** (`-$15,829.85`) and **-12.6%** (`-$8,825.41`) respectively (`run_3_2_feature_ablation.md`).
- **Cross-Disciplinary Physics/Biology Models (`results/cross_disciplinary_benchmark_results.json`):** All 6 models trailed `Passive_Buy_and_Hold_Baseline` (Sharpe `1.13`), with Max DDs down to `-67.95%`.
- **Standalone Crypto 1h/Daily Models (`results/crypto_1h_evaluation.json`):** Near-random OOS ROC-AUC (`0.4833–0.5105` on `BTC-USD`, `ETH-USD`, `SOL-USD`).
- **Low-Volatility Staples (`PG`):** Lost `-$1,807.83` (16.67% win rate) and was evicted in Run 4.1.

---

## 2. New Empirical Experiment: Fixing XGBoost Overfitting (`2026-12-16`)

Auditing `models/production_v4_1/manifest.json` revealed that **0/36** existing unregularized models passed `validate_model_integrity` (`overfit_gap` ranged from **0.2069 to 0.3309**, avg **0.2719**).

Re-running Purged 5-Fold CV with **Regularized Low-Variance XGBoost** (`max_depth=2`, `min_child_weight=25`, `reg_lambda=15.0`, `reg_alpha=2.0`, `n_estimators=80`) + OOF Platt calibration across 16 tickers cut `overfit_gap` to **0.033–0.125** on every ticker and produced **8/16 full `PASS` certifications**:

| Ticker | Samples | OOS Brier | OOS ECE | Overfit Gap | Platt Slope A | Guard Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GE` | 1,055 | 0.2453 | 0.0000 | +0.0332 | 0.27 | **PASS** |
| `COST` | 1,055 | 0.2481 | 0.0037 | +0.0683 | 0.69 | **PASS** |
| `LLY` | 1,405 | 0.2485 | 0.0000 | +0.0626 | 0.17 | **PASS** |
| `MSFT` | 1,406 | 0.2496 | 0.0065 | +0.1102 | 0.17 | **PASS** |
| `TSM` | 1,055 | 0.2498 | 0.0001 | +0.1043 | 0.03 | **PASS** |
| `CCJ` | 1,055 | 0.2499 | 0.0000 | +0.1251 | 0.00 | **PASS** |
| `LINK-USD` | 1,627 | 0.2495 | 0.0051 | +0.1026 | 0.40 | **PASS** |
| `XRP-USD` | 1,627 | 0.2494 | 0.0013 | +0.0897 | 0.46 | **PASS** |

*(Tickers with `A < 0` on single-ticker 5-fold splits like `NVDA`, `AAPL`, `GLD`, `XOM`, `QQQ`, `AMAT`, `ASML`, `CEG` should be trained via **Cross-Asset Pooled Multi-Task** so they learn from 20x more samples without small-sample noise.)*

---

## 3. Recommended Unified System Architecture

1. **Model Training Upgrade (`scripts/serialize_production_models.py`):**
   - Switch production XGBoost to regularized `max_depth=2, min_child_weight=25, reg_lambda=15.0, reg_alpha=2.0` + OOF Platt calibration (and optional pooled cross-asset fallback for any ticker with `A <= 0`).
   - Expand Canary selectively with guard-certified leaders (`GE`, `COST`, `TSM`, `CCJ`, `LINK-USD`, `XRP-USD`, etc.).
2. **Dual-Path 5-Agent + CRO Execution (`src/canary_trader.py`):**
   - **Stage 1 (Fast Filter):** Screen the universe in `<50 ms` via `fast_mode=True` + live Benzinga news wire + `CostAwareTradeFilter` + 3-Tier Adaptive Regime (Bull 80% cap / Adaptive Bear 30% cap for Defensive `Close > SMA200` + Fast-News Catalyst Override / `SGOV` sweep).
   - **Stage 2 (Final Sign-Off):** Run **full 5-Agent + Red-Team + `ChiefRiskOfficerAgent` (`fast_mode=False`)** on only the final admitted candidates right before submitting Alpaca Paper orders.
3. **Security Stack (Retain All Core Controls):**
   - Zero-`pickle`/`joblib` native XGBoost JSON + SHA-256 manifest verification + `overfitting_guard.py` + `defusedxml` + `.env` secret isolation + CI `Bandit`/`pip-audit`/`CodeQL`.

---

## 4. Streamlit (`app.py`) → NiceGUI (`web_app.py`) Full Replacement Plan

`app.py` and `src/ui/` (35 files) currently expose 5 Cockpits whose core modules are not yet wired into `web_app.py`. To replace `app.py` cleanly with `web_app.py` (`unslop` flat institutional UI, zero Streamlit dependencies):

1. **Workspace (Cockpit 1 + 5):** Add VPVR/Orderflow chart (`src.orderflow_chart`), Conformal intervals (`src.conformal_prediction`), full 5-Agent + Red-Team War Room (`fast_mode=False`), and SHAP waterfall (`*_shap_summary.png` / `*_shap_waterfall.png`).
2. **Smart Money & Catalysts (Cockpit 2):** Add `src.screener_engine` / `src.universe_mega_scanner`, `src.options_gex` (GEX + 3D IV Surface), interactive `src.benzinga_news_trader`, `src.insider_signals` universe table, and `src.reddit_premarket_station` + `src.ipo_radar`.
3. **Portfolio, Risk & Execution (Cockpit 3):** Add full Canary open-positions table (SL / BE Ratchet / TP), `src.webhook_dispatcher`, `src.portfolio` (HRP / Risk-Parity), `src.portfolio_diversity`, `src.macro_liquidity`, and `src.credit_risk` (Merton + NSS Yield Curve).
4. **Backtest & Deep Quant (Cockpit 4 + 5):** Add WFO Backtest equity curves + `src.factor_attribution` factsheet, `src.statistical_arbitrage` pairs scanner, `src.gnn_supply_chain`, `src.forensic_accounting` + `src.fundamental_valuation` full breakdowns, and `src.morning_briefing` `.mp3` player.
5. **Retire `app.py` Streamlit Entry Point:** Once all modules above are wired into `web_app.py`, replace `app.py` (or archive `src/ui/` Streamlit wrappers) and remove `streamlit` from hot-path workflows.
