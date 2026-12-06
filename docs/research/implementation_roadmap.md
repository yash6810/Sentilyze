# Sentilyze — Phased Implementation Roadmap & Engineering Plan

**Document Version:** 1.0.0  
**Audit Date:** October 29, 2026  
**Repository:** `D:\Sentilyze`  
**Auditor:** Quantitative Systems Architect & Research Lead  
**Scope:** Chronological engineering roadmap detailing priorities, sprint allocations, dependencies, and test strategies.

---

## 1. Phased Architecture Roadmap

```mermaid
flowchart TD
    subgraph Sprint_1 ["Sprint 1: Foundational Economics (P0 / P1) — 4 Dev-Days"]
        S1["1. Sentiment Recency Decay (t_1/2 = 3d) in feature_engineering.py"]
        S2["2. Continuous Probability Calibration (Platt Sigmoid in conformal_calibration.py)"]
        S3["3. Cost-Aware Trade Admission Filter (src/cost_filter.py)"]
    end

    subgraph Sprint_2 ["Sprint 2: Shared-Portfolio Backtester (P1) — 5 Dev-Days"]
        S4["4. SharedPortfolioEngine (Shared Cash Pool & Gross Exposure Control)"]
        S5["5. Correlation-Aware Concentration Haircut (src/correlation_matrix.py)"]
        S6["6. Grossman-Zhou Stochastic Drawdown Floor Integration"]
    end

    subgraph Sprint_3 ["Sprint 3: Alpha Factor Integration & Calibration (P2) — 5 Dev-Days"]
        S7["7. Ingest Top 5 Alpha158 Factors into src/config.py::FEATURES"]
        S8["8. Multiplicative Weights Update Algorithm for Dynamic Committee Voting"]
        S9["9. Bar Magnifier Engine for Same-Bar Conflict Resolution"]
    end

    subgraph Sprint_4 ["Sprint 4: Robustness & Universe Hardening (P3) — 4 Dev-Days"]
        S10["10. Expand Universe to Top 50 Liquid S&P 500 Equities"]
        S11["11. Point-in-Time Earnings Calendar & Form 8-K Event Integration"]
        S12["12. Automated Deflated Sharpe Ratio (DSR) Multi-Testing Gate"]
    end

    S1 --> S3
    S2 --> S3
    S3 --> S4
    S4 --> S5
    S5 --> S6
    S6 --> S7
    S7 --> S8
    S8 --> S9
    S9 --> S10
    S10 --> S11
    S11 --> S12
```

---

## 2. Sprint Breakdown & Task Specifications

### Sprint 1: Foundational Economics & Signal Cleaning (Days 1–4)
* **Task 1.1**: Add exponential half-life decay ($t_{1/2} = 3\text{ days}$) to `src/feature_engineering.py` daily sentiment aggregation, replacing unconditional forward-fill (`ffill()`).
* **Task 1.2**: Implement `PlattSigmoidCalibrator` in `src/conformal_calibration.py` to restore continuous probabilities and eliminate the 83-level discrete step function.
* **Task 1.3**: Create `src/cost_filter.py` with the pre-trade hurdle gate:
  $$\text{Expected Alpha} \ge 2.5 \times \text{Round-Trip Execution Friction}$$
* **Test Suite**: Add `tests/test_cost_filter.py` and `tests/test_sentiment_decay.py`.

### Sprint 2: Shared-Portfolio Simulation Engine (Days 5–9)
* **Task 2.1**: Implement `SharedPortfolioEngine` in `src/shared_portfolio_engine.py` simulating concurrent multi-asset execution against a single \$70k cash account.
* **Task 2.2**: Integrate rolling covariance risk budgeting (`src/correlation_matrix.py`) to reduce exposure when asset correlation exceeds $0.75$.
* **Task 2.3**: Connect `src/grossman_zhou.py` to enforce a hard 15% maximum portfolio drawdown floor.
* **Test Suite**: Add `tests/test_shared_portfolio_engine.py` verifying cash conservation and solvency invariants.

### Sprint 3: Alpha Factor Integration & Dynamic Committee (Days 10–14)
* **Task 3.1**: Ingest 5 top-performing, low-correlation factors from `src/alpha158_factors.py` (`CORR5`, `CORD20`, `WVMA10`, `KLOW2`, `KSFT2`) into `src/config.py::FEATURES`.
* **Task 3.2**: Implement Multiplicative Weights Update Algorithm in `src/agent_committee.py` to downweight underperforming agents (e.g. Sentiment Catalyst) automatically based on out-of-sample Brier loss.
* **Task 3.3**: Implement the 1-hour Bar Magnifier fallback in `src/backtesting.py` for same-bar stop/target crossings.
* **Test Suite**: Add `tests/test_committee_dynamic_weights.py`.

### Sprint 4: Universe & Governance Hardening (Days 15–18)
* **Task 4.1**: Expand backtest universe to top 50 S&P 500 components, evaluating cross-sectional ranking stability.
* **Task 4.2**: Ingest SEC Form 8-K material catalyst dates and quarterly earnings announcements to flag binary holding risks.
* **Task 4.3**: Integrate Deflated Sharpe Ratio (DSR) as an automated gate in CI/CD before strategy freezing.

---

## 3. Strict Safety & Ledger Invariants
* **Zero Disruption to Live Paper Trading**:
  All new experimental classes must operate in isolated research modules or under explicit configuration flags (`engine="shared"` vs `engine="legacy"`).
  `results/paper_portfolio.json` (\$100,000.00 cash) and `results/executed_trades.csv` must remain strictly untouched.
* **CodeQL & Serialization Standards**:
  Zero `pickle` or `joblib`. All models must serialize strictly in native XGBoost JSON or PyTorch tensors with `weights_only=True`.
* **Formatting Gate**:
  All modified code must pass `black==25.1.0` and `flake8` prior to test merging.
