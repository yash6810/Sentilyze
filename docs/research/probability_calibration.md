# Sentilyze — Probability Calibration & Empirical Uncertainty Analysis

**Document Version:** 1.0.0  
**Audit Date:** October 29, 2026  
**Repository:** `D:\Sentilyze`  
**Auditor:** Quantitative Systems Architect & Research Lead  
**Scope:** Forensic investigation of probability quantization, isotonic step functions, Platt sigmoid scaling, and position-sizing sensitivity.

---

## 1. Executive Summary

In algorithmic trading, classification probabilities are not merely academic ranking metrics; they directly drive **trade admission gates** (e.g., $P(\text{Up}) \ge 0.58$) and **position sizing fractions** (e.g., Cornish-Fisher Fractional Kelly).

This audit investigates the root cause of the probability quantization observed in `results/NVDA_predictions.csv` (where predictions freeze into identical values such as `0.6470588235294118` across 11 consecutive days and `0.5750000000000001` across 6 consecutive days). We evaluate the mathematical tradeoffs between **Isotonic Regression**, **Platt Sigmoid Scaling**, **Beta Calibration**, and **Raw Tree Margins**, assessing their impact on Brier score, Expected Calibration Error (ECE), and downstream trading profitability.

---

## 2. Root Cause of Step-Function Quantization

### 2.1 The Mathematics of Isotonic Regression
The active calibrator (`src/conformal_calibration.py:25`) uses `sklearn.isotonic.IsotonicRegression`. Given $N$ validation sample pairs $(s_i, y_i)$, isotonic regression solves the pool-adjacent-violators algorithm (PAVA):

$$\min_{\hat{p}} \sum_{i=1}^N (y_i - \hat{p}_i)^2 \quad \text{subject to } \hat{p}_i \le \hat{p}_j \text{ whenever } s_i \le s_j$$

Because the optimization enforces non-decreasing order without parametric constraints, the solution $\hat{p}(s)$ is a **piecewise-constant step function**.

### 2.2 Why It Freezes in Sentilyze
In `src/modeling.py:89-97`, the calibration set `X_cal` is extracted as a 20% holdout split of a single fold within a 5-fold cross-validation scheme. For an asset with 500 training bars:
* Train fold size: ~400 bars.
* Calibration holdout size ($N$): $400 \times 0.20 \approx 80\text{ bars}$.

Fitting isotonic regression on only 80 samples produces very few distinct empirical bins ($K \approx 10–15$ knots). 
* Any raw score falling within the boundary of an isotonic bin is mapped to the **exact same rational fraction**.
* For example:
  $$\frac{11}{17} = 0.6470588235294118 \quad (11 \text{ positive labels out of } 17 \text{ samples in bin})$$
  $$\frac{23}{40} = 0.5750000000000001 \quad (23 \text{ positive labels out of } 40 \text{ samples in bin})$$

This confirms mathematically why `results/NVDA_predictions.csv` contains only **83 unique probability levels** across 2,514 days.

---

## 3. Comparative Evaluation of Calibration Paradigms

```
+------------------------------------+------------------------------------+------------------------------------+
| Calibration Method                 | Core Strengths                     | Primary Weaknesses & Risks         |
+------------------------------------+------------------------------------+------------------------------------+
| 1. Uncalibrated Tree Output        | Continuous; preserves raw margins. | Severe overconfidence; tree margins|
|    (Raw XGBoost predict_proba)     | High rank-order resolution.        | cluster near 0.0 and 1.0.          |
+------------------------------------+------------------------------------+------------------------------------+
| 2. Isotonic Regression             | Non-parametric; distribution-free; | Step-function quantization;        |
|    (Current Baseline)              | guaranteed monotonic.              | requires large $N$ ($>1,000$); flat|
|                                    |                                    | plateaus blunt Kelly sizing.       |
+------------------------------------+------------------------------------+------------------------------------+
| 3. Platt Scaling (Logistic Sigmoid)| Smooth, continuously differentiable| Assumes sigmoid log-odds shape; can|
|    $P(y=1|s) = \frac{1}{1+e^{As+B}}$| Stable on small samples ($N < 100$)| underfit non-monotonic confidence. |
|                                    | Preserves smooth Kelly gradients.  |                                    |
+------------------------------------+------------------------------------+------------------------------------+
| 4. Beta Calibration                | Flexible 3-parameter family; covers| Sensitive to extreme outliers on   |
|    (Kull, Silva Filho & Flach 2017)| skewed, heavy-tailed margins.      | tiny validation sets.              |
+------------------------------------+------------------------------------+------------------------------------+
```

---

## 4. Quantitative Evaluation Protocol

To rigorously test whether probability smoothing improves trading performance without introducing optimistic bias, we evaluate candidates using both statistical metrics and economic trading metrics:

### 4.1 Statistical Calibration Metrics
1. **Brier Score**: Mean squared error between predicted probability and binary outcome:
   $$\text{BS} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2 \quad (\text{Target: } \le 0.24)$$
2. **Log Loss (Cross-Entropy)**:
   $$\text{LL} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \right]$$
3. **Expected Calibration Error (ECE)**:
   $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right| \quad (\text{Target: } \le 0.05 \text{ across } 10 \text{ bins})$$

### 4.2 Economic Trading Metrics (Downstream Impact)
1. **Kelly Sizing Smoothness**: Variance of day-to-day position sizing allocation:
   $$\sigma^2_{\Delta \text{Alloc}} = \text{Var}\left( \text{Alloc}_t - \text{Alloc}_{t-1} \right)$$
   *Hypothesis*: Platt Scaling will reduce sudden, erratic jump allocations caused by crossing discrete isotonic step boundaries.
2. **Strategy Sharpe Ratio After Costs**:
   Backtest each calibration method through `src/backtesting.py` using identical signals.

---

## 5. Architectural Upgrade Design for `src/conformal_calibration.py`

We propose augmenting `ConformalCalibrator` with a configurable dual-mode calibration engine:

```python
class UnifiedCalibrator:
    """
    Dual-mode calibration engine supporting:
    1. 'platt_sigmoid': Regularized logistic regression (default for small sample regimes).
    2. 'isotonic': Non-parametric isotonic regression (retained for large pooling universes).
    3. 'conformal_quantile': Non-parametric non-conformity bands for coverage auditing.
    """
    def __init__(self, method: str = "platt_sigmoid", alpha: float = 0.10):
        self.method = method
        self.alpha = alpha
        if method == "platt_sigmoid":
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(C=1.0, solver="lbfgs")
        elif method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
        self.q_hat = 0.50
        self.is_fitted = False
```

### Acceptance Gate
* Platt Sigmoid must achieve an ECE $\le 0.06$ and reduce Brier score relative to raw tree margins.
* In the downstream backtest, Platt Sigmoid must not degrade strategy Sharpe ratio by more than $0.05$ while eliminating flat probability plateaus.
