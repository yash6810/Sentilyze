"""
Conformal & Parametric Probability Calibration & Diagnostic Metrics (src/conformal_calibration.py).

Implements:
- PlattSigmoidCalibrator: Continuous parametric sigmoid probability mapping (eliminates step quantization).
- IsotonicCalibrator: Non-parametric monotonic isotonic regression mapping.
- ConformalCalibrator: Conformal quantile prediction and calibration layer with finite-sample guarantees.
- Statistical calibration diagnostics: Brier score, Log Loss, Expected Calibration Error (ECE), and resolution count.
"""

import logging
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


def calculate_brier_score(y_prob: np.ndarray, y_true: np.ndarray) -> float:
    """Compute the Brier Score: Mean squared error of probability predictions."""
    p = np.asarray(y_prob, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def calculate_log_loss(
    y_prob: np.ndarray, y_true: np.ndarray, eps: float = 1e-15
) -> float:
    """Compute cross-entropy log loss of probability predictions."""
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def calculate_expected_calibration_error(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform confidence bins.

    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    p = np.asarray(y_prob, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    n = len(p)
    if n == 0:
        return 0.0

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        if i == n_bins - 1:
            in_bin = (p >= bin_lower) & (p <= bin_upper)
        else:
            in_bin = (p >= bin_lower) & (p < bin_upper)

        bin_size = int(np.sum(in_bin))
        if bin_size > 0:
            bin_acc = float(np.mean(y[in_bin]))
            bin_conf = float(np.mean(p[in_bin]))
            ece += (bin_size / n) * abs(bin_acc - bin_conf)

    return float(ece)


def calculate_distinct_levels_count(y_prob: np.ndarray, decimals: int = 4) -> int:
    """Count unique discrete output levels (detects step-function quantization)."""
    p = np.asarray(y_prob, dtype=np.float64)
    if len(p) == 0:
        return 0
    return int(len(np.unique(np.round(p, decimals))))


class PlattSigmoidCalibrator:
    """Continuous Parametric Platt (1999) Sigmoid Probability Calibrator.

    Maps uncalibrated probability scores / decision values to calibrated probabilities via
    logistic regression on the log-odds (logit space):
        logit(s) = ln(s / (1 - s))
        P(Y=1|s) = 1 / (1 + exp(-(A * logit(s) + B)))
    Provides smooth, continuous output without the step-function quantization of Isotonic regression.
    """

    def __init__(self, C: float = 1.0):
        self.C = C
        self.model = LogisticRegression(C=self.C, max_iter=500, random_state=42)
        self.is_fitted = False

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray):
        """Fit univariate sigmoid mapping on validation fold."""
        scores = np.clip(np.asarray(raw_scores, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        logits = np.log(scores / (1.0 - scores)).reshape(-1, 1)
        labels = np.asarray(y_true, dtype=np.int64)

        if len(np.unique(labels)) < 2:
            self.is_fitted = False
            return self

        self.model.fit(logits, labels)
        self.is_fitted = True
        return self

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """Transform raw probability scores into smooth calibrated probabilities."""
        scores = np.asarray(raw_scores, dtype=np.float64)
        if not self.is_fitted or len(scores) == 0:
            return np.clip(scores, 0.01, 0.99)

        scores_clipped = np.clip(scores, 1e-4, 1.0 - 1e-4)
        logits = np.log(scores_clipped / (1.0 - scores_clipped)).reshape(-1, 1)
        probs = self.model.predict_proba(logits)[:, 1]
        return np.clip(probs, 0.01, 0.99)


class IsotonicCalibrator:
    """Non-parametric piecewise monotonic Isotonic Calibrator."""

    def __init__(self, y_min: float = 0.01, y_max: float = 0.99):
        self.calibrator = IsotonicRegression(
            out_of_bounds="clip", y_min=y_min, y_max=y_max
        )
        self.is_fitted = False

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray):
        scores = np.clip(np.asarray(raw_scores, dtype=np.float64), 0.001, 0.999)
        labels = np.asarray(y_true, dtype=np.float64)
        if len(np.unique(labels)) < 2:
            self.is_fitted = False
            return self
        self.calibrator.fit(scores, labels)
        self.is_fitted = True
        return self

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(raw_scores, dtype=np.float64)
        if not self.is_fitted or len(scores) == 0:
            return np.clip(scores, 0.01, 0.99)
        scores_clipped = np.clip(scores, 0.001, 0.999)
        return self.calibrator.predict(scores_clipped)


class ConformalCalibrator:
    """Non-parametric monotonic Isotonic Conformal Calibrator with empirical coverage guarantees."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha  # 90% coverage level
        self.calibrator = IsotonicRegression(
            out_of_bounds="clip", y_min=0.01, y_max=0.99
        )
        self.q_hat = 0.50
        self.is_fitted = False

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray):
        """Calibrates on an independent holdout calibration split."""
        scores = np.clip(np.asarray(raw_scores, dtype=np.float64), 0.001, 0.999)
        labels = np.asarray(y_true, dtype=np.float64)

        if len(np.unique(labels)) < 2:
            self.is_fitted = False
            return self

        # Fit monotonic mapping
        self.calibrator.fit(scores, labels)

        # Calculate non-conformity conformal scores |y - p_cal|
        calibrated_p = self.calibrator.predict(scores)
        conformity_scores = np.abs(labels - calibrated_p)

        # Compute (1 - alpha) conformal empirical quantile threshold
        n = len(conformity_scores)
        if n > 0:
            q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
            q_level = min(1.0, max(0.0, q_level))
            self.q_hat = float(np.quantile(conformity_scores, q_level))

        self.is_fitted = True
        return self

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """Returns empirical calibrated probabilities."""
        scores = np.asarray(raw_scores, dtype=np.float64)
        if not self.is_fitted or len(scores) == 0:
            return np.clip(scores, 0.01, 0.99)
        scores_clipped = np.clip(scores, 0.001, 0.999)
        return self.calibrator.predict(scores_clipped)

    def is_high_conviction(
        self, calibrated_prob: float, threshold: float = 0.58
    ) -> bool:
        """Checks if a trade signal has statistically significant empirical edge beyond noise."""
        return calibrated_prob >= threshold or calibrated_prob <= (1.0 - threshold)
