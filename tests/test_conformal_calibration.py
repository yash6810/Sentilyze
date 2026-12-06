"""
Unit test suite for Conformal & Parametric Calibration Module (src/conformal_calibration.py).
"""

import numpy as np
import pytest
from src.conformal_calibration import (
    PlattSigmoidCalibrator,
    IsotonicCalibrator,
    ConformalCalibrator,
    calculate_brier_score,
    calculate_log_loss,
    calculate_expected_calibration_error,
    calculate_distinct_levels_count,
)


def test_brier_score_known_cases():
    y_true = np.array([1, 0, 1, 0])
    # Perfect predictions
    y_perf = np.array([1.0, 0.0, 1.0, 0.0])
    assert calculate_brier_score(y_perf, y_true) == 0.0

    # Totally wrong
    y_wrong = np.array([0.0, 1.0, 0.0, 1.0])
    assert calculate_brier_score(y_wrong, y_true) == 1.0

    # Constant 0.5
    y_half = np.array([0.5, 0.5, 0.5, 0.5])
    assert pytest.approx(calculate_brier_score(y_half, y_true)) == 0.25


def test_log_loss_known_cases():
    y_true = np.array([1, 0])
    y_pred = np.array([0.5, 0.5])
    expected = -np.log(0.5)
    assert pytest.approx(calculate_log_loss(y_pred, y_true)) == expected


def test_expected_calibration_error():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.1, 0.2])
    ece = calculate_expected_calibration_error(y_pred, y_true, n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_distinct_levels_count():
    y_pred = np.array([0.55551, 0.55552, 0.60001])
    # At 4 decimals, 0.55551 and 0.55552 both round to 0.5555
    assert calculate_distinct_levels_count(y_pred, decimals=4) == 2


def test_platt_sigmoid_calibrator_continuity():
    np.random.seed(42)
    raw_scores = np.linspace(0.1, 0.9, 100)
    y_true = (raw_scores + np.random.normal(0, 0.2, 100) > 0.5).astype(int)

    calibrator = PlattSigmoidCalibrator()
    calibrator.fit(raw_scores, y_true)

    test_scores = np.linspace(0.2, 0.8, 50)
    calibrated = calibrator.calibrate(test_scores)

    # Output should be continuous and strictly monotonic
    assert len(calibrated) == 50
    assert np.all(calibrated >= 0.01)
    assert np.all(calibrated <= 0.99)
    # Check that resolution is high (no step-function collapse)
    unique_levels = calculate_distinct_levels_count(calibrated, decimals=4)
    assert unique_levels >= 40


def test_isotonic_calibrator_bounds():
    np.random.seed(42)
    raw_scores = np.linspace(0.1, 0.9, 50)
    y_true = (raw_scores > 0.5).astype(int)

    calibrator = IsotonicCalibrator()
    calibrator.fit(raw_scores, y_true)

    calibrated = calibrator.calibrate(raw_scores)
    assert np.all(calibrated >= 0.01)
    assert np.all(calibrated <= 0.99)
    # Check monotonicity
    assert np.all(np.diff(calibrated) >= -1e-6)


def test_conformal_calibrator_backward_compatibility():
    calibrator = ConformalCalibrator(alpha=0.10)
    raw_scores = np.array([0.2, 0.4, 0.6, 0.8])
    y_true = np.array([0, 0, 1, 1])
    calibrator.fit(raw_scores, y_true)
    assert calibrator.is_fitted
    calibrated = calibrator.calibrate(np.array([0.5, 0.7]))
    assert len(calibrated) == 2
    assert calibrator.is_high_conviction(0.65, threshold=0.60)
