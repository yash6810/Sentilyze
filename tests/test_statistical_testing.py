"""
Unit test suite for statistical testing and Deflated Sharpe Ratio (Run 3.5).
"""

import numpy as np

from src.statistical_testing import (
    calculate_deflated_sharpe_ratio,
    calculate_expected_maximum_sharpe,
    calculate_min_track_record_length,
    calculate_moments,
    calculate_probabilistic_sharpe_ratio,
    calculate_sharpe_ratio,
)


def test_calculate_moments_gaussian():
    """Verify sample moments for standard normal data."""
    np.random.seed(42)
    sample = np.random.normal(loc=0.001, scale=0.015, size=2000)
    mean, std, skew, kurt = calculate_moments(sample)

    assert abs(mean - 0.001) < 0.002
    assert abs(std - 0.015) < 0.002
    assert abs(skew) < 0.20
    assert abs(kurt - 3.0) < 0.35


def test_calculate_moments_edge_cases():
    """Verify moments handle empty or degenerate arrays gracefully."""
    mean, std, skew, kurt = calculate_moments([])
    assert mean == 0.0
    assert std == 1.0

    mean, std, skew, kurt = calculate_moments([0.05])
    assert mean == 0.0
    assert std == 1.0

    # Constant array (zero variance)
    mean, std, skew, kurt = calculate_moments([0.02, 0.02, 0.02, 0.02])
    assert mean == 0.02
    assert std < 1e-6


def test_calculate_sharpe_ratio():
    """Verify annualized Sharpe computation."""
    np.random.seed(42)
    # 10,000 samples for tight law of large numbers convergence
    daily_returns = np.random.normal(0.001, 0.01, size=10000)
    sr = calculate_sharpe_ratio(daily_returns)
    # Expected: 0.1 * sqrt(252) ~ 1.58745
    assert 1.45 < sr < 1.70


def test_probabilistic_sharpe_ratio():
    """Verify PSR properties: high for positive SR, exactly 0.5 for zero SR, low for negative."""
    np.random.seed(42)
    # Strong positive strategy
    pos_returns = np.random.normal(0.002, 0.01, size=500)
    psr_pos = calculate_probabilistic_sharpe_ratio(pos_returns, benchmark_sharpe=0.0)
    assert psr_pos > 0.99

    # Strictly zero-mean strategy
    zero_returns = np.random.normal(0.0, 0.01, size=500)
    zero_returns = zero_returns - np.mean(zero_returns)
    psr_zero = calculate_probabilistic_sharpe_ratio(zero_returns, benchmark_sharpe=0.0)
    assert abs(psr_zero - 0.50) < 1e-4

    # Negative strategy
    neg_returns = np.random.normal(-0.002, 0.01, size=500)
    psr_neg = calculate_probabilistic_sharpe_ratio(neg_returns, benchmark_sharpe=0.0)
    assert psr_neg < 0.05


def test_expected_maximum_sharpe():
    """Verify Bailey & López de Prado extreme value estimation of SR_0."""
    # When K=1, SR_0 is 0
    assert calculate_expected_maximum_sharpe(n_trials=1, var_sharpe=0.25) == 0.0

    # For K=25, var=0.15, SR_0 should be strictly positive and scale with sqrt(var)
    sr0_k25 = calculate_expected_maximum_sharpe(n_trials=25, var_sharpe=0.15)
    sr0_k100 = calculate_expected_maximum_sharpe(n_trials=100, var_sharpe=0.15)

    assert sr0_k25 > 0.0
    assert sr0_k100 > sr0_k25  # More trials increase expected max null Sharpe


def test_deflated_sharpe_ratio_comprehensive():
    """Verify DSR correctly discounts multiple testing."""
    np.random.seed(999)
    # A strategy with moderate returns
    daily_returns = np.random.normal(0.0006, 0.012, size=1175)

    # 1. With trial_sharpes list
    trial_sharpes = [0.1, -0.2, 0.35, -0.15, 0.45, -0.05, 0.25, 0.05, -0.3]
    res = calculate_deflated_sharpe_ratio(
        daily_returns,
        n_trials=25,
        trial_sharpes=trial_sharpes,
        benchmark_sharpe=0.0,
    )

    assert "observed_annualized_sharpe" in res
    assert "deflated_sharpe_ratio" in res
    assert "psr_zero" in res
    assert res["deflated_sharpe_ratio"] <= res["psr_zero"]  # DSR is always <= PSR
    assert 0.0 <= res["deflated_sharpe_ratio"] <= 1.0


def test_min_track_record_length():
    """Verify MinTRL increases when Sharpe is lower or target confidence is higher."""
    np.random.seed(42)
    strong_returns = np.random.normal(0.0015, 0.01, size=1000)
    weak_returns = np.random.normal(0.0003, 0.01, size=1000)

    min_trl_strong = calculate_min_track_record_length(
        strong_returns, benchmark_sharpe=0.0, target_prob=0.95
    )
    min_trl_weak = calculate_min_track_record_length(
        weak_returns, benchmark_sharpe=0.0, target_prob=0.95
    )

    assert min_trl_strong < min_trl_weak
