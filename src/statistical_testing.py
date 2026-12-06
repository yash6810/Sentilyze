"""
Statistical Significance and Deflated Sharpe Ratio Testing Suite (Run 3.5).

Implements the Bailey & López de Prado (2014) framework for evaluating strategy
significance under non-normal returns, small sample sizes, and multiple testing:
1. Higher moment estimation (Sample Skewness & Kurtosis).
2. Probabilistic Sharpe Ratio (PSR) accounting for non-normality and track record length.
3. Expected Maximum Sharpe Ratio (SR_0) under selection bias across K independent trials.
4. Deflated Sharpe Ratio (DSR) correcting for multiple hypothesis testing.
5. Minimum Track Record Length (MinTRL) required for statistical significance.

Reference:
- Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
  Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio Management, 40(5), 94-107.
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal, 58(4), 36-52.
"""

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats


def calculate_moments(
    returns: Union[np.ndarray, pd.Series, Sequence[float]],
) -> Tuple[float, float, float, float]:
    """Calculate sample mean, standard deviation, skewness, and non-excess (Pearson) kurtosis.

    Args:
        returns: Sequence or array of periodic returns (e.g., daily fractional returns).

    Returns:
        Tuple of (mean, std, skewness, kurtosis) where kurtosis for normal is 3.0.
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 3:
        return 0.0, 1.0, 0.0, 3.0

    mean_val = float(np.mean(arr))
    # Sample standard deviation with Bessel's correction (ddof=1)
    std_val = float(np.std(arr, ddof=1))
    if std_val < 1e-12:
        return mean_val, 1e-12, 0.0, 3.0

    # Skewness with bias correction
    skew_val = float(stats.skew(arr, bias=False))
    # Pearson kurtosis (uncentered: normal is 3.0)
    kurt_val = float(stats.kurtosis(arr, fisher=False, bias=False))

    return mean_val, std_val, skew_val, kurt_val


def calculate_sharpe_ratio(
    returns: Union[np.ndarray, pd.Series, Sequence[float]],
    risk_free_rate: float = 0.0,
    annualization_factor: float = 252.0,
) -> float:
    """Calculate annualized Sharpe Ratio.

    Args:
        returns: Sequence of periodic returns.
        risk_free_rate: Annualized risk-free benchmark rate (default: 0.0).
        annualization_factor: Number of periods per year (e.g. 252 for daily).

    Returns:
        Annualized Sharpe ratio.
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        return 0.0

    rf_per_period = (
        (1.0 + risk_free_rate) ** (1.0 / annualization_factor) - 1.0
        if risk_free_rate > 0
        else 0.0
    )
    excess_returns = arr - rf_per_period
    std = float(np.std(excess_returns, ddof=1))
    if std < 1e-12:
        return 0.0

    daily_sr = float(np.mean(excess_returns)) / std
    return daily_sr * math.sqrt(annualization_factor)


def calculate_probabilistic_sharpe_ratio(
    returns: Union[np.ndarray, pd.Series, Sequence[float]],
    benchmark_sharpe: float = 0.0,
    annualization_factor: float = 252.0,
) -> float:
    """Calculate Probabilistic Sharpe Ratio (PSR) under non-normality (Mertens 2002, Bailey & López de Prado 2014).

    PSR gives the probability that the true Sharpe ratio is greater than benchmark_sharpe:
        PSR(SR*) = Phi( (SR - SR*) * sqrt(N - 1) / sqrt(1 - gamma_3 * SR + (gamma_4 - 1)/4 * SR^2) )
    where gamma_3 is sample skewness and gamma_4 is sample Pearson kurtosis (normal = 3).
    Evaluated in daily return space for exact scale-invariance.

    Args:
        returns: Sequence of periodic returns (e.g., daily).
        benchmark_sharpe: Annualized benchmark Sharpe ratio (default: 0.0).
        annualization_factor: Number of periods per year (default: 252.0).

    Returns:
        Probability in [0.0, 1.0].
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 3:
        return 0.50

    mean_val, std_val, skew_val, kurt_val = calculate_moments(arr)
    if std_val < 1e-12:
        return 0.50

    # Daily Sharpe of observed sample
    sr_daily = mean_val / std_val
    # Convert benchmark from annualized to daily
    sr_star_daily = benchmark_sharpe / math.sqrt(annualization_factor)

    # Variance of sample Sharpe ratio under non-normality (Lo 2002, Mertens 2002)
    sr_var_term = 1.0 - skew_val * sr_daily + ((kurt_val - 1.0) / 4.0) * (sr_daily**2)
    if sr_var_term <= 1e-8:
        sr_var_term = 1e-8

    se_daily = math.sqrt(sr_var_term / (n - 1.0))
    if se_daily < 1e-12:
        return 1.0 if sr_daily > sr_star_daily else 0.0

    z_stat = (sr_daily - sr_star_daily) / se_daily
    psr = float(stats.norm.cdf(z_stat))
    return float(np.clip(psr, 0.0, 1.0))


def calculate_expected_maximum_sharpe(
    n_trials: int,
    var_sharpe: float,
    annualization_factor: float = 252.0,
) -> float:
    """Calculate the expected maximum Sharpe ratio from K independent null trials (Bailey & López de Prado 2014).

    SR_0 = sqrt(V[SR]) * ( (1 - gamma_E) * Phi^-1(1 - 1/K) + gamma_E * Phi^-1(1 - 1/(K * e)) )
    where gamma_E is the Euler-Mascheroni constant (~0.57721566) and e is Euler's number.

    Args:
        n_trials: Number of model configurations / strategy tests (K >= 1).
        var_sharpe: Variance of annualized Sharpe ratios across the K trials.
        annualization_factor: Factor to scale if var_sharpe is unannualized (default: 252.0).

    Returns:
        Expected maximum annualized Sharpe ratio under the null hypothesis (SR_0).
    """
    if n_trials <= 1:
        return 0.0
    if var_sharpe <= 0.0:
        return 0.0

    euler_mascheroni = float(np.euler_gamma)
    k = float(n_trials)

    # Quantile arguments in (0, 1)
    q1 = max(1.0 - 1.0 / k, 1e-12)
    q2 = max(1.0 - 1.0 / (k * math.e), 1e-12)

    z1 = float(stats.norm.ppf(q1))
    z2 = float(stats.norm.ppf(q2))

    sr_0_annualized = math.sqrt(var_sharpe) * (
        (1.0 - euler_mascheroni) * z1 + euler_mascheroni * z2
    )
    return float(max(sr_0_annualized, 0.0))


def calculate_deflated_sharpe_ratio(
    returns: Union[np.ndarray, pd.Series, Sequence[float]],
    n_trials: int = 25,
    trial_sharpes: Optional[Sequence[float]] = None,
    var_sharpe: Optional[float] = None,
    benchmark_sharpe: float = 0.0,
    annualization_factor: float = 252.0,
) -> Dict[str, Any]:
    """Calculate the Deflated Sharpe Ratio (DSR) correcting for selection bias and multiple testing.

    DSR = PSR(SR_0) where SR_0 is the expected maximum Sharpe ratio over K trials.

    Args:
        returns: Sequence of periodic returns for the champion strategy.
        n_trials: Total number of evaluated backtest configurations (default: 25).
        trial_sharpes: Optional list of annualized Sharpe ratios from historical trial runs.
        var_sharpe: Optional precomputed variance of trial Sharpe ratios.
        benchmark_sharpe: Base benchmark Sharpe (default: 0.0).
        annualization_factor: Periods per year (default: 252.0).

    Returns:
        Dictionary containing DSR, PSR, SR_0, observed Sharpe, moments, and statistical verdict.
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)

    mean_val, std_val, skew_val, kurt_val = calculate_moments(arr)
    obs_sharpe_ann = calculate_sharpe_ratio(
        arr,
        risk_free_rate=benchmark_sharpe,
        annualization_factor=annualization_factor,
    )

    # Determine variance of trial Sharpe ratios
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        v_sharpe = float(np.var(trial_sharpes, ddof=1))
        effective_k = max(n_trials, len(trial_sharpes))
    elif var_sharpe is not None and var_sharpe >= 0.0:
        v_sharpe = float(var_sharpe)
        effective_k = max(n_trials, 2)
    else:
        # Default empirical variance across typical quantitative sweeps: std ~ 0.35 -> var ~ 0.1225
        v_sharpe = 0.1225
        effective_k = max(n_trials, 2)

    # Compute expected maximum Sharpe under null hypothesis (annualized)
    sr_0_ann = calculate_expected_maximum_sharpe(
        n_trials=effective_k,
        var_sharpe=v_sharpe,
        annualization_factor=annualization_factor,
    )

    # Calculate PSR against zero
    psr = calculate_probabilistic_sharpe_ratio(
        arr,
        benchmark_sharpe=benchmark_sharpe,
        annualization_factor=annualization_factor,
    )

    # Calculate DSR: PSR against SR_0 threshold
    dsr = calculate_probabilistic_sharpe_ratio(
        arr,
        benchmark_sharpe=sr_0_ann,
        annualization_factor=annualization_factor,
    )

    # p-value = 1.0 - DSR
    p_value = float(max(1.0 - dsr, 0.0))
    is_significant_05 = bool(dsr >= 0.95)
    is_significant_01 = bool(dsr >= 0.99)

    return {
        "observed_annualized_sharpe": round(obs_sharpe_ann, 4),
        "expected_max_sharpe_null_sr0": round(sr_0_ann, 4),
        "psr_zero": round(psr, 4),
        "deflated_sharpe_ratio": round(dsr, 4),
        "p_value": round(p_value, 4),
        "is_significant_at_5pct": is_significant_05,
        "is_significant_at_1pct": is_significant_01,
        "n_trials_k": effective_k,
        "trial_sharpe_variance": round(v_sharpe, 6),
        "sample_size_n": n,
        "sample_skewness": round(skew_val, 4),
        "sample_kurtosis_pearson": round(kurt_val, 4),
    }


def calculate_min_track_record_length(
    returns: Union[np.ndarray, pd.Series, Sequence[float]],
    benchmark_sharpe: float = 0.0,
    target_prob: float = 0.95,
    annualization_factor: float = 252.0,
) -> float:
    """Calculate Minimum Track Record Length (MinTRL) in periods (e.g. days) required to reject null hypothesis.

    MinTRL = 1 + [1 - gamma_3 * SR + (gamma_4 - 1)/4 * SR^2] * (z_alpha / (SR - SR*))^2

    Args:
        returns: Sequence of periodic returns.
        benchmark_sharpe: Annualized benchmark Sharpe ratio (default: 0.0).
        target_prob: Desired confidence level (e.g., 0.95 for 95%).
        annualization_factor: Periods per year (default: 252.0).

    Returns:
        Required number of periods (trading days) N*.
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 3:
        return float("inf")

    mean_val, std_val, skew_val, kurt_val = calculate_moments(arr)
    if std_val < 1e-12:
        return float("inf")

    sr_daily = mean_val / std_val
    sr_star_daily = benchmark_sharpe / math.sqrt(annualization_factor)

    if sr_daily <= sr_star_daily:
        return float("inf")

    z_alpha = float(stats.norm.ppf(target_prob))
    sr_var_term = 1.0 - skew_val * sr_daily + ((kurt_val - 1.0) / 4.0) * (sr_daily**2)
    if sr_var_term <= 1e-8:
        sr_var_term = 1e-8

    min_trl = 1.0 + sr_var_term * ((z_alpha / (sr_daily - sr_star_daily)) ** 2)
    return float(min_trl)
