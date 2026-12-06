"""
Institutional Risk-Constrained Position Sizing for Sentilyze (src/position_sizing.py).

Implements the multi-constraint sizing function:
    N = min(N_risk, N_exposure, N_cash)
where:
    N_risk = floor((Equity * risk_fraction) / (delta_stop + gamma_gap * ATR_14))
    N_exposure = floor((Equity * max_position_pct) / entry_price) - held_shares
    N_cash = floor((Cash - cash_buffer) / (entry_price * (1 + slippage_buffer)))
"""

import math
from typing import Union


def calculate_risk_constrained_shares(
    ticker: str,
    entry_price: float,
    stop_loss_price: float,
    total_equity: float,
    available_cash: float,
    risk_fraction: float = 0.02,
    max_position_equity_pct: float = 0.25,
    cash_buffer: float = 1000.0,
    slippage_buffer_pct: float = 0.01,
    current_held_shares: float = 0.0,
    is_crypto: bool = False,
    atr14: float = 0.0,
    gamma_gap: float = 0.0,
) -> Union[int, float]:
    """Calculate risk-constrained share quantity satisfying capital, exposure, and risk bounds.

    Args:
        ticker: Asset ticker symbol.
        entry_price: Expected purchase price (> 0.0).
        stop_loss_price: Protective stop-loss exit level (< entry_price for long).
        total_equity: Total current mark-to-market portfolio equity.
        available_cash: Free unreserved cash balance.
        risk_fraction: Maximum capital fraction risked on stop distance (default: 0.02).
        max_position_equity_pct: Maximum nominal equity allocated to this ticker (default: 0.25).
        cash_buffer: Reserved cash safety moat (default: $1000.0).
        slippage_buffer_pct: Execution friction and slippage buffer (default: 0.01).
        current_held_shares: Quantity of shares already held in this asset (default: 0.0).
        is_crypto: Whether asset trades with fractional decimal shares (default: False).
        atr14: 14-day Average True Range for overnight gap damping (default: 0.0).
        gamma_gap: Overnight gap buffer multiplier on ATR14 (default: 0.0; recommended: 1.0).

    Returns:
        Integer share count for equities, float rounded to 6 decimal places for crypto.
        Returns 0 if any constraint cannot be satisfied or inputs are invalid (fails closed).
    """
    if (
        entry_price <= 0.0
        or math.isnan(entry_price)
        or math.isnan(stop_loss_price)
        or math.isnan(total_equity)
        or math.isnan(available_cash)
        or total_equity <= 0.0
    ):
        return 0.0 if is_crypto else 0

    delta_stop = entry_price - stop_loss_price
    if delta_stop <= 0.0:
        return 0.0 if is_crypto else 0

    # 1. Risk budget bound: equity * risk_fraction / (delta_stop + gamma_gap * atr14)
    dollar_risk_budget = total_equity * max(0.0, float(risk_fraction))
    gap_penalty = max(0.0, float(gamma_gap)) * max(0.0, float(atr14))
    effective_risk_denom = delta_stop + gap_penalty
    n_risk_raw = dollar_risk_budget / effective_risk_denom

    # 2. Maximum single-ticket nominal exposure bound
    max_nominal_dollar = total_equity * max(0.0, float(max_position_equity_pct))
    n_exposure_raw = max(
        0.0, (max_nominal_dollar / entry_price) - max(0.0, float(current_held_shares))
    )

    # 3. Available purchasing power bound accounting for cash moat and slippage
    spendable_cash = max(0.0, available_cash - max(0.0, float(cash_buffer)))
    effective_entry_cost = entry_price * (1.0 + max(0.0, float(slippage_buffer_pct)))
    n_cash_raw = (
        spendable_cash / effective_entry_cost if effective_entry_cost > 0.0 else 0.0
    )

    # Solve joint constraint
    n_shares = min(n_risk_raw, n_exposure_raw, n_cash_raw)

    if n_shares <= 0.0 or math.isnan(n_shares):
        return 0.0 if is_crypto else 0

    if is_crypto:
        return round(float(n_shares), 6)
    else:
        return int(math.floor(n_shares))
