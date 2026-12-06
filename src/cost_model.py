"""
Institutional Execution Cost Model for Sentilyze (src/cost_model.py).

Implements statutory and market microstructure transaction friction calculations:
- SEC Section 31 Fee (Sell side only: $27.80 per million notional = 0.0000278)
- FINRA Trading Activity Fee (TAF) (Sell side only: $0.000166 per share, capped at $8.30)
- Corwin-Schultz (2012) High-Low Bid-Ask Half-Spread
- Adverse Execution Slippage (default: 1.0 bps)
"""

from dataclasses import dataclass
import math


@dataclass
class CostBreakdown:
    """Detailed itemized transaction cost breakdown."""

    commission: float
    sec_fee: float
    finra_taf: float
    spread_cost: float
    slippage_cost: float
    total_cost: float


def calculate_execution_cost(
    side: str,
    shares: float,
    price: float,
    half_spread_cs: float = 0.00046,
    slippage_bps: float = 1.0,
    sec_fee_rate: float = 0.0000278,
    finra_taf_per_share: float = 0.000166,
    min_finra_fee: float = 0.01,
    max_finra_fee: float = 8.30,
) -> CostBreakdown:
    """Calculate realistic itemized execution costs for an equity transaction.

    Args:
        side: Order side ('BUY' or 'SELL').
        shares: Executed share quantity (> 0).
        price: Execution fill price (> 0).
        half_spread_cs: Corwin-Schultz half-spread fraction (e.g., 0.00046 = 4.6 bps).
        slippage_bps: Adverse execution slippage in basis points (default: 1.0 bps).
        sec_fee_rate: SEC Section 31 fee rate on sell leg (default: 0.0000278).
        finra_taf_per_share: FINRA Trading Activity Fee per share (default: $0.000166).
        min_finra_fee: Minimum FINRA fee if any shares sold (default: $0.01).
        max_finra_fee: Cap on FINRA fee per ticket (default: $8.30).

    Returns:
        CostBreakdown with itemized and total dollar fees.
    """
    if shares <= 0.0 or price <= 0.0 or math.isnan(shares) or math.isnan(price):
        return CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    notional = float(shares) * float(price)
    spread_fraction = (
        max(0.0, float(half_spread_cs)) if not math.isnan(half_spread_cs) else 0.0005
    )
    slippage_fraction = max(0.0, float(slippage_bps)) * 1e-4

    spread_cost = notional * spread_fraction
    slippage_cost = notional * slippage_fraction

    sec_fee = 0.0
    finra_taf = 0.0

    if side.upper() == "SELL":
        sec_fee = notional * float(sec_fee_rate)
        raw_taf = float(shares) * float(finra_taf_per_share)
        finra_taf = min(max_finra_fee, max(min_finra_fee, raw_taf))

    total_cost = spread_cost + slippage_cost + sec_fee + finra_taf

    return CostBreakdown(
        commission=0.0,
        sec_fee=sec_fee,
        finra_taf=finra_taf,
        spread_cost=spread_cost,
        slippage_cost=slippage_cost,
        total_cost=total_cost,
    )
