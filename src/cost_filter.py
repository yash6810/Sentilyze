"""
Pre-Trade Economic Cost Hurdle Filter for Sentilyze (src/cost_filter.py).

Implements a deterministic pre-trade economic admission filter (CostAwareTradeFilter)
that rejects candidate trade orders whose expected directional return does not overcome
the estimated two-way transaction friction hurdle by a safety factor (default: 2.5x).
"""

from dataclasses import dataclass, field
from typing import List
import math


@dataclass
class CostHurdleResult:
    """Evaluation result for an individual order through the cost hurdle filter."""

    ticker: str
    admitted: bool
    expected_return: float
    roundtrip_friction: float
    hurdle_threshold: float
    hurdle_multiplier: float
    reason: str
    p_up: float
    entry_price: float
    atr14: float
    half_spread_cs: float
    slippage_bps: float
    sec_fee_rate: float
    finra_taf_fee: float


@dataclass
class CostFilterDiagnostics:
    """Diagnostic tracking record for orders evaluated by CostAwareTradeFilter."""

    total_evaluated: int = 0
    total_admitted: int = 0
    total_suppressed: int = 0
    suppressed_orders: List[CostHurdleResult] = field(default_factory=list)
    admitted_orders: List[CostHurdleResult] = field(default_factory=list)


class CostAwareTradeFilter:
    """Pre-trade economic hurdle gate ensuring expected return clears round-trip friction.

    Formulation:
        C_roundtrip = 2 * (HalfSpread_CS + Slippage_base) + Fee_SEC + Fee_FINRA
        E[R] = max(0.0, 2 * (P_up - 0.50)) * (0.85 * ATR14 / P_entry)
        Admitted <=> E[R] >= hurdle_multiplier * C_roundtrip
    """

    def __init__(
        self,
        hurdle_multiplier: float = 2.5,
        slippage_base_bps: float = 1.0,
        sec_fee_rate: float = 0.0000278,
        finra_taf_per_share: float = 0.000166,
        atr_conditional_scale: float = 0.85,
        min_atr_pct: float = 0.0125,
    ):
        """Initialize CostAwareTradeFilter with regulatory and friction parameters.

        Args:
            hurdle_multiplier: Multiplier required over round-trip costs (default: 2.5).
            slippage_base_bps: Adverse execution slippage in basis points (default: 1.0 bps = 0.0001).
            sec_fee_rate: SEC Section 31 statutory fee rate on sell leg (default: 0.0000278).
            finra_taf_per_share: FINRA Trading Activity Fee per share on sell leg (default: $0.000166).
            atr_conditional_scale: Fraction of daily ATR expected under breakout (default: 0.85).
            min_atr_pct: Minimum required ATR14/Close volatility floor (default: 0.0125 = 1.25%).
        """
        self.hurdle_multiplier = float(hurdle_multiplier)
        self.slippage_base = float(slippage_base_bps) * 1e-4
        self.sec_fee_rate = float(sec_fee_rate)
        self.finra_taf_per_share = float(finra_taf_per_share)
        self.atr_conditional_scale = float(atr_conditional_scale)
        self.min_atr_pct = float(min_atr_pct)
        self.diagnostics = CostFilterDiagnostics()

    def estimate_roundtrip_friction(
        self,
        half_spread_cs: float,
        entry_price: float,
    ) -> float:
        """Calculate the estimated two-way round-trip transaction friction as a fraction of price.

        C_roundtrip = 2 * (Half-Spread_CS + Slippage_base) + Fee_SEC + Fee_FINRA
        """
        if entry_price <= 0.0 or math.isnan(entry_price):
            return 0.0

        spread = (
            max(0.0, float(half_spread_cs))
            if not math.isnan(half_spread_cs)
            else 0.0005
        )
        two_way_spread_and_slippage = 2.0 * (spread + self.slippage_base)
        sec_fee = self.sec_fee_rate
        finra_taf = self.finra_taf_per_share / max(entry_price, 1.0)

        return two_way_spread_and_slippage + sec_fee + finra_taf

    def estimate_expected_return(
        self,
        p_up: float,
        entry_price: float,
        atr14: float,
    ) -> float:
        """Calculate expected directional return conditional on model conviction and volatility.

        E[R] = max(0.0, 2 * (P_up - 0.50)) * (0.85 * ATR14 / P_entry)
        """
        if (
            entry_price <= 0.0
            or math.isnan(entry_price)
            or math.isnan(atr14)
            or math.isnan(p_up)
        ):
            return 0.0

        directional_conviction = max(0.0, 2.0 * (float(p_up) - 0.50))
        volatility_scale = self.atr_conditional_scale * (
            max(0.0, float(atr14)) / max(entry_price, 1e-4)
        )
        return directional_conviction * volatility_scale

    def evaluate(
        self,
        ticker: str,
        p_up: float,
        entry_price: float,
        atr14: float,
        half_spread_cs: float,
    ) -> CostHurdleResult:
        """Evaluate an order through the pre-trade cost hurdle gate.

        Returns CostHurdleResult with admission flag and full breakdown.
        """
        if entry_price <= 0.0 or math.isnan(entry_price):
            res = CostHurdleResult(
                ticker=ticker,
                admitted=False,
                expected_return=0.0,
                roundtrip_friction=0.0,
                hurdle_threshold=0.0,
                hurdle_multiplier=self.hurdle_multiplier,
                reason="INVALID_ENTRY_PRICE",
                p_up=p_up,
                entry_price=entry_price,
                atr14=atr14,
                half_spread_cs=half_spread_cs,
                slippage_bps=self.slippage_base * 1e4,
                sec_fee_rate=self.sec_fee_rate,
                finra_taf_fee=0.0,
            )
            self.diagnostics.total_evaluated += 1
            self.diagnostics.total_suppressed += 1
            self.diagnostics.suppressed_orders.append(res)
            return res

        # Structural Volatility Floor Check (min_atr_pct = 1.25%)
        atr_pct = (
            float(atr14) / max(entry_price, 1e-4) if not math.isnan(atr14) else 0.0
        )
        if self.min_atr_pct > 0.0 and atr_pct < self.min_atr_pct:
            res = CostHurdleResult(
                ticker=ticker,
                admitted=False,
                expected_return=0.0,
                roundtrip_friction=0.0,
                hurdle_threshold=0.0,
                hurdle_multiplier=self.hurdle_multiplier,
                reason="VOLATILITY_BELOW_MINIMUM_HURDLE",
                p_up=p_up,
                entry_price=entry_price,
                atr14=atr14,
                half_spread_cs=half_spread_cs,
                slippage_bps=self.slippage_base * 1e4,
                sec_fee_rate=self.sec_fee_rate,
                finra_taf_fee=self.finra_taf_per_share / max(entry_price, 1.0),
            )
            self.diagnostics.total_evaluated += 1
            self.diagnostics.total_suppressed += 1
            self.diagnostics.suppressed_orders.append(res)
            return res

        c_roundtrip = self.estimate_roundtrip_friction(half_spread_cs, entry_price)
        expected_ret = self.estimate_expected_return(p_up, entry_price, atr14)
        hurdle_threshold = self.hurdle_multiplier * c_roundtrip

        admitted = expected_ret >= hurdle_threshold
        reason = (
            "ADMITTED"
            if admitted
            else f"EXP_RET_{expected_ret:.5f}_BELOW_HURDLE_{hurdle_threshold:.5f}"
        )

        res = CostHurdleResult(
            ticker=ticker,
            admitted=admitted,
            expected_return=expected_ret,
            roundtrip_friction=c_roundtrip,
            hurdle_threshold=hurdle_threshold,
            hurdle_multiplier=self.hurdle_multiplier,
            reason=reason,
            p_up=p_up,
            entry_price=entry_price,
            atr14=atr14,
            half_spread_cs=half_spread_cs,
            slippage_bps=self.slippage_base * 1e4,
            sec_fee_rate=self.sec_fee_rate,
            finra_taf_fee=self.finra_taf_per_share / max(entry_price, 1.0),
        )

        self.diagnostics.total_evaluated += 1
        if admitted:
            self.diagnostics.total_admitted += 1
            self.diagnostics.admitted_orders.append(res)
        else:
            self.diagnostics.total_suppressed += 1
            self.diagnostics.suppressed_orders.append(res)

        return res

    def reset_diagnostics(self) -> None:
        """Reset diagnostics between simulation runs."""
        self.diagnostics = CostFilterDiagnostics()
