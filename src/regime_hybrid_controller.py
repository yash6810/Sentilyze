"""
Regime-Hybrid Multi-Agent Deliberation Controller (Run 3.5).

Dynamically routes trading deliberations between:
- Normal/Bull Regime (VIX <= 22.0): Config C (Full 4-Agent Static Committee) to capture alpha.
- High Volatility/Stress Regime (VIX > 22.0): Config D (Dynamic Hedge Sentinel) for capital preservation.

Enforces zero-latency in-memory deterministic switching without external network or LLM calls.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from src.agent_committee import HedgeWeightCalibrator

DEFAULT_STATIC_WEIGHTS: Dict[str, float] = {
    "technical": 0.35,
    "sentiment": 0.25,
    "forensic": 0.20,
    "scout": 0.20,
}


class RegimeHybridController:
    """Dynamic VIX-based committee deliberation router."""

    def __init__(
        self,
        vix_threshold: float = 22.0,
        static_weights: Optional[Dict[str, float]] = None,
        hedge_eta: float = 0.15,
        hedge_w_min: float = 0.05,
    ):
        """Initialize the hybrid controller.

        Args:
            vix_threshold: Threshold VIX level for regime switching (default: 22.0).
            static_weights: Voting weights for normal regime (Config C).
            hedge_eta: Multiplicative weights learning rate for stress regime (Config D).
            hedge_w_min: Minimum weight floor for hedge specialist agents.
        """
        self.vix_threshold = float(vix_threshold)
        self.static_weights = dict(static_weights or DEFAULT_STATIC_WEIGHTS)
        self.hedge_calibrator = HedgeWeightCalibrator(
            initial_weights=self.static_weights,
            eta=hedge_eta,
            w_min=hedge_w_min,
        )

        self.last_regime: Optional[str] = None
        self.regime_switches: int = 0
        self.history: List[Dict[str, Any]] = []

    def classify_regime(self, vix_level: float) -> str:
        """Classify the current market volatility regime based on VIX.

        Args:
            vix_level: Prevailing CBOE Volatility Index (VIX) level.

        Returns:
            'NORMAL' if vix_level <= vix_threshold, else 'STRESS'.
        """
        return "NORMAL" if float(vix_level) <= self.vix_threshold else "STRESS"

    def deliberate(
        self,
        ticker: str,
        spot_price: float,
        vix_level: float,
        specialist_convictions: Dict[str, float],
        base_prob: float,
        date_str: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Route deliberation through Config C or Config D based on current VIX.

        Args:
            ticker: Asset ticker symbol.
            spot_price: Contemporary asset close price.
            vix_level: Contemporary CBOE Volatility Index level.
            specialist_convictions: Dictionary of normalized specialist convictions in [0, 1].
            base_prob: Calibrated probability output from quantitative XGBoost model.
            date_str: Optional date string for audit telemetry.

        Returns:
            Dictionary with composite effective probability, active regime, active weights, and consensus.
        """
        current_regime = self.classify_regime(vix_level)

        if self.last_regime is not None and current_regime != self.last_regime:
            self.regime_switches += 1
        self.last_regime = current_regime

        if current_regime == "NORMAL":
            # Config C: Static weights
            active_config = "CONFIG_C_STATIC"
            active_weights = dict(self.static_weights)
            v_comm = sum(
                active_weights.get(k, 0.0) * float(specialist_convictions.get(k, 0.50))
                for k in active_weights
            )
        else:
            # Config D: Dynamic Hedge Sentinel
            active_config = "CONFIG_D_HEDGE"
            active_weights = dict(self.hedge_calibrator.get_normalized_weights())
            v_comm = self.hedge_calibrator.compute_consensus(specialist_convictions)

        # Equal blend: 50% Base Model + 50% Active Committee Consensus
        p_eff = float(np.clip(0.50 * float(base_prob) + 0.50 * v_comm, 0.0, 1.0))

        record = {
            "date": date_str,
            "ticker": ticker,
            "vix": round(float(vix_level), 2),
            "regime": current_regime,
            "active_config": active_config,
            "active_weights": {k: round(v, 4) for k, v in active_weights.items()},
            "committee_consensus": round(v_comm, 4),
            "base_prob": round(float(base_prob), 4),
            "effective_prob": round(p_eff, 4),
        }
        self.history.append(record)
        return record

    def update_calibrator(
        self,
        specialist_predictions: Dict[str, float],
        realized_outcome: int,
    ) -> Dict[str, float]:
        """Update the background Hedge specialist weights using realized market outcome.

        Args:
            specialist_predictions: Specialists' binary predictions or convictions for day t.
            realized_outcome: Realized market direction (1 if Close[t+1] > Close[t] else 0).

        Returns:
            Updated normalized weights.
        """
        return self.hedge_calibrator.update(specialist_predictions, realized_outcome)

    def get_telemetry_summary(self) -> Dict[str, Any]:
        """Summarize regime switching telemetry."""
        if not self.history:
            return {
                "total_deliberations": 0,
                "regime_switches": 0,
                "normal_regime_count": 0,
                "stress_regime_count": 0,
            }

        normal_count = sum(1 for r in self.history if r["regime"] == "NORMAL")
        stress_count = sum(1 for r in self.history if r["regime"] == "STRESS")

        return {
            "total_deliberations": len(self.history),
            "regime_switches": self.regime_switches,
            "normal_regime_count": normal_count,
            "stress_regime_count": stress_count,
            "normal_pct": round(normal_count / len(self.history), 4),
            "stress_pct": round(stress_count / len(self.history), 4),
            "vix_threshold": self.vix_threshold,
        }
