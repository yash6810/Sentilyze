"""
Anti-Overfitting & Agent Memory Integrity Guard (src/overfitting_guard.py).

Prevents silent model degradation, look-ahead leakage, and corrupted/overfitted
agent learning updates from entering production trading decisions:
1. Model Integrity Gate: Enforces minimum sample count, exact 24-feature schema parity,
   OOS Brier/ECE calibration bounds, train-vs-OOS overfitting gap, and valid Platt parameters.
2. Agent Memory Integrity Gate: Rejects NaN/Inf values, out-of-bounds Kelly multipliers,
   collapsed committee weights (< 0.05 floor), and future-dated timestamps, while
   classifying stale/legacy memory files cleanly.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from src.config import CHAMPION_FEATURES_24


@dataclass
class OverfitAuditResult:
    """Result of an anti-overfitting audit on a trained model."""

    ticker: str
    passed: bool
    reasons: List[str]
    warnings: List[str]
    overfit_gap: float
    brier_score: float
    ece: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize audit result to a plain JSON-safe dictionary."""
        return asdict(self)


@dataclass
class MemoryAuditResult:
    """Result of an integrity & staleness audit on agent memory/logs."""

    valid: bool
    freshness: str  # LIVE | STALE_LEGACY | FUTURE_INVALID | MISSING
    age_hours: Optional[float]
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize memory audit result to a plain JSON-safe dictionary."""
        return asdict(self)


def validate_model_integrity(
    ticker: str,
    features: List[str],
    training_samples: int,
    oof_brier: float,
    oof_ece: float,
    oof_accuracy: float,
    in_sample_accuracy: float,
    slope_a: float,
    intercept_b: float,
    min_samples: int = 250,
    max_brier: float = 0.270,
    max_ece: float = 0.150,
    max_overfit_gap: float = 0.150,
) -> OverfitAuditResult:
    """Validate a trained model against anti-overfitting and calibration guardrails."""
    reasons: List[str] = []
    warnings: List[str] = []

    if training_samples < min_samples:
        reasons.append(f"INSUFFICIENT_SAMPLES ({training_samples} < {min_samples})")

    if list(features) != list(CHAMPION_FEATURES_24):
        reasons.append("FEATURE_SCHEMA_MISMATCH")

    for name, val in [
        ("oof_brier", oof_brier),
        ("oof_ece", oof_ece),
        ("oof_accuracy", oof_accuracy),
        ("in_sample_accuracy", in_sample_accuracy),
        ("slope_a", slope_a),
        ("intercept_b", intercept_b),
    ]:
        if not math.isfinite(float(val)):
            reasons.append(f"NON_FINITE_{name.upper()}")

    if all(math.isfinite(float(x)) for x in (oof_brier, oof_ece, slope_a)):
        if oof_brier > max_brier:
            reasons.append(f"BRIER_TOO_HIGH ({oof_brier:.4f} > {max_brier:.4f})")
        if oof_ece > max_ece:
            reasons.append(f"ECE_TOO_HIGH ({oof_ece:.4f} > {max_ece:.4f})")
        if slope_a <= 0.0:
            reasons.append(f"NON_POSITIVE_PLATT_SLOPE ({slope_a:.4f})")

    overfit_gap = float(in_sample_accuracy) - float(oof_accuracy)
    if math.isfinite(overfit_gap) and overfit_gap > max_overfit_gap:
        reasons.append(
            f"OVERFIT_GAP_EXCEEDED ({overfit_gap:.4f} > {max_overfit_gap:.4f})"
        )

    if math.isfinite(oof_accuracy) and oof_accuracy < 0.505:
        warnings.append(f"NEAR_RANDOM_OOS_ACCURACY ({oof_accuracy:.4f})")

    return OverfitAuditResult(
        ticker=ticker,
        passed=len(reasons) == 0,
        reasons=reasons,
        warnings=warnings,
        overfit_gap=round(overfit_gap, 5) if math.isfinite(overfit_gap) else 0.0,
        brier_score=round(float(oof_brier), 5) if math.isfinite(oof_brier) else 1.0,
        ece=round(float(oof_ece), 5) if math.isfinite(oof_ece) else 1.0,
    )


def validate_agent_memory_payload(
    payload: Dict[str, Any],
    weights: Optional[Dict[str, Any]] = None,
    stale_after_hours: float = 168.0,
) -> MemoryAuditResult:
    """Validate agent learning memory and committee weights against corruption or staleness."""
    if not payload:
        return MemoryAuditResult(
            valid=False, freshness="MISSING", age_hours=None, reasons=["EMPTY_PAYLOAD"]
        )

    reasons: List[str] = []

    kelly = payload.get("adaptive_kelly_multiplier", 1.0)
    if not isinstance(kelly, (int, float)) or not math.isfinite(float(kelly)):
        reasons.append("INVALID_KELLY_MULTIPLIER")
    elif not (0.25 <= float(kelly) <= 1.50):
        reasons.append(f"KELLY_OUT_OF_BOUNDS ({float(kelly):.3f})")

    win_rate = payload.get("win_rate_pct", 50.0)
    if not isinstance(win_rate, (int, float)) or not math.isfinite(float(win_rate)):
        reasons.append("INVALID_WIN_RATE")
    elif not (0.0 <= float(win_rate) <= 100.0):
        reasons.append(f"WIN_RATE_OUT_OF_BOUNDS ({float(win_rate):.2f}%)")

    if weights:
        total_w = 0.0
        for ag_name, ag_val in weights.items():
            w = (
                float(ag_val)
                if isinstance(ag_val, (int, float))
                else (
                    float(ag_val.get("weight", 0.0))
                    if isinstance(ag_val, dict)
                    else float("nan")
                )
            )
            if not math.isfinite(w) or w < 0.05:
                reasons.append(f"WEIGHT_BELOW_FLOOR ({ag_name}={w})")
            else:
                total_w += w
        if not (0.95 <= total_w <= 1.05):
            reasons.append(f"WEIGHT_SUM_INVALID ({total_w:.4f})")

    ts_raw = (
        payload.get("last_updated")
        or payload.get("timestamp")
        or payload.get("created_at")
    )
    age_hours: Optional[float] = None
    freshness = "LIVE"
    if ts_raw:
        try:
            dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            if dt > now + timedelta(minutes=10):
                freshness = "FUTURE_INVALID"
                reasons.append("FUTURE_TIMESTAMP_DETECTED")
            else:
                age_hours = round((now - dt).total_seconds() / 3600.0, 2)
                if age_hours > stale_after_hours:
                    freshness = "STALE_LEGACY"
        except Exception:
            freshness = "UNKNOWN_TIMESTAMP"

    return MemoryAuditResult(
        valid=len(reasons) == 0,
        freshness=freshness,
        age_hours=age_hours,
        reasons=reasons,
    )
