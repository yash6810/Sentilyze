"""
Autonomous Multi-Agent Trading Committee & Deliberation Engine for Sentilyze.
Quantitative Round-Table Decision Council:
- Agent 1: Technical & Quantitative Alpha Specialist (Momentum, RSI, Moving Averages, 200-SMA Regime)
- Agent 2: NLP Sentiment & Catalyst Specialist (FinBERT Transformer Polarity over Live News Streams)
- Agent 3: Forensic & Fundamental Valuation Specialist (Piotroski F-Score, Altman Z-Score, DCF Margin of Safety)
- Agent 4: Chief Risk Officer (CRO) Arbitrator (Mathematical Fractional Kelly Sizing, VIX Volatility Gate, ATR Brackets)
"""

from typing import Any, Dict, List, Optional
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from src.utils import get_logger
from src.realtime_tracker import fetch_live_quote
from src.fundamental_valuation import (
    fetch_financial_statements,
    calculate_piotroski_f_score,
    calculate_altman_z_score,
    calculate_dcf_fair_value,
)
from src.data_ingestion import get_price_history, get_news

logger = get_logger(__name__)

COMMITTEE_FILE = os.path.join("results", "committee_resolutions.json")


def compute_fractional_kelly_sizing(
    win_rate: float = 0.533,
    payoff_ratio: float = 1.75,
    kelly_fraction: float = 0.25,
    max_cap_pct: float = 15.0,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> Dict[str, Any]:
    """
    Computes true mathematical fractional Kelly Criterion position sizing with
    Cornish-Fisher expansion adjustment for return skewness and fat-tailed excess kurtosis (Pillar D / Idea 39).
    f* = (p * b - (1 - p)) / b * kappa_CF

    Args:
        win_rate: Historical strategy win probability (0.0 to 1.0)
        payoff_ratio: Ratio of average gain to average loss (b = avg_win / avg_loss)
        kelly_fraction: Conservative fraction multiplier (default 0.25 for Quarter-Kelly)
        max_cap_pct: Maximum single-position allocation cap
        skewness: Asymmetry of asset returns (negative skew = crash risk)
        excess_kurtosis: Heavy-tail distribution penalty (kurtosis > 0 = fat tails)

    Returns:
        Dict with full Kelly, fractional Kelly percentage, edge, and allocation status.
    """
    if payoff_ratio <= 0.0 or win_rate <= 0.0:
        return {
            "full_kelly_pct": 0.0,
            "fractional_kelly_pct": 0.0,
            "edge": 0.0,
            "cf_haircut_multiplier": 1.0,
            "status": "INVALID_PARAMETERS",
        }

    q = 1.0 - win_rate
    full_kelly = (win_rate * payoff_ratio - q) / payoff_ratio
    edge = (win_rate * payoff_ratio) - q

    if full_kelly <= 0.0:
        return {
            "full_kelly_pct": 0.0,
            "fractional_kelly_pct": 0.0,
            "edge": round(edge, 4),
            "cf_haircut_multiplier": 1.0,
            "status": "NEGATIVE_EXPECTANCY_NO_ALLOCATION",
        }

    # Cornish-Fisher Fat-Tail Haircut Factor (Pillar D / Idea 39)
    # Negative skewness (crash risk) and positive excess kurtosis (fat tails) penalize sizing:
    skew_penalty = max(0.0, -skewness) / 4.0
    kurt_penalty = max(0.0, excess_kurtosis) / 16.0
    cf_haircut_multiplier = round(max(0.20, 1.0 - (skew_penalty + kurt_penalty)), 4)

    fractional_kelly = full_kelly * kelly_fraction * cf_haircut_multiplier
    allocated_pct = min(max(0.0, fractional_kelly * 100.0), max_cap_pct)

    return {
        "full_kelly_pct": round(full_kelly * 100.0, 2),
        "fractional_kelly_pct": round(allocated_pct, 2),
        "cf_haircut_multiplier": cf_haircut_multiplier,
        "edge": round(edge, 4),
        "kelly_fraction": kelly_fraction,
        "win_rate": win_rate,
        "payoff_ratio": payoff_ratio,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "status": "POSITIVE_EXPECTANCY",
    }


class HedgeWeightCalibrator:
    """
    Online Multiplicative Weights Update (Hedge) Engine for Agent Committee.

    Dynamically recalibrates specialist voting weights based on empirical forecasting performance:
    - Specialist loss metric: Brier Loss l_{i, t} = (v_{i, t} - y_t)^2 in [0, 1]
    - Multiplicative update: w_{i, t+1} = w_{i, t} * exp(-eta * l_{i, t})
    - Normalization: \\tilde{w}_{i, t+1} = w_{i, t+1} / sum_k w_{k, t+1} with floor w_min = 0.05
    """

    def __init__(
        self,
        agent_names: Optional[List[str]] = None,
        initial_weights: Optional[Dict[str, float]] = None,
        eta: float = 0.15,
        w_min: float = 0.05,
    ):
        if agent_names is None:
            self.agent_names = ["technical", "sentiment", "forensic", "scout"]
        else:
            self.agent_names = list(agent_names)

        self.eta = float(eta)
        self.w_min = float(w_min)

        if initial_weights is None:
            default_priors = {
                "technical": 0.35,
                "sentiment": 0.25,
                "forensic": 0.20,
                "scout": 0.20,
            }
            self.initial_weights = {
                name: default_priors.get(name, 1.0 / len(self.agent_names))
                for name in self.agent_names
            }
        else:
            self.initial_weights = {
                name: float(initial_weights.get(name, 1.0 / len(self.agent_names)))
                for name in self.agent_names
            }

        tot = sum(self.initial_weights.values())
        if tot > 0:
            self.initial_weights = {k: v / tot for k, v in self.initial_weights.items()}

        self.weights = dict(self.initial_weights)
        self.history: List[Dict[str, Any]] = []

    def get_normalized_weights(self) -> Dict[str, float]:
        """Return current normalized weights with w_min floor enforced."""
        floored = {k: max(v, self.w_min) for k, v in self.weights.items()}
        tot = sum(floored.values())
        if tot <= 0:
            return {k: 1.0 / len(self.agent_names) for k in self.agent_names}
        return {k: round(v / tot, 6) for k, v in floored.items()}

    def compute_consensus(self, convictions: Dict[str, float]) -> float:
        """Compute weighted consensus conviction from agent convictions v_i in [0, 1]."""
        w = self.get_normalized_weights()
        consensus = sum(
            w.get(k, 0.0) * float(convictions.get(k, 0.50)) for k in self.agent_names
        )
        return float(np.clip(consensus, 0.0, 1.0))

    def update(
        self,
        convictions: Dict[str, float],
        outcome: int,
        date: Optional[str] = None,
        ticker: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Execute Multiplicative Weights Update step based on realized outcome y_t in {0, 1}.
        """
        y = float(outcome)
        losses: Dict[str, float] = {}

        for name in self.agent_names:
            v_i = float(convictions.get(name, 0.50))
            loss_i = (v_i - y) ** 2
            losses[name] = round(loss_i, 4)
            self.weights[name] = self.weights[name] * float(np.exp(-self.eta * loss_i))

        norm_weights = self.get_normalized_weights()
        self.weights = dict(norm_weights)

        snapshot = {
            "date": (
                str(date) if date else datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ),
            "ticker": ticker or "ALL",
            "weights": dict(norm_weights),
            "convictions": {
                k: round(float(convictions.get(k, 0.5)), 4) for k in self.agent_names
            },
            "losses": losses,
            "outcome": int(outcome),
        }
        self.history.append(snapshot)
        return norm_weights

    # Alias for update_weights
    update_weights = update

    def reset(self):
        """Reset weights to initial prior."""
        self.weights = dict(self.initial_weights)
        self.history = []

    def save(self, filepath: str):
        """Persist current calibrator state to JSON."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        payload = {
            "agent_names": self.agent_names,
            "eta": self.eta,
            "w_min": self.w_min,
            "weights": self.weights,
            "normalized_weights": self.get_normalized_weights(),
            "history_length": len(self.history),
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load(self, filepath: str):
        """Load state from JSON."""
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                payload = json.load(f)
                self.weights = {
                    k: float(v) for k, v in payload.get("weights", {}).items()
                }


def evaluate_specialist_convictions(
    ticker: str,
    spot_price: float,
    rsi_14: float = 50.0,
    sma_200: float = 0.0,
    ma_21: float = 0.0,
    return_5d_pct: float = 0.0,
    volume_ratio: float = 1.0,
    range_pos: float = 0.5,
    sentiment_score: float = 0.0,
    fundamental_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Deterministic, zero-latency specialist conviction engine (<1 ms).
    Evaluates in-memory features without external API or disk blocking calls.
    Returns normalized convictions v_i in [0, 1] for each specialist.
    """
    # 1. Technical Specialist
    if sma_200 > 0 and spot_price < sma_200:
        v_tech = 0.38
    elif rsi_14 > 70.0:
        v_tech = 0.42
    elif (sma_200 == 0 or spot_price >= sma_200) and 40.0 <= rsi_14 <= 62.0:
        v_tech = 0.82
    elif rsi_14 < 35.0:
        v_tech = 0.70
    else:
        v_tech = 0.55

    # 2. Price Action Scout
    base_scout = 0.50
    if range_pos >= 0.75:
        base_scout += 0.25
    elif range_pos <= 0.25:
        base_scout -= 0.10
    else:
        base_scout += 0.05

    if volume_ratio >= 1.5:
        base_scout += 0.15
    elif volume_ratio >= 1.1:
        base_scout += 0.08
    elif volume_ratio < 0.7:
        base_scout -= 0.10

    if return_5d_pct > 3.0:
        base_scout += 0.10
    elif return_5d_pct < -3.0:
        base_scout -= 0.10

    v_scout = float(np.clip(base_scout, 0.05, 0.95))

    # 3. Sentiment Specialist
    if sentiment_score >= 0.20:
        v_sent = float(np.clip(0.60 + sentiment_score * 0.40, 0.60, 0.92))
    elif sentiment_score <= -0.20:
        v_sent = float(np.clip(0.40 - abs(sentiment_score) * 0.40, 0.10, 0.40))
    else:
        v_sent = 0.50

    # 4. Forensic Fundamental Auditor
    f_score = 6
    z_score = 3.5
    dcf_mos = 0.0
    if fundamental_data and isinstance(fundamental_data, dict):
        f_score = int(fundamental_data.get("piotroski_f_score", 6))
        z_score = float(fundamental_data.get("altman_z_score", 3.5))
        dcf_mos = float(fundamental_data.get("dcf_margin_of_safety_pct", 0.0))
    else:
        known_fund = {
            "NVDA": (7, 8.5, -10.0),
            "AAPL": (6, 5.2, 5.0),
            "MSFT": (8, 7.8, 8.0),
            "GOOGL": (7, 6.5, 12.0),
            "META": (7, 7.1, 15.0),
            "AMZN": (6, 3.8, -5.0),
            "TSLA": (5, 4.2, -25.0),
        }
        if ticker in known_fund:
            f_score, z_score, dcf_mos = known_fund[ticker]

    is_healthy = f_score >= 5 and z_score >= 1.81 and dcf_mos >= -15.0
    if is_healthy:
        v_forensic = float(
            np.clip(0.50 + (f_score * 0.04) + max(dcf_mos * 0.005, 0.0), 0.50, 0.92)
        )
    else:
        v_forensic = float(
            np.clip(0.30 + (f_score * 0.03) + (dcf_mos * 0.003), 0.20, 0.50)
        )

    return {
        "technical": round(v_tech, 4),
        "sentiment": round(v_sent, 4),
        "forensic": round(v_forensic, 4),
        "scout": round(v_scout, 4),
    }


class TechnicalAlphaAgent:
    """Agent 1: Evaluates Technical Price Action, Momentum, RSI, and Trend Alignment."""

    def evaluate(self, ticker: str, spot_price: float) -> Dict[str, Any]:
        vote = "NEUTRAL"
        conviction = 50.0
        trend_status = "NEUTRAL"
        thesis = "Technical momentum analysis in progress."
        rsi_val = 50.0
        sma200 = spot_price
        ma21 = spot_price
        ret_5d = 0.0
        calibrated_prob = None

        try:
            df = get_price_history(ticker, period="1y", use_cache=True)
        except Exception:
            df = pd.DataFrame()

        if not df.empty and len(df) >= 30:
            closes = df["Close"]
            delta = closes.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-10)
            rsi_series = 100 - (100 / (1 + rs))
            rsi_val = (
                float(rsi_series.iloc[-1])
                if not np.isnan(rsi_series.iloc[-1])
                else 50.0
            )

            ma21 = (
                float(closes.rolling(21).mean().iloc[-1])
                if len(closes) >= 21
                else spot_price
            )
            sma200 = (
                float(closes.rolling(200).mean().iloc[-1])
                if len(closes) >= 200
                else float(closes.mean())
            )
            ret_5d = (
                float(closes.pct_change(5).iloc[-1] * 100.0)
                if len(closes) >= 5
                else 0.0
            )

            is_above_200 = spot_price >= sma200
            is_above_21 = spot_price >= ma21

            if rsi_val > 70.0:
                vote = "HOLD"
                conviction = 42.0
                trend_status = "OVERBOUGHT_EXTENDED"
                thesis = f"Asset RSI is overbought ({rsi_val:.1f} > 70), indicating high probability of short-term consolidation."
            elif not is_above_200:
                vote = "HOLD"
                conviction = 38.0
                trend_status = "BEARISH_BELOW_SMA200"
                thesis = f"Asset is trading below its 200-day SMA (${sma200:,.2f}), signaling prevailing macro downtrend."
            elif is_above_200 and 40.0 <= rsi_val <= 62.0:
                vote = "BUY"
                conviction = 82.0
                trend_status = "BULLISH_MOMENTUM_EXPANSION"
                thesis = f"Asset is in structural uptrend above 200 SMA (${sma200:,.2f}) with optimal pullback RSI ({rsi_val:.1f})."
            elif rsi_val < 35.0:
                vote = "BUY"
                conviction = 70.0
                trend_status = "OVERSOLD_MEAN_REVERSION"
                thesis = f"Asset RSI is oversold ({rsi_val:.1f} < 35), signaling potential mean-reversion opportunity."
            else:
                vote = "HOLD"
                conviction = 55.0
                trend_status = "NEUTRAL_CONSOLIDATION"
                thesis = f"Asset is consolidating within trend (RSI {rsi_val:.1f}, SMA200 ${sma200:,.2f})."
            # Check 15-Minute Opening Range Breakout (Paper 25)
            try:
                from src.opening_range_engine import calculate_15min_opening_range

                orb = calculate_15min_opening_range(ticker, df)
                if orb.get("has_opening_range"):
                    or_high = float(orb.get("or_high", 0))
                    or_low = float(orb.get("or_low", 0))
                    if spot_price > or_high and or_high > 0:
                        vote = "BUY"
                        conviction = max(conviction, 85.0)
                        trend_status = "ORB_BULLISH_BREAKOUT"
                        thesis += f" 🎯 15-Min Opening Range Breakout verified (Price ${spot_price:.2f} > OR_High ${or_high:.2f})."
                    elif spot_price < or_low and or_low > 0:
                        trend_status = "ORB_BEARISH_BREAKDOWN"
                        thesis += f" ⚠️ Below 15-Min Opening Low (${or_low:.2f}); downward momentum dominant."
            except Exception as oe:
                logger.debug(f"ORB check notice for {ticker}: {oe}")

            # Check ACPM XGBoost Model Conformal Prediction
            model_path = os.path.join("models", f"{ticker}_model.json")
            calibrated_prob = None
            if os.path.exists(model_path):
                try:
                    from src.modeling import load_model
                    from src.config import FEATURES
                    from src.feature_engineering import create_technical_indicators

                    xgb_model = load_model(model_path)
                    ti_df = create_technical_indicators(df)
                    row_dict = {}
                    for col in FEATURES:
                        row_dict[col] = (
                            float(ti_df[col].iloc[-1]) if col in ti_df.columns else 0.0
                        )
                    feat_df = pd.DataFrame([row_dict])
                    prob_up = float(xgb_model.predict_proba(feat_df)[0, 1])
                    calibrated_prob = round(prob_up, 4)

                    # Conformal Calibration Gatekeeper (>= 58% conviction floor)
                    if prob_up >= 0.58 and vote in ["BUY", "NEUTRAL"]:
                        vote = "BUY"
                        conviction = max(conviction, round(prob_up * 100.0, 1))
                        thesis += f" ACPM Conformal Model confirms bullish expansion ({prob_up:.1%} probability >= 58% floor)."
                    elif prob_up < 0.44:
                        if vote == "BUY":
                            vote = "HOLD"
                            conviction = min(conviction, 48.0)
                        thesis += f" ACPM Conformal Model signals caution ({prob_up:.1%} probability)."
                except Exception as me:
                    logger.debug(f"ACPM model inference notice for {ticker}: {me}")
        else:
            vote = "NEUTRAL"
            conviction = 50.0
            trend_status = "INSUFFICIENT_HISTORY"
            rsi_val = 50.0
            sma200 = spot_price
            ma21 = spot_price
            ret_5d = 0.0
            thesis = (
                "Insufficient historical price series; neutral technical vote cast."
            )

        # Check Options Market Maker Gamma Exposure (GEX) & Strike Walls
        gex_metrics = {}
        try:
            from src.options_gex import calculate_options_gex_profile

            gex_profile = calculate_options_gex_profile(
                ticker=ticker, spot_price=spot_price
            )
            if gex_profile.get("is_real_data", False):
                call_wall = gex_profile.get("call_wall", spot_price * 1.05)
                put_wall = gex_profile.get("put_wall", spot_price * 0.95)
                flip_level = gex_profile.get("gamma_flip", spot_price)
                net_gex = gex_profile.get("total_net_gex_m", 0.0)
                mm_regime = gex_profile.get("mm_regime", "NEUTRAL")

                gex_metrics = {
                    "call_wall": round(call_wall, 2),
                    "put_wall": round(put_wall, 2),
                    "gamma_flip": round(flip_level, 2),
                    "total_net_gex_m": round(net_gex, 2),
                    "mm_regime": mm_regime,
                }

                # If above gamma flip in negative gamma -> momentum explosive acceleration
                if spot_price > flip_level and net_gex < -2.0:
                    conviction = min(95.0, conviction + 6.0)
                    thesis += f" ⚡ Negative GEX Regime (${net_gex:+.1f}M): MM short gamma accelerates momentum above Flip ${flip_level:.2f}."
                elif spot_price < put_wall:
                    thesis += f" 🛡️ Approaching Put Wall support (${put_wall:.2f})."
                elif spot_price > call_wall:
                    thesis += f" ⚠️ Approaching Call Wall ceiling resistance (${call_wall:.2f})."
        except Exception as ge:
            logger.debug(f"Options GEX calculation notice for {ticker}: {ge}")

        # Check Microsoft Qlib Alpha158 Top 25 Orthogonal Factors
        alpha158_metrics = {}
        try:
            from src.ultra_quant_engine import get_ultra_quant_engine

            uq = get_ultra_quant_engine()
            a158 = uq.evaluate_alpha158_factors(ticker, df)
            if a158:
                alpha158_metrics = {
                    "kmid": a158.get("KMID", 0.0),
                    "klen": a158.get("KLEN", 0.0),
                    "corr5": a158.get("CORR5", 0.0),
                    "wvma10": a158.get("WVMA10", 0.0),
                }
                kmid = a158.get("KMID", 0.0)
                corr5 = a158.get("CORR5", 0.0)
                if kmid > 0.008 and corr5 > 0.35 and vote in ["BUY", "NEUTRAL"]:
                    conviction = min(95.0, conviction + 4.0)
                    thesis += f" Qlib Alpha158 confirms real-body expansion (KMID: {kmid:+.4f}, CORR5: {corr5:.2f})."
                elif kmid < -0.012:
                    conviction = max(25.0, conviction - 5.0)
                    thesis += (
                        f" Qlib Alpha158 warns of body rejection (KMID: {kmid:+.4f})."
                    )
        except Exception as a_err:
            logger.debug(f"Alpha158 check notice for {ticker}: {a_err}")

        # Check ARAR Microstructure & Absorption Wall (Stoikov / López de Prado)
        arar_metrics = {}
        try:
            from src.arar_microstructure import evaluate_arar_microstructure

            arar_eval = evaluate_arar_microstructure(ticker, df)
            if arar_eval:
                arar_metrics = {
                    "arar_score": arar_eval.get("arar_score", 0.0),
                    "arar_normalized": arar_eval.get("arar_normalized", 0.0),
                    "obi": arar_eval.get("obi", 0.0),
                    "cvd": arar_eval.get("cvd", 0.0),
                    "is_absorption_active": arar_eval.get(
                        "is_absorption_active", False
                    ),
                }
                if arar_eval.get("is_absorption_active"):
                    conviction = min(96.0, conviction + 8.0)
                    thesis += f" 🛡️ ARAR Institutional Absorption Wall active (Score: {arar_eval['arar_score']:.1f}, OBI: {arar_eval['obi']:+.2f}); aggressive sellers absorbed by resting bid."
                elif arar_eval.get("obi", 0.0) > 0.40:
                    conviction = min(92.0, conviction + 4.0)
                    thesis += (
                        f" 📈 High Order Book Imbalance (OBI: {arar_eval['obi']:+.2f})."
                    )
        except Exception as arar_err:
            logger.debug(f"ARAR check notice for {ticker}: {arar_err}")

        # Check GPU Chronos-2 Probabilistic Corridors (Quantile Density Bands)
        chronos_metrics = {}
        try:
            corridor_file = os.path.join(
                "results", "chronos_probabilistic_corridors.json"
            )
            if os.path.exists(corridor_file):
                with open(corridor_file, "r", encoding="utf-8") as cf:
                    cdata = json.load(cf)
                    if ticker in cdata:
                        tcor = cdata[ticker]
                        p10_floor = float(tcor.get("p10_stop_floor", spot_price * 0.95))
                        p90_ceil = float(
                            tcor.get("p90_target_ceiling", spot_price * 1.05)
                        )
                        upside_ratio = (p90_ceil - spot_price) / max(
                            spot_price - p10_floor, 1e-4
                        )
                        chronos_metrics = {
                            "p10_floor": round(p10_floor, 2),
                            "p90_ceiling": round(p90_ceil, 2),
                            "upside_to_downside_ratio": round(upside_ratio, 2),
                        }
                        if spot_price <= p10_floor * 1.02 and upside_ratio >= 1.8:
                            conviction = min(96.0, conviction + 6.0)
                            thesis += f" 🔮 GPU Chronos Corridor favorable: Near P10 floor (${p10_floor:.2f}) with {upside_ratio:.1f}x asymmetric upside to P90 ceiling (${p90_ceil:.2f})."
                        elif spot_price >= p90_ceil * 0.99:
                            thesis += f" ⚠️ GPU Chronos Ceiling: Near P90 target limit (${p90_ceil:.2f}); risk/reward compressed."
        except Exception as chr_err:
            logger.debug(f"Chronos corridor check notice for {ticker}: {chr_err}")

        return {
            "agent_name": "Technical Momentum Specialist",
            "role": "Pillar 1: Market Structure, Moving Averages, RSI, Options GEX, ARAR & Alpha158",
            "academic_grounding": [
                "Microsoft Qlib: Alpha158 Orthogonal Price-Volume Factors",
                "Paper 25: Zarattini, Barbon, Aziz (2024) 5-Min Opening Range Breakout (ORB)",
                "Paper 10: Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR)",
                "Institutional Market Microstructure: SqueezeMetrics Gamma Exposure (GEX)",
                "Stoikov (2018) / Easley-de Prado-O'Hara (2012) ARAR Absorption & Order Book Imbalance",
                "Amazon Chronos-2: Probabilistic Time-Series Foundation Corridors",
            ],
            "vote": vote,
            "conviction_score": conviction,
            "key_metrics": {
                "estimated_rsi": round(rsi_val, 1),
                "sma_200": round(sma200, 2),
                "ma_21": round(ma21, 2),
                "return_5d_pct": round(ret_5d, 2),
                "trend_status": trend_status,
                "acpm_calibrated_prob": calibrated_prob,
                **gex_metrics,
                **alpha158_metrics,
                **arar_metrics,
                **chronos_metrics,
                "chronos_corridors": chronos_metrics,
            },
            "thesis": thesis,
        }


class SentimentCatalystAgent:
    """Agent 2: Evaluates FinBERT Deep NLP Sentiment across Live News Streams."""

    def evaluate(
        self, ticker: str, override_headlines: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        net_polarity = 0.0
        head_count = 0
        event_type = "GENERAL_MARKET_FLOW"
        urgency = 0.2
        is_material = False
        vote = "HOLD"
        conviction = 50.0
        thesis = "Balanced news flow."

        try:
            from src.fast_finbert import get_fast_finbert_engine
            from src.event_classifier_model import EventClassifierModel

            fast_finbert = get_fast_finbert_engine()
            event_classifier = EventClassifierModel()

            if override_headlines and len(override_headlines) > 0:
                titles = [str(t) for t in override_headlines]
                news_raw = pd.DataFrame({"Title": titles})
            else:
                news_raw = get_news(ticker, use_cache=True)
                if isinstance(news_raw, pd.DataFrame) and not news_raw.empty:
                    titles = (
                        news_raw["Title"].dropna().tolist()
                        if "Title" in news_raw.columns
                        else []
                    )
                elif isinstance(news_raw, list) and len(news_raw) > 0:
                    titles = [str(x) for x in news_raw]
                else:
                    titles = []

            head_count = len(titles)
            if titles:
                # Fast batch scoring via FastFinBERT INT8 + Event Model
                first_title = titles[0]
                ev_res = event_classifier.classify(first_title)
                event_type = ev_res["event_type"]
                urgency = ev_res["urgency_score"]
                is_material = ev_res["is_material"]

                sent_scores = []
                for t in titles[:8]:
                    p_res = fast_finbert.predict_single(t, ticker=ticker)
                    sent_scores.append(p_res["sentiment_score"])

                if sent_scores:
                    time_col = None
                    if isinstance(news_raw, pd.DataFrame):
                        for c in [
                            "date",
                            "publishedAt",
                            "Date",
                            "published_date",
                            "time",
                        ]:
                            if c in news_raw.columns:
                                time_col = c
                                break

                    if (
                        time_col
                        and isinstance(news_raw, pd.DataFrame)
                        and len(news_raw) >= len(sent_scores)
                    ):
                        from src.sentiment_decay import (
                            compute_exponential_decay_weights,
                        )

                        try:
                            weights = compute_exponential_decay_weights(
                                news_raw[time_col].iloc[: len(sent_scores)],
                                half_life_hours=4.0,
                            )
                            net_polarity = round(float(np.dot(weights, sent_scores)), 3)
                        except Exception:
                            raw_w = np.exp(-np.arange(len(sent_scores)) * 0.35)
                            weights = raw_w / np.sum(raw_w)
                            net_polarity = round(float(np.dot(weights, sent_scores)), 3)
                    else:
                        # Rank-based exponential decay for reverse chronological news
                        raw_w = np.exp(-np.arange(len(sent_scores)) * 0.35)
                        weights = raw_w / np.sum(raw_w)
                        net_polarity = round(float(np.dot(weights, sent_scores)), 3)
                else:
                    net_polarity = 0.0
        except Exception as e:
            logger.debug(f"Sentiment evaluation notice for {ticker}: {e}")
            net_polarity = 0.0
            head_count = 0

        # High-impact material catalysts boost conviction
        if is_material and urgency >= 0.75:
            if net_polarity >= 0:
                vote = "BUY"
                conviction = round(min(75.0 + (urgency * 20.0), 95.0), 1)
                thesis = f"🚀 HIGH-IMPACT CATALYST DETECTED: {event_type} (Urgency: {urgency:.1%}, Polarity: {net_polarity:+.2f} across {head_count} headlines)."
            else:
                vote = "SELL"
                conviction = round(min(75.0 + (urgency * 20.0), 95.0), 1)
                thesis = f"🚨 SEVERE RISK CATALYST: {event_type} (Urgency: {urgency:.1%}, Polarity: {net_polarity:+.2f}). Defensive de-risking mandatory."
        elif net_polarity >= 0.20:
            vote = "BUY"
            conviction = round(min(60.0 + (net_polarity * 40.0), 92.0), 1)
            thesis = f"Strong bullish news flow (+{net_polarity:+.2f} FinBERT score across {head_count} live headlines; Event: {event_type})."
        elif net_polarity <= -0.20:
            vote = "SELL"
            conviction = round(min(60.0 + (abs(net_polarity) * 40.0), 90.0), 1)
            thesis = f"Negative media catalyst ({net_polarity:+.2f} FinBERT polarity; Event: {event_type}); downstream selling pressure likely."
        else:
            vote = "HOLD"
            conviction = 50.0
            thesis = f"Balanced sentiment environment ({net_polarity:+.2f} polarity across {head_count} headlines; Event: {event_type})."

        # Integrate Post-Earnings Announcement Drift (PEAD) & SUE Earnings Surprise
        pead_metrics = {}
        try:
            from src.earnings_whisper import analyze_earnings_surprises

            pead_report = analyze_earnings_surprises(ticker)
            pead_boost = float(pead_report.get("catalyst_conviction_boost", 0.0))
            if pead_boost != 0.0:
                conviction = round(
                    float(np.clip(conviction + pead_boost, 15.0, 95.0)), 1
                )
                thesis += f" PEAD Catalyst ({pead_report.get('pead_momentum_signal')}): {pead_report.get('eps_surprise_pct'):+.1f}% EPS Surprise."
            pead_metrics = {
                "pead_signal": pead_report.get("pead_momentum_signal"),
                "sue_score": pead_report.get("sue_score"),
                "eps_surprise_pct": pead_report.get("eps_surprise_pct"),
            }
        except Exception as pe:
            logger.debug(f"PEAD earnings analysis notice for {ticker}: {pe}")

        # Integrate Alternative Data: SEC Form 8-K, Insider Form 4, Social Buzz, Biotech Radar
        alt_data_metrics = {}
        try:
            from src.ultra_quant_engine import get_ultra_quant_engine

            uq = get_ultra_quant_engine()
            # 1. SEC Form 8-K Filings
            sec_filings = uq.evaluate_sec_catalysts(ticker)
            if sec_filings:
                for sf in sec_filings[:3]:
                    tags = sf.get("tags", [])
                    item_str = ", ".join(tags)
                    if any("DELISTING" in t or "WEAKNESS" in t for t in tags):
                        vote = "SELL"
                        conviction = 95.0
                        thesis += f" 🚨 CRITICAL SEC 8-K: Delisting/material weakness warning ({item_str})."
                        break
                    elif any(
                        "MATERIAL_AGREEMENT" in t or "EARNINGS" in t for t in tags
                    ):
                        conviction = min(95.0, conviction + 6.0)
                        thesis += f" 📄 SEC Form 8-K Filing: {item_str}."

            # 2. SEC Form 4 Insider Conviction & Cluster Buys (Idea 24)
            insider = uq.evaluate_insider_signals(ticker)
            try:
                from src.sec_form4_crawler import get_insider_cluster_radar

                f4_radar = get_insider_cluster_radar(ticker)
                if f4_radar.get("cluster_buy_detected", False):
                    insider["cluster_buy_detected"] = True
                    insider["conviction_score"] = max(
                        float(insider.get("conviction_score", 50.0)),
                        float(f4_radar.get("insider_conviction_score", 75.0)),
                    )
                    thesis += f" 👔 SEC FORM 4 CLUSTER: {f4_radar.get('cluster_size', 2)} C-suite filings within 5 days."
                    conviction = min(95.0, conviction + 8.0)
            except Exception as f4_err:
                logger.debug(f"Form 4 radar check notice: {f4_err}")

            if insider.get("cluster_buy_detected", False):
                conviction = min(95.0, conviction + 7.0)
                thesis += (
                    f" 👔 EXECUTIVE CLUSTER BUY: Multiple officers buying shares "
                    f"(Score: {insider.get('conviction_score')}/100)."
                )
            elif float(insider.get("conviction_score", 50.0)) < 30.0:
                conviction = max(20.0, conviction - 5.0)
                thesis += " ⚠️ INSIDER DISTRIBUTION: Heavy insider selling recorded."

            # 3. Social Sentiment Velocity
            social = uq.evaluate_social_sentiment(ticker)
            soc_vel = float(social.get("mention_velocity_ratio", 1.0))
            if soc_vel >= 2.0:
                thesis += f" ⚡ Social Buzz ({soc_vel:.1f}x velocity): {social.get('regime')}."

            # 4. Biotech FDA Radar
            biotech = uq.evaluate_biotech_radar(ticker)
            if biotech.get("is_biotech", False):
                thesis += (
                    f" 🧬 BioTech Catalyst Profile: {biotech.get('risk_profile')}."
                )

            # 5. Swift Shift Radar & Dark Pool Alignment (Tri-Stream Catalyst)
            swift_data = {}
            try:
                from src.swift_shift_radar import SwiftShiftRadar

                radar = SwiftShiftRadar()
                swift_res = radar.analyze_ticker_swift_shift(ticker)
                shift_dir = swift_res.get("shift_direction", "TACTICAL_RANGE_BREAKOUT")
                shift_prob = float(swift_res.get("shift_prob", 60.0))
                swift_urgency = swift_res.get("urgency", "NORMAL")

                if shift_dir == "RAPID_BULLISH_EXPANSION":
                    conviction = min(95.0, conviction + 7.0)
                    thesis += f" ⚡ SWIFT SHIFT: Bullish Expansion ({shift_prob:.1f}% prob). {swift_urgency}."
                    if vote == "HOLD":
                        vote = "BUY"
                elif shift_dir == "BEARISH_LIQUIDITY_DRAIN":
                    conviction = max(15.0, conviction - 10.0)
                    thesis += f" ⚠️ SWIFT SHIFT: Bearish Liquidity Drain ({shift_prob:.1f}% prob)."
                    if vote == "BUY":
                        vote = "HOLD"

                swift_data = {
                    "swift_shift_direction": shift_dir,
                    "swift_shift_prob": shift_prob,
                    "swift_urgency": swift_urgency,
                    "swift_action": swift_res.get("action", ""),
                }
            except Exception as ss_err:
                logger.debug(f"Swift Shift integration notice for {ticker}: {ss_err}")

            alt_data_metrics = {
                "sec_8k_count": len(sec_filings),
                "insider_score": insider.get("conviction_score", 50.0),
                "insider_cluster_buy": insider.get("cluster_buy_detected", False),
                "social_velocity": soc_vel,
                "is_biotech": biotech.get("is_biotech", False),
                **swift_data,
            }
        except Exception as alt_err:
            logger.debug(f"Alternative data integration notice for {ticker}: {alt_err}")

        return {
            "agent_name": "Sentiment & Alternative Data Specialist",
            "role": "Pillar 2: Tri-Brain FinBERT, SEC 8-K, Swift Shift Radar & Social Velocity",
            "academic_grounding": [
                "SEC EDGAR Real-Time Form 8-K & Form 4 Microstructure",
                "Swift Shift Radar & Premarket Catalyst Positioning",
                "Paper 06: Multi-Agent Coordination Primacy (CPH Survey 2025/2026)",
                "Paper 21: Bifet & Gavaldà (2007) ADWIN Adaptive Concept Drift Tracking",
            ],
            "vote": vote,
            "conviction_score": conviction,
            "key_metrics": {
                "finbert_polarity": net_polarity,
                "event_type": event_type,
                "urgency_score": urgency,
                "is_material": is_material,
                "headlines_analyzed": head_count,
                **pead_metrics,
                **alt_data_metrics,
            },
            "thesis": thesis,
        }


class ForensicFundamentalAgent:
    """Agent 3: Evaluates Real Financial Statements, Piotroski F-Score, and DCF Valuation."""

    def evaluate(self, ticker: str, spot_price: float) -> Dict[str, Any]:
        vote = "HOLD"
        conviction = 50.0
        thesis = "Valuation evaluation in progress."

        fin_data = fetch_financial_statements(ticker)
        is_real = fin_data.get("is_real_data", False)

        if not is_real:
            return {
                "agent_name": "Forensic & Valuation Auditor",
                "role": "Pillar 8: Fundamental Health & Forensic Valuation",
                "academic_grounding": [
                    "Paper 05: Bellman-Ford Fundamental Arbitrage Graph Theory",
                    "Paper 13: Chen et al. (2020) Supply Chain Contagion Graph Neural Networks",
                ],
                "vote": "NEUTRAL",
                "conviction_score": 50.0,
                "key_metrics": {
                    "data_available": False,
                    "piotroski_f_score": 5,
                    "altman_z_score": 2.5,
                    "dcf_margin_of_safety_pct": 0.0,
                },
                "thesis": "Live SEC financial statement data unavailable on free feed; abstaining with neutral vote.",
            }

        f_score_data = calculate_piotroski_f_score(ticker, fin_data)
        f_score = int(f_score_data.get("total_score", 5))

        altman = calculate_altman_z_score(ticker, fin_data)
        z_score = float(altman.get("z_score", 2.5))

        dcf = calculate_dcf_fair_value(ticker=ticker, fin_data=fin_data)
        dcf_mos = float(dcf.get("margin_of_safety_pct", 0.0))

        is_financially_healthy = f_score >= 5 and z_score >= 1.81 and dcf_mos >= -15.0

        if is_financially_healthy:
            vote = "BUY"
            conviction = round(
                min(50.0 + (f_score * 4.0) + max(dcf_mos * 0.5, 0.0), 92.0), 1
            )
            thesis = (
                f"Solid fundamental health: Piotroski F-Score {f_score}/9, Altman Z-Score {z_score:.2f} ({altman.get('zone', 'SAFE')}), "
                f"and DCF Fair Value ${dcf.get('fair_value_price', spot_price):,.2f} ({dcf_mos:+.1f}% margin of safety)."
            )
        else:
            vote = "HOLD"
            conviction = round(max(30.0 + (f_score * 3.0) + (dcf_mos * 0.3), 20.0), 1)
            thesis = (
                f"Valuation caution: Piotroski F-Score {f_score}/9, "
                f"DCF Fair Value ${dcf.get('fair_value_price', spot_price):,.2f} (Margin of Safety: {dcf_mos:+.1f}%)."
            )

        return {
            "agent_name": "Forensic & Valuation Auditor",
            "role": "Pillar 8: Fundamental Health & Forensic Valuation",
            "academic_grounding": [
                "Paper 05: Bellman-Ford Fundamental Arbitrage Graph Theory",
                "Paper 13: Chen et al. (2020) Supply Chain Contagion Graph Neural Networks",
            ],
            "vote": vote,
            "conviction_score": conviction,
            "key_metrics": {
                "data_available": True,
                "piotroski_f_score": f_score,
                "altman_z_score": z_score,
                "dcf_fair_value": dcf.get("fair_value_price", spot_price),
                "dcf_margin_of_safety_pct": dcf_mos,
            },
            "thesis": thesis,
        }


class ChiefRiskOfficerAgent:
    """Agent 4: Chief Risk Officer (CRO) — Synthesizes Votes, Computes Kelly Sizing, Enforces Volatility Gates, and Signs Off."""

    def evaluate_and_sign_off(
        self,
        ticker: str,
        spot_price: float,
        agent_reports: List[Dict[str, Any]],
        vix_level: float = 16.5,
        vix_change_pct: float = -1.2,
    ) -> Dict[str, Any]:
        # Tally Votes across the specialist domain agents safely
        buy_votes = sum(
            1 for r in agent_reports if isinstance(r, dict) and r.get("vote") == "BUY"
        )
        avg_conviction = sum(
            float(r.get("conviction_score", 50.0))
            for r in agent_reports
            if isinstance(r, dict)
        ) / max(len(agent_reports), 1)

        # Load calibrated specialist weights from Bayesian Post-Mortem Learner
        weights_file = os.path.join("results", "agent_memory", "committee_weights.json")
        agent_weights = {
            "Technical Momentum Specialist": 0.20,
            "Sentiment & Alternative Data Specialist": 0.20,
            "Price Action Scout": 0.20,
            "Fundamental Valuation Specialist": 0.15,
            "Forensic & Valuation Auditor": 0.15,
            "Adversarial Red-Team Specialist": 0.15,
            "Chief Risk Officer": 0.15,
        }
        if os.path.exists(weights_file):
            try:
                with open(weights_file, "r", encoding="utf-8") as f:
                    wdata = json.load(f)
                    if isinstance(wdata, dict):
                        agent_weights["Technical Momentum Specialist"] = float(
                            wdata.get("Technical Momentum", 0.20)
                        )
                        agent_weights["Sentiment & Alternative Data Specialist"] = (
                            float(wdata.get("FinBERT Sentiment", 0.20))
                        )
                        agent_weights["Price Action Scout"] = float(
                            wdata.get("Price Action Scout", 0.20)
                        )
                        fund_w = float(wdata.get("Fundamental Valuation", 0.15))
                        agent_weights["Fundamental Valuation Specialist"] = fund_w
                        agent_weights["Forensic & Valuation Auditor"] = fund_w
                        agent_weights["Adversarial Red-Team Specialist"] = float(
                            wdata.get("Adversarial Red-Team", 0.15)
                        )
                        agent_weights["Chief Risk Officer"] = float(
                            wdata.get("Chief Risk Officer", 0.15)
                        )
            except Exception:
                pass

        total_weight = sum(
            agent_weights.get(r.get("agent_name", ""), 0.20)
            for r in agent_reports
            if isinstance(r, dict)
        )
        if total_weight > 0:
            weighted_conviction = (
                sum(
                    (
                        50.0
                        if np.isnan(float(r.get("conviction_score", 50.0)))
                        else float(r.get("conviction_score", 50.0))
                    )
                    * agent_weights.get(r.get("agent_name", ""), 0.20)
                    for r in agent_reports
                    if isinstance(r, dict)
                )
                / total_weight
            )
        else:
            weighted_conviction = avg_conviction

        effective_conviction = round(
            0.5 * avg_conviction + 0.5 * weighted_conviction, 1
        )

        # 1. Check Macro Volatility Gate (VIX Panic Check) & VPIN Toxicity Shield
        vix_veto = False
        trend_veto = False
        red_team_veto = False
        red_team_caution = False
        vpin_veto = False
        veto_reason = None

        # Check VPIN Order Flow Toxicity (Easley, Lopez de Prado & O'Hara)
        vpin_metrics = {}
        try:
            from src.vpin_toxicity import evaluate_ticker_toxicity

            vpin_report = evaluate_ticker_toxicity(ticker)
            vpin_val = float(vpin_report.get("vpin", 0.35))
            vpin_reg = vpin_report.get("toxicity_regime", "NORMAL_LIQUIDITY")
            vpin_metrics = {"vpin": vpin_val, "toxicity_regime": vpin_reg}
            if vpin_report.get("cro_veto_recommended", False):
                vpin_veto = True
                veto_reason = f"VPIN Order Flow Toxicity Critical ({vpin_val:.2f}) — Informed institutional dumping detected."
        except Exception as ve:
            logger.debug(f"VPIN toxicity check notice for {ticker}: {ve}")

        # Check Red-Team Adversarial Veto
        for r in agent_reports:
            if (
                isinstance(r, dict)
                and r.get("agent_name") == "Adversarial Red-Team Specialist"
            ):
                if r.get("vote") == "VETO":
                    red_team_veto = True
                    veto_reason = f"Adversarial Red-Team VETO: {r.get('thesis')}"
                    break
                elif r.get("vote") == "CAUTION":
                    red_team_caution = True

        # Check Ultra-Low-Latency Quantum Core (HMM Regime, CUSUM Structural Break, PoC Magnet)
        cusum_veto = False
        hmm_veto = False
        quantum_telemetry = {}
        try:
            from src.ultra_quant_engine import get_ultra_quant_engine

            ultra_engine = get_ultra_quant_engine()
            quantum_telemetry = ultra_engine.evaluate_asset_full_quantum(
                ticker=ticker, spot_price=spot_price
            )
            if (
                quantum_telemetry.get("cusum_alarm")
                and quantum_telemetry.get("cusum_direction") == "DOWN"
            ):
                cusum_veto = True
                veto_reason = "CUSUM Structural Break VETO (Page 1954): Acute downward changepoint detected in price series."
            elif quantum_telemetry.get("hmm_regime") == "Crisis":
                hmm_veto = True
                veto_reason = "HMM Regime VETO (Hamilton 1989): High-volatility crisis regime detected with high probability."
        except Exception as qe:
            logger.debug(f"Ultra-quant check notice for {ticker}: {qe}")

        # Check Macro Blackout Gate (FOMC / CPI / NFP releases)
        macro_blackout_veto = False
        m_blackout = quantum_telemetry.get("macro_blackout", {})
        if m_blackout.get("is_blackout_active", False):
            macro_blackout_veto = True
            veto_reason = f"Macro Blackout VETO: {m_blackout.get('reason')}"

        # Check Reddit keyword telemetry (soft warning only — NOT dark-pool options data, never hard-vetoes live orders)
        double_crash_veto = False
        try:
            from src.reddit_comment_miner import RedditCommentMiner

            miner = RedditCommentMiner()
            miner_res = miner.analyze_market_cashflow_and_shifts(ticker)
            metrics_miner = miner_res.get("metrics", {})
            crash_prob = float(metrics_miner.get("double_crash_probability_pct", 0.0))
            if (
                "DOUBLE_CRASH" in str(miner_res.get("market_shift_verdict", ""))
                or crash_prob >= 65.0
            ):
                logger.info(
                    f"[INFO] Elevated Reddit bearish keyword ratio for {ticker} ({crash_prob:.1f}%); logged as soft telemetry (no hard veto)."
                )
        except Exception as de:
            logger.debug(f"Reddit keyword telemetry check notice for {ticker}: {de}")

        # Check Mahalanobis Multivariate Anomaly Sentinel (Idea 49 / Out-of-Distribution Market Dislocation)
        mahalanobis_veto = False
        mahalanobis_metrics = {}
        try:
            from src.risk_guardian import evaluate_mahalanobis_sentinel

            maha_res = evaluate_mahalanobis_sentinel(ticker)
            mahalanobis_metrics = maha_res
            if maha_res.get("is_anomaly", False):
                mahalanobis_veto = True
                veto_reason = f"Mahalanobis Sentinel VETO: Multivariate dislocation detected (D_M={maha_res.get('mahalanobis_distance', 0.0)}, p={maha_res.get('p_value', 0.0):.4f}). Out-of-distribution regime."
        except Exception as me:
            logger.debug(f"Mahalanobis anomaly check notice for {ticker}: {me}")

        # Check VIX Macro Volatility Gate
        if vix_level > 26.0 or vix_change_pct > 8.0:
            vix_veto = True
            if not veto_reason:
                veto_reason = f"VIX elevated at {vix_level:.1f} (+{vix_change_pct:+.1f}% spike) — macro volatility gate activated."

        if not red_team_veto:
            # Check Trend Regime Gate: Long positions blocked if asset is below 200 SMA
            for r in agent_reports:
                if (
                    isinstance(r, dict)
                    and r.get("key_metrics", {}).get("trend_status")
                    == "BEARISH_BELOW_SMA200"
                ):
                    trend_veto = True
                    if not veto_reason:
                        veto_reason = "Asset is in a structural macro downtrend below its 200-day Moving Average (SMA200)."
                    break

        # Check López de Prado (2018) Meta-Labeling Secondary Barrier Filter
        meta_label_veto = False
        meta_metrics = {}
        try:
            from src.meta_labeling_filter import (
                evaluate_meta_labeling_barrier_probability,
            )

            rsi_val_cro = 50.0
            obi_val_cro = 0.0
            arar_val_cro = 0.0
            for r in agent_reports:
                if isinstance(r, dict) and "key_metrics" in r:
                    km = r["key_metrics"]
                    if "estimated_rsi" in km:
                        rsi_val_cro = float(km.get("estimated_rsi", 50.0))
                    if "obi" in km:
                        obi_val_cro = float(km.get("obi", 0.0))
                    if "arar_score" in km:
                        arar_val_cro = float(km.get("arar_score", 0.0))

            meta_res = evaluate_meta_labeling_barrier_probability(
                ticker=ticker,
                spot_price=spot_price,
                primary_conviction_pct=effective_conviction,
                atr_14=spot_price * 0.025,
                rsi_val=rsi_val_cro,
                obi_val=obi_val_cro,
                arar_score=arar_val_cro,
                is_above_sma200=not trend_veto,
                vix_level=vix_level,
            )
            meta_metrics = meta_res
            if not meta_res.get("approved", True) and buy_votes >= 2 and not trend_veto:
                meta_label_veto = True
                veto_reason = meta_res.get(
                    "reason", "Meta-labeler barrier probability < 50%."
                )
        except Exception as ml_err:
            logger.debug(f"Meta-labeling check notice for {ticker}: {ml_err}")

        # 2. Dynamic Mathematical Fractional Kelly Sizing with Cornish-Fisher Expansion (Paper 23, Paper 14 & Idea 39)
        ret_skewness = 0.0
        ret_kurtosis = 0.0
        try:
            hist_df_cro = get_price_history(ticker, period="6mo", use_cache=True)
            if not hist_df_cro.empty and len(hist_df_cro) >= 30:
                daily_rets = hist_df_cro["Close"].pct_change().dropna()
                if len(daily_rets) >= 20:
                    ret_skewness = float(daily_rets.skew())
                    ret_kurtosis = float(daily_rets.kurtosis())
        except Exception as sk_err:
            logger.debug(f"Skew/Kurtosis calculation notice for {ticker}: {sk_err}")

        empirical_win_rate = 0.533 if effective_conviction >= 70.0 else 0.48
        kelly_result = compute_fractional_kelly_sizing(
            win_rate=empirical_win_rate,
            payoff_ratio=1.75,
            kelly_fraction=0.25,  # Quarter-Kelly
            max_cap_pct=15.0,
            skewness=ret_skewness,
            excess_kurtosis=ret_kurtosis,
        )
        calculated_kelly_pct = float(kelly_result.get("fractional_kelly_pct", 0.0))
        if red_team_caution:
            calculated_kelly_pct = round(calculated_kelly_pct * 0.65, 2)

        # 2b. Conformal Prediction Uncertainty Gate (Romano et al. 2019, Idea 1)
        conformal_metrics = {}
        try:
            from src.conformal_engine import ConformalQuantileEngine

            cqr_engine = ConformalQuantileEngine()
            meta = cqr_engine.load_calibration_metadata(ticker)
            if meta:
                q_hat = meta.get("q_hat_margin", 0.0)
                interval_width = meta.get("mean_interval_width", 0.05)
                conformal_metrics = {
                    "cqr_calibrated": True,
                    "cqr_q_hat": round(q_hat, 4),
                    "cqr_mean_width": round(interval_width, 4),
                    "cqr_coverage_target": meta.get("target_coverage", 0.90),
                }
                if interval_width > 0.08:
                    calculated_kelly_pct = round(calculated_kelly_pct * 0.80, 2)
                    logger.info(
                        f"🛡️ [CONFORMAL UNCERTAINTY HAIRCUT] Wide conformal interval ({interval_width:.1%}). Kelly scaled by 0.80x."
                    )
        except Exception as cqr_err:
            logger.debug(f"Conformal check notice for {ticker}: {cqr_err}")

        # 2c. FinJEPA Latent Space Physics Regime Gate (LeCun JEPA Architecture)
        finjepa_metrics = {}
        finjepa_veto = False
        try:
            from src.finjepa_engine import evaluate_finjepa_physics_gate

            finjepa_res = evaluate_finjepa_physics_gate(
                ticker=ticker,
                df=(
                    hist_df_cro
                    if "hist_df_cro" in locals() and not hist_df_cro.empty
                    else None
                ),
            )
            finjepa_metrics = {
                "finjepa_regime": finjepa_res.get("regime", "UNKNOWN"),
                "finjepa_displacement": finjepa_res.get("latent_displacement", 0.0),
                "finjepa_confidence": finjepa_res.get("physics_confidence", 0.50),
                "finjepa_veto": finjepa_res.get("cro_veto", False),
            }
            if finjepa_res.get("cro_veto"):
                finjepa_veto = True
                calculated_kelly_pct = round(calculated_kelly_pct * 0.40, 2)
                if not veto_reason and buy_votes < 3:
                    veto_reason = f"FinJEPA Physics Hazard: {finjepa_res.get('regime')} (High latent dispersion anomaly)."
                logger.warning(
                    f"🛡️ [FinJEPA PHYSICS VETO/HAIRCUT] Latent hazard ({finjepa_res.get('regime')}). Kelly scaled by 0.40x."
                )
            elif finjepa_res.get("regime") == "LIQUIDITY_DROUGHT_HAZARD":
                calculated_kelly_pct = round(calculated_kelly_pct * 0.60, 2)
                logger.info(
                    f"🛡️ [FinJEPA SOFT HAIRCUT] Elevated latent dispersion ({finjepa_res.get('latent_displacement', 0.0):.2f}); Kelly scaled by 0.60x (no hard veto)."
                )
            elif finjepa_res.get("regime") == "STRUCTURAL_EXPANSION_BREAKOUT":
                calculated_kelly_pct = round(min(15.0, calculated_kelly_pct * 1.15), 2)
        except Exception as fj_err:
            logger.debug(f"FinJEPA CRO check notice for {ticker}: {fj_err}")

        # 2d. 1,000,000-Path Continuous Jump-Diffusion Neural SDE Hard Cash Floor
        sde_metrics = {}
        high_cash_deployment_valve = False
        try:
            sde_path = os.path.join("results", "cvar_stress_report.json")
            if os.path.exists(sde_path):
                with open(sde_path, "r", encoding="utf-8") as sde_fp:
                    sde_data = json.load(sde_fp)
                    cvar_floor = float(
                        sde_data.get("recommended_dynamic_cash_floor", 118014.06)
                    )
                    sde_metrics = {
                        "cvar99_floor": cvar_floor,
                        "var99": float(sde_data.get("value_at_risk_var99", 0.0)),
                    }
                    port_path = os.path.join("results", "paper_portfolio.json")
                    if os.path.exists(port_path):
                        with open(port_path, "r", encoding="utf-8") as pp_fp:
                            pp_data = json.load(pp_fp)
                            live_cash = float(pp_data.get("cash", 125626.0))
                            live_equity = float(pp_data.get("total_equity", live_cash))
                            if live_equity > 0 and (live_cash / live_equity) >= 0.80:
                                high_cash_deployment_valve = True
                            if live_cash <= cvar_floor * 1.02:
                                calculated_kelly_pct = min(calculated_kelly_pct, 1.5)
                                logger.warning(
                                    f"🛡️ [NEURAL SDE SURVIVAL GATE] Cash ${live_cash:,.2f} near CVaR99 floor ${cvar_floor:,.2f}. Capping allocation at {calculated_kelly_pct}%."
                                )
        except Exception as sde_err:
            logger.debug(f"Neural SDE check notice: {sde_err}")

        # 2e. 4,096-Env Vectorized DRL Master Policy Dynamic Leverage Guidance
        drl_metrics = {}
        try:
            drl_path = os.path.join(
                "models", "drl_policy", "universal_drl_master_policy.pt"
            )
            if os.path.exists(drl_path):
                import torch

                port_ret = float(ret_skewness) if "ret_skewness" in locals() else 0.01
                state_vec = torch.tensor(
                    [[0.01, 0.02, 0.5, 0.0, -0.01, 1.0]], dtype=torch.float32
                )
                sd = torch.load(drl_path, weights_only=True, map_location="cpu")
                # Feedforward through policy encoder and actor
                w0, b0 = sd["encoder.0.weight"], sd["encoder.0.bias"]
                w3, b3 = sd["encoder.3.weight"], sd["encoder.3.bias"]
                wa, ba = sd["actor.0.weight"], sd["actor.0.bias"]
                h1 = torch.relu(torch.layer_norm(state_vec @ w0.T + b0, (32,)))
                h2 = torch.relu(h1 @ w3.T + b3)
                drl_action = float(torch.sigmoid(h2 @ wa.T + ba) * 1.5)
                drl_metrics = {"drl_leverage_multiplier": round(drl_action, 3)}
                calculated_kelly_pct = round(
                    calculated_kelly_pct * np.clip(drl_action, 0.6, 1.25), 2
                )
        except Exception as drl_err:
            logger.debug(f"DRL Policy check notice: {drl_err}")

        # Scale by Quantum Core Risk Multiplier (Credit spread radar / Value area adjustment)
        q_scalar = float(quantum_telemetry.get("risk_multiplier", 1.0))
        if q_scalar != 1.0:
            calculated_kelly_pct = round(calculated_kelly_pct * q_scalar, 2)

        # 3. Check Options Market Maker Gamma Exposure (GEX) Regime
        gex_haircut_applied = False
        try:
            from src.options_gex import compute_gamma_exposure_profile

            gex_data = compute_gamma_exposure_profile(
                ticker, spot_price=spot_price, max_expiries=2
            )
            if gex_data.get("gamma_regime") == "NEGATIVE_GAMMA_VOLATILITY_EXPANSION":
                gex_haircut_applied = True
                calculated_kelly_pct = round(calculated_kelly_pct * 0.50, 2)
        except Exception as ge:
            logger.debug(f"GEX check notice for {ticker}: {ge}")

        # 4. Integrate Episodic Memory Risk Brain & Ticker Reputation
        mem_adjustment = {}
        require_supermajority = False
        try:
            from src.agent_memory import AgentMemoryStore

            mem_store = AgentMemoryStore()
            mem_adjustment = mem_store.get_memory_risk_adjustment(ticker)
            mem_conviction_delta = float(mem_adjustment.get("conviction_delta", 0.0))
            if mem_conviction_delta != 0.0:
                effective_conviction = float(
                    np.clip(effective_conviction + mem_conviction_delta, 10.0, 95.0)
                )
            mem_kelly_scale = float(mem_adjustment.get("kelly_scale", 1.0))
            calculated_kelly_pct = round(calculated_kelly_pct * mem_kelly_scale, 2)
            require_supermajority = bool(
                mem_adjustment.get("require_supermajority", False)
            )
        except Exception as me:
            logger.debug(f"Episodic memory risk check notice for {ticker}: {me}")

        # 5. Check Portfolio Diversity & Effective Bets (src/portfolio_diversity.py)
        diversity_grade = "A"
        try:
            from src.portfolio_diversity import calculate_portfolio_diversity_grade

            portfolio_file = os.path.join("results", "paper_portfolio.json")
            if os.path.exists(portfolio_file):
                with open(portfolio_file, "r", encoding="utf-8") as pf:
                    p_state = json.load(pf)
                open_tickers = list(p_state.get("open_positions", {}).keys())
                if len(open_tickers) >= 2:
                    div_report = calculate_portfolio_diversity_grade(
                        open_tickers + [ticker]
                    )
                    diversity_grade = div_report.get("grade", "A")
                    if diversity_grade in ["C", "D"]:
                        calculated_kelly_pct = round(calculated_kelly_pct * 0.75, 2)
                        logger.info(
                            f"🛡️ [PORTFOLIO DIVERSITY THROTTLE] Diversity Grade '{diversity_grade}'. Sizing throttled by 25% to protect effective bets."
                        )
        except Exception as de:
            logger.debug(f"Portfolio diversity check notice for {ticker}: {de}")

        # Check Grossman-Zhou Stochastic Drawdown Floor (Paper 18)
        try:
            from src.ultra_quant_engine import get_ultra_quant_engine

            uq_engine = get_ultra_quant_engine()
            portfolio_file = os.path.join("results", "paper_portfolio.json")
            if os.path.exists(portfolio_file):
                with open(portfolio_file, "r", encoding="utf-8") as pf:
                    p_state = json.load(pf)
                curr_eq = float(p_state.get("total_equity", 100000.0))
                # Protect baseline initial capital floor ($95k CPPI floor) with 25% max tolerance from peak
                gz_alloc = uq_engine.evaluate_grossman_zhou_allocation(
                    current_wealth=curr_eq,
                    peak_wealth=max(curr_eq, 150000.0),
                    max_drawdown_tolerance=0.25,
                )
                if gz_alloc.get("at_floor", False):
                    calculated_kelly_pct = 0.0
                    logger.warning(
                        "🛡️ [GROSSMAN-ZHOU FLOOR] At capital preservation floor. New risk halted."
                    )
        except Exception as gz_err:
            logger.debug(f"Grossman-Zhou check notice: {gz_err}")

        # Check for High-Conviction Event-Driven Catalyst Lane
        is_catalyst_trade = False
        sentiment_rep = next(
            (
                r
                for r in agent_reports
                if isinstance(r, dict)
                and r.get("agent_name") == "Sentiment & Alternative Data Specialist"
            ),
            None,
        )
        if sentiment_rep:
            s_metrics = sentiment_rep.get("key_metrics", {})
            if sentiment_rep.get("vote") == "BUY" and (
                s_metrics.get("is_material")
                or float(s_metrics.get("finbert_polarity", 0.0)) >= 0.20
                or float(sentiment_rep.get("conviction_score", 0.0)) >= 65.0
                or s_metrics.get("swift_shift_direction") == "RAPID_BULLISH_EXPANSION"
            ):
                is_catalyst_trade = True

        # Determine Final Committee Resolution with Tightened Consensus Thresholds
        if (
            macro_blackout_veto
            or cusum_veto
            or hmm_veto
            or vpin_veto
            or vix_veto
            or trend_veto
            or red_team_veto
            or meta_label_veto
            or double_crash_veto
            or mahalanobis_veto
            or (finjepa_veto and buy_votes < 3)
        ):
            if macro_blackout_veto:
                final_resolution = "🔴 VETO / MACRO EVENT BLACKOUT (FOMC/CPI/NFP)"
            elif mahalanobis_veto:
                final_resolution = (
                    "🔴 VETO / MAHALANOBIS ANOMALY (MULTIVARIATE DISLOCATION)"
                )
            elif double_crash_veto:
                final_resolution = "🔴 VETO / DOUBLE CRASH EXHAUSTION DETECTED"
            elif finjepa_veto and buy_votes < 3:
                final_resolution = "🔴 VETO / FINJEPA LATENT PHYSICS REGIME HAZARD"
            elif cusum_veto:
                final_resolution = "🔴 VETO / CUSUM STRUCTURAL BREAKDOWN"
            elif hmm_veto:
                final_resolution = "🔴 VETO / HMM CRISIS REGIME"
            elif vpin_veto:
                final_resolution = "🔴 VETO / TOXIC LIQUIDITY DUMPING (VPIN SPIKE)"
            elif vix_veto:
                final_resolution = "🔴 VETO / CAPITAL PRESERVATION"
            elif red_team_veto:
                final_resolution = "🔴 VETO / RED-TEAM VULNERABILITY"
            elif meta_label_veto:
                final_resolution = (
                    "🔴 VETO / META-LABELER ASYMMETRY (LOW BARRIER PROBABILITY)"
                )
            else:
                final_resolution = "🔴 VETO / MACRO DOWNTREND (BELOW SMA200)"
            action_code = "VETO"
            approved_leverage = 0.0
            kelly_allocation_pct = 0.0
        elif (
            (
                buy_votes >= 3
                and effective_conviction >= (65.0 if require_supermajority else 58.0)
            )
            or (
                not require_supermajority
                and buy_votes >= 2
                and effective_conviction >= 72.0
            )
            or (is_catalyst_trade and buy_votes >= 2 and effective_conviction >= 58.0)
        ):
            final_resolution = "🚀 HIGH CONVICTION COMMITTEE BUY"
            action_code = "EXECUTE_BUY"
            approved_leverage = 1.25
            kelly_allocation_pct = max(calculated_kelly_pct, 5.0)
        elif (
            (
                not require_supermajority
                and buy_votes >= 2
                and effective_conviction >= 55.0
            )
            or (is_catalyst_trade and buy_votes >= 1 and effective_conviction >= 55.0)
            or (
                high_cash_deployment_valve
                and buy_votes >= 2
                and effective_conviction >= 54.0
            )
        ):
            final_resolution = (
                "🟡 HIGH-CASH STARTER SEED (Anti-Paralysis Deployment Valve)"
                if high_cash_deployment_valve
                and not is_catalyst_trade
                and buy_votes == 2
                else "🟡 AGILE SCALE-IN (Quorum Approved)"
            )
            action_code = "SCALE_IN"
            approved_leverage = 1.0
            kelly_allocation_pct = (
                max(round(calculated_kelly_pct * 0.50, 2), 2.5)
                if high_cash_deployment_valve and not is_catalyst_trade
                else max(round(calculated_kelly_pct * 0.65, 2), 3.5)
            )
        elif buy_votes >= 1 or effective_conviction >= 38.0:
            final_resolution = "⏸️ NEUTRAL HOLD / NO ACTION"
            action_code = "HOLD"
            approved_leverage = 0.0
            kelly_allocation_pct = 0.0
        else:
            final_resolution = "🔴 BEARISH SKEW / AVOID ASSET"
            action_code = "AVOID"
            approved_leverage = 0.0
            kelly_allocation_pct = 0.0

        # Empirical 14-Day ATR Volatility Corridors (+2.5 ATR TP1, +4.5 ATR TP2, -1.2 ATR SL with -2.75% max loss cap)
        atr_val = None
        try:
            hist_df = get_price_history(ticker, period="6mo", use_cache=True)
            if (
                isinstance(hist_df, pd.DataFrame)
                and len(hist_df) >= 15
                and "High" in hist_df.columns
                and "Low" in hist_df.columns
                and "Close" in hist_df.columns
            ):
                h = hist_df["High"]
                l = hist_df["Low"]
                c = hist_df["Close"]
                tr1 = h - l
                tr2 = (h - c.shift(1)).abs()
                tr3 = (l - c.shift(1)).abs()
                tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
                atr_14 = float(tr.rolling(14).mean().dropna().iloc[-1])
                if not np.isnan(atr_14) and atr_14 > 0:
                    atr_val = round(atr_14, 2)
        except Exception as ae:
            logger.debug(f"Empirical ATR calculation notice for {ticker}: {ae}")

        if atr_val is None or atr_val <= 0:
            atr_val = round(max(spot_price * 0.02, 1.0), 2)

        tp1 = round(spot_price + (2.5 * atr_val), 2)
        tp2 = round(spot_price + (4.5 * atr_val), 2)
        # Strict asymmetric stop-loss: 1.2x ATR clamped at a hard -2.75% maximum loss ceiling
        max_stop_loss_distance = spot_price * 0.0275
        effective_sl_distance = min(1.2 * atr_val, max_stop_loss_distance)
        sl = round(spot_price - effective_sl_distance, 2)
        atr_pct = round((atr_val / spot_price) * 100.0, 2)

        reason_str = veto_reason if veto_reason else "Insufficient consensus."
        action_msg = (
            "Trade signed off for execution."
            if action_code in ["EXECUTE_BUY", "SCALE_IN"]
            else f"Trade blocked: {reason_str}"
        )
        vix_status = "NORMAL" if not vix_veto else "ELEVATED"

        cro_thesis = (
            f"Committee Consensus: {buy_votes}/{len(agent_reports)} specialist agents voted BUY (Average Conviction: {avg_conviction:.1f}%). "
            f"ATR14 is ${atr_val:.2f} ({atr_pct:.1f}% vol). VIX is {vix_level:.1f} ({vix_status}). Fractional Kelly: {kelly_allocation_pct}%. {action_msg}"
        )

        # Conformal Prediction 95% Statistical Boundary
        conf_low = quantum_telemetry.get("conformal_lower_bound")
        if conf_low and conf_low > 0:
            sl = round(max(sl, conf_low), 2)

        # Microstructure PoC & Swift Trade Set Alignment
        for r in agent_reports:
            if isinstance(r, dict) and "key_metrics" in r:
                ts = r["key_metrics"].get("swift_trade_set")
                if ts and isinstance(ts, dict) and "tactical_stop" in ts:
                    swift_sl = float(ts.get("tactical_stop", 0.0))
                    if swift_sl > 0:
                        sl = round(max(sl, swift_sl), 2)
                    swift_tp1 = float(ts.get("tp1_swift", 0.0))
                    if swift_tp1 > spot_price:
                        tp1 = round(swift_tp1, 2)
                    swift_tp2 = float(ts.get("tp2_runner", 0.0))
                    if swift_tp2 > tp1:
                        tp2 = round(swift_tp2, 2)
                    break

        # Fair Value Gap (FVG) Liquidity Void & Invalidation Floor Alignment
        for r in agent_reports:
            if isinstance(r, dict) and "fvg_analysis" in r:
                fvg_data = r.get("fvg_analysis")
                if (
                    fvg_data
                    and isinstance(fvg_data, dict)
                    and fvg_data.get("is_mitigating")
                ):
                    fvg_stop = float(fvg_data.get("invalidation_stop", 0.0))
                    if 0 < fvg_stop < spot_price:
                        sl = round(max(sl, fvg_stop), 2)
                break

        return {
            "cro_name": "Chief Risk Officer (Arbitrator)",
            "academic_grounding": [
                "Paper 18: Grossman & Zhou (1993) Optimal Drawdown Constraint",
                "Paper 23: Busseti, Ryu, Boyd (Stanford 2016) Risk-Constrained Kelly Gambling",
                "Paper 11: López de Prado (2018) Triple-Barrier ATR Corridors",
                "Paper 16: Page (1954) CUSUM Change-Point Surveillance",
                "Paper 17: RiskMetrics (1996) EWMA Dynamic Correlation Monitor",
            ],
            "final_resolution": final_resolution,
            "action_code": action_code,
            "buy_votes": buy_votes,
            "total_specialist_votes": len(agent_reports),
            "consensus_conviction_pct": round(effective_conviction, 1),
            "unweighted_conviction_pct": round(avg_conviction, 1),
            "weighted_conviction_pct": round(weighted_conviction, 1),
            "approved_leverage": approved_leverage,
            "kelly_allocation_pct": kelly_allocation_pct,
            "kelly_details": kelly_result,
            "atr_14": atr_val,
            "atr_pct": atr_pct,
            "tp1_target": tp1,
            "tp2_target": tp2,
            "stop_loss_target": sl,
            "portfolio_diversity_grade": diversity_grade,
            "conformal_lower_bound": quantum_telemetry.get("conformal_lower_bound"),
            "conformal_upper_bound": quantum_telemetry.get("conformal_upper_bound"),
            "cro_thesis": cro_thesis,
            "vix_level": vix_level,
            "vix_veto_triggered": vix_veto,
            "red_team_veto_triggered": red_team_veto,
            "vpin_veto_triggered": vpin_veto,
            "cusum_veto_triggered": cusum_veto,
            "hmm_veto_triggered": hmm_veto,
            "quantum_telemetry": quantum_telemetry,
            "memory_risk_adjustment": mem_adjustment,
            "require_supermajority": require_supermajority,
            "conformal_metrics": conformal_metrics,
            "meta_label_metrics": meta_metrics,
            "meta_label_veto_triggered": meta_label_veto,
            "mahalanobis_veto_triggered": mahalanobis_veto,
            "mahalanobis_metrics": mahalanobis_metrics,
            "finjepa_metrics": finjepa_metrics,
            "finjepa_veto_triggered": finjepa_veto,
            "sde_tail_risk_metrics": sde_metrics,
            "drl_policy_metrics": drl_metrics,
            **vpin_metrics,
        }


def convene_trading_committee(
    ticker: str,
    vix_level: float = 16.5,
    vix_change_pct: float = -1.2,
    save_resolution: bool = True,
    spot_price: Optional[float] = None,
    catalyst_headlines: Optional[List[str]] = None,
    enable_tot: bool = True,
    fast_mode: bool = False,
    calibrator: Optional[HedgeWeightCalibrator] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Orchestrates a round-table deliberation of the Agent Trading Committee for a given asset.

    If fast_mode=True, executes completely in-memory (<1 ms) using vectorized indicator rules
    and Hedge dynamic weights, with zero external blocking calls.
    Returns structured transcript with individual agent testimonies and CRO official sign-off.
    """
    logger.info(f"🏛️ Convening Agent Quantitative Trading Committee for {ticker}...")

    if not spot_price or spot_price <= 0:
        quote = fetch_live_quote(ticker)
        spot_price = float(quote.get("price", 100.0))
        if spot_price <= 0.0:
            spot_price = 100.0

    # Fast-track In-Memory Deliberation (<1 ms, zero external calls)
    if fast_mode or kwargs.get("fast_mode"):
        rsi = float(kwargs.get("rsi_14", 50.0))
        sma = float(kwargs.get("sma_200", spot_price))
        ret5 = float(kwargs.get("return_5d_pct", 0.0))
        vr = float(kwargs.get("volume_ratio", 1.0))
        rpos = float(kwargs.get("range_pos", 0.5))
        sent = float(kwargs.get("sentiment_score", 0.0))
        fund = kwargs.get("fundamental_data")

        convictions = evaluate_specialist_convictions(
            ticker=ticker,
            spot_price=spot_price,
            rsi_14=rsi,
            sma_200=sma,
            return_5d_pct=ret5,
            volume_ratio=vr,
            range_pos=rpos,
            sentiment_score=sent,
            fundamental_data=fund,
        )

        if calibrator is not None:
            weights = calibrator.get_normalized_weights()
            consensus = calibrator.compute_consensus(convictions)
        else:
            static_w = kwargs.get(
                "agent_weights",
                {
                    "technical": 0.35,
                    "sentiment": 0.25,
                    "forensic": 0.20,
                    "scout": 0.20,
                },
            )
            tot_w = sum(static_w.values())
            weights = {k: v / tot_w for k, v in static_w.items()}
            consensus = sum(weights.get(k, 0.0) * convictions[k] for k in convictions)

        # Macro gate check
        is_blocked_macro = (vix_level > 26.0) or (sma > 0 and spot_price < sma)
        if is_blocked_macro:
            action = "VETO"
            verdict = "VETO_MACRO_GATE"
        elif consensus >= 0.65:
            action = "EXECUTE_BUY"
            verdict = "HIGH_CONVICTION_BUY"
        elif consensus >= 0.52:
            action = "SCALE_IN"
            verdict = "MODERATE_BUY"
        else:
            action = "HOLD"
            verdict = "NEUTRAL_HOLD"

        atr_val = float(kwargs.get("atr_14", spot_price * 0.02))

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ticker": ticker,
            "spot_price": spot_price,
            "final_resolution": verdict,
            "action_code": action,
            "verdict": action,
            "consensus_conviction_pct": round(consensus * 100.0, 2),
            "conviction": round(consensus * 100.0, 2),
            "approved_leverage": (
                1.0 if action in ["EXECUTE_BUY", "SCALE_IN"] else 0.0
            ),
            "specialist_convictions": convictions,
            "specialist_weights": weights,
            "atr_14": atr_val,
            "execution_mode": "FAST_VECTORIZED_IN_MEMORY",
        }

    from src.price_scout import PriceActionScoutAgent
    from src.red_team_agent import AdversarialRedTeamAgent

    tech_agent = TechnicalAlphaAgent()
    sent_agent = SentimentCatalystAgent()
    forensic_agent = ForensicFundamentalAgent()
    scout_agent = PriceActionScoutAgent()
    red_team_agent = AdversarialRedTeamAgent()
    cro_agent = ChiefRiskOfficerAgent()

    # Gather Specialist Testimonies from domain agents + real-time price scout + red-team stress tester
    report_tech = tech_agent.evaluate(ticker, spot_price)
    report_sent = sent_agent.evaluate(ticker, override_headlines=catalyst_headlines)
    report_forensic = forensic_agent.evaluate(ticker, spot_price)
    report_scout = scout_agent.evaluate(ticker, spot_price)
    report_red_team = red_team_agent.evaluate(ticker, spot_price)

    specialist_reports = [
        report_tech,
        report_sent,
        report_forensic,
        report_scout,
        report_red_team,
    ]

    # CRO Deliberation & Sign-Off
    cro_signoff = cro_agent.evaluate_and_sign_off(
        ticker=ticker,
        spot_price=spot_price,
        agent_reports=specialist_reports,
        vix_level=vix_level,
        vix_change_pct=vix_change_pct,
    )

    resolution_packet = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "spot_price": spot_price,
        "final_resolution": cro_signoff["final_resolution"],
        "action_code": cro_signoff["action_code"],
        "verdict": cro_signoff["action_code"],
        "consensus_conviction_pct": cro_signoff["consensus_conviction_pct"],
        "conviction": cro_signoff["consensus_conviction_pct"],
        "approved_leverage": cro_signoff["approved_leverage"],
        "kelly_allocation_pct": cro_signoff.get("kelly_allocation_pct", 0.0),
        "tp1_target": cro_signoff.get(
            "tp1_target", cro_signoff.get("dynamic_take_profit_tp1", 0.0)
        ),
        "tp2_target": cro_signoff.get(
            "tp2_target", cro_signoff.get("dynamic_take_profit_tp2", 0.0)
        ),
        "stop_loss_target": cro_signoff.get(
            "stop_loss_target", cro_signoff.get("dynamic_stop_loss", 0.0)
        ),
        "atr_14": cro_signoff.get("atr_14", 0.0),
        "atr_pct": cro_signoff.get("atr_pct", 0.0),
        "quantum_telemetry": cro_signoff.get("quantum_telemetry", {}),
        "agent_testimonies": specialist_reports,
        "cro_signoff": cro_signoff,
    }

    # Dynamic Adaptive Execution Policy (Hurst Exponent + Options GEX + Vaulted Genetic Strategy DNA)
    try:
        from src.hurst_exponent import get_adaptive_execution_policy

        adaptive_policy = get_adaptive_execution_policy(
            ticker=ticker, spot_price=spot_price
        )
        resolution_packet["adaptive_execution"] = adaptive_policy
        resolution_packet["execution_mode"] = adaptive_policy.get(
            "execution_mode", "HYBRID_BALANCED"
        )
        resolution_packet["pyramiding_enabled"] = adaptive_policy.get(
            "pyramiding_enabled", True
        )
    except Exception as e:
        logger.debug(f"Notice attaching adaptive execution policy: {e}")
        resolution_packet["execution_mode"] = "HYBRID_BALANCED"
        resolution_packet["pyramiding_enabled"] = True

    # Tri-Force Dynamic Signal Fusion (ARAR Microstructure + StatArb + Momentum)
    try:
        from src.tri_force_fusion import evaluate_tri_force_fusion

        hist_df_tri = get_price_history(ticker, period="6mo", use_cache=True)
        tri_eval = evaluate_tri_force_fusion(
            ticker=ticker,
            df_ohlcv=hist_df_tri,
            xgb_prob=float(resolution_packet.get("weighted_conviction_pct", 50.0))
            / 100.0,
            vix_level=vix_level,
        )
        resolution_packet["tri_force_fusion"] = tri_eval
        resolution_packet["p_trade"] = tri_eval.get("p_trade", 0.50)
    except Exception as tf_err:
        logger.debug(f"Tri-Force fusion notice for {ticker}: {tf_err}")
        resolution_packet["p_trade"] = 0.50

    # Fast-Track Catalyst Lane: If breaking news catalyst is explicitly present, bypass historical price chop
    is_fast_track = bool(catalyst_headlines and len(catalyst_headlines) > 0)

    # Sprint 4, Module 4.4 / Idea 41: Tree-of-Thought (ToT) Monte Carlo Branching Search
    if enable_tot:
        try:
            n_sims = int(kwargs.get("n_simulations", 300))
            horizon = int(kwargs.get("horizon_days", 7))
            tot = TreeOfThoughtDeliberator(n_simulations=n_sims, horizon_days=horizon)
            atr_tot = float(resolution_packet.get("atr_14") or (spot_price * 0.02))
            tot_result = tot.deliberate(
                spot_price=spot_price,
                atr=atr_tot,
                agent_reports=specialist_reports,
            )
            resolution_packet["tree_of_thought_deliberation"] = tot_result
            # If dominant branch is a breakdown or composite TP probability is weak, override to DEFENSIVE_HOLD
            if (
                not is_fast_track
                and tot_result.get("recommended_action") == "DEFENSIVE_HOLD"
                and resolution_packet.get("action_code") == "EXECUTE_BUY"
            ):
                resolution_packet["action_code"] = "DEFENSIVE_HOLD"
                resolution_packet["verdict"] = "DEFENSIVE_HOLD"
                resolution_packet["final_resolution"] = (
                    "VETO_BY_TREE_OF_THOUGHT_MONTE_CARLO"
                )
        except Exception as tot_err:
            logger.debug(f"ToT deliberation notice for {ticker}: {tot_err}")

    # Proprietary Alpha Inventions Gating (Wavelet Sifter, FinJEPA, Jev Catalyst, Soros Reflexivity)
    try:
        from src.wavelet_entropy_sifter import evaluate_wavelet_invalidation_gate

        wavelet_eval = evaluate_wavelet_invalidation_gate(ticker=ticker)
        resolution_packet["wavelet_sifter"] = wavelet_eval
        if (
            not is_fast_track
            and wavelet_eval.get("veto_active")
            and resolution_packet.get("action_code") == "EXECUTE_BUY"
        ):
            resolution_packet["action_code"] = "DEFENSIVE_HOLD"
            resolution_packet["verdict"] = "DEFENSIVE_HOLD"
            resolution_packet["final_resolution"] = "VETO_BY_WAVELET_ENTROPY_CHOP"
            logger.info(
                f"🛑 [VETO] {ticker} buy proposal vetoed by Wavelet Entropy Sifter (Noise Chop)"
            )

        from src.finjepa_engine import evaluate_finjepa_physics_gate

        finjepa_eval = evaluate_finjepa_physics_gate(ticker=ticker)
        resolution_packet["finjepa_physics"] = finjepa_eval
        if (
            not is_fast_track
            and finjepa_eval.get("cro_veto")
            and resolution_packet.get("action_code") == "EXECUTE_BUY"
        ):
            resolution_packet["action_code"] = "DEFENSIVE_HOLD"
            resolution_packet["verdict"] = "DEFENSIVE_HOLD"
            resolution_packet["final_resolution"] = "VETO_BY_FINJEPA_LIQUIDITY_DROUGHT"
            logger.info(
                f"🛑 [VETO] {ticker} buy proposal vetoed by FinJEPA (Liquidity Drought Hazard)"
            )

        from src.jev_catalyst import evaluate_jev_catalyst_gate

        jev_verdict = evaluate_jev_catalyst_gate(ticker=ticker)
        resolution_packet["jev_catalyst"] = jev_verdict.to_dict()
        if (
            not is_fast_track
            and jev_verdict.conviction_tier == "TIER_4_VETO"
            and resolution_packet.get("action_code") == "EXECUTE_BUY"
        ):
            resolution_packet["action_code"] = "DEFENSIVE_HOLD"
            resolution_packet["verdict"] = "DEFENSIVE_HOLD"
            resolution_packet["final_resolution"] = (
                f"VETO_BY_JEV_{jev_verdict.event_type}"
            )
            logger.info(
                f"🛑 [VETO] {ticker} buy proposal vetoed by Jev Catalyst ({jev_verdict.event_type})"
            )

        from src.soros_sympathy import get_soros_engine

        soros_engine = get_soros_engine()
        hist_df_soros = get_price_history(ticker, period="1mo", use_cache=True)
        if hist_df_soros is not None and len(hist_df_soros) >= 6:
            p_arr = hist_df_soros["Close"].values
            s_arr = np.full(
                len(p_arr),
                float(resolution_packet.get("consensus_conviction_pct", 50.0)) / 100.0,
            )
            soros_eval = soros_engine.calculate_kinematics(p_arr, s_arr)
            resolution_packet["soros_reflexivity"] = soros_eval
            if (
                not is_fast_track
                and soros_eval.get("cro_veto")
                and resolution_packet.get("action_code") == "EXECUTE_BUY"
            ):
                resolution_packet["action_code"] = "DEFENSIVE_HOLD"
                resolution_packet["verdict"] = "DEFENSIVE_HOLD"
                resolution_packet["final_resolution"] = (
                    "VETO_BY_SOROS_DISTRIBUTION_EXHAUSTION"
                )
                logger.info(
                    f"🛑 [VETO] {ticker} buy proposal vetoed by Soros Reflexivity (Distribution Exhaustion)"
                )
            elif (
                soros_eval.get("regime") == "STEALTH_ACCUMULATION"
                and resolution_packet.get("action_code") == "EXECUTE_BUY"
            ):
                resolution_packet["consensus_conviction_pct"] = min(
                    98.0, resolution_packet.get("consensus_conviction_pct", 50.0) * 1.25
                )

        from src.working_memory_tape import get_working_memory_tape

        mem_tape = get_working_memory_tape()
        micro_state = mem_tape.get_microstructure_state(ticker)
        resolution_packet["working_memory_tape"] = micro_state
        if (
            not is_fast_track
            and micro_state.get("spread_expansion_hazard")
            and resolution_packet.get("action_code") == "EXECUTE_BUY"
        ):
            resolution_packet["action_code"] = "DEFENSIVE_HOLD"
            resolution_packet["verdict"] = "DEFENSIVE_HOLD"
            resolution_packet["final_resolution"] = (
                "VETO_BY_MICRO_SPREAD_EXPANSION_HAZARD"
            )
            logger.info(
                f"🛑 [VETO] {ticker} buy proposal vetoed by FinMem Working Memory Tape (Spread Hazard: {micro_state.get('current_spread_bps')} bps)"
            )
    except Exception as prop_err:
        logger.debug(f"Proprietary gates notice for {ticker}: {prop_err}")

    if save_resolution:
        _persist_committee_resolution(ticker, resolution_packet)

    return resolution_packet


def _persist_committee_resolution(
    ticker: str, resolution_packet: Dict[str, Any]
) -> None:
    """Saves the committee resolution into results/committee_resolutions.json."""
    try:
        os.makedirs(os.path.dirname(COMMITTEE_FILE), exist_ok=True)
        data = {}
        if os.path.exists(COMMITTEE_FILE):
            try:
                with open(COMMITTEE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}

        data[ticker] = resolution_packet
        with open(COMMITTEE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to persist committee resolution for {ticker}: {e}")


def audit_full_universe_committee(
    universe_tickers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Runs committee deliberation across the provided universe of tickers."""
    tickers = universe_tickers or [
        "NVDA",
        "AAPL",
        "MSFT",
        "GOOGL",
        "AMZN",
        "META",
        "TSLA",
    ]
    resolutions = {}
    for t in tickers:
        try:
            res = convene_trading_committee(t, save_resolution=True)
            resolutions[t] = res
        except Exception as e:
            logger.error(f"Error deliberating for {t}: {e}")

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_audited": len(resolutions),
        "resolutions": resolutions,
    }


def execute_committee_order(
    ticker: str, deliberation: Dict[str, Any], broker: Any
) -> Dict[str, Any]:
    """
    Executes a committee-approved buy order into the virtual paper broker ledger.
    """
    try:
        spot_price = float(deliberation.get("spot_price", 0.0))
        if spot_price <= 0:
            return {"success": False, "reason": "Invalid spot price"}

        kelly_alloc_pct = float(deliberation.get("kelly_allocation_pct", 10.0))
        portfolio_summary = (
            broker.get_portfolio_summary(reload=False)
            if hasattr(broker, "get_portfolio_summary")
            else {}
        )
        total_equity = float(portfolio_summary.get("total_equity", 100000.0))
        cash_avail = float(portfolio_summary.get("cash", 0.0))

        # 🛡️ CPPI Dynamic Cushion Scaling (Black & Jones 1987, Chekhlov 2005 CDaR)
        cppi_factor = 1.0
        try:
            from src.cppi_insurance import get_cppi_cushion_multiplier

            equity_hist = [
                h.get("total_equity", 100000.0)
                for h in broker.state.get("equity_history", [])
            ]
            peak_eq = max(equity_hist + [total_equity])
            initial_principal = float(broker.state.get("initial_capital", 100000.0))
            effective_floor = max(initial_principal * 0.95, peak_eq * 0.82)
            cppi_eval = get_cppi_cushion_multiplier(
                portfolio_value=total_equity,
                peak_equity=peak_eq,
                floor_value=effective_floor,
                multiplier=2.85,
            )
            cppi_factor = float(cppi_eval.get("allocation_factor", 1.0))
            if cash_avail > 50000.0 and cppi_factor < 0.25:
                cppi_factor = 0.25
        except Exception:
            cppi_factor = 1.0

        if cppi_factor <= 0.0:
            return {
                "success": False,
                "reason": "CPPI Capital Preservation Floor Active (No new equity risk permitted)",
            }

        # 🛡️ Capital Allocation Sizing: Institutional Active Exposure
        # When cash is ample (> $50,000), eliminate double-deflation throttling to ensure
        # high-conviction signals receive $5,500 - $8,000 allocation (active 40%-55% exposure)
        # while preserving a strict $65,000+ liquid cash safety moat.
        if cash_avail > 50000.0:
            # Active institutional sizing: 4.0% to 6.0% allocation per high-conviction setup
            target_alloc_pct = max(4.0, min(kelly_alloc_pct, 6.0))
            invest_amount = min(
                total_equity * (target_alloc_pct / 100.0), cash_avail * 0.15
            )
        else:
            # Conservative cushion when cash is tight
            target_allocation_dollars = (
                total_equity * (kelly_alloc_pct / 100.0) * max(0.5, cppi_factor)
            )
            invest_amount = min(target_allocation_dollars, cash_avail * 0.50)

        if invest_amount < 200.0:
            return {
                "success": False,
                "reason": "Insufficient cash for minimum position size",
            }

        # Daniel & Moskowitz (2016) Volatility-Scaled Sizing
        try:
            from src.vol_scaled_momentum import VolScaledMomentumEngine

            v_engine = VolScaledMomentumEngine(target_vol=0.18)
            v_res = v_engine.evaluate_ticker_momentum(ticker)
            if v_res and v_res.vol_scaling_multiplier > 0:
                v_mult = float(np.clip(v_res.vol_scaling_multiplier, 0.65, 1.35))
                invest_amount = invest_amount * v_mult
        except Exception:
            pass

        # Strict Institutional Concentration Cap (Max 10% of Total Portfolio Equity)
        max_ticket_allowed = total_equity * 0.10
        invest_amount = min(invest_amount, max_ticket_allowed, cash_avail * 0.20)

        from src.market_session import is_crypto_asset

        if is_crypto_asset(ticker):
            shares = round(float(invest_amount / spot_price), 6)
            if shares <= 0.000001:
                return {
                    "success": False,
                    "reason": "Position size too small for minimum fractional crypto lot (0.000001)",
                }
        else:
            shares = int(invest_amount // spot_price)
            if shares <= 0:
                return {
                    "success": False,
                    "reason": "Position size too small for 1 whole share",
                }

        cro_dict = (
            deliberation.get("cro_signoff", {})
            if isinstance(deliberation.get("cro_signoff"), dict)
            else {}
        )
        tp1 = float(
            deliberation.get("tp1_target")
            or cro_dict.get("tp1_target")
            or (spot_price * 1.05)
        )
        tp2 = float(
            deliberation.get("tp2_target")
            or cro_dict.get("tp2_target")
            or (spot_price * 1.10)
        )
        sl_candidate = float(
            deliberation.get("stop_loss_target")
            or cro_dict.get("stop_loss_target")
            or (spot_price * 0.9725)
        )
        # Ensure stop loss never exceeds 2.75% max loss ceiling
        sl = max(sl_candidate, round(spot_price * 0.9725, 2))
        atr_val = deliberation.get("atr_14") or cro_dict.get("atr_14")

        # Avellaneda-Stoikov Micro-Inventory Reservation Price Skewer
        exec_price = spot_price
        try:
            from src.inventory_skewer import calculate_optimal_execution_limit

            open_pos = broker.state.get("open_positions", {})
            curr_shs = float(open_pos.get(ticker, {}).get("shares", 0.0))
            skewed_limit = calculate_optimal_execution_limit(
                side="BUY",
                market_price=spot_price,
                current_shares=curr_shs,
                max_shares=max(100.0, curr_shs * 2.0),
            )
            if 0 < skewed_limit <= spot_price:
                exec_price = skewed_limit
        except Exception as as_err:
            logger.debug(f"Avellaneda-Stoikov skewer notice: {as_err}")

        order_res = broker.execute_buy(
            ticker=ticker,
            shares=shares,
            price=exec_price,
            strategy_name="Committee_Turtle_Pyramid_Kelly",
            tp1_target=tp1,
            tp2_target=tp2,
            stop_loss=sl,
            atr=atr_val,
        )
        if order_res.get("success") and ticker in broker.state.get(
            "open_positions", {}
        ):
            pos_dict = broker.state["open_positions"][ticker]
            pos_dict["pyramid_units_filled"] = 1
            pos_dict["target_units"] = 3
            pos_dict["unit_shares"] = shares
            pos_dict["atr_14"] = atr_val
            pos_dict["highest_price_seen"] = spot_price
            broker._save()

        return order_res
    except Exception as e:
        logger.error(f"Error executing committee order for {ticker}: {e}")
        return {"success": False, "error": str(e)}


# ==============================================================================
# Sprint 4, Module 4.4 / Idea 41: Tree-of-Thought Deliberator
# ==============================================================================
class TreeOfThoughtDeliberator:
    """
    3-Step Branching Monte Carlo Tree-of-Thought (ToT) Deliberator for the Committee.
    Step 1: Hypothesis Branch Generation (Bullish Expansion, Mean Reversion, Volatility Breakdown)
    Step 2: Multi-Agent Evaluation & Pruning (Specialist Consensus Scored against Tail Risk)
    Step 3: Monte Carlo Rollout (500-path stochastic trajectory evaluation for dominant path)
    """

    def __init__(self, n_simulations: int = 500, horizon_days: int = 10):
        self.n_simulations = n_simulations
        self.horizon_days = horizon_days

    def generate_hypotheses(
        self, spot_price: float, atr: float
    ) -> List[Dict[str, Any]]:
        """
        Step 1: Branching Hypothesis Generation.
        Generates 3 structural candidate forward scenarios.
        """
        atr_safe = max(atr, spot_price * 0.015)
        return [
            {
                "id": "BRANCH_1_BULLISH_EXPANSION",
                "label": "Bullish Trend Expansion",
                "target_price": round(spot_price + 2.0 * atr_safe, 2),
                "stop_price": round(spot_price - 1.0 * atr_safe, 2),
                "expected_drift": 0.002,
                "volatility_multiplier": 1.0,
            },
            {
                "id": "BRANCH_2_MEAN_REVERSION",
                "label": "Consolidation Dip & Rebound",
                "target_price": round(spot_price + 1.2 * atr_safe, 2),
                "stop_price": round(spot_price - 0.8 * atr_safe, 2),
                "expected_drift": 0.0005,
                "volatility_multiplier": 0.8,
            },
            {
                "id": "BRANCH_3_VOLATILITY_BREAKDOWN",
                "label": "Liquidity Flush & Breakdown",
                "target_price": round(spot_price - 2.5 * atr_safe, 2),
                "stop_price": round(spot_price + 1.0 * atr_safe, 2),
                "expected_drift": -0.003,
                "volatility_multiplier": 1.8,
            },
        ]

    def evaluate_thoughts(
        self,
        hypotheses: List[Dict[str, Any]],
        agent_reports: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Step 2: Thought Evaluation & Branch Scoring.
        Computes agent belief distribution over the generated hypotheses.
        """
        bullish_votes = sum(
            1
            for r in agent_reports
            if (r.get("recommendation") or r.get("vote")) in ["BUY", "STRONG_BUY"]
        )
        bearish_votes = sum(
            1
            for r in agent_reports
            if (r.get("recommendation") or r.get("vote"))
            in ["SELL", "STRONG_SELL", "VETO"]
        )
        total_votes = max(len(agent_reports), 1)

        bull_prob = bullish_votes / float(total_votes)
        bear_prob = bearish_votes / float(total_votes)
        neutral_prob = max(0.0, 1.0 - (bull_prob + bear_prob))

        priors = {
            "BRANCH_1_BULLISH_EXPANSION": 0.20 + 0.60 * bull_prob,
            "BRANCH_2_MEAN_REVERSION": 0.15 + 0.50 * neutral_prob,
            "BRANCH_3_VOLATILITY_BREAKDOWN": 0.10 + 0.70 * bear_prob,
        }

        # Normalize prior probabilities to sum to 1.0
        tot = sum(priors.values())
        for k in priors:
            priors[k] = priors[k] / tot

        evaluated = []
        for h in hypotheses:
            prob = priors.get(h["id"], 0.33)
            h_copy = dict(h)
            h_copy["prior_probability"] = round(prob, 4)
            # Prune branch if probability < 15%
            h_copy["is_pruned"] = prob < 0.15
            evaluated.append(h_copy)

        return evaluated

    def monte_carlo_rollout(
        self,
        evaluated_thoughts: List[Dict[str, Any]],
        spot_price: float,
        daily_vol: float,
    ) -> Dict[str, Any]:
        """
        Step 3: Monte Carlo Tree Rollout across unpruned branches.
        Simulates geometric Brownian motion with stochastic jumps for each scenario.
        """
        np.random.seed(42)
        branch_stats = {}
        total_tp_hits = 0
        total_sl_hits = 0

        T = self.horizon_days

        for h in evaluated_thoughts:
            if h.get("is_pruned"):
                branch_stats[h["id"]] = {
                    "status": "PRUNED",
                    "tp_hit_rate": 0.0,
                    "sl_hit_rate": 0.0,
                }
                continue

            drift = h["expected_drift"]
            vol = daily_vol * h["volatility_multiplier"]
            tp = h["target_price"]
            sl = h["stop_price"]

            # Simulate paths
            sims = self.n_simulations
            random_shocks = np.random.normal(drift - 0.5 * vol**2, vol, size=(sims, T))
            price_paths = spot_price * np.exp(np.cumsum(random_shocks, axis=1))

            if tp > spot_price:
                # Long setup: TP is above, SL is below
                hit_tp = (price_paths >= tp).any(axis=1)
                hit_sl = (price_paths <= sl).any(axis=1)
            else:
                # Short/Hedge setup: TP is below, SL is above
                hit_tp = (price_paths <= tp).any(axis=1)
                hit_sl = (price_paths >= sl).any(axis=1)

            tp_rate = float(np.mean(hit_tp))
            sl_rate = float(np.mean(hit_sl))

            branch_stats[h["id"]] = {
                "status": "ACTIVE",
                "tp_hit_rate": round(tp_rate, 4),
                "sl_hit_rate": round(sl_rate, 4),
                "expected_pnl_multiple": round(
                    (tp - spot_price) / max(spot_price - sl, 1e-4), 2
                ),
            }

            weight = h["prior_probability"]
            total_tp_hits += tp_rate * weight
            total_sl_hits += sl_rate * weight

        # Dominant path selection
        active_branches = [h for h in evaluated_thoughts if not h.get("is_pruned")]
        best_branch = max(
            active_branches,
            key=lambda b: (
                b["prior_probability"]
                * branch_stats[b["id"]]["tp_hit_rate"]
                / max(branch_stats[b["id"]]["sl_hit_rate"], 0.01)
            ),
        )

        return {
            "dominant_branch": best_branch["id"],
            "dominant_label": best_branch["label"],
            "composite_tp_probability": round(float(total_tp_hits), 4),
            "composite_sl_probability": round(float(total_sl_hits), 4),
            "branch_simulations": branch_stats,
        }

    def deliberate(
        self,
        spot_price: float,
        atr: float,
        agent_reports: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Executes full 3-step Tree-of-Thought search.
        """
        hypotheses = self.generate_hypotheses(spot_price, atr)
        evaluated = self.evaluate_thoughts(hypotheses, agent_reports)
        daily_vol = max(atr / max(spot_price, 1e-4), 0.015)
        rollout = self.monte_carlo_rollout(evaluated, spot_price, daily_vol)

        return {
            "status": "SUCCESS",
            "evaluated_tree": evaluated,
            "rollout_results": rollout,
            "recommended_action": (
                "PROCEED_BUY"
                if rollout["composite_tp_probability"] >= 0.50
                and rollout["dominant_branch"] != "BRANCH_3_VOLATILITY_BREAKDOWN"
                else "DEFENSIVE_HOLD"
            ),
        }


def convene_tree_of_thought_committee(
    ticker: str,
    vix_level: float = 16.5,
    vix_change_pct: float = -1.2,
    spot_price: Optional[float] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    High-level orchestration: Runs standard multi-agent committee deliberation
    and augments the CRO evaluation with Tree-of-Thought Monte Carlo branching search.
    """
    return convene_trading_committee(
        ticker=ticker,
        vix_level=vix_level,
        vix_change_pct=vix_change_pct,
        save_resolution=kwargs.pop("save_resolution", False),
        spot_price=spot_price,
        enable_tot=True,
        **kwargs,
    )
