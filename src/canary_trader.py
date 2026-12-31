"""
Canary Autonomous Trader Engine (src/canary_trader.py).

Implements the institutional Run 4.1 / 5.0 production trading gates for forward Canary paper trading:
1. Macro Trend Gate: Vetoes long entries if SPY Close_{t-1} <= SPY SMA200_{t-1} (with 2-year lookback warmup).
2. Calibrated Inference: Zero-pickle native XGBoost JSON inference + Platt Sigmoid logit mapping (A, B).
3. Fast-Mode Committee Deliberation: Static 4-agent weights (0.35 / 0.25 / 0.20 / 0.20) in < 50ms.
4. Pre-Trade Economic Cost & Volatility Hurdle: ATR14 >= 1.25% and expected return >= 2.5x roundtrip friction.
5. Multi-Sector Risk Allocator: 30% GICS sector cap, 80% gross leverage ceiling, gamma_gap = 1.0 sizing,
   2.5x ATR take profit, and +1.0x ATR breakeven ratchet.
6. Isolated Ledger Persistence: Operates strictly on `results/canary_paper_portfolio.json` and
   `results/canary_executed_trades.csv`, with zero access to legacy paper ledgers.
"""

import hashlib
import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

from src.agent_committee import convene_trading_committee
from src.config import (
    CHAMPION_FEATURES_24,
    CHAMPION_STRATEGY_PARAMS,
    GICS_SECTOR_MAP,
    SEMICONDUCTOR_TICKERS,
    UNIFIED_PORTFOLIO_TICKERS,
)
from src.cost_filter import CostAwareTradeFilter
from src.cost_model import calculate_execution_cost
from src.data_ingestion import get_price_history
from src.feature_engineering import create_technical_indicators
from src.position_sizing import calculate_risk_constrained_shares

logger = logging.getLogger(__name__)

CANARY_PORTFOLIO_PATH = Path("results/canary_paper_portfolio.json")
CANARY_TRADES_PATH = Path("results/canary_executed_trades.csv")
CANARY_BRAIN_PATH = Path("results/canary_brain_telemetry.json")
MODELS_DIR = Path("models/production_v4_1")
BEAR_DEFENSIVE_TICKERS = {"GLD", "SLV", "XOM", "CVX", "LEU", "UNH", "LLY", "MRK"}


@dataclass
class CanaryPosition:
    """Active open position in the Canary portfolio."""

    ticker: str
    shares: int
    entry_price: float
    entry_timestamp: str
    trailing_stop_price: float
    take_profit_price: float
    atr14_entry: float
    entry_cost: float
    current_price: float
    mtm_value: float
    unrealized_pnl: float
    high_water_mark: float
    breakeven_locked: bool
    alpaca_stop_confirmed: bool = False
    alpaca_stop_price: Optional[float] = None


class CanaryAutonomousTrader:
    """Production Canary Autonomous Trader implementing certified Run 4.1 gates."""

    def __init__(
        self,
        portfolio_path: Path = CANARY_PORTFOLIO_PATH,
        trades_path: Path = CANARY_TRADES_PATH,
        models_dir: Path = MODELS_DIR,
        initial_cash: float = 70000.0,
        dry_run: bool = False,
    ):
        self.portfolio_path = Path(portfolio_path)
        self.trades_path = Path(trades_path)
        self.models_dir = Path(models_dir)
        self.initial_cash = float(initial_cash)
        self.dry_run = dry_run
        self.params = CHAMPION_STRATEGY_PARAMS
        self.tickers = list(UNIFIED_PORTFOLIO_TICKERS)
        self.sector_map = dict(GICS_SECTOR_MAP)

        self.cost_filter = CostAwareTradeFilter(
            hurdle_multiplier=self.params["cost_filter_hurdle"],
            slippage_base_bps=self.params["slippage_bps"],
            min_atr_pct=self.params["min_atr_pct"],
        )

        self.boosters: Dict[str, xgb.Booster] = {}
        self.calibration_meta: Dict[str, Dict[str, Any]] = {}
        self.overfit_blocked_tickers: set[str] = set()
        self._load_production_models()
        self.state = self._load_or_initialize_ledger()

    def _load_production_models(self):
        """Load native JSON XGBoost boosters and Platt Sigmoid coefficients (strictly zero pickle)."""
        manifest_path = self.models_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Production manifest missing at {manifest_path}. Run serialize_production_models.py first."
            )

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        for ticker in self.tickers:
            xgb_path = self.models_dir / f"{ticker}_xgb.json"
            cal_path = self.models_dir / f"{ticker}_calibration.json"

            if not xgb_path.exists() or not cal_path.exists():
                raise FileNotFoundError(
                    f"Model artifacts for {ticker} missing in {self.models_dir}"
                )

            # Verify artifact integrity against manifest
            xgb_hash = self._compute_sha256(xgb_path)
            expected_xgb_hash = manifest["artifacts"][ticker]["xgb_model"]["sha256"]
            if xgb_hash != expected_xgb_hash:
                raise ValueError(
                    f"SHA-256 mismatch for {xgb_path}: expected {expected_xgb_hash}, got {xgb_hash}"
                )

            booster = xgb.Booster()
            booster.load_model(str(xgb_path))
            self.boosters[ticker] = booster

            with open(cal_path, "r", encoding="utf-8") as f:
                cal_meta = json.load(f)
            self.calibration_meta[ticker] = cal_meta
            og_meta = cal_meta.get("overfit_guard")
            if isinstance(og_meta, dict) and og_meta.get("passed") is False:
                self.overfit_blocked_tickers.add(ticker)
                logger.warning(
                    f"[{ticker}] Blocked by runtime overfit guard: {og_meta.get('reasons', [])}"
                )

        # Also load calibrated 24/7 crypto production artifacts if present in manifest
        for c_ticker, c_meta in manifest.get("crypto_artifacts", {}).items():
            xgb_path = self.models_dir / f"{c_ticker}_xgb.json"
            cal_path = self.models_dir / f"{c_ticker}_calibration.json"
            if xgb_path.exists() and cal_path.exists():
                xgb_hash = self._compute_sha256(xgb_path)
                expected_hash = c_meta["xgb_model"]["sha256"]
                if xgb_hash != expected_hash:
                    raise ValueError(
                        f"SHA-256 mismatch for {xgb_path}: expected {expected_hash}, got {xgb_hash}"
                    )
                booster = xgb.Booster()
                booster.load_model(str(xgb_path))
                self.boosters[c_ticker] = booster
                with open(cal_path, "r", encoding="utf-8") as f:
                    self.calibration_meta[c_ticker] = json.load(f)

    @staticmethod
    def _load_benzinga_sentiment_map(
        refresh_live: bool = False,
    ) -> Dict[str, float]:
        """Load bounded [-0.25, +0.25] per-ticker sentiment from cached and live Benzinga news."""
        scores: Dict[str, float] = {}
        try:
            from src.benzinga_news_trader import get_latest_benzinga_scan_report

            report = get_latest_benzinga_scan_report()
            if isinstance(report, dict):
                for item in (
                    report.get("catalysts", []) or report.get("signals", []) or []
                ):
                    if not isinstance(item, dict):
                        continue
                    tk = str(item.get("ticker", "")).upper().strip()
                    if not tk:
                        continue
                    raw_s = float(item.get("sentiment_score", item.get("score", 0.0)))
                    if math.isfinite(raw_s):
                        scores[tk] = max(-0.25, min(0.25, raw_s))
        except Exception as exc:
            logger.debug(f"Benzinga catalyst cache read skipped: {exc}")

        if refresh_live:
            try:
                from src.benzinga_news_trader import fetch_top_benzinga_news_wire

                articles = fetch_top_benzinga_news_wire(limit=50)
                for art in articles or []:
                    if not isinstance(art, dict):
                        continue
                    s_val = float(art.get("sentiment_score", 0.0))
                    if not math.isfinite(s_val) or s_val == 0.0:
                        continue
                    for tk in art.get("tickers", []) or []:
                        tk_u = str(tk).upper().strip()
                        if tk_u:
                            prev = scores.get(tk_u, 0.0)
                            scores[tk_u] = max(-0.25, min(0.25, prev + s_val * 0.15))
            except Exception as exc:
                logger.debug(f"Live Benzinga wire refresh skipped: {exc}")
        return scores

    @staticmethod
    def _fetch_live_benzinga_headlines(limit: int = 8) -> list[Dict[str, Any]]:
        """Fetch top breaking Benzinga headlines safely for brain telemetry."""
        try:
            from src.benzinga_news_trader import fetch_top_benzinga_news_wire

            items = fetch_top_benzinga_news_wire(limit=30) or []
            return [
                {
                    "title": str(a.get("title", "")),
                    "tickers": list(
                        a.get("extracted_tickers") or a.get("tickers") or []
                    ),
                    "sentiment_score": float(a.get("sentiment_score", 0.0)),
                    "pub_date": str(a.get("pub_date", "")),
                }
                for a in items[:limit]
                if isinstance(a, dict) and a.get("title")
            ]
        except Exception:
            return []

    @staticmethod
    def _check_insider_form4_veto(ticker: str) -> Tuple[bool, float, str]:
        """Evaluate SEC Form 4 insider cluster signal for admitted candidates."""
        try:
            from src.sec_form4_crawler import get_insider_cluster_radar

            radar = get_insider_cluster_radar(ticker)
            if not isinstance(radar, dict):
                return False, 0.0, "NEUTRAL"
            sig = str(
                radar.get("cluster_signal", radar.get("signal", "NEUTRAL"))
            ).upper()
            if "SELL" in sig and "CLUSTER" in sig:
                return True, 0.0, sig
            if "BUY" in sig and "CLUSTER" in sig:
                return False, 0.015, sig
            return False, 0.0, sig or "NEUTRAL"
        except Exception as exc:
            logger.debug(f"Form 4 insider check skipped for {ticker}: {exc}")
            return False, 0.0, "NEUTRAL"

    @staticmethod
    def _full_cro_signoff(
        ticker: str, close_p: float, p_eff: float
    ) -> Tuple[bool, str]:
        """Run full 5-Agent + Red-Team + CRO sign-off on admitted live candidates."""
        try:
            res = convene_trading_committee(
                ticker=ticker,
                spot_price=close_p,
                prob_up=p_eff,
                fast_mode=False,
            )
            action = str(res.get("action_code", "HOLD")).upper()
            resolution = str(res.get("final_resolution", action))
            if action in {"VETO", "AVOID"}:
                return False, resolution
            return True, resolution
        except Exception as exc:
            logger.warning(f"Full 5-Agent CRO signoff exception for {ticker}: {exc}")
            return False, f"CRO_EXCEPTION:{type(exc).__name__}"

    @staticmethod
    def _compute_sha256(filepath: Path) -> str:
        sha = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(8192):
                sha.update(chunk)
        return sha.hexdigest().lower()

    def _load_or_initialize_ledger(self) -> Dict[str, Any]:
        """Load or initialize isolated Canary paper portfolio ledger at $70,000."""
        if self.portfolio_path.exists():
            try:
                with open(self.portfolio_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading canary portfolio ledger: {e}")

        initial_state = {
            "version": "v4_1_canary",
            "initialized_at": datetime.now(timezone.utc).isoformat(),
            "initial_cash": self.initial_cash,
            "cash": self.initial_cash,
            "total_equity": self.initial_cash,
            "gross_exposure": 0.0,
            "net_realized_pnl": 0.0,
            "gross_realized_pnl": 0.0,
            "total_frictions_paid": 0.0,
            "closed_trades_count": 0,
            "open_positions": {},
            "history": [],
        }

        if not self.dry_run:
            self._save_ledger(initial_state)
            if not self.trades_path.exists():
                self.trades_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.trades_path, "w", encoding="utf-8") as f:
                    f.write(
                        "trade_id,ticker,side,shares,entry_price,exit_price,entry_time,exit_time,pnl_gross,costs,pnl_net,exit_reason\n"
                    )

        return initial_state

    def record_stop_sync_confirmation(
        self,
        ticker: str,
        confirmed: bool,
        broker_stop_price: Optional[float] = None,
        previous_stop_price: Optional[float] = None,
        previous_breakeven_locked: bool = False,
    ) -> bool:
        """Persist Alpaca stop-ratchet confirmation or revert local protected flag on failure."""
        if self.dry_run or not self.portfolio_path.exists():
            return False
        with open(self.portfolio_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        pos = state.get("open_positions", {}).get(ticker.upper())
        if not isinstance(pos, dict):
            return False
        if confirmed:
            pos["alpaca_stop_confirmed"] = True
            if broker_stop_price is not None and broker_stop_price > 0:
                pos["alpaca_stop_price"] = round(float(broker_stop_price), 4)
        else:
            pos["alpaca_stop_confirmed"] = False
            pos["breakeven_locked"] = bool(previous_breakeven_locked)
            if previous_stop_price is not None and previous_stop_price > 0:
                pos["trailing_stop_price"] = round(float(previous_stop_price), 4)
        self._save_ledger(state)
        return True

    def _save_ledger(self, state: Dict[str, Any]):
        """Atomic write of isolated Canary paper ledger."""
        if self.dry_run:
            return
        self.portfolio_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.portfolio_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp_path, self.portfolio_path)

    def reconcile_open_positions_with_alpaca(
        self,
        open_positions: Dict[str, CanaryPosition],
        broker_positions: Optional[List[Dict[str, Any]]] = None,
        is_macro_bull: bool = True,
        broker_stop_prices: Optional[Dict[str, float]] = None,
        broker_orders_ok: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Sync Canary open-position cost basis & stop state to real Alpaca fills/stops.

        Rules:
        - If the Alpaca positions or orders query fails, leave the ledger unchanged and ALERT.
        - When Alpaca holds a confirmed active stop leg, set ledger ``trailing_stop_price``
          to that EXACT broker stop price (never tighten/widen above/below it).
        - Use the regime ATR multiplier (bull: 3.0x, bear: 1.5x) ONLY when no broker stop
          exists, and emit a loud ALERT marking the position unprotected.
        """
        if not open_positions:
            return []

        if broker_positions is None:
            api_key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
            secret_key = os.getenv("ALPACA_SECRET_KEY") or os.getenv(
                "APCA_API_SECRET_KEY"
            )
            if not api_key or not secret_key:
                return []
            hdrs = {
                "APCA-API-KEY-ID": api_key,
                "APCA-API-SECRET-KEY": secret_key,
            }
            try:
                resp = requests.get(
                    "https://paper-api.alpaca.markets/v2/positions",
                    headers=hdrs,
                    timeout=8,
                )
                if resp.status_code != 200:
                    logger.error(
                        f"ALERT: Alpaca position reconciliation failed (HTTP {resp.status_code}) "
                        f"— leaving ledger unchanged."
                    )
                    return []
                data = resp.json()
                broker_positions = data if isinstance(data, list) else []
            except Exception as exc:
                logger.error(
                    f"ALERT: Alpaca position reconciliation error ({exc}) "
                    f"— leaving ledger unchanged."
                )
                return []

            if broker_stop_prices is None and broker_orders_ok is None:
                broker_stop_prices = {}
                try:
                    ord_resp = requests.get(
                        "https://paper-api.alpaca.markets/v2/orders?status=all&limit=100&nested=true",
                        headers=hdrs,
                        timeout=8,
                    )
                    if ord_resp.status_code != 200:
                        logger.error(
                            f"ALERT: Alpaca orders fetch failed (HTTP {ord_resp.status_code}) "
                            f"— leaving ledger stops unchanged."
                        )
                        broker_orders_ok = False
                    else:
                        ord_data = ord_resp.json()
                        if not isinstance(ord_data, list):
                            broker_orders_ok = False
                        else:
                            broker_orders_ok = True
                            active_st = {
                                "held",
                                "new",
                                "accepted",
                                "pending_new",
                                "partially_filled",
                            }
                            for order in ord_data:
                                parent_sym = (
                                    str(order.get("symbol", "")).upper().strip()
                                )
                                for item in [order, *(order.get("legs") or [])]:
                                    if not isinstance(item, dict):
                                        continue
                                    isym = (
                                        str(item.get("symbol") or parent_sym)
                                        .upper()
                                        .strip()
                                    )
                                    if isym not in open_positions:
                                        continue
                                    if str(item.get("type", "")).lower() not in (
                                        "stop",
                                        "stop_limit",
                                    ):
                                        continue
                                    if str(item.get("status", "")).lower() not in (
                                        active_st
                                    ):
                                        continue
                                    try:
                                        sp = float(item.get("stop_price") or 0.0)
                                        lq = float(item.get("qty") or 0.0)
                                    except (TypeError, ValueError):
                                        continue
                                    pos_q = float(open_positions[isym].shares)
                                    if sp > 0 and abs(lq - pos_q) <= 1e-6:
                                        prev_sp = broker_stop_prices.get(isym, 0.0)
                                        if sp > prev_sp:
                                            broker_stop_prices[isym] = round(sp, 4)
                except Exception as exc:
                    logger.error(
                        f"ALERT: Alpaca orders fetch error ({exc}) "
                        f"— leaving ledger stops unchanged."
                    )
                    broker_orders_ok = False

        orders_ok = (
            True
            if broker_orders_ok is None and broker_stop_prices is not None
            else bool(broker_orders_ok)
        )
        if not orders_ok:
            logger.error(
                "ALERT: Broker orders unavailable — leaving all ledger stops unchanged."
            )
            return []

        adjustments: List[Dict[str, Any]] = []
        trigger = float(self.params["breakeven_trigger_atr"])
        sl_mult = float(
            self.params.get("trailing_stop_atr_mult_bull", 3.0)
            if is_macro_bull
            else self.params.get("trailing_stop_atr_mult_bear", 1.5)
        )
        for bp in broker_positions:
            sym = str(bp.get("symbol", "")).upper().strip()
            if sym not in open_positions:
                continue
            raw_entry = bp.get("avg_entry_price")
            if raw_entry is None:
                continue
            try:
                broker_entry = float(raw_entry)
            except (TypeError, ValueError):
                continue
            if broker_entry <= 0:
                continue

            pos = open_positions[sym]
            raw_broker_sl = (broker_stop_prices or {}).get(sym)
            has_broker_stop = False
            broker_stop = 0.0
            if raw_broker_sl is not None:
                try:
                    broker_stop = float(raw_broker_sl)
                    has_broker_stop = broker_stop > 0
                except (TypeError, ValueError):
                    has_broker_stop = False

            entry_changed = abs(broker_entry - pos.entry_price) > 0.01
            old_entry = pos.entry_price
            old_stop = pos.trailing_stop_price
            if entry_changed:
                pos.entry_price = round(broker_entry, 4)

            if has_broker_stop:
                # Confirmed Alpaca stop exists: match EXACT broker stop price.
                pos.trailing_stop_price = round(broker_stop, 4)
                pos.alpaca_stop_price = round(broker_stop, 4)
                pos.alpaca_stop_confirmed = True
                pos.breakeven_locked = (pos.high_water_mark - pos.entry_price) >= (
                    trigger * pos.atr14_entry
                ) and pos.trailing_stop_price >= pos.entry_price - 1e-6
            elif entry_changed:
                # No active stop exists on Alpaca: fall back to regime ATR multiplier and ALERT.
                pos.alpaca_stop_confirmed = False
                if (pos.high_water_mark - pos.entry_price) >= (
                    trigger * pos.atr14_entry
                ):
                    pos.trailing_stop_price = max(
                        pos.trailing_stop_price, pos.entry_price
                    )
                    pos.breakeven_locked = True
                else:
                    pos.breakeven_locked = False
                    pos.trailing_stop_price = round(
                        pos.entry_price - sl_mult * pos.atr14_entry, 4
                    )
                logger.error(
                    f"ALERT: [{sym}] UNPROTECTED — no active stop-loss held on Alpaca; "
                    f"using regime {sl_mult:.1f}x ATR ledger stop ${pos.trailing_stop_price:.2f}."
                )
            else:
                # Entry unchanged and no active stop found on Alpaca -> ALERT clearly.
                pos.alpaca_stop_confirmed = False
                logger.error(
                    f"ALERT: [{sym}] UNPROTECTED — no active stop-loss held on Alpaca."
                )

            if entry_changed or abs(pos.trailing_stop_price - old_stop) > 1e-6:
                adjustments.append(
                    {
                        "ticker": sym,
                        "old_entry": old_entry,
                        "new_entry": pos.entry_price,
                        "breakeven_locked": pos.breakeven_locked,
                        "trailing_stop_price": pos.trailing_stop_price,
                        "alpaca_stop_confirmed": pos.alpaca_stop_confirmed,
                    }
                )
                logger.info(
                    f"[{sym}] Reconciled Canary entry ${old_entry:.2f} -> Alpaca fill ${pos.entry_price:.2f} "
                    f"(breakeven_locked={pos.breakeven_locked}, SL=${pos.trailing_stop_price:.2f}, "
                    f"alpaca_confirmed={pos.alpaca_stop_confirmed})"
                )
        return adjustments

    def predict_calibrated_prob(
        self,
        ticker: str,
        features_series: pd.Series,
        method: Optional[str] = None,
    ) -> float:
        """Compute native XGBoost raw prediction and apply parametric calibration.

        Supports:
        - ``"platt"`` (default): ``sigmoid(slope_A * logit(p_raw) + intercept_B)``
        - ``"prior_shift"`` (opt-in via arg or ``SENTILYZE_CALIBRATION_METHOD``):
          preserves the raw logit slope (1.0) and applies only the intercept shift
          (``prior_shift_parameters.shift_B`` if present, else ``platt_parameters.intercept_B``).
        """
        booster = self.boosters[ticker]
        cal_info = self.calibration_meta[ticker]
        feature_order = cal_info.get("features", CHAMPION_FEATURES_24)

        x_vals = features_series[feature_order].values.astype(np.float32).reshape(1, -1)
        dmatrix = xgb.DMatrix(x_vals, feature_names=feature_order)
        raw_prob = float(booster.predict(dmatrix)[0])

        active_method = (
            (
                method
                or os.getenv("SENTILYZE_CALIBRATION_METHOD")
                or CHAMPION_STRATEGY_PARAMS.get("calibration_method", "platt")
            )
            .strip()
            .lower()
        )

        p_clipped = max(1e-4, min(raw_prob, 1.0 - 1e-4))
        logit_s = math.log(p_clipped / (1.0 - p_clipped))

        if active_method == "prior_shift":
            ps_params = cal_info.get("prior_shift_parameters")
            if not isinstance(ps_params, dict) or "shift_B" not in ps_params:
                raise ValueError(
                    f"Missing prior_shift_parameters.shift_B for {ticker}; refusing to reuse Platt intercept under slope=1.0."
                )
            shift_b = float(ps_params["shift_B"])
            cal_z = logit_s + shift_b
        else:
            # Platt Sigmoid: logit(s) -> P_cal = 1 / (1 + exp(-(A * logit(s) + B)))
            slope_a = cal_info["platt_parameters"]["slope_A"]
            intercept_b = cal_info["platt_parameters"]["intercept_B"]
            cal_z = slope_a * logit_s + intercept_b

        cal_z = max(-20.0, min(20.0, cal_z))
        cal_prob = 1.0 / (1.0 + math.exp(-cal_z))
        return float(np.clip(cal_prob, 0.01, 0.99))

    def _fetch_live_ohlcv(self, ticker: str, use_cache: bool = False) -> pd.DataFrame:
        """Fetch fresh daily OHLCV bars via src.data_ingestion.get_price_history."""
        df = get_price_history(ticker, period="10y", use_cache=use_cache)
        if df is None or df.empty:
            raise ValueError(f"Failed to fetch live OHLCV data for {ticker}")
        df = df.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df.sort_index()

    def evaluate_spy_macro_regime(self) -> Tuple[bool, float, float]:
        """Evaluate live SPY Close vs 200 SMA with 2-year lookback warmup buffer."""
        spy_raw = self._fetch_live_ohlcv("SPY", use_cache=False)

        # Full 2-year warmup from 2020-01-01
        spy_warmup = spy_raw.loc["2020-01-01":].copy()
        spy_warmup["sma200"] = (
            spy_warmup["Close"].rolling(window=200, min_periods=200).mean()
        )

        latest_bar = spy_warmup.dropna(subset=["sma200"]).iloc[-1]
        self._last_spy_bar_date = str(latest_bar.name)[:10]
        close_p = float(latest_bar["Close"])
        sma200_p = float(latest_bar["sma200"])
        is_bull = close_p > sma200_p
        return is_bull, close_p, sma200_p

    def run_daily_session(self, dry_run: Optional[bool] = None) -> Dict[str, Any]:
        """Execute complete daily Canary cycle across all 12 assets."""
        if dry_run is not None:
            self.dry_run = dry_run

        logger.info(
            f"=== Starting Canary Autonomous Session (Dry Run: {self.dry_run}) ==="
        )

        # 1. Macro Regime Gate
        self._last_spy_bar_date = "N/A"
        is_macro_bull, spy_close, spy_sma200 = self.evaluate_spy_macro_regime()
        logger.info(
            f"SPY Macro Gate ({self._last_spy_bar_date}): Close=${spy_close:.2f}, "
            f"SMA200=${spy_sma200:.2f} -> Bull Regime: {is_macro_bull}"
        )

        live_ohlcv_cache: Dict[str, pd.DataFrame] = {}

        def _get_ticker_df(tk: str) -> pd.DataFrame:
            if tk not in live_ohlcv_cache:
                live_ohlcv_cache[tk] = self._fetch_live_ohlcv(tk, use_cache=False)
            return live_ohlcv_cache[tk]

        cash = float(self.state["cash"])
        open_positions = {
            k: CanaryPosition(**v)
            for k, v in self.state.get("open_positions", {}).items()
        }

        if not self.dry_run and open_positions:
            self.reconcile_open_positions_with_alpaca(
                open_positions, is_macro_bull=is_macro_bull
            )

        closed_trades_this_session = []
        executed_orders_this_session = []
        ratcheted_stops_this_session = []
        diagnostic_table = []

        # 2. Process Exits on Open Positions (Take-Profit, Trailing Stop, Breakeven Ratchet)
        holdings_val = 0.0
        tickers_to_close = []

        for ticker, pos in open_positions.items():
            raw_df = _get_ticker_df(ticker)
            latest_bar = raw_df.iloc[-1]

            open_p = float(latest_bar["Open"])
            high_p = float(latest_bar["High"])
            low_p = float(latest_bar["Low"])
            close_p = float(latest_bar["Close"])
            atr14 = float(latest_bar.get("atr", close_p * 0.02))

            # Update High Water Mark & Ratchet Breakeven
            if high_p > pos.high_water_mark:
                pos.high_water_mark = high_p
                # Ratchet to breakeven if price gained +1.0x ATR
                if not pos.breakeven_locked and (
                    pos.high_water_mark - pos.entry_price
                ) >= (self.params["breakeven_trigger_atr"] * pos.atr14_entry):
                    prev_sl = float(pos.trailing_stop_price)
                    prev_locked = bool(pos.breakeven_locked)
                    pos.trailing_stop_price = max(
                        pos.trailing_stop_price, pos.entry_price
                    )
                    pos.breakeven_locked = True
                    ratcheted_stops_this_session.append(
                        {
                            "ticker": ticker,
                            "shares": int(pos.shares),
                            "previous_stop_price": round(prev_sl, 4),
                            "previous_breakeven_locked": prev_locked,
                            "new_stop_price": round(pos.trailing_stop_price, 2),
                        }
                    )
                    logger.info(
                        f"[{ticker}] Breakeven stop ratchet queued at ${pos.entry_price:.2f} "
                        f"(awaiting broker confirmation)"
                    )

            # Check exits
            exit_triggered = False
            exit_price = 0.0
            exit_reason = ""

            if open_p <= pos.trailing_stop_price:
                exit_triggered = True
                exit_price = open_p
                exit_reason = "GAP_DOWN_STOP"
            elif low_p <= pos.trailing_stop_price and high_p >= pos.take_profit_price:
                exit_triggered = True
                exit_price = pos.trailing_stop_price
                exit_reason = "CONFLICT_STOP_FIRST"
            elif low_p <= pos.trailing_stop_price:
                exit_triggered = True
                exit_price = pos.trailing_stop_price
                exit_reason = "INTRADAY_STOP"
            elif high_p >= pos.take_profit_price:
                exit_triggered = True
                exit_price = pos.take_profit_price
                exit_reason = "TAKE_PROFIT"

            if exit_triggered:
                exit_cost_bd = calculate_execution_cost(
                    side="SELL",
                    shares=pos.shares,
                    price=exit_price,
                    half_spread_cs=0.0005,
                    slippage_bps=self.params["slippage_bps"],
                )
                gross_pnl = float(pos.shares) * (exit_price - pos.entry_price)
                total_trade_costs = pos.entry_cost + exit_cost_bd.total_cost
                net_pnl = gross_pnl - total_trade_costs

                cash += (float(pos.shares) * exit_price) - exit_cost_bd.total_cost
                tickers_to_close.append(ticker)

                trade_record = {
                    "trade_id": f"CANARY_{ticker}_{int(datetime.now(timezone.utc).timestamp())}",
                    "ticker": ticker,
                    "side": "SELL",
                    "shares": pos.shares,
                    "entry_price": round(pos.entry_price, 2),
                    "exit_price": round(exit_price, 2),
                    "entry_time": pos.entry_timestamp,
                    "exit_time": datetime.now(timezone.utc).isoformat(),
                    "pnl_gross": round(gross_pnl, 2),
                    "costs": round(total_trade_costs, 2),
                    "pnl_net": round(net_pnl, 2),
                    "exit_reason": exit_reason,
                }
                closed_trades_this_session.append(trade_record)
                logger.info(
                    f"[{ticker}] EXIT TRIGGERED ({exit_reason}): Net PnL = ${net_pnl:,.2f}"
                )
            else:
                pos.current_price = close_p
                pos.mtm_value = float(pos.shares) * close_p
                pos.unrealized_pnl = pos.mtm_value - (
                    float(pos.shares) * pos.entry_price
                )
                holdings_val += pos.mtm_value

        for t in tickers_to_close:
            del open_positions[t]

        current_equity = cash + holdings_val

        # 3. Deliberation and Candidate Evaluation for New Orders
        benzinga_map = self._load_benzinga_sentiment_map(refresh_live=not self.dry_run)
        candidates = []
        for ticker in self.tickers:
            if ticker in open_positions:
                diagnostic_table.append(
                    {
                        "ticker": ticker,
                        "sector": self.sector_map.get(ticker, "UNKNOWN"),
                        "status": "HELD",
                        "close": open_positions[ticker].current_price,
                        "atr_pct": "N/A",
                        "p_up": "N/A",
                        "p_eff": "N/A",
                        "hurdle_decision": "POSITION_OPEN",
                        "admitted": False,
                    }
                )
                continue

            if ticker in self.overfit_blocked_tickers:
                diagnostic_table.append(
                    {
                        "ticker": ticker,
                        "sector": self.sector_map.get(ticker, "UNKNOWN"),
                        "status": "VETO_OVERFIT_GUARD",
                        "close": 0.0,
                        "atr_pct": "N/A",
                        "p_up": "N/A",
                        "p_eff": "N/A",
                        "hurdle_decision": "FAILED_OVERFIT_INTEGRITY_GUARD",
                        "admitted": False,
                    }
                )
                continue

            raw_df = _get_ticker_df(ticker)

            ti = create_technical_indicators(raw_df)
            latest_ti = ti.iloc[-1]
            close_p = float(latest_ti["Close"])
            atr14 = (
                float(latest_ti["atr"])
                if "atr" in latest_ti and not np.isnan(latest_ti["atr"])
                else close_p * 0.02
            )
            atr_pct = atr14 / max(close_p, 1e-4)

            # 1. Model Inference
            p_up = self.predict_calibrated_prob(ticker, latest_ti)

            # 2. Fast-Mode Committee Deliberation (with Benzinga cached catalyst sentiment)
            comm_decision = convene_trading_committee(
                ticker=ticker,
                spot_price=close_p,
                prob_up=p_up,
                sentiment_score=benzinga_map.get(ticker, 0.0),
                rsi_14=float(latest_ti.get("rsi", 50.0)),
                sma_200=float(latest_ti.get("sma200", close_p)),
                return_5d_pct=float(latest_ti.get("return_5d", 0.0)) * 100.0,
                volume_ratio=float(latest_ti.get("volume_ratio", 1.0)),
                range_pos=0.5,
                fast_mode=True,
            )

            v_comm = float(comm_decision["consensus_conviction_pct"]) / 100.0
            p_eff = 0.50 * p_up + 0.50 * v_comm

            # 3. Adaptive 3-Tier Regime Gate (Bull | Bear Defensive Strength | Fast-News Override)
            bz_score = benzinga_map.get(ticker, 0.0)
            asset_sma200 = float(latest_ti.get("sma200", close_p))
            asset_sma50 = float(latest_ti.get("sma50", close_p))
            if not is_macro_bull:
                defensive_ok = (
                    ticker in BEAR_DEFENSIVE_TICKERS and close_p > asset_sma200
                )
                catalyst_override_ok = (
                    bz_score >= 0.12 and close_p > asset_sma50 and p_eff >= 0.58
                )
                if not (defensive_ok or catalyst_override_ok):
                    diagnostic_table.append(
                        {
                            "ticker": ticker,
                            "sector": self.sector_map.get(ticker, "UNKNOWN"),
                            "status": "VETO_MACRO_REGIME",
                            "close": round(close_p, 2),
                            "atr_pct": f"{atr_pct:.2%}",
                            "p_up": round(p_up, 4),
                            "p_eff": round(p_eff, 4),
                            "hurdle_decision": "SPY_BELOW_SMA200",
                            "admitted": False,
                        }
                    )
                    continue

            # 4. Conviction Threshold
            if p_eff < self.params["prob_threshold"]:
                diagnostic_table.append(
                    {
                        "ticker": ticker,
                        "sector": self.sector_map.get(ticker, "UNKNOWN"),
                        "status": "VETO_LOW_CONVICTION",
                        "close": round(close_p, 2),
                        "atr_pct": f"{atr_pct:.2%}",
                        "p_up": round(p_up, 4),
                        "p_eff": round(p_eff, 4),
                        "hurdle_decision": f"P_EFF_{p_eff:.4f}_BELOW_{self.params['prob_threshold']}",
                        "admitted": False,
                    }
                )
                continue

            # 5. Pre-Trade Economic Cost Hurdle Filter (with 1.25% Volatility Floor)
            filter_res = self.cost_filter.evaluate(
                ticker=ticker,
                p_up=p_eff,
                entry_price=close_p,
                atr14=atr14,
                half_spread_cs=0.0005,
            )

            if not filter_res.admitted:
                diagnostic_table.append(
                    {
                        "ticker": ticker,
                        "sector": self.sector_map.get(ticker, "UNKNOWN"),
                        "status": f"VETO_{filter_res.reason}",
                        "close": round(close_p, 2),
                        "atr_pct": f"{atr_pct:.2%}",
                        "p_up": round(p_up, 4),
                        "p_eff": round(p_eff, 4),
                        "hurdle_decision": filter_res.reason,
                        "admitted": False,
                    }
                )
                continue

            insider_veto, insider_boost, insider_sig = self._check_insider_form4_veto(
                ticker
            )
            if insider_veto:
                diagnostic_table.append(
                    {
                        "ticker": ticker,
                        "sector": self.sector_map.get(ticker, "UNKNOWN"),
                        "status": f"VETO_{insider_sig}",
                        "close": round(close_p, 2),
                        "atr_pct": f"{atr_pct:.2%}",
                        "p_up": round(p_up, 4),
                        "p_eff": round(p_eff, 4),
                        "hurdle_decision": insider_sig,
                        "admitted": False,
                    }
                )
                continue

            p_eff_adj = min(0.99, p_eff + insider_boost)
            priority_edge = (p_eff_adj - 0.50) / max(atr_pct, 0.005)
            candidates.append((priority_edge, ticker, p_eff_adj, close_p, atr14))

            diagnostic_table.append(
                {
                    "ticker": ticker,
                    "sector": self.sector_map.get(ticker, "UNKNOWN"),
                    "status": "ADMITTED",
                    "close": round(close_p, 2),
                    "atr_pct": f"{atr_pct:.2%}",
                    "p_up": round(p_up, 4),
                    "p_eff": round(p_eff_adj, 4),
                    "hurdle_decision": (
                        f"CLEARED_HURDLE_{insider_sig}"
                        if insider_boost > 0
                        else "CLEARED_HURDLE"
                    ),
                    "admitted": True,
                }
            )

        # Sort candidates descending by priority edge
        candidates.sort(key=lambda x: x[0], reverse=True)

        # 4. Sizing & Capital Allocation under Sector and Adaptive Gross Exposure Caps
        effective_gross_cap = (
            self.params["max_gross_leverage"] if is_macro_bull else 0.30
        )
        bear_size_scale = 1.0 if is_macro_bull else 0.50
        for priority_edge, ticker, p_eff, close_p, atr14 in candidates:
            current_gross_exposure = holdings_val / max(current_equity, 1.0)
            if current_gross_exposure >= effective_gross_cap:
                logger.warning(
                    f"[{ticker}] Vetoed: Gross leverage {current_gross_exposure:.2%} >= ceiling {effective_gross_cap:.0%}"
                )
                continue

            if not self.dry_run:
                cro_ok, cro_res = self._full_cro_signoff(ticker, close_p, p_eff)
                if not cro_ok:
                    logger.warning(f"[{ticker}] Vetoed by Full 5-Agent CRO: {cro_res}")
                    continue

            candidate_sector = self.sector_map.get(ticker, "OTHER")
            current_sector_val = sum(
                p.mtm_value
                for p in open_positions.values()
                if self.sector_map.get(p.ticker, "OTHER") == candidate_sector
            )
            if (current_sector_val / max(current_equity, 1.0)) >= self.params[
                "max_single_sector_pct"
            ]:
                logger.warning(
                    f"[{ticker}] Vetoed: Sector {candidate_sector} exposure >= "
                    f"{self.params['max_single_sector_pct']:.0%} cap"
                )
                continue

            # Targets (tighter 1.5x ATR stop in Bear Regime, 3.0x ATR in Bull Regime)
            sl_mult = (
                self.params["trailing_stop_atr_mult_bull"]
                if is_macro_bull
                else self.params["trailing_stop_atr_mult_bear"]
            )
            initial_sl = close_p - (sl_mult * atr14)
            initial_tp = close_p + (self.params["take_profit_atr_mult"] * atr14)

            shares = calculate_risk_constrained_shares(
                ticker=ticker,
                entry_price=close_p,
                stop_loss_price=initial_sl,
                total_equity=current_equity,
                available_cash=cash - self.params["min_cash_buffer"],
                risk_fraction=self.params["risk_fraction"],
                max_position_equity_pct=self.params["max_single_position_pct"],
                cash_buffer=self.params["cash_moat"],
                slippage_buffer_pct=self.params["slippage_bps"] * 1e-4,
                atr14=atr14,
                gamma_gap=self.params["gamma_gap"],
            )
            if bear_size_scale < 1.0 and shares > 1:
                shares = max(1, int(math.floor(shares * bear_size_scale)))

            # Enforce Adaptive Gross Leverage and Sector Cap limits on proposed position size
            max_allowed_gross_val = (
                effective_gross_cap * current_equity
            ) - holdings_val
            max_allowed_sector_val = (
                self.params["max_single_sector_pct"] * current_equity
            ) - current_sector_val
            max_allowed_capital = min(max_allowed_gross_val, max_allowed_sector_val)
            # Enforce 20% semiconductor/AI sub-cap (v5.0 RFC)
            semi_cap = float(self.params.get("max_semiconductor_sub_cap_pct", 0.20))
            if ticker in SEMICONDUCTOR_TICKERS:
                semi_val = sum(
                    p.mtm_value
                    for tk, p in open_positions.items()
                    if tk in SEMICONDUCTOR_TICKERS
                )
                max_allowed_semi_val = (semi_cap * current_equity) - semi_val
                if max_allowed_semi_val <= 0:
                    logger.warning(
                        f"[{ticker}] Rejected: Semiconductor sub-cap ({semi_cap:.0%}) reached."
                    )
                    continue
                max_allowed_capital = min(max_allowed_capital, max_allowed_semi_val)

            if max_allowed_capital <= 0:
                continue

            max_cap_shares = int(math.floor(max_allowed_capital / max(close_p, 1e-4)))
            shares = min(shares, max_cap_shares)

            if shares <= 0:
                continue

            entry_cost_bd = calculate_execution_cost(
                side="BUY",
                shares=shares,
                price=close_p,
                half_spread_cs=0.0005,
                slippage_bps=self.params["slippage_bps"],
            )
            total_entry_capital = (float(shares) * close_p) + entry_cost_bd.total_cost

            if total_entry_capital > (cash - self.params["min_cash_buffer"]):
                spendable = max(0.0, cash - self.params["min_cash_buffer"])
                shares = int(
                    math.floor(
                        spendable
                        / (
                            close_p
                            * (1.0 + (self.params["slippage_bps"] * 1e-4) + 0.0005)
                        )
                    )
                )
                if shares <= 0:
                    continue
                entry_cost_bd = calculate_execution_cost(
                    side="BUY",
                    shares=shares,
                    price=close_p,
                    half_spread_cs=0.0005,
                    slippage_bps=self.params["slippage_bps"],
                )
                total_entry_capital = (
                    float(shares) * close_p
                ) + entry_cost_bd.total_cost

            cash -= total_entry_capital
            holdings_val += float(shares) * close_p

            new_pos = CanaryPosition(
                ticker=ticker,
                shares=shares,
                entry_price=close_p,
                entry_timestamp=datetime.now(timezone.utc).isoformat(),
                trailing_stop_price=initial_sl,
                take_profit_price=initial_tp,
                atr14_entry=atr14,
                entry_cost=entry_cost_bd.total_cost,
                current_price=close_p,
                mtm_value=float(shares) * close_p,
                unrealized_pnl=0.0,
                high_water_mark=close_p,
                breakeven_locked=False,
            )
            open_positions[ticker] = new_pos

            order_record = {
                "ticker": ticker,
                "shares": shares,
                "entry_price": round(close_p, 2),
                "allocated_capital": round(total_entry_capital, 2),
                "initial_sl": round(initial_sl, 2),
                "initial_tp": round(initial_tp, 2),
                "costs": round(entry_cost_bd.total_cost, 2),
            }
            executed_orders_this_session.append(order_record)
            logger.info(
                f"[{ticker}] ORDER ALLOCATED: {shares} shares @ ${close_p:.2f} (${total_entry_capital:,.2f})"
            )

        # 5. Ledger State Update & Persistence
        total_realized_net = float(self.state.get("net_realized_pnl", 0.0)) + sum(
            t["pnl_net"] for t in closed_trades_this_session
        )
        total_realized_gross = float(self.state.get("gross_realized_pnl", 0.0)) + sum(
            t["pnl_gross"] for t in closed_trades_this_session
        )
        total_frictions = float(self.state.get("total_frictions_paid", 0.0)) + sum(
            t["costs"] for t in closed_trades_this_session
        )

        final_equity = cash + sum(p.mtm_value for p in open_positions.values())
        holdings_total = sum(p.mtm_value for p in open_positions.values())
        gross_exposure = holdings_total / max(final_equity, 1.0)

        history = list(self.state.get("history", []))
        history_entry = {
            "date": self._last_spy_bar_date,
            "total_equity": round(final_equity, 2),
            "cash": round(cash, 2),
            "holdings_value": round(holdings_total, 2),
            "gross_exposure": round(gross_exposure, 4),
            "net_realized_pnl": round(total_realized_net, 2),
            "spy_bull": is_macro_bull,
        }
        if history and history[-1].get("date") == self._last_spy_bar_date:
            history[-1] = history_entry
        else:
            history.append(history_entry)

        updated_state = {
            "version": "v4_1_canary",
            "manifest_ref": self.state.get(
                "manifest_ref", "models/production_v4_1/manifest.json"
            ),
            "last_session_timestamp": datetime.now(timezone.utc).isoformat(),
            "initial_cash": self.initial_cash,
            "cash": round(cash, 2),
            "total_equity": round(final_equity, 2),
            "gross_exposure": round(gross_exposure, 4),
            "net_realized_pnl": round(total_realized_net, 2),
            "gross_realized_pnl": round(total_realized_gross, 2),
            "total_frictions_paid": round(total_frictions, 2),
            "closed_trades_count": int(self.state.get("closed_trades_count", 0))
            + len(closed_trades_this_session),
            "open_positions": {k: asdict(v) for k, v in open_positions.items()},
            "history": history,
        }

        if not self.dry_run:
            self._save_ledger(updated_state)
            try:
                brain_payload = {
                    "engine": "CANARY_V4_1",
                    "timestamp": updated_state["last_session_timestamp"],
                    "latest_bar_date": self._last_spy_bar_date,
                    "portfolio_equity": round(final_equity, 2),
                    "cash_balance": round(cash, 2),
                    "gross_exposure": round(gross_exposure, 4),
                    "spy_bull": is_macro_bull,
                    "admitted_count": sum(
                        1 for d in diagnostic_table if d.get("admitted")
                    ),
                    "buys": executed_orders_this_session,
                    "closed_exits": closed_trades_this_session,
                    "benzinga_headlines": self._fetch_live_benzinga_headlines(limit=8),
                }
                CANARY_BRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(CANARY_BRAIN_PATH, "w", encoding="utf-8") as bf:
                    json.dump(brain_payload, bf, indent=2)
            except Exception as exc:
                logger.warning(f"Failed to persist Canary brain telemetry: {exc}")
            if closed_trades_this_session:
                with open(self.trades_path, "a", encoding="utf-8") as f:
                    for t in closed_trades_this_session:
                        f.write(
                            f"{t['trade_id']},{t['ticker']},{t['side']},{t['shares']},"
                            f"{t['entry_price']},{t['exit_price']},{t['entry_time']},{t['exit_time']},"
                            f"{t['pnl_gross']},{t['costs']},{t['pnl_net']},{t['exit_reason']}\n"
                        )

        self.state = updated_state

        return {
            "session_timestamp": datetime.now(timezone.utc).isoformat(),
            "latest_bar_date": self._last_spy_bar_date,
            "dry_run": self.dry_run,
            "macro_regime": {
                "is_bull": is_macro_bull,
                "spy_close": round(spy_close, 2),
                "spy_sma200": round(spy_sma200, 2),
                "latest_bar_date": self._last_spy_bar_date,
            },
            "portfolio_summary": {
                "cash": round(cash, 2),
                "holdings_value": round(
                    sum(p.mtm_value for p in open_positions.values()), 2
                ),
                "total_equity": round(final_equity, 2),
                "gross_exposure": round(gross_exposure, 4),
                "open_positions_count": len(open_positions),
            },
            "closed_trades": closed_trades_this_session,
            "executed_orders": executed_orders_this_session,
            "ratcheted_stops": ratcheted_stops_this_session,
            "diagnostic_table": diagnostic_table,
        }


def get_canary_telemetry(
    portfolio_path: Path = CANARY_PORTFOLIO_PATH,
    trades_path: Path = CANARY_TRADES_PATH,
) -> Dict[str, Any]:
    """Compute live Canary Production Desk (v4.1) telemetry & 4 graduation gates."""
    from src.statistical_testing import calculate_probabilistic_sharpe_ratio

    p_path = Path(portfolio_path)
    t_path = Path(trades_path)

    if not p_path.exists():
        return {"status": "NOT_INITIALIZED", "error": f"Missing {p_path}"}

    with open(p_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    initial_cash = float(state.get("initial_cash", 70000.0))
    cash = float(state.get("cash", initial_cash))
    total_equity = float(state.get("total_equity", cash))
    gross_exposure = float(state.get("gross_exposure", 0.0))
    net_realized_pnl = float(state.get("net_realized_pnl", 0.0))

    raw_positions = state.get("open_positions", {})
    open_positions = []
    sector_values: Dict[str, float] = {}
    holdings_value = 0.0
    unrealized_pnl = 0.0

    for ticker, pos in raw_positions.items():
        sector = GICS_SECTOR_MAP.get(ticker, "OTHER")
        mtm = float(pos.get("mtm_value", 0.0))
        upnl = float(pos.get("unrealized_pnl", 0.0))
        holdings_value += mtm
        unrealized_pnl += upnl
        sector_values[sector] = sector_values.get(sector, 0.0) + mtm
        open_positions.append(
            {
                "ticker": ticker,
                "sector": sector,
                "shares": int(pos.get("shares", 0)),
                "entry_price": float(pos.get("entry_price", 0.0)),
                "current_price": float(pos.get("current_price", 0.0)),
                "mtm_value": mtm,
                "unrealized_pnl": upnl,
                "trailing_stop_price": float(pos.get("trailing_stop_price", 0.0)),
                "take_profit_price": float(pos.get("take_profit_price", 0.0)),
                "breakeven_locked": bool(pos.get("breakeven_locked", False)),
                "high_water_mark": float(pos.get("high_water_mark", 0.0)),
            }
        )

    sector_exposure = {
        sec: {
            "value": round(val, 2),
            "pct": round(val / max(total_equity, 1.0), 4),
            "cap_pct": float(
                CHAMPION_STRATEGY_PARAMS.get("max_single_sector_pct", 0.30)
            ),
            "within_cap": (val / max(total_equity, 1.0))
            <= float(CHAMPION_STRATEGY_PARAMS.get("max_single_sector_pct", 0.30))
            + 1e-5,
        }
        for sec, val in sorted(sector_values.items())
    }

    closed_trades = []
    if t_path.exists():
        try:
            df_trades = pd.read_csv(t_path)
            if not df_trades.empty:
                closed_trades = df_trades.to_dict(orient="records")
        except Exception as e:
            logger.warning(f"Could not read canary trades CSV: {e}")

    # 4 Real-Money Graduation Gates (120-day forward window)
    cumulative_net_pnl = round(total_equity - initial_cash, 2)
    history = state.get("history", [])

    if closed_trades:
        pnls = [float(t.get("pnl_net", 0.0)) for t in closed_trades]
        wins = sum(p for p in pnls if p > 0)
        losses = abs(sum(p for p in pnls if p < 0))
        profit_factor = (
            round(wins / losses, 2) if losses > 0 else (99.0 if wins > 0 else 0.0)
        )
    else:
        profit_factor = 0.0

    if len(history) >= 2:
        eq_series = [initial_cash] + [
            float(h.get("total_equity", initial_cash)) for h in history
        ]
        eq_arr = np.asarray(eq_series, dtype=float)
        peaks = np.maximum.accumulate(eq_arr)
        dds = (peaks - eq_arr) / np.maximum(peaks, 1.0)
        max_drawdown = round(float(np.max(dds)), 4)

        daily_rets = np.diff(eq_arr) / np.maximum(eq_arr[:-1], 1.0)
        forward_psr = (
            round(
                calculate_probabilistic_sharpe_ratio(daily_rets, benchmark_sharpe=0.0),
                4,
            )
            if len(daily_rets) >= 3
            else 0.50
        )
        psr_ready = len(daily_rets) >= 3
    elif closed_trades:
        pnls = [float(t.get("pnl_net", 0.0)) for t in closed_trades]
        eq_curve = [initial_cash]
        for p in pnls:
            eq_curve.append(eq_curve[-1] + p)
        eq_arr = np.asarray(eq_curve, dtype=float)
        peaks = np.maximum.accumulate(eq_arr)
        dds = (peaks - eq_arr) / np.maximum(peaks, 1.0)
        max_drawdown = round(float(np.max(dds)), 4)

        trade_rets = [p / initial_cash for p in pnls]
        forward_psr = round(
            calculate_probabilistic_sharpe_ratio(trade_rets, benchmark_sharpe=0.0), 4
        )
        psr_ready = len(closed_trades) >= 3
    else:
        max_drawdown = max(0.0, round((initial_cash - total_equity) / initial_cash, 4))
        forward_psr = 0.50
        psr_ready = False

    return {
        "status": "ACTIVE",
        "version": state.get("version", "v4_1_canary"),
        "last_session_timestamp": state.get(
            "last_session_timestamp", state.get("initialized_at")
        ),
        "trading_days_logged": len(history),
        "initial_cash": round(initial_cash, 2),
        "cash": round(cash, 2),
        "holdings_value": round(holdings_value, 2),
        "total_equity": round(total_equity, 2),
        "gross_exposure": round(gross_exposure, 4),
        "net_realized_pnl": round(net_realized_pnl, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "cumulative_net_pnl": cumulative_net_pnl,
        "open_positions": open_positions,
        "sector_exposure": sector_exposure,
        "closed_trades_count": len(closed_trades),
        "closed_trades": closed_trades,
        "graduation_gates": {
            "cumulative_net_pnl": {
                "value": cumulative_net_pnl,
                "target": "> $0.00",
                "passed": cumulative_net_pnl > 0.0,
            },
            "max_drawdown": {
                "value": max_drawdown,
                "target": "< 13.80%",
                "passed": max_drawdown < 0.1380,
            },
            "profit_factor": {
                "value": profit_factor,
                "target": ">= 1.25",
                "passed": profit_factor >= 1.25,
            },
            "forward_psr": {
                "value": forward_psr,
                "target": ">= 0.90",
                "passed": forward_psr >= 0.90 and psr_ready,
            },
        },
    }
