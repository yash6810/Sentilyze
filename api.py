"""
Sentilyze v5.0 Production REST API (FastAPI).

Endpoints:
- GET /                 : Service info, version, and endpoint directory
- GET /health           : Liveness + model artifact readiness check
- GET /api/v1/regime    : SPY vs SMA200 macro regime shield (public)
- GET /api/v1/ranker    : 3-seed 1K U.S. Liquid Ranker shadow Top-30 & allocation mix (public)
- GET /api/v1/universe  : All 45 production Option B / crypto models metadata (public)
- GET /api/v1/predict   : Single-ticker XGBoost inference + TreeSHAP top-5 (public, 20 req/min/IP)
- GET /api/v1/portfolio : Live Alpaca Paper balances, positions & sector caps (protected; fails closed)
- GET /canary/status    : Canary ledger & graduation gate telemetry (protected; fails closed)

Security:
- Protected endpoints (`/api/v1/portfolio`, `/canary/status`) deny access (403) when
  `SENTILYZE_API_KEY` is not configured, and require a matching `X-API-Key` (401) when set.
- `ALLOWED_ORIGINS` defaults to empty (no cross-origin browser access unless explicitly configured).
- `/api/v1/predict` (and `/predict` alias) enforces a 20 req/min per-IP sliding-window rate limit.
- Zero pickle/joblib, zero torch/transformers/shap, zero stack traces, zero synthetic balances.
- Paper-trading research microservice only — not financial advice.
"""

from __future__ import annotations

import collections
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import xgboost as xgb
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config import (
    CRYPTO_PRODUCTION_TICKERS,
    FEATURES,
    GICS_SECTOR_MAP,
    UNIFIED_PORTFOLIO_TICKERS,
)
from src.modeling import get_prediction_on_latest_data, load_model
from src.preprocessing import preprocess_data
from src.utils import get_logger, safe_path_join, sanitize_filename

logger = get_logger(__name__)

TICKER_RE = re.compile(r"^[A-Z0-9.\-]{1,12}$")
PREDICT_RATE_LIMIT = 20
PREDICT_RATE_WINDOW_SEC = 60.0
_MAX_RATE_BUCKETS = 10_000

app = FastAPI(
    title="Sentilyze Quant API",
    description=(
        "Production REST microservice for Sentilyze v5.0 (paper trading research only, "
        "not financial advice): SPY regime shield, 45-asset Option B model calibration, "
        "1K U.S. Liquid Ranker shadow picks, and single-ticker XGBoost + native TreeSHAP "
        "inference."
    ),
    version="5.0.0",
)

# Empty by default — no cross-origin access unless ALLOWED_ORIGINS is explicitly set.
_raw_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["X-API-Key", "Content-Type"],
    )

SUPPORTED_TICKERS = list(UNIFIED_PORTFOLIO_TICKERS)
MANIFEST_PATH = Path("models") / "production_v4_1" / "manifest.json"
RANKER_LATEST_PATH = Path("results") / "us_ranker_latest.json"

_rate_lock = threading.Lock()
_predict_hits: Dict[str, Deque[float]] = {}


def _reset_rate_limiter() -> None:
    """Clear rate-limit buckets (used by tests)."""
    with _rate_lock:
        _predict_hits.clear()


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        first = xff.split(",", 1)[0].strip()
        if first and len(first) <= 64:
            return first
    if request.client and request.client.host:
        return str(request.client.host)[:64]
    return "unknown"


def _enforce_predict_rate_limit(request: Request) -> None:
    """Sliding-window 20 requests/minute/IP limiter for public inference endpoints."""
    now = time.monotonic()
    cutoff = now - PREDICT_RATE_WINDOW_SEC
    ip = _client_ip(request)
    with _rate_lock:
        if len(_predict_hits) >= _MAX_RATE_BUCKETS and ip not in _predict_hits:
            stale_keys = [
                k for k, dq in _predict_hits.items() if not dq or dq[-1] <= cutoff
            ]
            for k in stale_keys:
                _predict_hits.pop(k, None)
            if len(_predict_hits) >= _MAX_RATE_BUCKETS:
                oldest_key = min(
                    _predict_hits,
                    key=lambda k: _predict_hits[k][-1] if _predict_hits[k] else 0.0,
                )
                _predict_hits.pop(oldest_key, None)

        bucket = _predict_hits.setdefault(ip, collections.deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= PREDICT_RATE_LIMIT:
            retry_after = max(1, int(PREDICT_RATE_WINDOW_SEC - (now - bucket[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded: maximum 20 requests per minute per IP.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


def _require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Fail-closed auth guard for private endpoints (403 if unconfigured, 401 if invalid)."""
    expected = os.getenv("SENTILYZE_API_KEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=403,
            detail="Endpoint disabled: SENTILYZE_API_KEY is not configured.",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header.",
        )


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Failed reading {path}: {exc}")
        return None


@app.exception_handler(Exception)
async def _unhandled_exception_handler(
    _request: Request, exc: Exception
) -> JSONResponse:
    """Never expose stack traces or raw internal exception strings to callers."""
    logger.exception(f"Unhandled API exception: {type(exc).__name__}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )


class FeatureContribution(BaseModel):
    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature input value")
    shap_value: float = Field(
        ..., description="Exact TreeSHAP attribution impact on prediction (margin)"
    )


class PredictionResponse(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol")
    signal: str = Field(..., description="Trading signal: BUY, SELL, or HOLD")
    prediction: int = Field(
        ..., description="Binary directional prediction: 1 (Up) or 0 (Down)"
    )
    confidence: float = Field(
        ..., description="Predicted probability of positive momentum"
    )
    rsi: float = Field(..., description="Current 14-period RSI indicator")
    trend: str = Field(
        ..., description="Macro trend relative to 200-day SMA: Bullish or Bearish"
    )
    top_features: List[FeatureContribution] = Field(
        ..., description="Top contributing features by TreeSHAP attribution magnitude"
    )
    metadata: Dict[str, Any] = Field(
        ..., description="Execution metadata and pipeline information"
    )


@app.get("/", tags=["Info"])
def root() -> Dict[str, Any]:
    return {
        "service": "Sentilyze Quant API",
        "version": "5.0.0",
        "disclaimer": "Paper trading research only — not financial advice.",
        "supported_tickers": SUPPORTED_TICKERS,
        "auth_enabled": bool(os.getenv("SENTILYZE_API_KEY", "").strip()),
        "endpoints": {
            "health": "/health",
            "regime": "/api/v1/regime",
            "ranker": "/api/v1/ranker",
            "universe": "/api/v1/universe",
            "predict": "/api/v1/predict?ticker=NVDA",
            "portfolio": "/api/v1/portfolio (API key required; disabled if unset)",
            "canary_status": "/canary/status (API key required; disabled if unset)",
            "docs": "/docs",
        },
        "docs": "/docs",
    }


@app.get("/health", tags=["Monitoring"])
def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "service": "sentilyze-api",
        "version": "5.0.0",
        "artifacts": {
            "option_b_manifest": MANIFEST_PATH.exists(),
            "us_ranker_latest": RANKER_LATEST_PATH.exists(),
        },
    }


@app.get(
    "/api/v1/portfolio",
    tags=["Live Account"],
    dependencies=[Depends(_require_api_key)],
)
def get_live_portfolio() -> Dict[str, Any]:
    """Return live Alpaca Paper balances, positions & sector exposure (protected)."""
    if not (os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY")):
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: Broker credentials not configured.",
        )
    try:
        from src.alpaca_broker import AlpacaBrokerBridge

        broker = AlpacaBrokerBridge(is_paper=True)
        account = broker.get_account_summary()
        if account.get("status") != "CONNECTED":
            raise HTTPException(
                status_code=503,
                detail="DATA_UNAVAILABLE: Broker unavailable.",
            )
        positions = broker.get_open_positions() or []
        equity = float(account.get("equity") or 0.0)
        cash = float(account.get("cash") or 0.0)
        bp = float(account.get("buying_power") or 0.0)
        unrealized = round(
            sum(float(p.get("unrealized_pl", 0.0)) for p in positions), 2
        )
        sec_totals: Dict[str, float] = {}
        for p in positions:
            sym = str(p.get("symbol", "")).upper()
            sec = GICS_SECTOR_MAP.get(sym, "OTHER")
            sec_totals[sec] = sec_totals.get(sec, 0.0) + float(
                p.get("market_value", 0.0)
            )
        sector_exposure_pct = (
            {
                k: round(v / equity * 100.0, 2)
                for k, v in sorted(sec_totals.items(), key=lambda kv: -kv[1])
            }
            if equity > 0
            else {}
        )
        cap_breaches = [k for k, pct in sector_exposure_pct.items() if pct > 30.0]
        return {
            "status": "LIVE",
            "is_paper": True,
            "equity": round(equity, 2),
            "cash": round(cash, 2),
            "buying_power": round(bp, 2),
            "unrealized_pl": unrealized,
            "gross_exposure_pct": (
                round(max(0.0, equity - cash) / equity * 100.0, 2)
                if equity > 0
                else 0.0
            ),
            "sector_exposure_pct": sector_exposure_pct,
            "sector_cap_breaches": cap_breaches,
            "positions": positions,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Portfolio endpoint error: {type(exc).__name__}")
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: Broker service error.",
        )


@app.get("/api/v1/regime", tags=["Market Regime"])
def get_market_regime() -> Dict[str, Any]:
    """Return SPY vs SMA200 macro regime status from latest ranker snapshot."""
    rk = _read_json_safe(RANKER_LATEST_PATH)
    if not rk:
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: Regime snapshot unavailable.",
        )
    bull = bool(rk.get("spy_bull", False))
    return {
        "status": "OK",
        "regime": "BULL" if bull else "DEFENSIVE",
        "spy_bull": bull,
        "spy_close": rk.get("spy_close"),
        "spy_sma200": rk.get("spy_sma200"),
        "latest_bar_date": rk.get("latest_bar_date"),
        "target_allocation": rk.get("target_allocation", {}),
    }


@app.get("/api/v1/ranker", tags=["US Liquid Ranker (1K)"])
def get_us_ranker() -> Dict[str, Any]:
    """Return 3-seed bagged 1K U.S. Liquid Ranker shadow-only Top-30 & benchmark."""
    data = _read_json_safe(RANKER_LATEST_PATH)
    if not data:
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: Ranker snapshot unavailable.",
        )
    return data


@app.get("/api/v1/universe", tags=["Production Models"])
def get_universe_models() -> Dict[str, Any]:
    """Return calibration, Overfit Guard, and SHA-256 metadata for all production models."""
    manifest = _read_json_safe(MANIFEST_PATH)
    if not manifest:
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: Model manifest unavailable.",
        )
    items = []
    for t in list(UNIFIED_PORTFOLIO_TICKERS) + list(CRYPTO_PRODUCTION_TICKERS):
        is_crypto = t in CRYPTO_PRODUCTION_TICKERS
        art = (
            manifest.get("crypto_artifacts", {}).get(t, {})
            if is_crypto
            else manifest.get("artifacts", {}).get(t, {})
        )
        items.append(
            {
                "ticker": t,
                "asset_class": "CRYPTO" if is_crypto else "EQUITY",
                "sector": "CRYPTO" if is_crypto else GICS_SECTOR_MAP.get(t, "EQUITY"),
                "oof_brier": art.get("oof_brier"),
                "oof_ece": art.get("oof_ece"),
                "platt_slope_a": art.get("slope_A"),
                "overfit_gap": art.get("overfit_gap"),
                "overfit_guard_passed": bool(art.get("overfit_guard_passed", False)),
                "training_end_date": art.get("training_end_date"),
                "xgb_sha256": art.get("xgb_model", {}).get("sha256", "")[:12],
            }
        )
    return {
        "version": manifest.get("version", "v4_1_production"),
        "count": len(items),
        "guard_passed_count": sum(1 for x in items if x["overfit_guard_passed"]),
        "models": items,
    }


@app.get(
    "/canary/status",
    tags=["Canary Production Desk"],
    dependencies=[Depends(_require_api_key)],
)
def canary_status() -> Dict[str, Any]:
    """Returns Canary ledger & graduation gate telemetry (protected)."""
    try:
        from src.canary_trader import get_canary_telemetry

        return get_canary_telemetry()
    except Exception as exc:
        logger.error(f"Canary status error: {type(exc).__name__}")
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: Canary telemetry unavailable.",
        )


def _compute_tree_shap(model: Any, latest_features: Any) -> List[float]:
    """Compute exact TreeSHAP feature attributions using XGBoost native pred_contribs."""
    booster = model.get_booster()
    dmat = xgb.DMatrix(latest_features, feature_names=FEATURES)
    contribs = booster.predict(dmat, pred_contribs=True)
    # Last column is the bias/expected value term; drop it to keep per-feature impacts.
    return [float(v) for v in contribs[0, :-1]]


@app.get(
    "/api/v1/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    dependencies=[Depends(_enforce_predict_rate_limit)],
)
@app.get(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    dependencies=[Depends(_enforce_predict_rate_limit)],
)
def predict(
    ticker: str = Query(
        ...,
        min_length=1,
        max_length=12,
        description="Stock ticker symbol (e.g. NVDA, AAPL, MSFT)",
    ),
    use_cache: bool = Query(
        True, description="Whether to favor cached data for fast response"
    ),
) -> PredictionResponse:
    """
    Runs single-ticker XGBoost inference + native TreeSHAP feature attributions.
    Public endpoint, rate-limited to 20 requests/minute/IP.
    """
    candidate = ticker.strip().upper()
    if not TICKER_RE.fullmatch(candidate):
        raise HTTPException(
            status_code=400,
            detail="Invalid ticker format. Use 1-12 characters: A-Z, 0-9, '.', or '-'.",
        )
    ticker_upper = sanitize_filename(candidate)
    if ticker_upper != candidate:
        raise HTTPException(
            status_code=400,
            detail="Invalid ticker format. Use 1-12 characters: A-Z, 0-9, '.', or '-'.",
        )

    prod_model_path = safe_path_join(
        "models", "production_v4_1", f"{ticker_upper}_xgb.json"
    )
    legacy_model_path = safe_path_join("models", f"{ticker_upper}_model.json")

    if os.path.exists(prod_model_path):
        model_path = prod_model_path
    elif os.path.exists(legacy_model_path):
        model_path = legacy_model_path
    else:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Trained model for ticker '{ticker_upper}' not found. "
                f"Supported tickers: {SUPPORTED_TICKERS}"
            ),
        )

    try:
        features_df, price_hist, _news_df = preprocess_data(
            ticker_upper, use_cache=use_cache
        )
        if features_df.empty:
            raise HTTPException(
                status_code=503,
                detail=f"DATA_UNAVAILABLE: Insufficient market data for {ticker_upper}.",
            )

        model = load_model(model_path)
        latest_features = features_df.iloc[-1:][FEATURES]

        _pred, conf = get_prediction_on_latest_data(model, latest_features, FEATURES)
        confidence = float(conf[0][1])
        rsi = float(price_hist["rsi"].iloc[-1])
        sma200 = float(price_hist["sma200"].iloc[-1])
        latest_close = float(price_hist["Close"].iloc[-1])
        trend = "Bullish" if latest_close > sma200 else "Bearish"

        if confidence > 0.50 and rsi < 70:
            signal = "BUY"
            final_pred = 1
        elif confidence <= 0.50:
            signal = "SELL"
            final_pred = 0
        else:
            signal = "HOLD"
            final_pred = 0

        shap_vec = _compute_tree_shap(model, latest_features)
        contributions = [
            FeatureContribution(
                feature=feat_name,
                value=round(float(latest_features[feat_name].iloc[0]), 4),
                shap_value=round(float(shap_val), 4),
            )
            for feat_name, shap_val in zip(FEATURES, shap_vec)
        ]
        top_features = sorted(
            contributions, key=lambda c: abs(c.shap_value), reverse=True
        )[:5]

        return PredictionResponse(
            ticker=ticker_upper,
            signal=signal,
            prediction=final_pred,
            confidence=round(confidence, 4),
            rsi=round(rsi, 2),
            trend=trend,
            top_features=top_features,
            metadata={
                "model_type": "XGBClassifier (Native JSON)",
                "attribution_method": "xgboost_pred_contribs (exact TreeSHAP)",
                "sentiment_model": "EventClassifierModel (zero-transformers)",
                "model_file": os.path.basename(model_path),
                "cached": use_cache,
                "data_points": len(features_df),
                "disclaimer": "Paper trading research only — not financial advice.",
            },
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Inference error for {ticker_upper}: {type(exc).__name__}")
        raise HTTPException(
            status_code=500,
            detail="Prediction pipeline failure.",
        )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", os.getenv("API_HOST", "0.0.0.0"))  # nosec B104
    port = int(os.getenv("PORT", os.getenv("API_PORT", "8000")))
    uvicorn.run(app, host=host, port=port, workers=1)
