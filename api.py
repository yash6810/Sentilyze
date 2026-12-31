"""
Sentilyze v5.0 Production REST API (FastAPI).

Endpoints:
- GET /                 : Service info, version, and endpoint directory
- GET /health           : Liveness + model artifact readiness check
- GET /api/v1/portfolio : Live Alpaca Paper ([REDACTED_ALPACA_ACCOUNT_ID]) balances, positions & sector caps (fail-closed 503)
- GET /api/v1/regime    : SPY vs SMA200 macro regime shield
- GET /api/v1/ranker    : 3-seed 1K U.S. Liquid Ranker shadow Top-30 & allocation mix
- GET /api/v1/universe  : All 45 production Option B / crypto models (Brier, ECE, Guard, SHA-256)
- GET /api/v1/predict   : Single-ticker XGBoost inference + SHAP top-5 (aliased at /predict)
- GET /canary/status    : Backward-compatible Canary ledger & graduation gate telemetry

Security:
- Optional timing-safe `X-API-Key` auth when `SENTILYZE_API_KEY` env var is set.
- Safe CORS via `ALLOWED_ORIGINS` (comma-separated); never pairs `*` with credentials.
- Zero pickle/joblib, zero synthetic fallback balances.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

import shap
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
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

app = FastAPI(
    title="Sentilyze Quant API",
    description=(
        "Production REST microservice for Sentilyze v5.0: live Alpaca Paper ([REDACTED_ALPACA_ACCOUNT_ID]) "
        "portfolio telemetry, 40-stock Option B model calibration, 1K U.S. Liquid Ranker "
        "shadow picks, and single-ticker XGBoost + SHAP inference."
    ),
    version="5.0.0",
)

_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] or ["*"]
_allow_creds = _origins != ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_allow_creds,
    allow_methods=["GET"],
    allow_headers=["*"],
)

SUPPORTED_TICKERS = list(UNIFIED_PORTFOLIO_TICKERS)
MANIFEST_PATH = Path("models") / "production_v4_1" / "manifest.json"
RANKER_LATEST_PATH = Path("results") / "us_ranker_latest.json"


def _verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Enforce X-API-Key only when SENTILYZE_API_KEY is configured in environment."""
    expected = os.getenv("SENTILYZE_API_KEY", "").strip()
    if not expected:
        return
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


class FeatureContribution(BaseModel):
    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature input value")
    shap_value: float = Field(..., description="SHAP attribution impact on prediction")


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
        ..., description="Top contributing features by SHAP attribution magnitude"
    )
    metadata: Dict[str, Any] = Field(
        ..., description="Execution metadata and pipeline information"
    )


@app.get("/", tags=["Info"])
def root() -> Dict[str, Any]:
    return {
        "service": "Sentilyze Quant API",
        "version": "5.0.0",
        "supported_tickers": SUPPORTED_TICKERS,
        "auth_enabled": bool(os.getenv("SENTILYZE_API_KEY", "").strip()),
        "endpoints": {
            "health": "/health",
            "portfolio": "/api/v1/portfolio",
            "regime": "/api/v1/regime",
            "ranker": "/api/v1/ranker",
            "universe": "/api/v1/universe",
            "predict": "/api/v1/predict?ticker=NVDA",
            "canary_status": "/canary/status",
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
    dependencies=[Depends(_verify_api_key)],
)
def get_live_portfolio() -> Dict[str, Any]:
    """Return live Alpaca Paper ([REDACTED_ALPACA_ACCOUNT_ID]) balances, positions & sector exposure."""
    if not (os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY")):
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: Alpaca credentials not configured.",
        )
    try:
        from src.alpaca_broker import AlpacaBrokerBridge

        broker = AlpacaBrokerBridge(is_paper=True)
        account = broker.get_account_summary()
        if account.get("status") != "CONNECTED":
            raise HTTPException(
                status_code=503,
                detail=f"DATA_UNAVAILABLE: Alpaca status {account.get('status', 'DISCONNECTED')}",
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
            "account": "[REDACTED_ALPACA_ACCOUNT_ID]",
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
        logger.error(f"Alpaca portfolio endpoint error: {exc}")
        raise HTTPException(
            status_code=503,
            detail=f"DATA_UNAVAILABLE: {exc}",
        )


@app.get("/api/v1/regime", tags=["Market Regime"])
def get_market_regime() -> Dict[str, Any]:
    """Return SPY vs SMA200 macro regime status from latest ranker snapshot."""
    rk = _read_json_safe(RANKER_LATEST_PATH)
    if not rk:
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: results/us_ranker_latest.json missing.",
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
            detail="DATA_UNAVAILABLE: results/us_ranker_latest.json missing.",
        )
    return data


@app.get("/api/v1/universe", tags=["Production Models"])
def get_universe_models() -> Dict[str, Any]:
    """Return calibration, Overfit Guard, and SHA-256 metadata for all production models."""
    manifest = _read_json_safe(MANIFEST_PATH)
    if not manifest:
        raise HTTPException(
            status_code=503,
            detail="DATA_UNAVAILABLE: models/production_v4_1/manifest.json missing.",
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


@app.get("/canary/status", tags=["Canary Production Desk"])
def canary_status() -> Dict[str, Any]:
    """Returns legacy Canary ledger & graduation gate telemetry."""
    from src.canary_trader import get_canary_telemetry

    return get_canary_telemetry()


@app.get(
    "/api/v1/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    dependencies=[Depends(_verify_api_key)],
)
@app.get(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    dependencies=[Depends(_verify_api_key)],
)
def predict(
    ticker: str = Query(..., description="Stock ticker symbol (e.g. NVDA, AAPL, MSFT)"),
    use_cache: bool = Query(
        True, description="Whether to favor cached data for fast response"
    ),
) -> PredictionResponse:
    """
    Runs single-ticker XGBoost inference + SHAP feature attributions.
    Checks Option B production model (`models/production_v4_1/{ticker}_xgb.json`)
    with fallback to `models/{ticker}_model.json` for backward compatibility.
    """
    ticker_upper = sanitize_filename(ticker.strip().upper())
    prod_model_path = safe_path_join(
        "models", os.path.join("production_v4_1", f"{ticker_upper}_xgb.json")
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
                status_code=500,
                detail=f"Insufficient data to generate prediction for {ticker_upper}",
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

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(latest_features)
        if isinstance(shap_values, list):
            shap_vec = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
        elif len(shap_values.shape) == 2:
            shap_vec = shap_values[0]
        else:
            shap_vec = shap_values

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
                "sentiment_model": "EventClassifierModel (zero-transformers)",
                "model_file": model_path,
                "cached": use_cache,
                "data_points": len(features_df),
            },
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Inference error for {ticker_upper}: {exc}")
        raise HTTPException(
            status_code=500, detail=f"Prediction pipeline failure: {exc}"
        )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", os.getenv("API_HOST", "0.0.0.0"))  # nosec B104
    port = int(os.getenv("PORT", os.getenv("API_PORT", "8000")))
    uvicorn.run(app, host=host, port=port)
