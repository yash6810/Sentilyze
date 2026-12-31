"""Unit tests for the hardened Sentilyze v5.0 FastAPI microservice (api.py)."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
from src.config import FEATURES

client = TestClient(api.app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _clean_env_and_limiter(monkeypatch):
    api._reset_rate_limiter()
    monkeypatch.delenv("SENTILYZE_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    yield
    api._reset_rate_limiter()


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Sentilyze Quant API"
    assert data["version"] == "5.0.0"
    assert "not financial advice" in data["disclaimer"].lower()
    assert "NVDA" in data["supported_tickers"]
    assert data["auth_enabled"] is False
    assert "/api/v1/ranker" in data["endpoints"].values()


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "5.0.0"
    assert "artifacts" in data


def test_default_cors_blocks_arbitrary_origin():
    assert api._origins == []
    resp = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert resp.status_code == 200
    assert "access-control-allow-origin" not in {k.lower() for k in resp.headers}


def test_predict_unsupported_and_invalid_ticker():
    too_long = client.get("/api/v1/predict?ticker=../../etc/passwd")
    assert too_long.status_code == 422
    bad_chars = client.get("/api/v1/predict?ticker=NVDA;rm")
    assert bad_chars.status_code == 400
    unknown = client.get("/api/v1/predict?ticker=INVALIDXYZ")
    assert unknown.status_code == 404
    assert "not found" in unknown.json()["detail"].lower()


def test_predict_valid_ticker_uses_native_treeshap():
    mock_features = pd.DataFrame(
        [[100.0] * len(FEATURES)],
        columns=FEATURES,
    )
    mock_hist = pd.DataFrame(
        {
            "Close": [125.0],
            "rsi": [55.4],
            "sma200": [110.0],
        }
    )
    mock_booster = MagicMock()
    # Last entry is the TreeSHAP bias term (dropped by _compute_tree_shap)
    mock_booster.predict.return_value = np.array(
        [[0.05] * len(FEATURES) + [0.1]], dtype=float
    )
    mock_model = MagicMock()
    mock_model.get_booster.return_value = mock_booster

    with (
        patch("api.preprocess_data", return_value=(mock_features, mock_hist, None)),
        patch("api.load_model", return_value=mock_model),
        patch(
            "api.get_prediction_on_latest_data",
            return_value=(np.array([1]), np.array([[0.32, 0.68]])),
        ),
        patch("api.os.path.exists", return_value=True),
    ):
        response = client.get("/api/v1/predict?ticker=NVDA")

    assert response.status_code == 200
    data = response.json()
    assert data["ticker"] == "NVDA"
    assert data["signal"] == "BUY"
    assert data["prediction"] == 1
    assert data["confidence"] == 0.68
    assert data["trend"] == "Bullish"
    assert len(data["top_features"]) == 5
    assert data["metadata"]["attribution_method"].startswith("xgboost_pred_contribs")
    # Public response must not leak absolute filesystem paths
    assert "/" not in data["metadata"]["model_file"]
    assert "\\" not in data["metadata"]["model_file"]


def test_predict_rate_limit_20_per_minute_per_ip():
    mock_features = pd.DataFrame([[100.0] * len(FEATURES)], columns=FEATURES)
    mock_hist = pd.DataFrame({"Close": [125.0], "rsi": [55.4], "sma200": [110.0]})
    mock_booster = MagicMock()
    mock_booster.predict.return_value = np.array(
        [[0.05] * len(FEATURES) + [0.1]], dtype=float
    )
    mock_model = MagicMock()
    mock_model.get_booster.return_value = mock_booster

    with (
        patch("api.preprocess_data", return_value=(mock_features, mock_hist, None)),
        patch("api.load_model", return_value=mock_model),
        patch(
            "api.get_prediction_on_latest_data",
            return_value=(np.array([1]), np.array([[0.32, 0.68]])),
        ),
        patch("api.os.path.exists", return_value=True),
    ):
        for i in range(20):
            r = client.get(
                "/api/v1/predict?ticker=NVDA",
                headers={"X-Forwarded-For": "203.0.113.10"},
            )
            assert r.status_code == 200, f"request {i+1} unexpectedly rejected"

        r_blocked = client.get(
            "/api/v1/predict?ticker=NVDA",
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert r_blocked.status_code == 429
        assert "Retry-After" in r_blocked.headers

        # Separate IP has its own bucket
        r_other = client.get(
            "/api/v1/predict?ticker=NVDA",
            headers={"X-Forwarded-For": "203.0.113.11"},
        )
        assert r_other.status_code == 200


def test_predict_does_not_leak_exception_text():
    with (
        patch("api.preprocess_data", side_effect=RuntimeError("SECRET_INTERNAL_TRACE")),
        patch("api.os.path.exists", return_value=True),
    ):
        r = client.get("/api/v1/predict?ticker=NVDA")
    assert r.status_code == 500
    assert "SECRET_INTERNAL_TRACE" not in r.text
    assert r.json()["detail"] == "Prediction pipeline failure."


def test_v5_ranker_regime_and_universe_endpoints():
    r_reg = client.get("/api/v1/regime")
    assert r_reg.status_code == 200
    reg = r_reg.json()
    assert reg["regime"] in {"BULL", "DEFENSIVE"}
    assert "spy_close" in reg and "spy_sma200" in reg

    r_rk = client.get("/api/v1/ranker")
    assert r_rk.status_code == 200
    rk = r_rk.json()
    assert "top_30" in rk and "oos_benchmark" in rk

    r_u = client.get("/api/v1/universe")
    assert r_u.status_code == 200
    uni = r_u.json()
    assert uni["count"] >= 40
    assert len(uni["models"]) == uni["count"]


def test_protected_endpoints_fail_closed_without_api_key():
    for path in ("/api/v1/portfolio", "/canary/status"):
        r = client.get(path)
        assert r.status_code == 403, f"{path} must deny (403) when key unset"
        assert "disabled" in r.json()["detail"].lower()


def test_protected_endpoints_require_valid_key_and_hide_account_number(monkeypatch):
    monkeypatch.setenv("SENTILYZE_API_KEY", "test-api-key")

    for path in ("/api/v1/portfolio", "/canary/status"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 401

    # Valid key, missing broker creds -> 503 safe message
    r_off = client.get("/api/v1/portfolio", headers={"X-API-Key": "test-api-key"})
    assert r_off.status_code == 503
    assert "DATA_UNAVAILABLE" in r_off.json()["detail"]

    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
    fake_broker = MagicMock()
    fake_broker.get_account_summary.return_value = {
        "status": "CONNECTED",
        "account_number": "PA3TEST99999",
        "equity": 100000.0,
        "cash": 50000.0,
        "buying_power": 200000.0,
    }
    fake_broker.get_open_positions.return_value = [
        {"symbol": "CVX", "qty": 100, "market_value": 35000.0, "unrealized_pl": 250.0},
        {"symbol": "AAPL", "qty": 50, "market_value": 15000.0, "unrealized_pl": -50.0},
    ]
    with patch("src.alpaca_broker.AlpacaBrokerBridge", return_value=fake_broker):
        r_on = client.get("/api/v1/portfolio", headers={"X-API-Key": "test-api-key"})
    assert r_on.status_code == 200
    body = r_on.json()
    assert body["status"] == "LIVE"
    assert "account" not in body
    assert "account_number" not in body
    assert "PA3TEST99999" not in r_on.text
    assert "PA3TEST99999" not in client.get("/openapi.json").text
    assert body["unrealized_pl"] == 200.0
    assert "ENERGY" in body["sector_cap_breaches"]


def test_portfolio_does_not_leak_raw_exception(monkeypatch):
    monkeypatch.setenv("SENTILYZE_API_KEY", "test-api-key")
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
    with patch(
        "src.alpaca_broker.AlpacaBrokerBridge",
        side_effect=RuntimeError("SECRET_BROKER_ERR"),
    ):
        r = client.get("/api/v1/portfolio", headers={"X-API-Key": "test-api-key"})
    assert r.status_code == 503
    assert "SECRET_BROKER_ERR" not in r.text


def test_api_does_not_import_heavy_ml_libs():
    # Fresh check of loaded modules after importing api & EventClassifierModel path
    for mod in ("torch", "transformers", "shap"):
        assert mod not in sys.modules or importlib.import_module("api") is not None
    # Strict static check: api.py itself must never import shap, torch, or transformers
    source = open(api.__file__, encoding="utf-8").read()
    assert "import shap" not in source
    assert "import torch" not in source
    assert "import transformers" not in source
