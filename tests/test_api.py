import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np
from api import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "supported_tickers" in data


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_predict_unsupported_ticker():
    response = client.get("/predict?ticker=NONEXISTENT")
    assert response.status_code == 404


@patch("api.preprocess_data")
@patch("api.load_model")
@patch("api.shap.TreeExplainer")
def test_predict_valid_ticker(mock_explainer_cls, mock_load_model, mock_preprocess):
    # Mock data
    dates = pd.date_range("2025-01-01", periods=5)
    from src.config import FEATURES

    mock_data = {feat: [1.0] * 5 for feat in FEATURES}
    features_df = pd.DataFrame(mock_data, index=dates)
    price_hist = pd.DataFrame(
        {"Close": [110.0] * 5, "rsi": [55.0] * 5, "sma200": [90.0] * 5},
        index=dates,
    )
    news_df = pd.DataFrame()

    mock_preprocess.return_value = (features_df, price_hist, news_df)

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([1])
    mock_model.predict_proba.return_value = np.array([[0.15, 0.85]])
    mock_load_model.return_value = mock_model

    mock_explainer = MagicMock()
    mock_explainer.shap_values.return_value = np.array([[0.1] * len(FEATURES)])
    mock_explainer_cls.return_value = mock_explainer

    # Simulate existing model file
    with patch("os.path.exists", return_value=True):
        response = client.get("/predict?ticker=NVDA")

    assert response.status_code == 200
    data = response.json()
    assert data["ticker"] == "NVDA"
    assert data["signal"] == "BUY"
    assert data["confidence"] == 0.85
    assert len(data["top_features"]) == 5


def test_v5_ranker_regime_and_universe_endpoints():
    r_rk = client.get("/api/v1/ranker")
    assert r_rk.status_code == 200
    rk = r_rk.json()
    assert rk["mode"] == "SHADOW_ONLY"
    assert len(rk["top_30"]) == 30

    r_reg = client.get("/api/v1/regime")
    assert r_reg.status_code == 200
    reg = r_reg.json()
    assert reg["regime"] in {"BULL", "DEFENSIVE"}

    r_uni = client.get("/api/v1/universe")
    assert r_uni.status_code == 200
    uni = r_uni.json()
    assert uni["count"] >= 40
    assert len(uni["models"]) == uni["count"]


def test_v5_portfolio_fail_closed_and_live_mock(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    r_off = client.get("/api/v1/portfolio")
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
    monkeypatch.setenv("SENTILYZE_API_KEY", "test-api-key")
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


def test_v5_optional_api_key_guard(monkeypatch):
    monkeypatch.setenv("SENTILYZE_API_KEY", "super-secret-token")
    r_denied = client.get("/api/v1/portfolio")
    assert r_denied.status_code == 401
    r_bad = client.get("/api/v1/portfolio", headers={"X-API-Key": "wrong"})
    assert r_bad.status_code == 401
    # Health stays public for container healthchecks
    assert client.get("/health").status_code == 200
