# Sentilyze

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20v5.0-009688?style=flat-square&logo=fastapi&logoColor=white)](api.py)
[![NiceGUI](https://img.shields.io/badge/UI-NiceGUI-4C82FB?style=flat-square)](web_app.py)
[![XGBoost](https://img.shields.io/badge/Models-XGBoost%20JSON-10B981?style=flat-square)](models/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000?style=flat-square)](https://github.com/psf/black)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](LICENSE)

A pure-Python quantitative equity trading, ranking, and research platform combining calibrated XGBoost classifiers, a cross-sectional U.S. equity ranker, automated risk controls, Alpaca Paper execution, a FastAPI REST microservice, and a dark-mode NiceGUI workstation.

---

## Overview

Sentilyze runs two independent systematic equity tracks alongside an automated weekly performance audit and live monitoring dashboard:

| Track | Universe | Model & Methodology | Risk Controls | Mode | Schedule |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Systematic Equity Desk** | 40 U.S. large-cap equities (`models/production_v4_1/`) | Native XGBoost JSON classifiers with out-of-fold `prior_shift` calibration (`p ≥ 0.58`), bounded news keyword sentiment (`±0.25`), and SEC Form 4 insider screening | `SPY > SMA200` regime shield, 30% sector cap, 20% semiconductor sub-cap, bracket stop orders | Alpaca Paper | Daily (`canary_paper_daily.yml`) |
| **U.S. Liquid Ranker** | Top 1,000 non-penny stocks (`≥ $10`, `models/us_liquid_ranker/`) | 3-seed bagged XGBoost `rank:ndcg` (`17` momentum, volatility, trend, and cross-sectional rank features) with inverse-volatility Top-30 weighting | Dynamic regime allocation (`50% SPY / 25% Ranker / 25% SGOV` in bull; `50% SPY / 50% SGOV` in bear) | Shadow | Weekly Sunday `13:00 UTC` (`weekly_us_ranker.yml`) |
| **Forward Scorecard** | Live Alpaca Paper vs. `SPY` | Equity curve, drawdown, gross exposure, and spread attribution | Read-only audit + Discord reporting | Automated | Weekly Sunday `12:00 UTC` (`weekly_scorecard.yml`) |

> **Experimental Research Notice:** Sentilyze is a systematic research and paper-trading platform. Nothing in this repository constitutes investment or financial advice.

---

## Architecture

```text
Market & Fundamental Data                    Models & Risk Controls                 Execution & Interfaces
─────────────────────────                    ──────────────────────                 ──────────────────────
Alpaca Data API (IEX bars)  ───────────────► SPY > SMA200 Regime Shield ──────────► Alpaca Paper
Benzinga RSS (live wire)    ───────────────► 40-Equity Option B (XGBoost JSON)      NiceGUI Workstation (web_app.py)
SEC EDGAR (Form 4 + XBRL)   ───────────────► 1K U.S. Ranker (3-seed NDCG, Shadow)   FastAPI Microservice (api.py)
NewsAPI / Google News / 8-K ───────────────► EventClassifier + Sector Caps (30%)    Discord Weekly Reports & Briefings
```

- **Pure-Python Stack:** NiceGUI (`web_app.py`), FastAPI (`api.py`), XGBoost native JSON models, Pandas/NumPy/DuckDB, Plotly/ECharts.
- **Deterministic Headline Scoring:** Uses `EventClassifierModel` (`src/fast_finbert.py`) for low-latency event detection (earnings, dilution, regulatory/fraud inquiries) without heavy transformer dependencies.
- **Source of Truth:** Active balances, fills, and open positions come strictly from Alpaca Paper. Legacy v4 ledgers are archived immutably under [`results/archive/v4_pre_reset_20261230/`](results/archive/v4_pre_reset_20261230/) with `SHA256SUMS.json`.

---

## Out-of-Sample Research Benchmarks

**U.S. Liquid Ranker (`2023–2026`, strict expanding walk-forward, 10-day embargo, weekly rebalance, 10 bps round-trip cost, dividend-adjusted `SGOV`):**

| Strategy | Total Return | Max Drawdown | Sharpe | Calmar |
| :--- | :---: | :---: | :---: | :---: |
| **50% SPY / 25% Ranker T30 / 25% SGOV** *(3-seed mean, 17 features)* | **+96.11%** *(±6.76%)* | **-12.21%** | **1.40** | **7.93** |
| 50% SPY / 25% Ranker T30 / 25% SGOV *(3-seed mean, 18 features w/ RSI-14)* | +83.98% *(±7.80%)* | -13.95% | 1.27 | 6.03 |
| 67% SPY / 33% SGOV *(dividend-adjusted benchmark)* | +65.64% | -11.40% | 1.35 | 5.76 |
| SPY Buy & Hold | +92.05% | -17.02% | 1.19 | 5.41 |

*Disclosure: Historical liquidity screening used the Nov–Dec 2026 top-1,200 U.S. stock universe (mild survivorship bias). Live forward shadow runs are tracked as ground truth before promotion to order execution.*

**Model Selection Notes:** Head-to-head GPU out-of-sample testing (`seed=42`, same 17-feature panel) favored **XGBoost `rank:ndcg`** (`+72.05%` blend, `SR 1.21`, `Calmar 6.28`) over **CatBoost `YetiRank`** (`+61.16%`, `SR 1.16`, `Calmar 6.06`) and a 50/50 ensemble (`+61.04%`, `SR 1.12`).

---

## REST API (`api.py` v5.0.0)

**Live Demo (Interactive OpenAPI / Swagger UI):** [https://sentilyze-api.onrender.com/docs](https://sentilyze-api.onrender.com/docs)

> **Free-tier cold start & disclaimer:** Hosted on Render Free (`$0/month`, `512 MB RAM`, no trading secrets). The instance sleeps after inactivity, so the first request may take **30–60 seconds**. This API is for **paper trading research only — not financial advice**.

| Endpoint | Method | Auth / Limits | Description |
| :--- | :---: | :---: | :--- |
| `/health` | `GET` | Public | Liveness and model artifact readiness |
| `/api/v1/regime` | `GET` | Public | `SPY` vs. `SMA200` regime classification and target allocation |
| `/api/v1/ranker` | `GET` | Public | Latest 1,000-stock shadow Top-30 rankings, weights, and model SHA-256 |
| `/api/v1/universe` | `GET` | Public | Calibration metrics (`OOF Brier`, `ECE`, `Platt Slope`, `Overfit Guard`, `SHA-256`) for all production models |
| `/api/v1/predict?ticker=NVDA` | `GET` | Public · `20 req/min/IP` | Single-ticker XGBoost inference and top-5 exact TreeSHAP attributions (`/predict` alias supported) |
| `/api/v1/portfolio` | `GET` | Protected (`X-API-Key`) | Returns **`403`** when `SENTILYZE_API_KEY` is unset (disabled on public deployment); never returns account numbers |
| `/canary/status` | `GET` | Protected (`X-API-Key`) | Returns **`403`** when `SENTILYZE_API_KEY` is unset (disabled on public deployment) |

### Example Request & Live Response

```bash
curl "https://sentilyze-api.onrender.com/api/v1/predict?ticker=NVDA"
```

```json
{
  "ticker": "NVDA",
  "signal": "BUY",
  "prediction": 1,
  "confidence": 0.525,
  "rsi": 53.3,
  "trend": "Bearish",
  "top_features": [
    {"feature": "volatility_21d", "value": 0.0431, "shap_value": -0.0714},
    {"feature": "alpha_vol_skew_20d", "value": 0.9697, "shap_value": 0.0564},
    {"feature": "stochastic_oscillator", "value": 66.5463, "shap_value": 0.052},
    {"feature": "alpha_range_vol_ratio", "value": 0.5442, "shap_value": -0.0418},
    {"feature": "return_5d", "value": 0.0129, "shap_value": 0.0293}
  ],
  "metadata": {
    "model_type": "XGBClassifier (Native JSON)",
    "attribution_method": "xgboost_pred_contribs (exact TreeSHAP)",
    "sentiment_model": "EventClassifierModel (zero-transformers)",
    "model_file": "NVDA_xgb.json",
    "cached": true,
    "data_points": 2513,
    "disclaimer": "Paper trading research only — not financial advice."
  }
}
```

### Model Limitations

- Outputs reflect daily-bar historical patterns and keyword/event heuristics (`EventClassifierModel`) — they do not capture intraday order-book dynamics, sudden macro shocks, or unannounced corporate events.
- Walk-forward backtests and Ranker panels include mild universe-selection survivorship bias and are not guarantees of future returns.
- Live forward-test trade counts are still accumulating; treat all API signals strictly as experimental research.

---

## Workstation (`web_app.py`)

Built in pure Python with NiceGUI and Tailwind utility styling on a dark obsidian (`#080A0F`) Bento design system:

- **Home:** Live portfolio value, unrealized P&L, sector composition & cap alerts, market regime, clickable open positions, market pulse, and Top-5 ranker preview.
- **Markets:** Interactive Area/Candles chart (`SMA20/50`, `BB`, `VWAP`, `RSI`, `TP/SL` levels), searchable watchlist (`/` hotkey), and Intelligence Dock.
- **Universe:** Overfit-Guard filtering (`ALL` / `PASS` / `FLAG`), sector treemap, Brier vs. P&L scatter, and sortable calibration table.
- **US Ranker:** Current regime allocation mix, OOS KPI strip, and sortable Top-30 shadow table.
- **Smart Money, Execution, Risk & Research:** Options GEX & Form 4 screening, live Alpaca positions & dry-run scanner, macro/solvency diagnostics, adaptive memory integrity checks, and research report reader.

---

## Quickstart

### Local Development

```bash
git clone https://github.com/yash6810/Sentilyze.git
cd Sentilyze

python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Configure `.env`:

```env
ALPACA_API_KEY=your_paper_key
ALPACA_SECRET_KEY=your_paper_secret
ALPACA_BASE_URL=https://paper-api.alpaca.markets
DISCORD_WEBHOOK_URL=your_discord_webhook     # optional
SENTILYZE_API_KEY=your_api_key               # optional: protects /api/v1/portfolio & /predict
ALLOWED_ORIGINS=https://your-dashboard.app   # optional: CORS allowlist
```

Run services:

```bash
# Web workstation (http://localhost:8502)
python web_app.py

# REST API (http://localhost:8000/docs)
uvicorn api:app --host 127.0.0.1 --port 8000

# Test suite
pytest tests/ -v
```

### Docker & Cloud Deployment

A single `python:3.11-slim` CPU-only [`Dockerfile`](Dockerfile) supports both services via `SERVICE_MODE`:

```bash
# Launch both dashboard (8502) and API (8000)
docker compose up --build
```

For hosted deployment (Railway, Render, or Google Cloud Run), create two services from this repository:
- **Web service:** `SERVICE_MODE=web`, `PORT=8502`, Alpaca credentials.
- **API service:** `SERVICE_MODE=api`, `PORT=8000`, Alpaca credentials, `SENTILYZE_API_KEY`, `ALLOWED_ORIGINS`.

---

## Repository Structure

```text
├── api.py                        # FastAPI v5.0 REST microservice
├── web_app.py                    # NiceGUI dark-mode workstation
├── Dockerfile / docker-compose.yml
├── .github/workflows/            # Daily Option B, weekly Ranker, Scorecard, CI & CodeQL
├── models/
│   ├── production_v4_1/          # 40-equity calibrated XGBoost JSON models + manifest
│   └── us_liquid_ranker/         # 3-seed bagged 1K Ranker JSON models + ticker universe
├── results/
│   ├── archive/v4_pre_reset_20261230/  # Immutable v4 ledger archive (SHA256SUMS.json)
│   └── us_ranker_latest.json     # Latest shadow-only Top-30 ranking snapshot
├── scripts/                      # Ranker training, weekly scorecard, Discord & Alpaca checks
├── src/                          # Trading engine, broker bridge, risk gates, UI cockpits
├── docs/                         # Design RFCs & quantitative research reports
└── tests/                        # Automated pytest suite
```

---

## Security & Quality Assurance

- **Safe Serialization:** All production models use native **XGBoost JSON** (`.json`) verified by SHA-256 manifests. `pickle` and `joblib` deserialization are disallowed; experimental PyTorch checkpoints enforce `weights_only=True`.
- **Fail-Closed Design:** Missing broker, news, or market feeds surface explicit `DATA_UNAVAILABLE` or `STALE_LEGACY` states without synthetic fallbacks.
- **Automated CI:** GitHub Actions runs `black==25.1.0`, `flake8 --select=E9,F63,F7,F82`, `Bandit`, `pip-audit`, `CodeQL`, and `pytest` on every push.

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE) for details.
