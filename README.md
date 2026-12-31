# Sentilyze — Quantitative Equity Trading & Research Workstation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![UI: NiceGUI](https://img.shields.io/badge/UI-NiceGUI%20%28Pure%20Python%29-4C82FB?style=for-the-badge)](web_app.py)
[![Models: Native XGBoost JSON](https://img.shields.io/badge/Security-XGBoost%20JSON%20%7C%20Zero%20Pickle-10B981?style=for-the-badge)](models/)
[![Code Style: Black](https://img.shields.io/badge/Code%20Style-Black%2025.1.0-000000?style=for-the-badge)](https://github.com/psf/black)
[![Alpaca Paper](https://img.shields.io/badge/Broker-Alpaca%20Paper%20%28[REDACTED_ALPACA_ACCOUNT_ID]%29-F59E0B?style=for-the-badge)](src/alpaca_broker.py)
[![Discord Alerts](https://img.shields.io/badge/Alerts-Discord%20Weekly%20Scorecard-5865F2?style=for-the-badge&logo=discord&logoColor=white)](scripts/weekly_scorecard.py)

A pure-Python algorithmic equity trading research platform powered by **calibrated XGBoost models**, a **3-seed full-U.S. cross-sectional ranker**, **Alpaca Paper (`[REDACTED_ALPACA_ACCOUNT_ID]`)**, and a modern **NiceGUI** dark workstation (`web_app.py`).

> **Disclaimer:** *Sentilyze is an experimental quantitative research and paper-trading platform. It does not constitute investment advice.*

---

## Architecture (v5.0 — What Actually Runs)

| Track | Status | Universe | Model / Rules | Schedule |
| :--- | :---: | :--- | :--- | :--- |
| **Option B Equity Loop** | **LIVE (Paper)** | `40` equities (`models/production_v4_1/`) | Native XGBoost JSON + OOF `prior_shift` calibration, `prob_threshold = 0.58`, `30%` sector cap / `20%` chip cap, `SPY > SMA200` regime shield | Daily (`canary_paper_daily.yml`) |
| **U.S. Liquid Ranker (`1K`)** | **SHADOW ONLY** | `1,000` `$10+` non-penny NYSE/NASDAQ stocks (`models/us_liquid_ranker/`) | 3-seed bagged XGBoost `rank:ndcg` (`17` features; noisy `rsi_14` removed after 3-seed ablation), weekly Inv-Vol Top-30 (`50% SPY / 25% T30 / 25% SGOV` in bull, `50/0/50` in bear) | Weekly Sunday `13:00 UTC` (`weekly_us_ranker.yml`) |
| **Weekly Scorecard** | **LIVE** | Live Alpaca Paper (`[REDACTED_ALPACA_ACCOUNT_ID]`) vs `SPY` | Equity, drawdown, exposure, Discord embed | Weekly Sunday `12:00 UTC` (`weekly_scorecard.yml`) |
| **Crypto Pilot** | **PARKED** | `BTC/ETH/SOL-USD` | Isolated simulation ledger — paused while focusing on U.S. equities | Manual only |

### Do We Still Use Hugging Face / FinBERT / Streamlit?
- **Hugging Face Spaces:** **No.** Dead Spaces YAML metadata was removed from this README.
- **FinBERT (`transformers`):** **Removed (`b0a41f31`).** `transformers` and `models/finbert-fine-tuned/` were dropped after our ablation study (`results/committee_ablation_study.json`) showed an average **-11.81% return drag** (`-0.18` Sharpe). Legacy headline scoring now uses the zero-dependency `EventClassifierModel` (`src/fast_finbert.py`, `src/preprocessing.py`).
- **Streamlit (`app.py`):** Kept only as a minimal legacy fallback; **`web_app.py` (NiceGUI)** is the active workstation.

---

## Verified Empirical Results (Strict OOS, Zero Synthetic Data)

- **U.S. Liquid Ranker (`1K` `$10+` stocks, 2023–2026, 3-seed mean, strict 10-day embargo, dividend-adjusted `SGOV`, 10 bps RT cost):**
  - `50% SPY + 25% Ranker Top-30 Inv-Vol + 25% SGOV` (**17 features, no `rsi_14`**): **`+96.11%`** (`±6.76%`), **`MDD -12.21%`**, **`Sharpe 1.40`**, **`Calmar 7.93`**
  - Same model **with `rsi_14` (18 features)**: `+83.98%` (`±7.80%`), `MDD -13.95%`, `Sharpe 1.27`, `Calmar 6.03`
  - `67% SPY / 33% SGOV` (dividend-adjusted): `+65.64%`, `MDD -11.40%`, `Sharpe 1.35`, `Calmar 5.76`
  - `SPY` Buy & Hold: `+92.05%`, `MDD -17.02%`, `Sharpe 1.19`, `Calmar 5.41`
  - *Caveat:* The initial top-1,200 liquidity screen was built as of Nov–Dec 2026 (mild survivorship bias); treat live forward shadow results as ground truth.
- **Immutable v4 Archive:** Legacy v4 ledgers are archived read-only under [`results/archive/v4_pre_reset_20261230/`](results/archive/v4_pre_reset_20261230/) (tagged `v4-final-ledger` with `SHA256SUMS.json`).
- **Active Source of Truth:** Live balances, fills, and open positions come strictly from **Alpaca Paper (`[REDACTED_ALPACA_ACCOUNT_ID]`)** — never from hardcoded fallbacks or synthetic data.

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 2. Configure environment (.env)
# ALPACA_API_KEY=...
# ALPACA_SECRET_KEY=...
# ALPACA_BASE_URL=https://paper-api.alpaca.markets
# DISCORD_WEBHOOK_URL=...  (optional)

# 3. Launch the NiceGUI workstation (http://localhost:8502)
python web_app.py

# 4. Launch the FastAPI REST API (http://localhost:8000/docs)
uvicorn api:app --host 127.0.0.1 --port 8000

# 5. Or run both services together with Docker Compose
docker compose up --build

# 6. Run the test suite
pytest tests/ -v
```

### REST API (`api.py` v5.0.0) & Container Deployment
The repository ships a lean `python:3.11-slim` CPU-only [`Dockerfile`](Dockerfile) that runs either service via `SERVICE_MODE`:
- **`SERVICE_MODE=web`** (default, `PORT=8502`): NiceGUI Bento workstation (`web_app.py`).
- **`SERVICE_MODE=api`** (`PORT=8000`): FastAPI REST microservice (`api.py`).

| Endpoint | Auth | Purpose |
| :--- | :---: | :--- |
| `GET /health` | Public | Liveness + model artifact readiness |
| `GET /api/v1/portfolio` | Optional `X-API-Key` | Live Alpaca Paper (`[REDACTED_ALPACA_ACCOUNT_ID]`) equity, cash, positions & sector cap breaches (`503 DATA_UNAVAILABLE` if offline) |
| `GET /api/v1/regime` | Public | `SPY` vs `SMA200` regime (`BULL` / `DEFENSIVE`) |
| `GET /api/v1/ranker` | Public | 3-seed `1K` U.S. Liquid Ranker shadow Top-30 & allocation mix |
| `GET /api/v1/universe` | Public | All `45` production models (`OOF Brier`, `ECE`, `Platt Slope`, `Overfit Guard`, SHA-256) |
| `GET /api/v1/predict?ticker=NVDA` | Optional `X-API-Key` | Single-ticker XGBoost JSON inference + SHAP top-5 (`/predict` alias kept) |

Set `SENTILYZE_API_KEY` to protect `/api/v1/portfolio` and `/predict` on public hosts, and `ALLOWED_ORIGINS` to your dashboard domain.

### Useful Scripts
- `python scripts/train_us_liquid_ranker.py --fetch-alpaca --notify-discord` — refresh bars from Alpaca IEX, train the 3-seed `1K` Ranker (`models/us_liquid_ranker/`), write `results/us_ranker_latest.json`, and optionally post to Discord.
- `python scripts/weekly_scorecard.py --notify-discord` — audit live Alpaca Paper performance vs `SPY`.
- `python scripts/check_alpaca_connectivity.py` — verify Alpaca Paper API connectivity.
- `python sentilyze.py NVDA` — run CLI analysis on a single ticker.

---

## Security & Code Quality
- **Zero `pickle` / `joblib`:** All production models use native **XGBoost JSON** (`.json`) with SHA-256 verification manifests. PyTorch checkpoints (experimental) require `weights_only=True`.
- **Fail-Closed Data Handling:** Missing broker or market data returns explicit `DATA_UNAVAILABLE` / `STALE_LEGACY` states — zero dummy news or fabricated balances.
- **CI Gates:** `black==25.1.0`, `flake8 --select=E9,F63,F7,F82`, `Bandit`, `pip-audit`, `CodeQL`, and `pytest`.
- **Repo Hygiene:** Legacy uncalibrated per-ticker models, raw audit dumps, and unused benchmark artifacts were pruned (**`334 MB` → `~31 MB`**).

---

## License
Distributed under the **Apache 2.0 License**. See [`LICENSE`](LICENSE).
