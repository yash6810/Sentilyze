# Run 5.1 — Repository Ground-Truth Audit, Live Data Verification & Dashboard Canary Sync

**Role:** Principal Quantitative Systems Architect & Production Engineer  
**Audit Timestamp:** `2026-11-28T20:47:44+05:30`  
**Working Directory:** `D:\Sentilyze`  

---

## 1. Repository & Integration Status

### 1.1 Git & Workspace State
- `git status -s` / `git log -n 5 --oneline`: Returned `fatal: not a git repository (or any of the parent directories): .git` (the workspace at `D:\Sentilyze` is an unpacked snapshot without a `.git` metadata directory).

### 1.2 Environment & Service Readiness (Boolean Only — Zero Secrets Exposed)
Verified via `python-dotenv` against `.env`:
- `ALPACA_API_KEY`: `Configured=True`
- `ALPACA_SECRET_KEY`: `Configured=True`
- `ALPACA_BASE_URL`: `Configured=True` (`paper-api.alpaca.markets` confirmed: `True`)
- `DISCORD_WEBHOOK_URL`: `Configured=True`
- Live pre-flight check (`scripts/check_alpaca_connectivity.py`): **CONNECTED** to `ALPACA PAPER` account `[REDACTED_ALPACA_ACCOUNT_ID]` (`Equity: $102,035.35`, `Buying Power: $408,141.40`, `Cash: $102,035.35`).

### 1.3 Live Data Feed Audit & Remediation (`src/canary_trader.py` & `scripts/run_canary_paper_session.py`)
- **Finding:** Prior to Run 5.1, `src/canary_trader.py` read directly from static CSVs (`data/raw/SPY_price_history.csv` and `data/raw/{ticker}_price_history.csv`), which were stale at `2026-10-23` (+36 days behind).
- **Remediation:** Patched `src/canary_trader.py` with `_fetch_live_ohlcv(ticker, use_cache=False)` routing through `src.data_ingestion.get_price_history(ticker, period="10y", use_cache=False)` (with the mandatory `2020-01-01` SPY SMA200 warmup) and per-session caching (`live_ohlcv_cache`).
- **CLI Banner Update:** Patched `scripts/run_canary_paper_session.py` to print `Latest Bar Date: {summary.get('latest_bar_date', 'N/A')}` in its banner.
- **Verified Live Data Source:** `query1.finance.yahoo.com` via `src.data_ingestion.get_price_history`, fetching `2,514` daily bars per asset up to **`2026-11-27`** (most recent completed US trading day).

---

## 2. Code Verification Summary

### 2.1 Multi-Day Open Positions, Stops & Breakeven Ratchet (`src/canary_trader.py`)
- **Initial Stop-Loss & Take-Profit (`CanaryAutonomousTrader.run_daily_session`):**
  - Bull regime initial stop-loss: `close_p - (3.0 * atr14)` (`CHAMPION_STRATEGY_PARAMS["trailing_stop_atr_mult_bull"] = 3.0`; bear multiplier parameter `1.5` is defined in `src/config.py`).
  - Take-profit target: `close_p + (2.5 * atr14)` (`take_profit_atr_mult = 2.5`).
- **Breakeven Stop Ratchet (`+1.0x ATR`):**
  - On each subsequent daily bar, `pos.high_water_mark` updates to `max(pos.high_water_mark, high_p)`.
  - If `not pos.breakeven_locked` and `(pos.high_water_mark - pos.entry_price) >= (1.0 * pos.atr14_entry)`, `pos.trailing_stop_price` ratchets up to `max(pos.trailing_stop_price, pos.entry_price)` and `pos.breakeven_locked = True`.
- **Exit Priority Order:**
  1. `GAP_DOWN_STOP` (`open_p <= trailing_stop_price`)
  2. `CONFLICT_STOP_FIRST` (`low_p <= trailing_stop_price and high_p >= take_profit_price`)
  3. `INTRADAY_STOP` (`low_p <= trailing_stop_price`)
  4. `TAKE_PROFIT` (`high_p >= take_profit_price`)
- **Persistence:** Multi-day state persists atomically via temporary file swap (`os.replace`) to `results/canary_paper_portfolio.json`, and closed trades append to `results/canary_executed_trades.csv`.

### 2.2 Dashboard & API Canary Telemetry Wiring
- **Shared Telemetry Engine (`src/canary_trader.py::get_canary_telemetry`):** Reads `results/canary_paper_portfolio.json` and `results/canary_executed_trades.csv`, computes GICS sector exposure against the `50%` cap, and evaluates the **4 Real-Money Graduation Gates** over the 120-day forward window:
  1. Cumulative Net P&L `> $0.00`
  2. Max Drawdown `< 13.80%`
  3. Profit Factor `>= 1.25`
  4. Forward Single-Trial PSR(>0) `>= 0.90` (via `src.statistical_testing.calculate_probabilistic_sharpe_ratio`)
- **Streamlit UI (`src/ui/ws_canary_desk.py` wired into `src/ui/cockpit_trading.py`):** Added `"🛡️ Canary Production Desk (v4.1)"` tab to Cockpit 1 without altering any legacy tabs. Displays Total Equity, Cash, Holdings Value, Gross Exposure, Net Realized P&L, all 4 Graduation Gates, Open Positions (with Stop-Loss, Breakeven Ratchet badge, and Take-Profit), GICS Sector Exposure, and Closed Trade Blotter.
- **FastAPI Endpoint (`api.py`):** Added `GET /canary/status` returning the live `get_canary_telemetry()` JSON payload.

---

## 3. Verbatim `--dry-run` Output

Executed: `<HOME>\anaconda3\python.exe scripts/run_canary_paper_session.py --dry-run`

```text
=========================================================================================================
SENTILYZE CANARY PAPER TRADING SESSION (2026-11-28T15:15:38.776990+00:00)
Latest Bar Date: 2026-11-27 | Mode: DRY RUN (Simulated Only - No Ledger Mutation)
=========================================================================================================
Macro Gate : SPY Close = $728.32 | SMA200 = $733.34 | Bull Market: False
Portfolio  : Cash = $38,859.03 | Holdings = $28,929.32 | Total Equity = $67,788.35 | Gross Exposure = 42.68%
---------------------------------------------------------------------------------------------------------
DIAGNOSTIC ADMISSION & VETO MATRIX (12 ASSETS):
Ticker  Sector         Close     ATR%     P_up     P_eff    Decision                 Hurdle Reason
---------------------------------------------------------------------------------------------------------
NVDA    TECH           $150.49   10.52%   0.9900   0.7570   VETO_MACRO_REGIME        SPY_BELOW_SMA200
AAPL    TECH           $358.54   2.24%    0.1992   0.4371   VETO_MACRO_REGIME        SPY_BELOW_SMA200
MSFT    TECH           $492.85   3.46%    0.2517   0.4419   VETO_MACRO_REGIME        SPY_BELOW_SMA200
GOOGL   TECH           $274.96   4.23%    0.0460   0.2810   VETO_MACRO_REGIME        SPY_BELOW_SMA200
META    TECH           $628.96   N/A      N/A      N/A      HELD                     POSITION_OPEN
AMD     TECH           $424.54   12.36%   0.9900   0.7430   VETO_MACRO_REGIME        SPY_BELOW_SMA200
AMZN    CONSUMER_DISC  $254.12   4.12%    0.0773   0.3244   VETO_MACRO_REGIME        SPY_BELOW_SMA200
CAT     INDUSTRIALS    $561.74   5.16%    0.0293   0.2727   VETO_MACRO_REGIME        SPY_BELOW_SMA200
LLY     HEALTHCARE     $1392.38  2.88%    0.0516   0.3608   VETO_MACRO_REGIME        SPY_BELOW_SMA200
UNH     HEALTHCARE     $351.41   4.53%    0.5074   0.5117   VETO_MACRO_REGIME        SPY_BELOW_SMA200
XOM     ENERGY         $160.18   N/A      N/A      N/A      HELD                     POSITION_OPEN
JPM     FINANCIALS     $322.96   2.39%    0.6667   0.5914   VETO_MACRO_REGIME        SPY_BELOW_SMA200
---------------------------------------------------------------------------------------------------------
EXECUTED / PROPOSED ORDERS: None (All signals vetoed or capital fully deployed).

CLOSED TRADES THIS SESSION (2):
  🔴 SELL 19 shares of AMD @ $420.27 | Reason: GAP_DOWN_STOP | Net PnL: $-1,927.30
  🔴 SELL 38 shares of AAPL @ $346.15 | Reason: TAKE_PROFIT | Net PnL: $619.97
=========================================================================================================
```

> **Critical Audit Validation:** Switching from stale `2026-10-23` CSVs to live `2026-11-27` bars revealed that `SPY Close ($728.32) < SMA200 ($733.34)` (`Bull Market: False`), correctly suppressing all new long entries under `VETO_MACRO_REGIME`, while triggering `AAPL` `TAKE_PROFIT` (`+$619.97`) and `AMD` `GAP_DOWN_STOP` (`-$1,927.30`) in simulation.

---

## 4. Test Suite, Formatting & Legacy Ledger Hash Proof

- **Formatting (`black`):** All 6 modified/created files (`src/canary_trader.py`, `scripts/run_canary_paper_session.py`, `src/ui/ws_canary_desk.py`, `src/ui/cockpit_trading.py`, `api.py`, `tests/test_canary_deployment.py`) formatted cleanly.
- **Linting (`flake8`):** Zero warnings on `src/canary_trader.py`, `scripts/run_canary_paper_session.py`, `src/ui/ws_canary_desk.py`, and `tests/test_canary_deployment.py`.
- **Production Test Suite (`pytest`, 65 tests across 10 core modules):**
  - **64 passed, 1 failed** in `105.55s`.
  - **Canary Suite (`tests/test_canary_deployment.py`):** **5/5 PASSED** (including `test_canary_telemetry_and_graduation_gates`).
  - **Single Failure Note:** `tests/test_agent_committee.py::test_cro_agent_approval_and_veto` failed because `ChiefRiskOfficerAgent.evaluate_and_sign_off("NVDA", ...)` reads the live/updated `SPY` cache (`2026-11-27`) where `SPY < SMA200`, triggering a real-world bear-regime `VETO` instead of `EXECUTE_BUY`.
  - **Full Repo Collection Note:** 15 legacy/research test files (`test_api.py`, `test_chronos_forecaster.py`, `test_duckdb_engine.py`, etc.) require optional packages (`fastapi`, `torch`, `duckdb`, `lightgbm`, `gtts`) not installed in the local Python 3.14 environment.
- **Legacy Ledger SHA-256 Verification (100% Untouched):**
  - `results/paper_portfolio.json`: `1bd76579c08e1d4bb49132e1e6010ed634e0a1d32baf0c85ab4fc82e19ea5961`
  - `results/executed_trades.csv`: `90a8adcbff9e9302ff6c20d4ccd8a371e45229edffa5a3e72195df79879593e0`
