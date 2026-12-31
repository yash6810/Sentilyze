# Forward-Test Operations Log

All dates and times are in **UTC**. Active live-paper balances and fills come strictly from Alpaca Paper (account ID omitted from repository).

## 2026-12-31

- **Workflow pause & history redaction (`~08:55–14:28 UTC`):**
  - Paused all 7 scheduled/write-capable GitHub Actions workflows (`autonomous_live_trader.yml`, `canary_paper_daily.yml`, `discord_briefing.yml`, `repo_issue_auto_triage.yml`, `weekly_retrain_canary.yml`, `weekly_scorecard.yml`, `weekly_us_ranker.yml`) to rewrite git history and remove the Alpaca paper account ID, personal email, and local home paths (`b47d774b` → `1238c962`).
  - **0** scheduled runs were missed during the pause.
  - All 7 workflows were re-enabled (`active`) at `14:28 UTC` with no manual trading triggered.

- **Bug 1 — Held OCO bracket stop ratchets silently skipped (found `14:28 UTC`, fixed on `fix/alpaca-stop-ratchet`):**
  - `scripts/run_canary_paper_session.py` called `bridge.get_open_orders(nested=True)` (`status=open`), which omits Alpaca `status="held"` stop-loss child legs attached to open bracket orders. As a result, `_find_open_stop_order_id()` returned `None` and never replaced Alpaca stops on breakeven ratchets.
  - **Observed impact:** `CVX` (`83` shares) showed `breakeven_locked: true` at `$211.02` locally while Alpaca's `held` stop leg remained at `$197.41`.
  - **One-time guarded sync (`~14:38 UTC`):** Verified live `CVX` price (`$213.93 > $211.02`), qty (`83 == 83`), and intact TP leg (`limit $220.09`, `new`). Updated Alpaca stop leg to `$211.02` (`status=held`, new leg ID `1e4789f6-4b09-4620-866c-b648bd2b9b03`) and re-fetched parent order to confirm both legs intact.
  - **Code fix (merged in `444dbe0d`, test alignment `70ad8533`):** `src/alpaca_broker.py` accepts `status="all"` + `limit`; `scripts/run_canary_paper_session.py` matches active stop legs (incl. `held`) by exact symbol and quantity, refuses to lower any existing stop, alerts loudly on failures, and reverts local `breakeven_locked` / `trailing_stop_price` unless Alpaca confirms (`src/canary_trader.py`).

- **Bug 2 / Execution Rule Change — Option A (found `14:28 UTC`, merged in `444dbe0d`):**
  - `submit_extended_hours_limit_order()` submitted plain `day` `limit` orders outside regular market hours (`09:30–16:00 ET`), with no stop-loss or take-profit legs (Alpaca disables stop triggers outside RTH).
  - **Unfilled extended-hours buys at cutover (`~14:38 UTC`):** `0`.
  - **Rule change (Option A):** All new buys (single-stock and bear-regime `SGOV`) are now **blocked** whenever `is_open=False`. Risk-reducing exits (`closed_trades`, bull-regime `SGOV` unwind) and stop ratchets remain enabled.

- **Step 2 — Exact Broker-Stop Reconciliation & `XOM` Option 3 Correction (`~15:22 UTC`):**
  - Root cause: commit `19b8d889` (`2026-12-30 20:53 UTC`) corrected `XOM` entry from `$160.16` to Alpaca fill `$161.0114` and unlocked `breakeven_locked: false`, but `src/canary_trader.py:394` hardcoded `2.0 × ATR` (`$154.3778`) instead of matching Alpaca's held stop (`$150.21`).
  - Re-verified live on Alpaca before correcting (`105` `XOM` shs, stop leg `14d02b44-4f14-4fb1-829d-5639d3e72245`, `status="held"`, `stop_price=$150.21`, untouched).
  - **One-time ledger-only correction (Option 3):** updated `XOM` in `results/canary_paper_portfolio.json` from `trailing_stop_price: 154.3778` → `150.21`, `alpaca_stop_price: 150.21`, `alpaca_stop_confirmed: true` (Alpaca order untouched).
  - **Rule fix (`fix/reconcile-stop-multiplier`):** `reconcile_open_positions_with_alpaca()` now fetches `/v2/orders?status=all&limit=100&nested=true` alongside positions; sets `trailing_stop_price` to Alpaca's exact confirmed stop price when present (never overrides with calculated ATR); falls back to the regime ATR multiplier (`3.0×` bull / `1.5×` bear) **only** when no broker stop exists (with loud `UNPROTECTED` alert); leaves the ledger completely unchanged with `ALERT:` if either broker query fails.

- **Note — Energy sector exposure (`34.4%` of Alpaca equity):**
  - `CVX` + `XOM` entered on `2026-12-28` under the prior `0.50` sector cap before it was lowered to `0.30` in `src/config.py:176`. Grandfathered exposure left untouched; new `ENERGY` buys remain blocked while `>= 30%`.
