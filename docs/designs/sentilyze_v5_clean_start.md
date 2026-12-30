# Sentilyze v5.0 Clean Start — Concepts Brief

* **Author:** Sentilyze Quant
* **Date:** 2026-12-30
* **Status:** Draft after 7-lens parallel Goldfish review (`egm-brainstorm` Step 2)
* **Scope:** Equity-only paper trading (`[REDACTED_ALPACA_ACCOUNT_ID]`), fresh `$100,000` starting baseline, daily + weekly Discord reporting

---

## 1. Overview

Sentilyze v5.0 replaces three conflicting paper-trading trackers and hidden fallback generators with one clean, Alpaca-backed equity trading loop starting from a fresh `$100,000` paper balance.

The core goal is straightforward: stop silent data fabrication, stop conflicting balance trackers from causing bad bet sizes, protect the portfolio from heavy single-sector drops and Monday open-gap slippage, and report only real broker numbers through your existing daily and weekly Discord workflows.

**Plain-English expectation check:** No trading strategy makes money every single day or week. Paper trading fills often look better than real-money fills. Backtests from 2023–2026 show that even the strongest validated stock-picking setup (`+52.46%`, worst drop `-12.75%`, Sharpe `0.88`) trailed simply holding the `SPY` index (`+94.38%`, worst drop `-19.00%`, Sharpe `1.16`). The system must prove itself against a simple low-risk benchmark (`67% SPY / 33% SGOV` T-bills) before any move toward real money.

---

## 2. Analysis

All 7 independent Goldfish reviewers audited the repository directly. Below are the deduplicated findings, organized by severity, followed by the core trade-offs and design transforms.

### 2.1 Day-1 Blockers (Would Break or Corrupt a Fresh `$100K` Account Immediately)

1. **Stale cash-floor locks block all buys on `$100,000`.**
   * `src/autonomous_trader.py` hardcodes a `109,362.04` CPPI floor and reads `results/cvar_stress_report.json` (`118,023.37`, fallback `118,014.06`) computed for an old `$136.6K` account. On a fresh `$100K` balance, buying is blocked immediately on Day 1.
   * *Fix:* Express any cash floor strictly as a percentage of live Alpaca equity, never a saved dollar amount from an older account balance.

2. **No engine actually uses Alpaca Paper as the single source of truth.**
   * `src/canary_trader.py` simulates fills locally at daily close price (`1.0 bps` assumed slippage) and only patches `entry_price` for matched tickers. It ignores live cash, equity, share count mismatches, and broker-held positions missing locally.
   * `src/autonomous_trader.py` trades only local JSON files (`paper_portfolio.json`, `pilot_crypto_portfolio.json`).
   * `src/alpaca_broker.py` returns fake `$100,000` equity / `$100,000` cash / `$200,000` buying power and `SIMULATED_SUCCESS` when disconnected.
   * *Fix:* Invert ownership so Alpaca `[REDACTED_ALPACA_ACCOUNT_ID]` owns cash, shares, fill prices, open orders, and closed trades. Fail closed (abort trading and send a Discord error alert) if Alpaca cannot be reached. Store zero competing mutable ledgers in Git.

3. **`prior_shift` calibration math is missing from saved model files.**
   * Production files (`models/production_v4_1/*_calibration.json`) do not contain a `prior_shift_parameters.shift_B` field. Turning on `prior_shift` today silently reuses Platt's intercept (fitted with `slope=0.05`) under `slope=1.0`, which is mathematically wrong.
   * Around 28 of 40 tickers have `slope_A` pinned at `0.05`, and `CRM` fails `overfit_guard_passed`.
   * *Fix:* Compute and save true out-of-fold `prior_shift_parameters.shift_B` during retraining, fail startup if missing, and reconcile `prob_threshold` drift (`0.60` in `src/config.py` vs. `0.62` in `manifest.json`).

4. **Hidden fake/placeholder data survives beyond the first 3 files spotted.**
   * `src/data_ingestion.py` runs `_generate_dummy_news()` on API failures, and old dummy articles stay cached on disk in `data/raw/*_news.csv`.
   * `src/biotech_catalyst_radar.py` creates fake `NCT-MOCK-*` trials (with `PHASE_3` hardcoded, stamping `"HIGH_BINARY_EVENT_RISK"` onto unrelated stocks like `NVDA`/`AAPL`/`MSFT`) and fake `NDA-{ticker}-01` FDA records.
   * `src/credit_risk.py` always falls back to fake `total_debt = 0.35 * market_cap`, `spot_price = 100.0`, `equity_vol = 0.30`, and `100.0` bps credit spreads because `fetch_financial_statements()` returns an empty balance sheet.
   * `scripts/send_discord_briefing.py` filters fake headline tags (`[Ephemeral_Key]`, `[_0xWhale]`) but falls back to `raw_titles` when real headlines are absent, letting fake headlines back in. Meanwhile `src/news_filter.py` still boosts those same markers at `2.8x` weight.
   * *Fix:* Remove all fake generators, purge cached dummy CSVs, and use explicit `DATA_UNAVAILABLE` / `STALE_CACHE` states. On missing critical data, skip new buys, keep existing holdings protected by stops, and send a plain-English Discord warning.

5. **Weekly scorecard and daily Discord alerts fail silently and read stale data.**
   * `scripts/weekly_scorecard.py` does not call the Alpaca API at all (it reads local CSVs inside silent `except Exception: pass`), hardcodes `START_DATE_STR = "2026-11-02"` (docstring says `2026-10-26`), hardcodes `baseline_equity = 100000.0`, hardcodes `avg_invested_pct = 0.0` (guaranteed FAIL at week 8), reads frozen `paper_portfolio.json`, and `.github/workflows/weekly_scorecard.yml` has no Discord notification step or `ALPACA_BASE_URL`.
   * `scripts/send_discord_briefing.py` exits `0` even when Alpaca is disconnected or the Discord POST fails, labels output `"19-Asset Universe"` for a 40-stock list, and runs heavy cold scraping inside a full PyTorch install twice a day.
   * *Fix:* Query Alpaca `/v2/account`, `/v2/account/portfolio/history`, and `/v2/orders?status=all` directly; compute real invested exposure; exit non-zero on failure; add `if: failure()` Discord error alerts; standardize `ALPACA_BASE_URL` and `DISCORD_WEBHOOK_URL` across both workflows.

6. **Governance file (`GEMINI.md`) contradicts the clean start.**
   * `GEMINI.md` still forbids archiving/replacing `results/paper_portfolio.json` / `results/executed_trades.csv` (citing `$152,198.09`, while disk actually shows `$136,489.18` with anomalous same-day `+364.95%` AMD and `+490.81%` PLTR rows) and still documents the dummy news fallback as expected behavior.
   * *Fix:* In Phase 0, tag `v4-final-ledger`, copy all old ledgers to immutable `results/archive/v4_pre_reset_<UTC_DATE>/` with SHA-256 checksums, and update `GEMINI.md` before changing execution code.

### 2.2 Major Structural & Quantitative Objections

* **The signal itself trails a simple 2-ETF blend at the same drawdown.** A passive **`67% SPY / 33% SGOV`** portfolio matches the `-12.7%` max drop of `XGBoost + prior_shift` while historically earning roughly `+63%` plus T-bill interest and Sharpe `>= 1.16` with zero ML models, zero sector caps, and near-zero failure surface.
* **News/FinBERT hurt historical performance.** Your own ablation (`results/committee_ablation_study.json`) shows FinBERT sentiment produced **`-11.81%` average return drag (`-0.18` Sharpe)**. Dropping news gating from live order decisions cuts both negative alpha and most fake-data failure surface.
* **Two conflicting sector maps & factor clustering.** `src/cross_asset_pooling.py` misses 17 of the 40 production tickers (sending them to `"General_Market"` and bypassing sector limits). Even with a `30–35%` GICS sector cap in `src/config.py`, `TECH` holds 16 of 40 tickers (40% of the universe) and semiconductors behave as one correlated bet.
* **Three overlapping orchestrators & heavy CI waste.** `src/autonomous_trader.py` (2,081 lines), `src/canary_trader.py` (1,226 lines), and `src/agent_committee.py` (2,485 lines) overlap heavily; `src/master_loop.py:311` calls `submit_bracket_order(..., timeout=10)` which raises `TypeError`; `autonomous_live_trader.yml` runs 48 times a day (~240 runs/week) for a daily-bar strategy; and CI installs `torch==2.15.0` CPU wheels even though neural networks are frozen.
* **Realized slippage vs. cost model.** Last Monday's `$252` fill gap across 4 orders is roughly `25–45 bps`, far above the `1.0 bps` assumed in `src/config.py`. Also, `src/alpaca_broker.py`'s `submit_bracket_order` hardcodes `"type": "market"`, `"time_in_force": "gtc"`, with no `limit_price` and no `client_order_id` (risking duplicate orders on retry).
* **Test isolation leak.** `PaperBroker._save()` only guards `paper_portfolio.json` during `pytest`; `tests/test_autonomous_trader.py` can still touch live `results/pilot_crypto_portfolio.json`.

### 2.3 Core Trade-Offs & Inventive Resolutions

| Trade-Off Accepted as Inevitable | Resolution Pattern | Concrete v5.0 Transform |
|---|---|---|
| Safe passive limit orders miss breakouts vs. market orders pay gap slippage | Dynamics + Cushioning | RTH-only collared marketable limit (`mid + ATR/spread cap`, `time_in_force="day"`, idempotent `client_order_id`). Unfilled capital stays earning yield in `SGOV`. |
| Deleting fake data causes crashes vs. keeping fake data poisons trades | Cushioning + Fail-Closed | Fail closed on trading (`skip new buys, keep stops`), fail open on observability (explicit `DATA_UNAVAILABLE` warning in Discord). |
| Cash shield misses V-shaped rebounds vs. staying invested suffers big drops | Dual-Threshold Hysteresis | Core **`SPY` / `SGOV` allocator** with a buffer band around `SMA200` (avoiding single-day flip-flops), plus staged re-entry and sell-first cash sequencing. |
| Single-stock ML overfits small samples vs. pooled DL adds noise (`std 36%`) | Core-Satellite / Shadow | Use `SPY`/`SGOV` (or a small capped liquid equity sleeve) as the live core; run per-stock `XGBoost + prior_shift` strictly in shadow or a bounded sleeve until it beats `67/33 SPY/SGOV` out-of-sample. |
| Clean `$100K` reset vs. keeping past history | Extraction + Single Truth | Archive v4 files read-only under `results/archive/v4_pre_reset_<DATE>/`; stamp every v5.0 report with `epoch=v5` and read balances live from Alpaca only. |
| Tight sector cap forces money into weaker stocks | Overflow Cushioning | Route capped-sector overflow directly into `SGOV` instead of forcing weak trades. Exempt `SPY` and `SGOV` from sector caps. |

### 2.4 Plain-English Glossary (For Owner & Discord Alerts)

* **`XGBoost`:** A decision-tree computer model trained on past stock price and volume patterns to estimate whether a stock is more likely to go up or down next.
* **`prior_shift`:** A simple adjustment that keeps the model's ranking of strong vs. weak stocks intact while shifting its overall odds to match how often that stock actually went up historically (fixing overly flat `platt` scores).
* **`SPY`:** An ETF tracking the 500 largest U.S. companies (the market benchmark).
* **`SGOV`:** An ETF holding very short-term U.S. Treasury bills (cash-like storage that earns steady interest during weak markets).
* **Two-gear regime allocator:** A traffic-light rule. When `SPY` stays above its 200-day average trend (with a small buffer), the portfolio takes normal stock risk; when it stays below, money rotates into `SGOV` T-bills to limit drops.

---

## 3. Architecture & Directory Boundaries

| Layer | Status in v5.0 | Contents / Rule |
|---|---|---|
| **Active Execution Path** | Live | One small `v5` pipeline (~300–500 lines), one canonical config (`account_id`, `inception_date`, `initial_capital`, `sector_cap`, `order_policy`, `regime_pair`), Alpaca-only `AlpacaBrokerBridge` (fail-closed, `client_order_id`, limit-collar support), `requirements-live.txt` (no PyTorch/CatBoost/Streamlit/MLflow). |
| **Reporting Workflows** | Reused & Fixed | `discord_briefing.yml` (daily Mon–Fri plain-English broker snapshot + skipped/unfilled order report) and `weekly_scorecard.yml` (Sunday live Alpaca query + real exposure % + benchmark vs. `67/33 SPY/SGOV` + Discord post + `if: failure()` alert). |
| **Frozen / Archived** | Inactive (zero active imports) | `results/archive/v4_pre_reset_<DATE>/` (old ledgers + SHA-256), crypto pilot modules, pooled neural nets (`ResNet-MLP`, `Gated GLU`), legacy `autonomous_trader.py` 48×/day cron, `agent_committee.py` FinBERT gating, and unverified news/biotech/credit scrapers. |

---

## 4. Goals vs. Non-Goals

### In-Scope Goals
* One reconciled `$100,000` Alpaca Paper (`[REDACTED_ALPACA_ACCOUNT_ID]`) equity portfolio with zero competing local ledgers in Git.
* Zero fake/dummy/placeholder data in active code paths or cached files, with fail-closed behavior and loud Discord alerts on errors.
* One canonical config driving sizing (ratio of live equity, never stale dollar floors), sector caps, limit-order collars, and kill switch (`TRADING_HALT=true`).
* Clear plain-English daily and weekly Discord reports showing real fills, unfilled limit orders, current regime gear (`SPY` vs. `SGOV`), data health, and progress vs. `67/33 SPY/SGOV`.
* Pre-live test safety guard (`conftest.py` blocking real Alpaca network calls by default) and 1-week dry-run shadow validation before unlocking live paper orders.

### Out-of-Scope Non-Goals
* Real-money brokerage execution (strictly Alpaca Paper `[REDACTED_ALPACA_ACCOUNT_ID]`).
* Crypto trading and separate `ALPACA_CRYPTO_*` wallets (frozen).
* Pooled deep-learning models (`ResNet-MLP`, `Gated GLU`, Transformers, Mamba) — rejected after 5-seed robustness failure.
* Rebuilding UI dashboards while core execution, broker reconciliation, and reporting are being simplified.
* Complex multi-step limit-chasing order engines beyond a single RTH collared limit order with `day` TIF.

---

## 5. Alternatives Weighed

1. **Patching `canary_trader.py` and keeping both `autonomous_trader.py` + local JSON ledgers:** Rejected — preserves three conflicting balances, stale `$118K` CPPI/SDE cash floors, 48×/day CI waste, and silent failure paths.
2. **Promoting pooled PyTorch `ResNet-MLP` or `Gated GLU`:** Rejected — failed 5-seed robustness (`std 27–36%`), drawdowns `-24%` to `-27%`, and `ResNet-MLP` was beaten by a random date shuffle (`+87.02%` vs. `+64.12%`).
3. **Keeping FinBERT news sentiment in the live buy gate:** Rejected — historical ablation showed `-11.81%` return drag / `-0.18` Sharpe drag and re-exposes the pipeline to dummy-news and ticker-extraction failures.
4. **Deleting old `results/paper_portfolio.json` and `results/executed_trades.csv`:** Rejected — violates audit-trail integrity; archive immutably with SHA-256 checksums instead.

---

## 6. Key Decisions & Sequencing for Next Steps

### Ordered Cutover Plan (Do Not Skip)
1. **Phase 0 — Governance & Archive:** Tag `v4-final-ledger`, copy legacy ledgers into `results/archive/v4_pre_reset_<DATE>/` with SHA-256 manifest, update `GEMINI.md`, and disable redundant `autonomous_live_trader.yml` (48×/day) and crypto crons.
2. **Phase 1 — Broker Hygiene & Fail-Closed Core:** Verify `[REDACTED_ALPACA_ACCOUNT_ID]` is flat (`0` positions, `0` open orders) at exact reset balance (manual confirmation required before closing the 4 live green positions). Make `AlpacaBrokerBridge` fail closed (delete fake `$100K` and `SIMULATED_SUCCESS`), add `client_order_id` and RTH `day` collared limit orders, and add `TRADING_HALT` kill switch.
3. **Phase 2 — Single v5 Pipeline & Zero Fake Data:** Create one canonical v5 config + slim `requirements-live.txt` (no PyTorch). Remove `_generate_dummy_news`, `NCT-MOCK-*`, fake FDA `NDA-*`, hardcoded `credit_risk.py` defaults, and purge tainted `data/raw/*_news.csv`. Add true `prior_shift_parameters.shift_B` if the equity sleeve is active.
4. **Phase 3 — Honest Daily & Weekly Discord Reporting:** Rewrite `weekly_scorecard.py` to query Alpaca directly, compute real invested %, benchmark against `67/33 SPY/SGOV`, wire `DISCORD_WEBHOOK_URL` + `ALPACA_BASE_URL`, decouple `send_discord_briefing.py` from legacy 40-ticker cold scrapes, and fail loudly (`non-zero` exit + `if: failure()` alert).
5. **Phase 4 — Offline Tests & 1-Week Dry-Run:** Add `conftest.py` Alpaca network guard, verify idempotent reruns / partial fills / sector caps / kill switch / zero fake fallbacks using `tmp_path`, then run 1 week in `DRY_RUN=true` inspecting real Discord embeds before enabling paper execution.

### Open Decisions Resolved by Owner (`2026-12-30`)
1. **Deadlock-free single-pass core (no waiting between systems):** Run one linear pass per daily cycle — (a) read live Alpaca balance (abort only if Alpaca itself is unreachable), (b) set max stock budget from `SPY` vs. `SMA200` (with a small buffer band), (c) rank stocks with valid data using per-stock `XGBoost + prior_shift` (skip only any single ticker whose data is missing — never freeze the whole portfolio), (d) exclude news/FinBERT from blocking buys so news outages can never deadlock orders, (e) route any unfilled or capped-sector budget straight into `SGOV` T-bills so capital never sits idle.
2. **Risk caps (confirmed):** Fixed **`30%` max per GICS sector** plus a **`20%` chip/AI sub-cap**. If a winning position drifts above the cap, **block new buys** in that sector (do not force-sell winners); route overflow cash into `SGOV`.
3. **Existing 4 open positions (`CVX`, `XOM`, `RTX`, `AAPL`):** **Keep them open** (do not force-close). Stamp v5.0 inception honestly using Alpaca's exact live broker equity at cutover (e.g., `$102,080.40`, noting `$100,000` nominal base + prior realized carry separately) so v5.0 return math has zero fabricated numbers.
4. **Loss brake & smart re-entry:** Warn on Discord at **`-10%`** drawdown from v5.0 peak and automatically pause **new buys** at **`-13.8%`** drawdown (existing stop-losses stay active). After any stock closes, enforce a **`72-hour` (`3`-trading-day) cooldown** to prevent ping-pong churn — then allow automatic re-entry whenever `SPY` regime, `XGBoost + prior_shift`, and sector caps all clear again.

### Note on Remaining Pre-Implementation Work
* All 7 Goldfish blockers remain mandatory before enabling live v5.0 order execution: archive v4 ledgers & update `GEMINI.md`, remove all fake fallbacks (`alpaca_broker.py`, `data_ingestion.py`, `biotech_catalyst_radar.py`, `credit_risk.py`, `send_discord_briefing.py`), replace stale `$109K`/`$118K` floors with live equity ratios, compute/save real `prior_shift_parameters.shift_B`, rewrite `weekly_scorecard.py` against live Alpaca API + wire Discord failure alerts, and complete 1 week of `DRY_RUN=true` shadow verification.
