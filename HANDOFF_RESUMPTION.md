# SENTILYZE — ENGINEERING HANDOFF & RESUMPTION GUIDE

**Timestamp:** October 28, 2026  
**Active Branch:** `fix/risk-based-position-sizing`  
**Active HEAD Commit:** `ff2c18059e8e188d1ca24d2bd2234b6769c24622`  
**Base `main` Commit:** `21cc2b32d1917ea68b01065d95b3f663f6e35236` (Phase 6.2 merged)  
**Working Tree Status:** 100% Clean (`git status --short` returns 0 changes)  

---

## 1. What Was Accomplished in this Session

1. **Phase 6.2 Merged into `main`:**
   - Baseline `main` was fast-forward merged to `21cc2b32d1917ea68b01065d95b3f663f6e35236`.
   - Contains all Phase 4–6.2 authoritative broker reconciliation fixes (non-expiring 404 reservations, exact-match closed-order exits, active covering stop verification).
2. **Feature Branch Created:**
   - `git checkout -b fix/risk-based-position-sizing` from `21cc2b32`.
3. **Institutional Risk-Constrained Position Sizing Implemented:**
   - Created `src/position_sizing.py` with `calculate_risk_constrained_shares(...)`:
     - Solves $N = \min(N_{\text{risk}}, N_{\text{exposure}}, N_{\text{cash}})$.
     - Bounds capital at risk to configurable budget (default: $2.0\%$ of equity).
     - Preserves $25\%$ nominal concentration cap and respects committee `target_kelly_pct`.
     - Accounts for available unreserved cash, $\$1,000$ cash moat, and $1.0\%$ slippage buffer.
     - Whole-share rounding for equities, 6-decimal precision for crypto.
     - Strict fail-closed zero-share rejection (eliminates naive `max(1.0, ...)` rounding).
4. **Primary Engine Integration:**
   - Replaced old sizing in `src/autonomous_trader.py:2940` with `calculate_risk_constrained_shares`.
   - Added **Invariant 7 (`risk_budget_bound`)** to `FormalLogicZ3RuleGate` in `src/autonomous_trader.py:246`.
5. **Testing Verification:**
   - `tests/test_risk_position_sizing.py`: **12/12 PASSED** (0.85s).
   - `tests/test_broker_execution_safety.py`: **54/54 PASSED** (241.22s).
   - **Total:** **66/66 tests passing with ZERO regressions.**
6. **Code Quality:**
   - Formatted with `black`, zero `flake8` lint errors.
   - Rebuilt knowledge graph via `graphify update .` (5,215 nodes, 265 communities).
   - Committed cleanly as `ff2c1805`.

---

## 2. Remaining Tasks to Complete

There are 3 specific, tightly scoped tasks remaining to finalize risk-sizing integration:

### Task 1: Unify the Two Legacy Bypass Paths
Two legacy entry points currently bypass `calculate_risk_constrained_shares`:
1. **`execute_committee_order` in `src/agent_committee.py:1940-1970`:**
   - Currently uses `invest_amount = min(invest_amount, max_ticket_allowed, cash_avail * 0.20)` and `shares = int(invest_amount // spot_price)`.
   - Fix: Route through `calculate_risk_constrained_shares(ticker, spot_price, sl, total_equity, cash_avail, ...)`.
2. **`execute_daily_signals` in `src/paper_broker.py:915-950`:**
   - Currently uses `allocation_per_stock = min(raw_allocation, 10500.0)` and `shares = int(allocation_per_stock // price)`.
   - Fix: Move `sl_target` calculation *before* share sizing, and route through `calculate_risk_constrained_shares`.

### Task 2: Remove Dead Code
- Delete dead function `_generate_dummy_news` from `src/data_ingestion.py:634`.

### Task 3: Add End-to-End Quantity Verification Test
- In `tests/test_risk_position_sizing.py`, add `test_autonomous_trader_e2e_risk_sizing_quantity()` verifying that `run_autonomous_cycle` dispatches the exact quantity calculated by `calculate_risk_constrained_shares` to `mock_alpaca.submit_bracket_order`.

### Task 4: Merge to `main`
- Run all 66+ tests.
- Merge `fix/risk-based-position-sizing` into `main`.

---

## 3. Copy-Paste Prompt for Your Second Account

When opening a new session in your second account, simply paste this exact prompt:

```markdown
Resume the Sentilyze engineering work from `HANDOFF_RESUMPTION.md`.

Current state:
- Active branch: `fix/risk-based-position-sizing` at commit `ff2c1805`
- Phase 6.2 is already merged into `main` (`21cc2b32`)
- `src/position_sizing.py` is implemented with 66/66 tests passing

Please execute the remaining tasks:
1. Route the two legacy entry paths through `calculate_risk_constrained_shares`:
   - `src/agent_committee.py:1940-1970` (`execute_committee_order`)
   - `src/paper_broker.py:915-950` (`execute_daily_signals`)
2. Delete orphaned `_generate_dummy_news` in `src/data_ingestion.py:634`.
3. Add end-to-end integration test in `tests/test_risk_position_sizing.py`.
4. Run tests, format with black, run flake8, and merge `fix/risk-based-position-sizing` into `main`.
```
