Resume the Sentilyze engineering work from `HANDOFF_RESUMPTION.md`.

Current state:
- Active branch: `fix/risk-based-position-sizing` at commit `42a7bc56`
- Phase 6.2 is already merged into `main` (`21cc2b32`)
- `src/position_sizing.py` is implemented with 66/66 tests passing

Please execute the remaining tasks:
1. Route the two legacy entry paths through `calculate_risk_constrained_shares`:
   - `src/agent_committee.py:1940-1970` (`execute_committee_order`)
   - `src/paper_broker.py:915-950` (`execute_daily_signals`)
2. Delete orphaned `_generate_dummy_news` in `src/data_ingestion.py:634`.
3. Add end-to-end integration test in `tests/test_risk_position_sizing.py`.
4. Run tests, format with black, run flake8, and merge `fix/risk-based-position-sizing` into `main`.
