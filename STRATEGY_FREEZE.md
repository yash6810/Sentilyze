# Sentilyze Quantitative Strategy Freeze Protocol

**Effective Freeze Date**: `2026-11-02`  
**Baseline Fix Commit Hash**: `GIT_COMMIT_HASH_PLACEHOLDER`  
**Freeze Expiration**: When `results/scorecard.md` outputs `PASS` or `FAIL` (minimum 8 full weeks and 30 closed trades).  
**Enforcement Mechanism**: Automated CI test [`tests/test_strategy_freeze.py`](tests/test_strategy_freeze.py).  

## 1. Freeze Mandate

From **November 02, 2026 forward**, no changes, adjustments, re-calibrations, or hotfixes are permitted to:
1. **Core Strategy & Risk Source Modules (195 files)**: All modules in [`src/*.py`](src/)
2. **Production Model Weights (1974 models)**: All XGBoost JSON models in [`models/*.json`](models/)
3. **Persistent Learned State & Memory**: [`results/agent_learning_memory.json`](results/agent_learning_memory.json) and all files in [`results/agent_memory/`](results/agent_memory/)
4. **Live Execution Workflow & Scripts**: [`.github/workflows/autonomous_live_trader.yml`](.github/workflows/autonomous_live_trader.yml), [`scripts/run_247_daemon.py`](scripts/run_247_daemon.py), [`scripts/weekly_scorecard.py`](scripts/weekly_scorecard.py)
5. **Pinned Dependency Requirements**: [`requirements.txt`](requirements.txt) & [`requirements-dev.txt`](requirements-dev.txt)

> [!IMPORTANT]
> **Any change to a frozen file restarts the 8-week clock and must be logged in `CHANGELOG.md` with date and reason.**

Any modification to strategy parameters, thresholds, risk gates, learning state, dependencies, or model weights will cause the continuous integration test `tests/test_strategy_freeze.py` to immediately fail.

## 2. Learned State & Pinned Configuration Hashes (SHA-256)

| File Path | SHA-256 Digest |
| :--- | :--- |
| `.github/workflows/autonomous_live_trader.yml` | `54e423ac2bea2e3c882b0859414f8d46680ae72778fad0e716f9d8da9331d52a` |
| `requirements.txt` | `ecb8365cf752da713623a1c701ac6c158dfc5b7efd1c91b412e33c7f0869475c` |
| `requirements-dev.txt` | `4c9e67f52217c5c10dfd725804913f3d36294f8981f8b3f4d9d0b2a30330f780` |
| `scripts/run_247_daemon.py` | `05fc3fc025ff2f71ecd749144fce2687ac498b3df6347bd2269811ff483f84ce` |
| `scripts/weekly_scorecard.py` | `2b61eb95af650a699047d7a44447028a33b8bacf7a088422def1ddeb18ac1c81` |
| `results/agent_learning_memory.json` | `9c5b84f27812d179d845d4722e6b90d781941199b728916baea7893f622a644b` |
| `results/agent_memory/committee_weights.json` | `523f964dcc6bccf3cd383aa0ecfb32ab8278468c1befdb0f6f89ebaa513bbd58` |
| `results/agent_memory/semantic_rules.json` | `244897ab6250ee84963d1ab99c15a3bd74251cf735d739d11bf40c5c5b26a206` |
| `results/agent_memory/session_episodic_memory.json` | `2f5b75a57fcdfb06c51c9868c25978c9afc87d7b7b6e9b02d0e5a7f53525e5e9` |
| `results/agent_memory/trade_postmortems.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

## 3. Core Strategy Modules Sample (SHA-256)

| Core Module | SHA-256 Digest |
| :--- | :--- |
| `src/agent_committee.py` | `e3d6712c8c2affb52d089a39c585cc2ea8466a3b4e64b9f45465d11da842e927` |
| `src/autonomous_trader.py` | `bc75d7a3e850afd9cee0277152edd28f8127e9c599b13ad747b9af6824830dcf` |
| `src/paper_broker.py` | `6e47ed5fe0073792e01f98114bdf20c7239cfedf9d2e589a4c4479484603a406` |
| `src/alpaca_broker.py` | `d48079772b2e89df98f8e3e3aa46d0fef0ee62ce3ed89173bc0d73014e3ff596` |
| `src/post_mortem_learner.py` | `e56670a47ae6074d2a2e528d019c9eb8fbfe8a024c1c57c7fcbb3fa192f67eed` |
| `src/agent_memory.py` | `d6c4ef9b2a91a16b685006bce8a1a8d633108cae61ec14c3aee9cfd29ecc7ca2` |

## 4. Production Model Weights (1974 Models)

All 1974 XGBoost production models in `models/*.json` are cryptographically frozen. The complete list of SHA-256 signatures is tracked in [`results/strategy_freeze_manifest.json`](results/strategy_freeze_manifest.json). Below is a sample of key active universe models:

| Model File | SHA-256 Digest |
| :--- | :--- |
| `models/NVDA_model.json` | `cb6708b9e4614729063bd4f38d103f9de43b40127c3b67fdbbc03674c032dcb2` |
| `models/AAPL_model.json` | `b8c1e20dda370c0525100c0e1ca6cd94370f89a60a13c850aae235d1bb9573cf` |
| `models/MSFT_model.json` | `e752e0e9b1a0264391e740af18e18af4fd9341a907019d8f1ce4d37497e2caf3` |
| `models/GOOGL_model.json` | `b1a5521057ba0296a04f7588c577661a3b3f8b5271655121dd02fb5de9361271` |
| `models/AMZN_model.json` | `d8333357a895074917209d001bb49093bb087c03aa53e2505188cd5168dc45c2` |
| `models/META_model.json` | `2500941fda415e9e4cb5f9127984a814bb97d965e4997fe43f6c9277921cde78` |
| `models/TSLA_model.json` | `21af4b8905c11173dbf55b7c5e5e2c104be26840836c9df1f99470423361a27b` |
| `models/SPY_model.json` | `4789d6461e45b3243b5ce3549cdb324a5387ab31b5416687ebeacfb06b5cb331` |
| `models/QQQ_model.json` | `c38284fe59614dbd133b1f3439ca354b89b673a08f03cdf6c29cdbe900c29268` |
| `models/WMT_model.json` | `ab09fa25e44c169b3df1a9847218d103ea87c26d1a35b6fe2bfccc8b53b25d80` |

## 5. Runtime Inputs & Neural Tensorial Weights (SHA-256)

Every non-.py file read on the live execution path is cryptographically signed:

| File Path | SHA-256 Digest |
| :--- | :--- |
| `stocks.txt` | `1e97879792f54438b0c7be1b7f3e06a014787f56bd64e238e62e327e509679c6` |
| `models/drl_policy/ADP_drl_weights.pt` | `52b74dc2b6db9ff286d0846da42ae8885903d4006f8c76971f06b5e635e23d44` |
| `models/drl_policy/NVDA_drl_weights.pt` | `de5e314f2a2da6e91fa404509fa89247abe74c11e46485831b2c6b8b5a9d6e81` |
| `models/drl_policy/universal_drl_master_policy.pt` | `a638fc083a4f6ed58b453f26330cb739c1d7e702e2e2fe13837086f5ad296410` |
| `models/drl_policy/universal_drl_policy.pt` | `65fff01e1b6af260b7f6c6aa759bcfc961d3d0f8388b6d5765b5ae66fd1946b0` |
| `models/finbert-fine-tuned/config.json` | `49cd08cc0309bd3682c1caa557d48ee586f3587070085a088d226452ac54ae9c` |
| `models/finbert-fine-tuned/model.safetensors` | `efac5d3b168d32c8c5bd11205822717122018bc05f70404ff0b4e1094a6ce6f5` |
| `models/finbert-fine-tuned/special_tokens_map.json` | `720daf6039a8e7b67c1d9f4c4c7861ef46e3571056438701790bff4569bb43d3` |
| `models/finbert-fine-tuned/tokenizer.json` | `b0b91124598d9742e559898743160c7957ef46d10047021a6026836d9ec8c92a` |
| `models/finbert-fine-tuned/tokenizer_config.json` | `1a7877ca5109efce475863c3dd861c1d6dd00a6bd0a1c2ead4a6b59e0a5a0775` |
| `models/finbert-fine-tuned/vocab.txt` | `85f2481b4e3c25a7ece5e0e4930631a75c1a5fe2d31b0ecd9b5d51136ab98de8` |
| `models/fingpt_materiality_adapter.pt` | `8e544950cb2f5fcae621c098b0332a3cbc5519effe65cd4c9f7b6c2e2c898912` |
| `models/finjepa_latent_physics.pt` | `feb22f2f4dfd350fde0f6c85f44342151b9722256989e963534c26f3969b476a` |
| `models/finmamba_jepa_master.pt` | `ec372dbd1e8ced55220b49e6edce19b4a39867b60c46bd88a114f9bc9df61e0b` |
| `models/ft_transformer.pt` | `4f482b9deeabdad0d28c9d72adee1da030e858997cde7c2fbfc710be0b60bf60` |
| `models/neural_sde_jump.pt` | `023b112a53e2640b769a48b54f46ff41328e0ccec13fa23d33fcdcee67c03826` |

## 6. Exit Behavior & Brokerage Execution Model

- **Alpaca Live Account**: In the live autonomous execution path (`autonomous_live_trader.yml`), all equity exits on Alpaca (`[REDACTED_ALPACA_ACCOUNT_ID]`) occur **exclusively through native entry-time exchange-side OCO bracket legs** (`take_profit.limit_price` and `stop_loss.stop_price`). Alpaca's matching engine executes either the limit sell (take-profit) or stop sell (stop-loss) automatically; when one leg fills, Alpaca server-side cancels the other leg.
- **Simulation Ledger**: Intraday discretionary exits, breakeven trails, and committee veto exits evaluated in `AutonomousTradingEngine._evaluate_portfolio_exits()` and `PaperBroker.execute_manual_sell()` apply **strictly to the local simulation ledger** (`results/paper_portfolio.json`). They do not submit market or limit sell orders to Alpaca.
- **Historical Orders Source of Truth**: Across all 19 realized sell executions recorded in `results/alpaca_orders.csv`, exactly 17 closed via limit bracket legs (take-profit fills), 1 closed via a stop bracket leg (AKAM stop-loss fill), and 1 closed via an immediate test market order on `BTC/USD` (order `78c12d32-43d8-4d9f-9ba1-1eb5053baea5` placed on 2026-10-16 at 15:43:21Z; Alpaca does not support OCO brackets on crypto assets). The function `execute_daily_signals()` (which contains the `MODEL_SELL` hook and calls `alpaca.close_position()` at `src/paper_broker.py:697`) is never called by the live trader (`autonomous_live_trader.yml` / `src/autonomous_trader.py`) nor by any scheduled GitHub Actions workflow (0 occurrences across `.github/workflows/`).

---
*Enforced by Sentilyze Audit Protocol and `tests/test_strategy_freeze.py`.*