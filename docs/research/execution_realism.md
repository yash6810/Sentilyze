# Sentilyze — Execution Realism, Bar Magnification & Gap Protocol

**Document Version:** 1.0.0  
**Audit Date:** October 29, 2026  
**Repository:** `D:\Sentilyze`  
**Auditor:** Quantitative Systems Architect & Research Lead  
**Scope:** Forensic analysis of intraday execution assumptions, same-bar stop/target conflicts, adverse gap fills, and bar magnification.

---

## 1. Executive Summary

Daily-bar (OHLCV) backtesting inherently suffers from the **intraday sequencing ambiguity**: when a daily candle's Low breaches the stop-loss price and its High reaches the take-profit price on the same trading session, daily summary statistics cannot determine which price level was touched first.

In retail trading platforms, strategies often assume optimistic fills (claiming the take-profit executed first). In institutional quantitative modeling, this assumption introduces severe survivorship bias and inflates strategy win rates.

This document audits Sentilyze's current execution policy in `src/backtesting.py` and establishes an institutional execution realism protocol incorporating **conservative worst-case fill heuristics**, **adverse gap-through-stop modeling**, and a **lower-timeframe Bar Magnifier Engine**.

---

## 2. Current Execution Mechanics in `src/backtesting.py`

### 2.1 The Same-Bar Conflict Policy
Inspection of `src/backtesting.py` (lines 373–390) reveals the active handling:
```python
# Intraday bar boundary checks
stop_hit = today_low_price <= current_stop_loss
target_hit = today_high_price >= take_profit_price

if stop_hit and target_hit:
    # Institutional Worst-Case Fill: stop executes first
    exit_triggered = True
    exit_price = current_stop_loss
    exit_reason = "stop_loss_conflict"
```
* **Audit Finding**: Sentilyze currently implements an **Institutional Worst-Case Fill Policy**. Whenever both boundaries are breached on the same day, the engine assumes the stop-loss executed first.
* **Empirical Analysis**: While conservative and non-optimistic, this heuristic penalizes wide-range volatile days (e.g. Fed announcement days) where prices may have surged to take-profit before selling off late in the session.

### 2.2 Gap-Through-Stop Mechanics
In lines 363–372:
```python
# Opening gap checks
if today_open_price <= current_stop_loss:
    exit_triggered = True
    exit_price = today_open_price
    exit_reason = "stop_loss_gap"
```
* **Audit Finding**: When an equity gaps down overnight below the stop-loss level, the strategy does **not** fill at the theoretical stop price. It fills at `today_open_price`, correctly capturing the adverse overnight slippage and gap loss.

---

## 3. The Bar Magnifier Engine (Lower-Timeframe Sequencing)

To eliminate the heuristic conflict assumption without requiring massive tick databases, we specify a **Bar Magnifier Engine** inspired by TradingView Pine Script v6:

```mermaid
flowchart TD
    A["Daily Bar Evaluation: High >= TP AND Low <= SL"] --> B{"Is Intraday Hourly (1h) Bar Cache Available?"}
    B -- YES --> C["Load 7 Hourly Bars for Date t from DuckDB Lake"]
    C --> D["Iterate Through Hourly Bars chronologically: 09:30 -> 15:30"]
    D --> E{"Which Hourly Bar breaches boundary first?"}
    E -- Hourly Low <= SL First --> F["Fill Stop-Loss at SL Price (or Hourly Open if gapped)"]
    E -- Hourly High >= TP First --> G["Fill Take-Profit at TP Price (or Hourly Open if gapped)"]
    B -- NO --> H["Fallback to Institutional Worst-Case Heuristic: Fill Stop-Loss First"]
```

### 3.1 Data Requirements for Bar Magnification
* Source: 1-hour OHLCV bars cached in DuckDB (`data/sentilyze_market.duckdb`).
* Footprint: 7 bars per trading day $\times$ 1,175 days $\approx 8,225$ rows per ticker ($\approx 600\text{ KB}$ Parquet per ticker).
* Storage: Entire 7-ticker universe requires $< 5\text{ MB}$ of local DuckDB storage.

---

## 4. Volatility-Scaled Adverse Slippage

While the baseline currently applies a fixed $1.0\text{ bps}$ adverse slippage on both BUY and SELL legs, physical execution during high-volatility regimes experiences wider execution slippage. 

We specify a **Volatility-Scaled Slippage Model** inside `src/cost_model.py`:

$$\text{Slippage}_{\text{effective}, t} = \text{Slippage}_{\text{base}} \cdot \max\left(1.0, \frac{\text{ATR}_{14, t}}{\overline{\text{ATR}}_{14, 50}} \right) \cdot \left( 1.0 + \mathbf{1}_{\{\text{VIX}_t > 25\}} \cdot 0.50 \right)$$

* In normal market conditions ($\text{VIX} \le 20$), slippage remains $1.0\text{ bps}$.
* In extreme crisis regimes ($\text{VIX} > 30$, $\text{ATR}$ doubling), slippage expands realistically to $2.5–3.5\text{ bps}$, preventing backtest over-optimism during market panics.

---

## 5. Market Impact Relevance Assessment (Almgren-Chriss)

Sentilyze includes an Almgren-Chriss implementation in `src/almgren_chriss_execution.py`.
* **Institutional Assessment**: The average order size for Sentilyze's risk-constrained strategy is \$2,000–\$2,500 (~15–50 shares of mega-cap equities like NVDA, AAPL).
* **Average Daily Volume (ADV)**: NVDA trades ~40,000,000 shares daily. An order of 50 shares represents $0.000125\%$ of daily turnover.
* **Conclusion**: Permanent and temporary market impact is mathematically negligible ($< 0.001\text{ bps}$) for these position sizes. Enabling complex market-impact equations in the daily backtester adds computational overhead without affecting results. Almgren-Chriss is appropriately retained for large-ticket broker routing and disabled for daily backtest benchmarks.
