# Sentilyze — Data Coverage Audit & Gap Analysis

**Document Version:** 1.0.0  
**Audit Date:** October 29, 2026  
**Repository:** `D:\Sentilyze`  
**Auditor:** Quantitative Systems Architect & Research Lead  
**Scope:** In-depth audit of data sources, latency, point-in-time integrity, staleness risks, and expansion priority.

---

## 1. Executive Summary

A trading strategy cannot outperform the statistical information content of its underlying data. This audit examines every market data stream, news feed, regulatory filing crawler, and macroeconomic input currently active or accessible in Sentilyze.

### Primary Data Findings
1. **Synthetic News Quarantined**: `_generate_dummy_news()` in `src/data_ingestion.py` is confirmed **strictly quarantined**. When news is unavailable, an explicit `news_available = False` flag is emitted; synthetic news never reaches trading decisions.
2. **Sentiment Forward-Fill Poisoning Vulnerability**: In `src/feature_engineering.py:407`, `merged_df.ffill(inplace=True)` indefinitely propagates single news sentiment scores across days, weeks, and months where zero news occurred. For instance, in `data/raw/AAPL_news.csv`, an isolated headline from 2022 remains frozen in the feature matrix for subsequent months.
3. **SEC EDGAR High-Fidelity Filings Underutilized**: Form 8-K material events and Form 4 insider cluster buys are accurately extracted from `data.sec.gov`, but only feed a standalone crawler rather than generating persistent multi-horizon event features for XGBoost.

---

## 2. Comprehensive Inventory of Current Data Sources

| Provider / Source | Data Type | Frequency / Horizon | Delay / Freshness | Licensing & Cost | Point-in-Time Safe? | Failure Behavior |
|---|---|---|---|---|:---:|---|
| **Alpaca Data API v2** | US Equity OHLCV, Volume | Daily bars (10y) | 15-min delay (IEX) / Real-time (SIP) | Free tier / \$99 institutional | **Yes** (Date normalized) | Falls back to Polygon $\to$ FMP $\to$ Yahoo $\to$ Cache |
| **Polygon.io** | US Equity OHLCV, Quotes | Daily bars | 15-min delay (Free tier) | Free tier / \$29-\$199/mo | **Yes** | Emits warning, falls back to FMP |
| **Yahoo Direct Chart / yfinance** | US Equity OHLCV, Splits, Divs | Daily bars | 15-min delay | Free / Web scraping rate limits | **Yes** (shifted by 1 day) | Rate-limits with 30s sleep; falls back to disk cache |
| **SEC EDGAR REST API** | Form 8-K, Form 4 Filings | Real-time filing ingest | Instantaneous (<1s) | **Free government public endpoint** (10 req/s) | **Yes** (Filing timestamp logged) | Emits empty list; returns neutral sentiment |
| **Google News RSS** | Financial news headlines | Continuous RSS feeds | ~5–30 min delay | Free public RSS | **Yes** (`publishedAt` parsed) | Falls back to Yahoo Finance stream |
| **Benzinga News Wire** | Breaking market catalysts | Real-time news wire | ~1–5 min delay | API key / RSS feed | **Yes** | Falls back to Reddit stream |
| **Reddit Comment Stream** | Social retail sentiment | Continuous stream | Sub-minute | Free public Reddit JSON | **Partial** (noisy timestamps) | Emits empty list |
| **CBOE VIX Index** | Implied market volatility | Daily Close, MA5 | Daily Close ($t-1$) | Free Yahoo Finance index | **Yes** (Shifted by 1 day) | Defaults to 0.0 if missing |

---

## 3. Data Ingestion Architecture & Provenance Flow

```mermaid
flowchart TD
    subgraph Market_Data_Router ["Market Data Priority Router (src/data_ingestion.py)"]
        M1["1. Alpaca API v2 (v2/stocks/bars)"] -->|If empty/no key| M2["2. Polygon.io Feed"]
        M2 -->|If empty/no key| M3["3. Financial Modeling Prep (FMP)"]
        M3 -->|If empty/no key| M4["4. EOD Historical Data (EODHD)"]
        M4 -->|If empty/no key| M5["5. Direct Yahoo Chart API"]
        M5 -->|If empty/blocked| M6["6. yfinance Library"]
        M6 -->|If empty/offline| M7["7. DuckDB Local Lakehouse"]
        M7 -->|If empty| M8["8. Local CSV: data/raw/{ticker}_price_history.csv"]
    end

    subgraph News_Data_Router ["News & Catalyst Priority Router (src/data_ingestion.py)"]
        N0["0. Committed Daily Universe Cache (news_cache_YYYY-MM-DD.json)"]
        N0 -->|Cache miss| N1["1. Google News RSS"]
        N1 -->|If empty| N2["2. Yahoo Finance Live Stream"]
        N2 -->|If empty| N3["3. Finnhub Company News API"]
        N3 -->|If empty| N4["4. Marketaux Financial News API"]
        N4 -->|If empty| N5["5. Polygon.io Reference News"]
        N5 -->|If empty| N6["6. NewsAPI.org Endpoint"]
        N6 --> N7["7. ALWAYS Ingest SEC Form 8-K Regulatory Filings"]
        N7 --> N8["8. ALWAYS Ingest Benzinga News Wire"]
        N8 --> N9["9. ALWAYS Ingest Reddit 8-Station Stream"]
        N9 --> N10["10. Semantic Deduplication & Sentiment Scoring"]
        N10 -->|If all fail| N11["11. NO SYNTHETIC FALLBACK (news_available = False)"]
    end
```

---

## 4. Critical Data Gaps & Vulnerabilities

### Gap 1: Sentiment Forward-Fill Poisoning
* **Vulnerability**: In `src/feature_engineering.py:407`:
  ```python
  merged_df.ffill(inplace=True)
  ```
  Financial news is episodic. If a company receives positive news on Monday, and zero news for the next three weeks, forward-filling holds `mean_sentiment_score` constant for 15 consecutive trading sessions.
* **Remediation**: Implement exponential sentiment decay:
  $$S_t = S_{t-1} \cdot e^{-\lambda \Delta t} + S_{\text{new}, t}$$
  With a half-life of 3 trading days ($\lambda = \frac{\ln(2)}{3} \approx 0.231$), sentiment naturally returns to neutral ($0.0$) in the absence of new catalysts.

### Gap 2: Survivorship Bias in Universe Definition
* **Vulnerability**: Evaluating only the 2026 tech leaders (NVDA, AAPL, MSFT, GOOGL, META, AMZN, TSLA) over 2022–2026 creates strong survivorship and selection bias. These stocks represent the strongest performers in US equity history.
* **Remediation**: Test strategies against a broader liquid cross-section, including companies that lagged (e.g. INTC, WBD) or experienced severe drawdowns, to evaluate downside risk accurately.

### Gap 3: Missing Macro & Fundamental Event Inputs
* **Vulnerability**: The strategy relies on technical indicators, VIX, and news headlines, but ignores:
  - Federal Reserve FOMC interest rate announcements.
  - Quarterly Earnings Report release dates and EPS surprises.
  - Historical corporate balance sheet trends (e.g., Debt/Equity, Free Cash Flow yield).
* **Remediation**: Connect `src/sec_crawler.py` (Item 2.02 earnings) and FRED macro series (10-Year Treasury Yield, Fed Funds Effective Rate) to construct event-distance features.

---

## 5. Source-Priority Table & Cost-versus-Value Assessment

| Priority | Proposed Source / Data Category | Estimated Integration Cost | Expected Incremental Alpha Value | Complexity | Feasibility |
|:---:|---|:---:|:---:|:---:|:---:|
| **P0** | **Sentiment Exponential Half-Life Decay ($t_{1/2} = 3\text{d}$)** | **Zero** (Algorithmic fix) | **High** (Eliminates sentiment drag) | Low | Immediate |
| **P1** | **FRED Macroeconomic Series (10Y Yield, Fed Funds, Credit Spread)** | **Zero** (Free St. Louis Fed API) | **High** (Regime identification) | Low | 1 Day |
| **P1** | **Point-in-Time Earnings Announcement Calendar (yfinance/SEC)** | **Zero** (Available in yfinance/SEC) | **High** (Avoids holding into earnings binary risk) | Medium | 2 Days |
| **P2** | **Top 50 S&P 500 Historical OHLCV Pool** | **Zero** (Cached locally via Alpaca) | **High** (Eliminates single-asset overfit) | Medium | 2 Days |
| **P3** | **Options Implied Volatility Surface & GEX Walls** | Paid API (\$50–\$150/mo) | Medium | High | Deferred |
| **P4** | **Tick-Level / 1-Minute Level Intrabar Feeds** | Paid (\$100–\$500/mo, Storage heavy) | Low for daily momentum | Very High | Deferred |
