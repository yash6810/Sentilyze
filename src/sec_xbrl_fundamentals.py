"""
Zero-cost institutional SEC EDGAR XBRL fundamental data extractor.

Fetches official US-GAAP company facts from:
    https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json

Design invariants:
- Uses declared SEC Fair Access User-Agent and 0.12s throttle (<= 10 req/s).
- Indexes facts by SEC ``filed`` date (point-in-time causal; supports ``as_of_date``).
- Never fabricates synthetic fundamentals when EDGAR is unavailable.
- Caches normalized facts on disk (24h TTL) and in memory.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.sec_crawler import SECCatalystCrawler, SEC_USER_AGENT
from src.utils import get_logger, sanitize_filename

logger = get_logger(__name__)

SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_REQUEST_INTERVAL_SEC = 0.12
EDGAR_CACHE_DIR = Path("data") / "processed" / "fundamentals"
EDGAR_CACHE_TTL_SEC = 86_400

_LAST_REQUEST_TS: float = 0.0
_MEM_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CRAWLER: Optional[SECCatalystCrawler] = None

# Ordered US-GAAP concept fallbacks per normalized field
GAAP_CONCEPT_MAP: Dict[str, List[str]] = {
    "totalRevenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "netIncomeToCommon": ["NetIncomeLoss"],
    "operatingIncome": ["OperatingIncomeLoss"],
    "operatingCashflow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "totalAssets": ["Assets"],
    "currentAssets": ["AssetsCurrent"],
    "currentLiabilities": ["LiabilitiesCurrent"],
    "longTermDebt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "shortTermDebt": ["DebtCurrent", "ShortTermBorrowings"],
    "totalCash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
    ],
    "stockholdersEquity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "retainedEarnings": ["RetainedEarningsAccumulatedDeficit"],
    "sharesOutstanding": ["CommonStockSharesOutstanding"],
}

ANNUAL_FORMS = {"10-K", "10-K/A", "20-F", "20-F/A"}


def _get_crawler() -> SECCatalystCrawler:
    global _CRAWLER
    if _CRAWLER is None:
        _CRAWLER = SECCatalystCrawler(user_agent=SEC_USER_AGENT)
    return _CRAWLER


def _throttle() -> None:
    """Enforce SEC Fair Access rate limit (<= 10 requests/sec)."""
    global _LAST_REQUEST_TS
    elapsed = time.monotonic() - _LAST_REQUEST_TS
    if elapsed < SEC_REQUEST_INTERVAL_SEC:
        time.sleep(SEC_REQUEST_INTERVAL_SEC - elapsed)
    _LAST_REQUEST_TS = time.monotonic()


def _extract_latest_fact(
    us_gaap: Dict[str, Any],
    concepts: List[str],
    preferred_unit: str = "USD",
    as_of_date: Optional[str] = None,
    annual_only: bool = True,
) -> Optional[Dict[str, Any]]:
    """Extract the most recently *filed* point-in-time fact across fallback tags."""
    candidates: List[Dict[str, Any]] = []
    for tag in concepts:
        node = us_gaap.get(tag)
        if not isinstance(node, dict):
            continue
        units = node.get("units", {})
        entries = units.get(preferred_unit)
        if not entries and preferred_unit == "USD":
            entries = next(iter(units.values()), [])
        if not entries:
            continue

        for entry in entries:
            filed = str(entry.get("filed", ""))
            if not filed:
                continue
            if as_of_date and filed > as_of_date:
                continue
            form = str(entry.get("form", ""))
            if annual_only and form not in ANNUAL_FORMS:
                continue
            val = entry.get("val")
            if val is None:
                continue
            candidates.append(
                {
                    "tag": tag,
                    "val": float(val),
                    "filed": filed,
                    "end": str(entry.get("end", "")),
                    "form": form,
                }
            )
        if candidates:
            break

    if not candidates:
        return None
    # Sort causally by SEC publication (filed) date, then fiscal period end
    candidates.sort(key=lambda r: (r["filed"], r["end"]))
    return candidates[-1]


def parse_company_facts(
    ticker: str,
    facts_payload: Dict[str, Any],
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize raw SEC EDGAR companyfacts JSON into Yahoo-compatible ``info`` dict."""
    us_gaap = facts_payload.get("facts", {}).get("us-gaap", {})
    dei = facts_payload.get("facts", {}).get("dei", {})
    if not us_gaap:
        return {}

    extracted: Dict[str, float] = {}
    filed_dates: Dict[str, str] = {}

    for field, tags in GAAP_CONCEPT_MAP.items():
        unit = "shares" if field == "sharesOutstanding" else "USD"
        annual_only = field != "sharesOutstanding"
        fact = _extract_latest_fact(
            us_gaap,
            tags,
            preferred_unit=unit,
            as_of_date=as_of_date,
            annual_only=annual_only,
        )
        if fact is None and annual_only:
            fact = _extract_latest_fact(
                us_gaap,
                tags,
                preferred_unit=unit,
                as_of_date=as_of_date,
                annual_only=False,
            )
        if fact is not None:
            extracted[field] = fact["val"]
            filed_dates[field] = fact["filed"]

    # Fallback to DEI namespace for shares outstanding when absent in us-gaap
    if "sharesOutstanding" not in extracted and dei:
        dei_shares = _extract_latest_fact(
            dei,
            ["EntityCommonStockSharesOutstanding"],
            preferred_unit="shares",
            as_of_date=as_of_date,
            annual_only=False,
        )
        if dei_shares is not None:
            extracted["sharesOutstanding"] = dei_shares["val"]
            filed_dates["sharesOutstanding"] = dei_shares["filed"]

    if not extracted:
        return {}

    info: Dict[str, Any] = {}
    for key in (
        "totalRevenue",
        "netIncomeToCommon",
        "operatingCashflow",
        "totalAssets",
        "totalCash",
        "stockholdersEquity",
        "retainedEarnings",
        "sharesOutstanding",
    ):
        if key in extracted:
            info[key] = extracted[key]

    lt_debt = extracted.get("longTermDebt", 0.0)
    st_debt = extracted.get("shortTermDebt", 0.0)
    if "longTermDebt" in extracted or "shortTermDebt" in extracted:
        info["totalDebt"] = lt_debt + st_debt

    if "operatingCashflow" in extracted:
        capex = abs(extracted.get("capex", 0.0))
        info["freeCashflow"] = extracted["operatingCashflow"] - capex

    rev = extracted.get("totalRevenue", 0.0)
    op_inc = extracted.get("operatingIncome", 0.0)
    net_inc = extracted.get("netIncomeToCommon", 0.0)
    assets = extracted.get("totalAssets", 0.0)
    equity = extracted.get("stockholdersEquity", 0.0)
    cur_assets = extracted.get("currentAssets")
    cur_liab = extracted.get("currentLiabilities")

    if rev > 0 and "operatingIncome" in extracted:
        info["operatingMargins"] = op_inc / rev
    if assets > 0 and "netIncomeToCommon" in extracted:
        info["returnOnAssets"] = net_inc / assets
    if equity > 0 and "netIncomeToCommon" in extracted:
        info["returnOnEquity"] = net_inc / equity
    if cur_assets is not None and cur_liab and cur_liab > 0:
        info["currentRatio"] = cur_assets / cur_liab

    return {
        "ticker": ticker.upper(),
        "cik": (
            str(facts_payload.get("cik", "")).zfill(10)
            if facts_payload.get("cik")
            else ""
        ),
        "entity_name": str(facts_payload.get("entityName", "")),
        "info": info,
        "filed_dates": filed_dates,
        "latest_filed": max(filed_dates.values()) if filed_dates else "",
        "source": "sec_edgar_xbrl",
        "is_real_data": True,
    }


def _load_cache(
    ticker: str, cache_dir: Path = EDGAR_CACHE_DIR
) -> Optional[Dict[str, Any]]:
    safe_tk = sanitize_filename(ticker.upper())
    path = cache_dir / f"{safe_tk}_edgar_xbrl.json"
    if not path.exists():
        return None
    try:
        if time.time() - path.stat().st_mtime > EDGAR_CACHE_TTL_SEC:
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.debug(f"SEC XBRL cache read notice for {ticker}: {e}")
        return None


def _save_cache(
    ticker: str, data: Dict[str, Any], cache_dir: Path = EDGAR_CACHE_DIR
) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_tk = sanitize_filename(ticker.upper())
        path = cache_dir / f"{safe_tk}_edgar_xbrl.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.debug(f"SEC XBRL cache write notice for {ticker}: {e}")


def fetch_sec_xbrl_fundamentals(
    ticker: str,
    as_of_date: Optional[str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Fetch normalized point-in-time US-GAAP fundamentals from SEC EDGAR XBRL."""
    tk = ticker.upper().strip()
    now = time.time()

    if use_cache and as_of_date is None:
        if tk in _MEM_CACHE:
            ts, cached = _MEM_CACHE[tk]
            if now - ts < EDGAR_CACHE_TTL_SEC:
                return cached
        disk = _load_cache(tk)
        if disk:
            _MEM_CACHE[tk] = (now, disk)
            return disk

    crawler = _get_crawler()
    cik_map = crawler.load_sec_cik_map()
    cik = cik_map.get(tk)
    if not cik:
        logger.debug(f"No SEC CIK mapping found for {tk}.")
        return {}

    url = SEC_COMPANY_FACTS_URL.format(cik=str(cik).zfill(10))
    headers = {
        "User-Agent": SEC_USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    }
    try:
        _throttle()
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:  # nosec B310
            raw = resp.read()
            if raw.startswith(b"\x1f\x8b"):
                raw = gzip.decompress(raw)
            payload = json.loads(raw.decode("utf-8"))
        parsed = parse_company_facts(tk, payload, as_of_date=as_of_date)
        if parsed and as_of_date is None:
            _save_cache(tk, parsed)
            _MEM_CACHE[tk] = (now, parsed)
        return parsed
    except Exception as e:
        logger.warning(f"SEC EDGAR XBRL fetch failed for {tk} (CIK {cik}): {e}")
        return {}
