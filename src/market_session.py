"""
Unified US Stock Market (NYSE / NASDAQ) Session & Calendar Engine for Sentilyze.
Enforces that all execution workflows and price guardians respect US Eastern Time (EDT / EST),
regular trading hours (09:30 - 16:00 EDT), and market holidays.
"""

from datetime import datetime, timezone, timedelta, date
from typing import Dict, Any
import os

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo

from src.utils import get_logger

logger = get_logger(__name__)

# US Federal Exchange Market Holidays for 2025 - 2027
US_MARKET_HOLIDAYS = {
    # 2025
    date(2025, 1, 1),  # New Year's Day
    date(2025, 1, 20),  # MLK Jr. Day
    date(2025, 2, 17),  # Washington's Birthday (Presidents' Day)
    date(2025, 4, 18),  # Good Friday
    date(2025, 5, 26),  # Memorial Day
    date(2025, 6, 19),  # Juneteenth
    date(2025, 7, 4),  # Independence Day
    date(2025, 9, 1),  # Labor Day
    date(2025, 11, 27),  # Thanksgiving Day
    date(2025, 12, 25),  # Christmas Day
    # 2026
    date(2026, 1, 1),  # New Year's Day
    date(2026, 1, 19),  # MLK Jr. Day
    date(2026, 2, 16),  # Presidents' Day
    date(2026, 4, 3),  # Good Friday
    date(2026, 5, 25),  # Memorial Day
    date(2026, 6, 19),  # Juneteenth
    date(2026, 7, 3),  # Independence Day (Observed)
    date(2026, 9, 7),  # Labor Day
    date(2026, 11, 26),  # Thanksgiving Day
    date(2026, 12, 25),  # Christmas Day
    # 2027
    date(2027, 1, 1),  # New Year's Day
    date(2027, 1, 18),  # MLK Jr. Day
    date(2027, 2, 15),  # Presidents' Day
    date(2027, 3, 26),  # Good Friday
    date(2027, 5, 31),  # Memorial Day
    date(2027, 6, 18),  # Juneteenth (Observed)
    date(2027, 7, 5),  # Independence Day (Observed)
    date(2027, 9, 6),  # Labor Day
    date(2027, 11, 25),  # Thanksgiving Day
    date(2027, 12, 24),  # Christmas Day (Observed)
}


def get_current_ny_time() -> datetime:
    """Returns the current precise timestamp in America/New_York (Eastern Time)."""
    try:
        return datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        # Fallback approximation (UTC - 4 hours during EDT)
        return datetime.now(timezone.utc) - timedelta(hours=4)


def get_us_market_session() -> Dict[str, Any]:
    """
    Computes the exact real-time US equity market session (NYSE / NASDAQ).

    Session Windows (Eastern Time — 23/24h US Equity Format):
    - Regular Trading Hours: 09:30 - 16:00 EDT (13:30 - 20:00 UTC) -> Bracket / Market
    - Pre-Market Session: 04:00 - 09:30 EDT -> Extended-Hours Limit Orders
    - After-Hours Session: 16:00 - 20:00 EDT -> Extended-Hours Limit Orders
    - Overnight 24h ATS Session: 20:00 - 04:00 EDT (Sun 20:00 ET - Fri 04:00 ET) -> Extended-Hours Limit Orders
    - Weekend / Holiday: Closed (Fri 20:00 ET - Sun 20:00 ET)
    """
    now_ny = get_current_ny_time()
    today_date = now_ny.date()
    weekday = now_ny.weekday()  # 0 = Monday, 4 = Friday, 5 = Saturday, 6 = Sunday
    hour = now_ny.hour
    minute = now_ny.minute
    time_float = hour + (minute / 60.0)

    time_edt_str = now_ny.strftime("%I:%M:%S %p EDT")
    date_edt_str = now_ny.strftime("%A, %B %d, %Y")
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Check Weekend: Saturday all day, Sunday before 20:00 ET, or Friday >= 20:00 ET
    is_weekend_closed = (
        weekday == 5
        or (weekday == 6 and time_float < 20.0)
        or (weekday == 4 and time_float >= 20.0)
    )
    if is_weekend_closed:
        return {
            "status": "MARKET_CLOSED_WEEKEND",
            "is_open": False,
            "is_extended_open": False,
            "can_execute": False,
            "can_execute_extended": False,
            "order_mode": "closed",
            "session_name": "Weekend Market Break",
            "time_edt": time_edt_str,
            "date_edt": date_edt_str,
            "utc_time": utc_str,
            "badge_color": "#EF4444",
            "icon": "🔴",
            "message": f"US Exchanges (NYSE/NASDAQ) are closed for the weekend (Current: {time_edt_str}).",
        }

    # Check US Holiday
    if today_date in US_MARKET_HOLIDAYS:
        return {
            "status": "MARKET_CLOSED_HOLIDAY",
            "is_open": False,
            "is_extended_open": False,
            "can_execute": False,
            "can_execute_extended": False,
            "order_mode": "closed",
            "session_name": "US Exchange Holiday",
            "time_edt": time_edt_str,
            "date_edt": date_edt_str,
            "utc_time": utc_str,
            "badge_color": "#EF4444",
            "icon": "🔴",
            "message": f"US Exchanges are closed today in observance of a federal holiday ({date_edt_str}).",
        }

    # Check Regular Trading Hours (09:30 - 16:00 EDT)
    if 9.5 <= time_float < 16.0:
        return {
            "status": "REGULAR_MARKET_OPEN",
            "is_open": True,
            "is_extended_open": True,
            "can_execute": True,
            "can_execute_extended": True,
            "order_mode": "bracket_or_market",
            "session_name": "Regular Trading Session (NYSE / NASDAQ)",
            "time_edt": time_edt_str,
            "date_edt": date_edt_str,
            "utc_time": utc_str,
            "badge_color": "#10B981",
            "icon": "🟢",
            "message": f"🟢 US Market is LIVE & OPEN for continuous execution (09:30 - 16:00 EDT). Current: {time_edt_str}.",
        }

    # Check Pre-Market (04:00 - 09:30 EDT)
    elif 4.0 <= time_float < 9.5:
        return {
            "status": "PRE_MARKET",
            "is_open": False,
            "is_extended_open": True,
            "can_execute": False,
            "can_execute_extended": True,
            "order_mode": "limit_extended_hours",
            "session_name": "Early Pre-Market Session (Extended Limit)",
            "time_edt": time_edt_str,
            "date_edt": date_edt_str,
            "utc_time": utc_str,
            "badge_color": "#F59E0B",
            "icon": "🟡",
            "message": (
                f"🟡 Pre-Market active (04:00 - 09:30 EDT). "
                f"Extended-hours limit orders enabled; regular open in {round(9.5 - time_float, 1)}h."
            ),
        }

    # Check After-Hours (16:00 - 20:00 EDT)
    elif 16.0 <= time_float < 20.0:
        return {
            "status": "AFTER_HOURS",
            "is_open": False,
            "is_extended_open": True,
            "can_execute": False,
            "can_execute_extended": True,
            "order_mode": "limit_extended_hours",
            "session_name": "Post-Market / After-Hours (Extended Limit)",
            "time_edt": time_edt_str,
            "date_edt": date_edt_str,
            "utc_time": utc_str,
            "badge_color": "#8B5CF6",
            "icon": "🟣",
            "message": "🟣 After-Hours active (16:00 - 20:00 EDT). Extended-hours limit orders enabled.",
        }

    # Overnight 24h Session (20:00 - 04:00 EDT, Sun 20:00 ET through Fri 04:00 ET)
    else:
        return {
            "status": "OVERNIGHT_24H",
            "is_open": False,
            "is_extended_open": True,
            "can_execute": False,
            "can_execute_extended": True,
            "order_mode": "limit_extended_hours",
            "session_name": "Overnight 24h Equity Session (Extended Limit)",
            "time_edt": time_edt_str,
            "date_edt": date_edt_str,
            "utc_time": utc_str,
            "badge_color": "#3B82F6",
            "icon": "🌙",
            "message": "🌙 US Overnight 24h session active (20:00 - 04:00 EDT). Extended-hours limit orders enabled.",
        }


def check_market_hours_preflight(
    allow_force_execution: bool = False,
    allow_extended: bool = False,
) -> bool:
    """
    Pre-flight sanity check for automated workflows.
    Returns True if execution should proceed, False if it should be skipped.
    """
    session = get_us_market_session()
    logger.info(
        f"🏛️ [US Market Pre-Flight] Session: {session['status']} | "
        f"EDT: {session['time_edt']} | Live: {session['is_open']} | "
        f"Ext: {session.get('is_extended_open', False)}"
    )

    if session["is_open"] or (
        allow_extended and session.get("can_execute_extended", False)
    ):
        return True

    # If force flag is enabled (e.g. simulation or test override)
    force_env = os.getenv("FORCE_OFF_HOURS_EXECUTION", "false").lower() == "true"
    if allow_force_execution or force_env:
        logger.warning("⚠️ Off-hours execution forced via configuration flag.")
        return True

    logger.info(
        f"🛑 Execution skipped because US Market is closed: {session['message']}"
    )
    return False


CRYPTO_SYMBOLS = {
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "BNB-USD",
    "XRP-USD",
    "DOGE-USD",
    "ADA-USD",
    "AVAX-USD",
    "BTC",
    "ETH",
    "SOL",
    "BNB",
    "XRP",
    "DOGE",
    "ADA",
    "AVAX",
}


def is_crypto_asset(ticker: str) -> bool:
    """Checks whether a ticker symbol represents a 24/7 cryptocurrency asset."""
    if not ticker or not isinstance(ticker, str):
        return False
    t_clean = ticker.upper().strip()
    return (
        t_clean in CRYPTO_SYMBOLS
        or t_clean.endswith("-USD")
        or t_clean.endswith("/USD")
        or t_clean.endswith("USDT")
        or t_clean.endswith("-PERP")
    )


def is_asset_market_open(
    ticker: str, allow_force: bool = False, allow_extended: bool = False
) -> bool:
    """
    Returns True if trading is active for the specified asset:
    - 24/7/365 continuous execution for Crypto.
    - Regular NYSE/NASDAQ hours (09:30-16:00 EDT) for US equities, or
      extended/overnight 23h session when allow_extended=True.
    """
    if is_crypto_asset(ticker):
        return True

    session = get_us_market_session()
    if session["is_open"] or (
        allow_extended and session.get("can_execute_extended", False)
    ):
        return True

    force_env = os.getenv("FORCE_OFF_HOURS_EXECUTION", "false").lower() == "true"
    return bool(allow_force or force_env)
