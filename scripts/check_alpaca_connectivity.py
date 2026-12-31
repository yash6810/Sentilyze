"""
Pre-Flight Alpaca Brokerage Connectivity Check.
Validates Alpaca API credentials, connectivity, and account state
before running live or paper trading execution in CI/CD or production.
"""

import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv  # noqa: E402
from src.alpaca_broker import AlpacaBrokerBridge  # noqa: E402
from src.utils import get_logger  # noqa: E402

load_dotenv()
logger = get_logger(__name__)


def main():
    print("=" * 60)
    print(" Alpaca Broker Pre-Flight Connectivity Check")
    print("=" * 60)

    api_key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
    secret_key = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")

    if not api_key or not secret_key:
        is_live_required = os.getenv("LIVE_ALPACA_REQUIRED", "false").lower() in (
            "true",
            "1",
            "yes",
        )
        msg = "Alpaca API credentials (ALPACA_API_KEY / ALPACA_SECRET_KEY) not found in environment."
        if is_live_required:
            print(f"FAILED: {msg} (LIVE_ALPACA_REQUIRED is true)")
            sys.exit(1)
        else:
            print(f"NOTICE: {msg} Operating in local simulated paper mode.")
            sys.exit(0)

    bridge = AlpacaBrokerBridge(api_key=api_key, secret_key=secret_key)
    if bridge.is_connected():
        summary = bridge.get_account_summary()
        print("Status:        CONNECTED")
        print(f"Mode:          {summary.get('mode', 'N/A')}")
        raw_acct = str(summary.get("account_number", "") or "")
        masked_acct = "****" if raw_acct and raw_acct != "N/A" else "N/A"
        print(f"Account:       {masked_acct}")
        print(f"Equity:        ${summary.get('equity', 0.0):,.2f}")
        print(f"Buying Power:  ${summary.get('buying_power', 0.0):,.2f}")
        print(f"Cash:          ${summary.get('cash', 0.0):,.2f}")
        print("=" * 60)
        print("Pre-flight connectivity check PASSED.")
        sys.exit(0)
    else:
        is_live_required = os.getenv("LIVE_ALPACA_REQUIRED", "false").lower() in (
            "true",
            "1",
            "yes",
        )
        if is_live_required:
            print("FAILED: Could not connect to Alpaca API with provided credentials.")
            sys.exit(1)
        else:
            print(
                "WARNING: Could not connect to Alpaca API. Continuing in paper fallback mode."
            )
            sys.exit(0)


if __name__ == "__main__":
    main()
