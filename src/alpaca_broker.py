import os
import requests
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from src.utils import get_logger

load_dotenv()
logger = get_logger(__name__)

ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
ALPACA_LIVE_BASE_URL = "https://api.alpaca.markets"


class AlpacaBrokerBridge:
    """
    Institutional Alpaca Brokerage Execution Bridge for Paper & Live Trading.
    Supports automated Bracket Orders (Buy Market + Take-Profit Limit + Stop-Loss Stop).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        base_url: Optional[str] = None,
        is_paper: bool = True,
    ):
        self.api_key = api_key or os.getenv("ALPACA_API_KEY", "")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY", "")
        raw_url = base_url or os.getenv(
            "ALPACA_BASE_URL",
            (ALPACA_PAPER_BASE_URL if is_paper else ALPACA_LIVE_BASE_URL),
        )
        # Normalize URL by removing trailing slash and /v2 if present
        self.base_url = raw_url.rstrip("/").removesuffix("/v2")
        self.is_paper = is_paper
        self.headers = {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Content-Type": "application/json",
        }

    def is_connected(self) -> bool:
        """Verifies active connection to Alpaca Brokerage API."""
        if not self.api_key or not self.secret_key:
            return False
        try:
            res = requests.get(
                f"{self.base_url}/v2/account", headers=self.headers, timeout=6
            )
            return res.status_code == 200
        except Exception:
            return False

    def get_account_summary(self) -> Dict[str, Any]:
        """Fetches live Alpaca account equity, buying power, and cash. Fails closed when disconnected."""
        if not self.is_connected():
            logger.error(
                "Alpaca API disconnected — refusing to return synthetic account balance."
            )
            return {
                "status": "DISCONNECTED",
                "equity": None,
                "cash": None,
                "buying_power": None,
                "currency": "USD",
                "mode": "DISCONNECTED",
            }
        try:
            res = requests.get(
                f"{self.base_url}/v2/account", headers=self.headers, timeout=6
            )
            if res.status_code == 200:
                data = res.json()
                return {
                    "status": "CONNECTED",
                    "equity": float(data.get("equity", 0)),
                    "cash": float(data.get("cash", 0)),
                    "buying_power": float(data.get("buying_power", 0)),
                    "last_equity": float(
                        data.get("last_equity", data.get("equity", 0))
                    ),
                    "currency": data.get("currency", "USD"),
                    "mode": "ALPACA PAPER" if self.is_paper else "ALPACA LIVE",
                    "account_number": data.get("account_number", "N/A"),
                }
        except Exception as e:
            logger.error(f"Alpaca account fetch error: {e}")

        return {"status": "ERROR", "equity": None, "cash": None, "buying_power": None}

    @staticmethod
    def _is_trading_halted() -> bool:
        return os.getenv("TRADING_HALT", "").strip().lower() in ("1", "true", "yes")

    def submit_bracket_order(
        self,
        ticker: str,
        qty: int,
        take_profit_price: float,
        stop_loss_price: float,
        side: str = "buy",
        limit_price: Optional[float] = None,
        time_in_force: str = "gtc",
        client_order_id: Optional[str] = None,
        timeout: int = 8,
    ) -> Dict[str, Any]:
        """
        Submits an institutional Bracket Order (fails closed on kill-switch or disconnect):
        - Entry: Market order (or collared Limit order when ``limit_price`` is provided)
        - Exit 1: Limit order @ Take-Profit
        - Exit 2: Stop order @ Stop-Loss
        """
        if self._is_trading_halted():
            logger.warning(f"TRADING_HALT active — blocking order for {qty} {ticker}.")
            return {
                "status": "HALTED",
                "reason": "TRADING_HALT active",
                "ticker": ticker,
            }

        if not self.is_connected():
            logger.error(
                f"Alpaca API disconnected — refusing to simulate bracket order for {qty} {ticker}."
            )
            return {
                "status": "DISCONNECTED",
                "error": "Alpaca API not connected",
                "ticker": ticker,
                "qty": qty,
            }

        payload: Dict[str, Any] = {
            "symbol": ticker,
            "qty": qty,
            "side": side,
            "type": "limit" if limit_price is not None else "market",
            "time_in_force": time_in_force,
            "order_class": "bracket",
            "take_profit": {"limit_price": round(take_profit_price, 2)},
            "stop_loss": {"stop_price": round(stop_loss_price, 2)},
        }
        if limit_price is not None:
            payload["limit_price"] = round(limit_price, 2)
        if client_order_id:
            payload["client_order_id"] = str(client_order_id)[:48]

        try:
            res = requests.post(
                f"{self.base_url}/v2/orders",
                headers=self.headers,
                json=payload,
                timeout=timeout,
            )
            if res.status_code in [200, 201]:
                order_data = res.json()
                logger.info(
                    f"✅ [ALPACA LIVE] Bracket order submitted: {ticker} (Order ID: {order_data.get('id')})"
                )
                return {"status": "SUBMITTED", "order": order_data}
            else:
                logger.warning(f"Alpaca order rejected: {res.text}")
                return {"status": "REJECTED", "details": res.text}
        except Exception as e:
            logger.error(f"Alpaca order execution error: {e}")
            return {"status": "ERROR", "error": str(e)}

    def replace_order_stop_price(
        self, order_id: str, new_stop_price: float
    ) -> Dict[str, Any]:
        """
        Replaces an open stop-loss order on Alpaca with a new, higher stop price.
        Fails closed when disconnected.
        """
        if not self.is_connected():
            logger.error(
                f"Alpaca API disconnected — refusing to simulate stop replace for {order_id}."
            )
            return {
                "status": "DISCONNECTED",
                "error": "Alpaca API not connected",
                "order_id": order_id,
            }

        payload = {"stop_price": round(new_stop_price, 2)}
        try:
            res = requests.patch(
                f"{self.base_url}/v2/orders/{order_id}",
                headers=self.headers,
                json=payload,
                timeout=8,
            )
            if res.status_code == 200:
                data = res.json()
                logger.info(
                    f"✅ [ALPACA LIVE] Stop order {order_id} replaced to ${new_stop_price:.2f}"
                )
                return {"status": "REPLACED", "order": data}
            else:
                logger.warning(
                    f"Alpaca replace order failed for {order_id}: {res.text}"
                )
                return {"status": "FAILED", "details": res.text}
        except Exception as e:
            logger.error(f"Error replacing Alpaca order {order_id}: {e}")
            return {"status": "ERROR", "error": str(e)}

    def get_open_orders(
        self,
        nested: bool = True,
        status: str = "open",
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Fetches orders (including nested bracket child legs) from Alpaca.

        Pass ``status="all", nested=True`` to include ``status="held"`` stop-loss
        child legs attached to open OCO bracket orders.
        """
        if not self.is_connected():
            return []
        safe_status = status if status in ("open", "closed", "all") else "open"
        nested_str = "true" if nested else "false"
        url = f"{self.base_url}/v2/orders?status={safe_status}&nested={nested_str}"
        if limit is not None and int(limit) > 0:
            url += f"&limit={int(limit)}"
        try:
            res = requests.get(
                url,
                headers=self.headers,
                timeout=6,
            )
            if res.status_code == 200:
                return res.json()
        except Exception as e:
            logger.error(f"Alpaca orders fetch error: {e}")
        return []

    def submit_market_order(
        self,
        ticker: str,
        qty: int,
        side: str = "buy",
    ) -> Dict[str, Any]:
        """Submits a simple whole-share market order (e.g. for defensive T-bill ETF SGOV)."""
        if not self.is_connected():
            logger.info(f"[ALPACA SIMULATED] Market {side.upper()} {qty} {ticker}")
            return {
                "status": "SIMULATED_SUCCESS",
                "ticker": ticker,
                "qty": qty,
                "side": side,
            }

        payload = {
            "symbol": ticker.upper(),
            "qty": int(qty),
            "side": side,
            "type": "market",
            "time_in_force": "day",
        }
        try:
            res = requests.post(
                f"{self.base_url}/v2/orders",
                headers=self.headers,
                json=payload,
                timeout=8,
            )
            if res.status_code in [200, 201]:
                order_data = res.json()
                logger.info(
                    f"✅ [ALPACA LIVE] Market {side.upper()} submitted: {qty} {ticker} (Order ID: {order_data.get('id')})"
                )
                return {"status": "SUBMITTED", "order": order_data}
            else:
                logger.warning(f"Alpaca market order rejected: {res.text}")
                return {"status": "REJECTED", "details": res.text}
        except Exception as e:
            logger.error(f"Alpaca market order error: {e}")
            return {"status": "ERROR", "error": str(e)}

    def submit_extended_hours_limit_order(
        self,
        ticker: str,
        qty: int,
        side: str = "buy",
        limit_price: float = 0.0,
    ) -> Dict[str, Any]:
        """Submits an extended-hours / overnight limit order (required by Alpaca outside 09:30-16:00 ET)."""
        if limit_price <= 0:
            return {
                "status": "ERROR",
                "error": "limit_price must be > 0 for extended-hours orders",
            }

        rounded_limit = round(float(limit_price), 2)
        if not self.is_connected():
            logger.info(
                f"[ALPACA SIMULATED] Extended-Hours Limit {side.upper()} {qty} {ticker} @ ${rounded_limit:.2f}"
            )
            return {
                "status": "SIMULATED_SUCCESS",
                "ticker": ticker,
                "qty": int(qty),
                "side": side,
                "limit_price": rounded_limit,
                "extended_hours": True,
            }

        payload = {
            "symbol": ticker.upper(),
            "qty": int(qty),
            "side": side,
            "type": "limit",
            "time_in_force": "day",
            "limit_price": rounded_limit,
            "extended_hours": True,
        }
        try:
            res = requests.post(
                f"{self.base_url}/v2/orders",
                headers=self.headers,
                json=payload,
                timeout=8,
            )
            if res.status_code in [200, 201]:
                order_data = res.json()
                logger.info(
                    f"✅ [ALPACA LIVE] Extended-Hours Limit {side.upper()} submitted: "
                    f"{qty} {ticker} @ ${rounded_limit:.2f} (Order ID: {order_data.get('id')})"
                )
                return {"status": "SUBMITTED", "order": order_data}
            logger.warning(f"Alpaca extended-hours limit order rejected: {res.text}")
            return {"status": "REJECTED", "details": res.text}
        except Exception as e:
            logger.error(f"Alpaca extended-hours order error: {e}")
            return {"status": "ERROR", "error": str(e)}

    def submit_crypto_order(
        self,
        symbol: str,
        side: str = "buy",
        qty: Optional[float] = None,
        notional: Optional[float] = None,
        limit_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Submits a 24/7 fractional crypto order on Alpaca (BTC/USD, ETH/USD, SOL/USD).
        Alpaca Crypto requires fractional qty or notional, time_in_force='gtc', and no bracket legs.
        """
        clean_sym = symbol.upper().replace("-USD", "/USD")
        if "/" not in clean_sym:
            clean_sym = f"{clean_sym}/USD"
        if qty is None and notional is None:
            return {"status": "ERROR", "error": "Either qty or notional is required"}

        if not self.is_connected():
            logger.info(
                f"[ALPACA SIMULATED] 24/7 Crypto {side.upper()} {clean_sym} "
                f"(qty={qty}, notional={notional})"
            )
            return {
                "status": "SIMULATED_SUCCESS",
                "symbol": clean_sym,
                "side": side,
                "qty": qty,
                "notional": notional,
            }

        payload: Dict[str, Any] = {
            "symbol": clean_sym,
            "side": side,
            "type": "limit" if limit_price else "market",
            "time_in_force": "gtc",
        }
        if limit_price is not None:
            payload["limit_price"] = round(float(limit_price), 2)
        if notional is not None:
            payload["notional"] = round(float(notional), 2)
        else:
            payload["qty"] = round(float(qty), 8)

        try:
            res = requests.post(
                f"{self.base_url}/v2/orders",
                headers=self.headers,
                json=payload,
                timeout=8,
            )
            if res.status_code in [200, 201]:
                order_data = res.json()
                logger.info(
                    f"✅ [ALPACA CRYPTO] {side.upper()} submitted: {clean_sym} "
                    f"(Order ID: {order_data.get('id')})"
                )
                return {"status": "SUBMITTED", "order": order_data}
            logger.warning(f"Alpaca crypto order rejected: {res.text}")
            return {"status": "REJECTED", "details": res.text}
        except Exception as e:
            logger.error(f"Alpaca crypto order error: {e}")
            return {"status": "ERROR", "error": str(e)}

    def get_open_positions(self) -> List[Dict[str, Any]]:
        """Fetches active positions from Alpaca brokerage."""
        if not self.is_connected():
            return []
        try:
            res = requests.get(
                f"{self.base_url}/v2/positions", headers=self.headers, timeout=6
            )
            if res.status_code == 200:
                return res.json()
        except Exception as e:
            logger.error(f"Alpaca positions error: {e}")
        return []

    def close_position(self, ticker: str) -> Dict[str, Any]:
        """Liquidates an active position on Alpaca and cancels all open child orders."""
        if not self.is_connected():
            logger.info(f"[ALPACA SIMULATED] Closed position for {ticker}")
            return {"status": "SIMULATED_CLOSED", "ticker": ticker}
        try:
            res = requests.delete(
                f"{self.base_url}/v2/positions/{ticker.upper()}",
                headers=self.headers,
                timeout=8,
            )
            if res.status_code in [200, 204]:
                logger.info(f"✅ [ALPACA LIVE] Closed position for {ticker}")
                return {"status": "CLOSED", "ticker": ticker}
            else:
                logger.warning(f"Notice closing Alpaca position {ticker}: {res.text}")
                return {
                    "status": "FAILED",
                    "ticker": ticker,
                    "details": res.text,
                }
        except Exception as e:
            logger.error(f"Error closing Alpaca position {ticker}: {e}")
            return {"status": "ERROR", "ticker": ticker, "error": str(e)}

    def close_all_positions(self) -> Dict[str, Any]:
        """Emergency liquidator: closes all positions and cancels all open orders."""
        if not self.is_connected():
            logger.info("[ALPACA SIMULATED] Emergency liquidated all positions")
            return {"status": "SIMULATED_LIQUIDATED_ALL"}
        try:
            res = requests.delete(
                f"{self.base_url}/v2/positions?cancel_orders=true",
                headers=self.headers,
                timeout=10,
            )
            if res.status_code in [200, 204, 207]:
                logger.info(
                    "🚨 [ALPACA LIVE] Liquidated all positions and canceled open orders."
                )
                return {"status": "LIQUIDATED_ALL"}
            else:
                return {"status": "FAILED", "details": res.text}
        except Exception as e:
            logger.error(f"Error liquidating all Alpaca positions: {e}")
            return {"status": "ERROR", "error": str(e)}
