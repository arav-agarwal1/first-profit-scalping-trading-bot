"""
Bracket order construction and submission for the live/paper runner.

Every order is a bracket: market entry + TP limit child + SL stop child,
submitted atomically in a single Alpaca API call. A deterministic
client_order_id derived from strategy name, symbol, and bar timestamp
ensures a network retry never opens a duplicate position.

Handled Alpaca errors (log + return None, do not crash):
  - Insufficient buying power
  - Market closed
  - Symbol halted / not tradable

All other APIErrors are re-raised so the runner's top-level handler can
alert Discord and halt cleanly.
"""

import math
from datetime import datetime
from typing import Optional

from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import (
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)
from loguru import logger


def make_client_order_id(
    strategy_name: str,
    symbol: str,
    bar_timestamp: datetime,
) -> str:
    """Return a deterministic, Alpaca-safe client_order_id.

    Format: <strategy>-<symbol>-<YYYYMMDDTHHmmSS>, truncated to 48 chars.
    Alpaca allows only alphanumeric characters and hyphens; underscores in
    the strategy name are replaced with hyphens.
    """
    ts_str = bar_timestamp.strftime("%Y%m%dT%H%M%S")
    raw = f"{strategy_name}-{symbol}-{ts_str}"
    safe = raw.replace("_", "-").replace(":", "").replace("+", "").replace(" ", "")
    return safe[:48]


def calculate_position_size(
    entry_price: float,
    stop_loss_pct: float,
    risk_per_trade_pct: float,
    equity: float,
) -> int:
    """Return share count: floor(risk_dollars / stop_distance_per_share).

    Returns 0 when the calculation yields less than 1 share so the caller
    can skip the order without a crash.
    """
    risk_dollars = risk_per_trade_pct * equity
    stop_distance = entry_price * stop_loss_pct
    if stop_distance <= 0:
        return 0
    shares = math.floor(risk_dollars / stop_distance)
    return shares


def build_bracket_request(
    symbol: str,
    qty: int,
    take_profit_price: float,
    stop_loss_price: float,
    client_order_id: str,
) -> MarketOrderRequest:
    """Construct a bracket MarketOrderRequest without making any API call.

    Prices are rounded to 2 decimal places to satisfy Alpaca's tick
    requirements for US equities.
    """
    return MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
        order_class=OrderClass.BRACKET,
        take_profit=TakeProfitRequest(limit_price=round(take_profit_price, 2)),
        stop_loss=StopLossRequest(stop_price=round(stop_loss_price, 2)),
        client_order_id=client_order_id,
    )


def submit_bracket_order(
    client: TradingClient,
    request: MarketOrderRequest,
    symbol: str,
) -> Optional[object]:
    """Submit the bracket order to Alpaca. Returns the order object or None.

    Returns None (and logs a warning) for known recoverable errors so the
    live runner can continue processing the next symbol rather than halting.
    Re-raises unknown APIErrors for the runner's top-level alert handler.
    """
    try:
        order = client.submit_order(request)
        logger.info(
            f"Bracket order submitted: {symbol} qty={request.qty} "
            f"client_order_id={request.client_order_id}"
        )
        return order
    except APIError as exc:
        error_text = str(exc).lower()

        if "insufficient" in error_text or "buying power" in error_text:
            logger.warning(f"Skipping {symbol}: insufficient buying power — {exc}")
            return None

        if "market is closed" in error_text or "not open" in error_text:
            logger.warning(f"Skipping {symbol}: market is closed — {exc}")
            return None

        if "halted" in error_text or "not tradable" in error_text:
            logger.warning(f"Skipping {symbol}: symbol halted or not tradable — {exc}")
            return None

        raise
