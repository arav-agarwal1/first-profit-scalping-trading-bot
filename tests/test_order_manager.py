"""
Tests for src/execution/order_manager.py.

The Alpaca TradingClient is mocked throughout — no real API calls.
"""

import math
import re
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.execution.order_manager import (
    build_bracket_request,
    calculate_position_size,
    make_client_order_id,
    submit_bracket_order,
)


# ---------------------------------------------------------------------------
# make_client_order_id
# ---------------------------------------------------------------------------

_BAR_TS = datetime(2024, 6, 3, 14, 30, tzinfo=timezone.utc)
_SAFE_CHARS = re.compile(r"^[A-Za-z0-9\-]+$")


def test_client_order_id_is_deterministic():
    id1 = make_client_order_id("meanreversion_v1", "SPY", _BAR_TS)
    id2 = make_client_order_id("meanreversion_v1", "SPY", _BAR_TS)
    assert id1 == id2


def test_client_order_id_differs_by_symbol():
    spy_id = make_client_order_id("meanreversion_v1", "SPY", _BAR_TS)
    qqq_id = make_client_order_id("meanreversion_v1", "QQQ", _BAR_TS)
    assert spy_id != qqq_id


def test_client_order_id_differs_by_timestamp():
    ts1 = datetime(2024, 6, 3, 14, 30, tzinfo=timezone.utc)
    ts2 = datetime(2024, 6, 3, 14, 35, tzinfo=timezone.utc)
    assert make_client_order_id("s", "SPY", ts1) != make_client_order_id("s", "SPY", ts2)


def test_client_order_id_max_48_chars():
    order_id = make_client_order_id("meanreversion_v1", "SPY", _BAR_TS)
    assert len(order_id) <= 48, f"ID too long: {len(order_id)} chars — '{order_id}'"


def test_client_order_id_only_safe_chars():
    order_id = make_client_order_id("meanreversion_v1", "GOOGL", _BAR_TS)
    assert _SAFE_CHARS.match(order_id), f"Unsafe characters in ID: '{order_id}'"


# ---------------------------------------------------------------------------
# calculate_position_size
# ---------------------------------------------------------------------------


def test_position_size_basic():
    # risk_dollars = 0.01 * 100_000 = 1_000; stop = 100 * 0.003 = 0.30
    # shares = floor(1_000 / 0.30) = 3_333
    shares = calculate_position_size(
        entry_price=100.0,
        stop_loss_pct=0.003,
        risk_per_trade_pct=0.01,
        equity=100_000.0,
    )
    assert shares == math.floor(1_000 / 0.30)


def test_position_size_returns_zero_when_stop_distance_exceeds_risk():
    # entry = 100, stop = 50 % → stop_distance = 50; risk = 1 % of 50 = 0.50 < 1 share
    shares = calculate_position_size(
        entry_price=100.0,
        stop_loss_pct=0.50,
        risk_per_trade_pct=0.01,
        equity=50.0,
    )
    assert shares == 0


def test_position_size_is_floored():
    # risk = 10; stop_distance = 3 → 10/3 = 3.33 → floor = 3
    shares = calculate_position_size(
        entry_price=100.0,
        stop_loss_pct=0.03,
        risk_per_trade_pct=0.001,
        equity=10_000.0,
    )
    assert shares == 3


# ---------------------------------------------------------------------------
# build_bracket_request
# ---------------------------------------------------------------------------


def test_build_bracket_request_symbol_and_qty():
    req = build_bracket_request(
        symbol="SPY",
        qty=10,
        take_profit_price=101.0,
        stop_loss_price=99.5,
        client_order_id="test-id-001",
    )
    assert req.symbol == "SPY"
    assert req.qty == 10


def test_build_bracket_request_prices_rounded():
    req = build_bracket_request(
        symbol="AAPL",
        qty=5,
        take_profit_price=150.12345,
        stop_loss_price=148.98765,
        client_order_id="test-id-002",
    )
    assert req.take_profit.limit_price == round(150.12345, 2)
    assert req.stop_loss.stop_price == round(148.98765, 2)


def test_build_bracket_request_client_order_id():
    order_id = "meanreversion-v1-SPY-20240603T143000"
    req = build_bracket_request(
        symbol="SPY",
        qty=1,
        take_profit_price=100.5,
        stop_loss_price=99.7,
        client_order_id=order_id,
    )
    assert req.client_order_id == order_id


# ---------------------------------------------------------------------------
# submit_bracket_order — success path
# ---------------------------------------------------------------------------


def test_submit_returns_order_on_success():
    mock_client = MagicMock()
    mock_order = MagicMock()
    mock_client.submit_order.return_value = mock_order

    req = build_bracket_request("SPY", 10, 101.0, 99.5, "test-ok")
    result = submit_bracket_order(mock_client, req, "SPY")

    assert result is mock_order
    mock_client.submit_order.assert_called_once_with(req)


# ---------------------------------------------------------------------------
# submit_bracket_order — handled Alpaca error paths
# ---------------------------------------------------------------------------


def _api_error(message: str):
    """Build an APIError-like exception with the given message."""
    from alpaca.common.exceptions import APIError
    err = APIError.__new__(APIError)
    err.args = (message,)
    return err


def test_insufficient_buying_power_returns_none(caplog):
    import logging
    mock_client = MagicMock()
    mock_client.submit_order.side_effect = _api_error("insufficient buying power")

    req = build_bracket_request("SPY", 100, 500.5, 498.0, "test-bp")
    with caplog.at_level(logging.WARNING):
        result = submit_bracket_order(mock_client, req, "SPY")

    assert result is None


def test_market_closed_returns_none(caplog):
    import logging
    mock_client = MagicMock()
    mock_client.submit_order.side_effect = _api_error("market is closed")

    req = build_bracket_request("SPY", 5, 101.0, 99.5, "test-closed")
    with caplog.at_level(logging.WARNING):
        result = submit_bracket_order(mock_client, req, "SPY")

    assert result is None


def test_symbol_halted_returns_none(caplog):
    import logging
    mock_client = MagicMock()
    mock_client.submit_order.side_effect = _api_error("symbol is halted")

    req = build_bracket_request("GME", 1, 25.0, 24.5, "test-halted")
    with caplog.at_level(logging.WARNING):
        result = submit_bracket_order(mock_client, req, "GME")

    assert result is None


def test_unknown_api_error_is_reraised():
    from alpaca.common.exceptions import APIError

    mock_client = MagicMock()
    mock_client.submit_order.side_effect = _api_error("something unexpected exploded")

    req = build_bracket_request("SPY", 5, 101.0, 99.5, "test-reraise")
    with pytest.raises(APIError):
        submit_bracket_order(mock_client, req, "SPY")
