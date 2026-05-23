"""
Tests for the backtester. Uses synthetic bar data — no Alpaca API calls.
Verifies: no look-ahead bias, correct TP/SL/time-stop exits, slippage
application, position sizing, and metric computation.
"""

import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.backtest.runner import (
    ClosedTrade,
    _compute_metrics,
    _simulate_symbol,
)
from src.config import Config, load_config

CONFIG_PATH = __import__("pathlib").Path(__file__).parent.parent / "config.yaml"


# ---------------------------------------------------------------------------
# Config fixture
# ---------------------------------------------------------------------------


def _load_config() -> Config:
    import os
    os.environ.setdefault("MODE", "paper")
    os.environ.setdefault("APCA_API_KEY_ID_PAPER", "test-key")
    os.environ.setdefault("APCA_API_SECRET_KEY_PAPER", "test-secret")
    return load_config(CONFIG_PATH)


# ---------------------------------------------------------------------------
# Bar builders
# ---------------------------------------------------------------------------


def _make_bars(
    prices: list[float],
    volumes: list[float] | None = None,
    start: datetime | None = None,
    high_pct: float = 0.001,
    low_pct: float = 0.001,
) -> pd.DataFrame:
    """Build a minimal OHLCV DataFrame. high = close*(1+high_pct), low = close*(1-low_pct)."""
    n = len(prices)
    if volumes is None:
        volumes = [1_000_000.0] * n
    if start is None:
        start = datetime(2024, 6, 3, 14, 30, tzinfo=timezone.utc)  # 9:30 ET

    index = pd.date_range(start=start, periods=n, freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "open": prices,
            "high": [p * (1 + high_pct) for p in prices],
            "low": [p * (1 - low_pct) for p in prices],
            "close": prices,
            "volume": volumes,
        },
        index=index,
    )


# Index into bars where the entry signal fires.
_SIGNAL_IDX = 42


def _make_entry_signal_bars(config: Config, base_price: float = 100.0) -> pd.DataFrame:
    """
    Build a bar series that fires exactly one RSI-crossup entry signal.

    Phase 1 (bars 0-29, 30 bars): +0.3 %/bar uptrend.
        RSI builds toward 100 (all gains). EMA tracks the rising price.

    Phase 2 (bars 30-41, 12 bars): -1 %/bar decline.
        RSI drops below 30 (verified by computing: with EWM alpha=1/14, ~8 bars
        of pure decline after a high-RSI phase pushes RSI below 30).
        EMA lags — still elevated relative to the bottom.

    Phase 3 (bar 42, signal bar): +12 % single bar.
        close > EMA: EMA at bar 42 ≈ 102, close ≈ 108.6 ✓
        RSI crosses from <30 to ~57 ✓
        Volume is 3× baseline ✓

    Phase 4 (bars 43-72, 30 bars): +0.2 %/bar gentle uptrend.
        TP (entry×1.005) is hit around bar 45-46 under default config.
    """
    ind = config.indicators

    # Phase 1
    up_prices = [base_price * (1.003 ** i) for i in range(30)]

    # Phase 2
    start_decline = up_prices[-1]
    decline_prices = [start_decline * (0.99 ** (i + 1)) for i in range(12)]

    # Phase 3 — signal bar
    bottom = decline_prices[-1]
    signal_price = bottom * 1.12   # +12 % ensures close > EMA

    # Phase 4 — uptrend so TP triggers within time_stop window
    tail_prices = [signal_price * (1.002 ** (i + 1)) for i in range(30)]

    all_prices = up_prices + decline_prices + [signal_price] + tail_prices
    assert len(all_prices) == 73
    assert _SIGNAL_IDX == 42  # sanity

    baseline_volume = 500_000.0
    volumes = [baseline_volume] * len(all_prices)
    volumes[_SIGNAL_IDX] = baseline_volume * ind.volume_multiplier * 2  # 3× > 1.5×

    return _make_bars(all_prices, volumes=volumes)


# ---------------------------------------------------------------------------
# Exit-reason tests
# ---------------------------------------------------------------------------


def test_take_profit_exit():
    """TP fires when bar high reaches take_profit_price."""
    config = _load_config()
    bars = _make_entry_signal_bars(config)
    trades = _simulate_symbol("SPY", bars, config, starting_equity=100_000.0)

    assert trades, "Expected at least one trade; check _make_entry_signal_bars"
    tp_trades = [t for t in trades if t.exit_reason == "take_profit"]
    assert tp_trades, f"Expected TP exit; got reasons: {[t.exit_reason for t in trades]}"
    for trade in tp_trades:
        assert trade.exit_price >= trade.entry_price
        assert trade.pnl > 0


def test_stop_loss_exit():
    """SL fires when bar low drops below stop_loss_price."""
    config = _load_config()
    bars = _make_entry_signal_bars(config).copy()

    # Replace every bar after the signal bar with a price that is below SL
    # SL = entry × 0.997 ≈ signal_price × 0.997; crash to signal_price × 0.985
    signal_close = bars["close"].iloc[_SIGNAL_IDX]
    crash_price = signal_close * 0.985
    post_signal_idx = bars.index[_SIGNAL_IDX + 1 :]
    bars.loc[post_signal_idx, "close"] = crash_price
    bars.loc[post_signal_idx, "high"] = crash_price * 1.001
    bars.loc[post_signal_idx, "low"] = crash_price * 0.995  # low < SL → SL fires

    trades = _simulate_symbol("SPY", bars, config, starting_equity=100_000.0)
    assert trades, "Expected at least one trade"
    sl_trades = [t for t in trades if t.exit_reason == "stop_loss"]
    assert sl_trades, f"Expected SL exit; got: {[t.exit_reason for t in trades]}"
    for trade in sl_trades:
        assert trade.exit_price < trade.entry_price
        assert trade.pnl < 0


def test_time_stop_exit():
    """Time stop fires after time_stop_minutes when TP and SL are never reached."""
    config = _load_config()
    bars = _make_entry_signal_bars(config).copy()

    # Clamp all post-signal bars so high/low stay between SL and TP
    signal_close = bars["close"].iloc[_SIGNAL_IDX]
    post_signal_idx = bars.index[_SIGNAL_IDX + 1 :]
    bars.loc[post_signal_idx, "close"] = signal_close
    bars.loc[post_signal_idx, "high"] = signal_close * 1.0001   # far below TP (×1.005)
    bars.loc[post_signal_idx, "low"] = signal_close * 0.9999    # far above SL (×0.997)

    trades = _simulate_symbol("SPY", bars, config, starting_equity=100_000.0)
    assert trades, "Expected at least one trade"
    ts_trades = [t for t in trades if t.exit_reason == "time_stop"]
    assert ts_trades, f"Expected time_stop exit; got: {[t.exit_reason for t in trades]}"

    time_stop_bars = config.exit.time_stop_minutes // 5
    for trade in ts_trades:
        bars_held = int((trade.exit_time - trade.entry_time).total_seconds() / 300)
        assert bars_held >= time_stop_bars, (
            f"Time stop fired at {bars_held} bars < minimum {time_stop_bars}"
        )


# ---------------------------------------------------------------------------
# No look-ahead bias
# ---------------------------------------------------------------------------


def test_no_lookahead_entry_uses_only_past_bars():
    """
    Adding a future bar with an extreme price must not alter entry decisions
    on earlier bars — proof that indicators are sliced to bars[0..i] at each step.
    """
    config = _load_config()
    bars_short = _make_entry_signal_bars(config)

    extra = bars_short.iloc[[-1]].copy()
    extra.index = [extra.index[0] + pd.Timedelta(minutes=5)]
    extra["close"] = 999_999.0
    extra["high"] = 999_999.0
    extra["low"] = 999_999.0
    bars_long = pd.concat([bars_short, extra])

    trades_short = _simulate_symbol("SPY", bars_short, config, 100_000.0)
    trades_long = _simulate_symbol("SPY", bars_long, config, 100_000.0)

    entry_times_short = {t.entry_time for t in trades_short}
    entry_times_long = {t.entry_time for t in trades_long}

    # All entry times from the shorter run must appear in the longer run unchanged
    shared = entry_times_short & entry_times_long
    assert shared == entry_times_short or not entry_times_short, (
        "Adding a future bar changed entry decisions — look-ahead bias detected"
    )


# ---------------------------------------------------------------------------
# Position sizing
# ---------------------------------------------------------------------------


def test_position_sizing_formula():
    """shares = floor(risk_dollars / stop_distance_per_share), verified per trade."""
    config = _load_config()
    starting_equity = 100_000.0
    bars = _make_entry_signal_bars(config)
    trades = _simulate_symbol("SPY", bars, config, starting_equity)

    assert trades, "Expected trades"
    for trade in trades:
        risk_dollars = config.risk.risk_per_trade_pct * starting_equity
        stop_distance = trade.entry_price * config.exit.stop_loss_pct
        expected_shares = math.floor(risk_dollars / stop_distance)
        assert trade.shares == expected_shares, (
            f"Expected {expected_shares} shares, got {trade.shares}"
        )


# ---------------------------------------------------------------------------
# Slippage
# ---------------------------------------------------------------------------


def test_slippage_raises_entry_price_above_close():
    """Entry price = close × (1 + slippage). It must exceed the raw signal-bar close."""
    config = _load_config()
    bars = _make_entry_signal_bars(config)
    trades = _simulate_symbol("SPY", bars, config, 100_000.0)

    assert trades, "Expected trades"
    signal_close = bars["close"].iloc[_SIGNAL_IDX]
    slippage = config.backtest.slippage_bps / 10_000
    expected_entry = signal_close * (1 + slippage)

    for trade in trades:
        assert abs(trade.entry_price - expected_entry) < 0.01, (
            f"Entry price {trade.entry_price:.4f} != expected {expected_entry:.4f}"
        )


# ---------------------------------------------------------------------------
# _compute_metrics unit tests (no simulation needed)
# ---------------------------------------------------------------------------


def _fake_trades(pnls: list[float]) -> list[ClosedTrade]:
    base = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
    trades = []
    for i, pnl in enumerate(pnls):
        entry = base + timedelta(hours=i * 2)
        exit_ = entry + timedelta(minutes=30)
        trades.append(
            ClosedTrade(
                symbol="SPY",
                entry_time=pd.Timestamp(entry),
                exit_time=pd.Timestamp(exit_),
                side="long",
                entry_price=100.0,
                exit_price=100.0 + pnl,
                shares=1,
                pnl=pnl,
                exit_reason="take_profit" if pnl > 0 else "stop_loss",
            )
        )
    return trades


def _fake_equity(trades: list[ClosedTrade]) -> pd.Series:
    equity = 100_000.0
    timestamps = [pd.Timestamp("2024-01-02", tz="UTC")]
    values = [equity]
    for t in trades:
        equity += t.pnl
        timestamps.append(t.exit_time)
        values.append(equity)
    return pd.Series(values, index=pd.DatetimeIndex(timestamps))


def test_metrics_win_rate():
    trades = _fake_trades([100, -50, 100, -50, 100])
    m = _compute_metrics(trades, _fake_equity(trades))
    assert m["win_rate"] == pytest.approx(3 / 5, abs=1e-4)


def test_metrics_profit_factor():
    trades = _fake_trades([100, -50, 100, -50])
    m = _compute_metrics(trades, _fake_equity(trades))
    assert m["profit_factor"] == pytest.approx(200 / 100, abs=1e-4)


def test_metrics_max_drawdown_all_wins():
    trades = _fake_trades([100, 100, 100])
    m = _compute_metrics(trades, _fake_equity(trades))
    assert m["max_drawdown_pct"] == pytest.approx(0.0, abs=1e-4)


def test_metrics_no_trades_returns_error():
    equity = pd.Series([100_000.0], index=pd.DatetimeIndex(["2024-01-02"], tz="UTC"))
    assert "error" in _compute_metrics([], equity)


def test_metrics_total_pnl():
    trades = _fake_trades([50, -30, 80])
    m = _compute_metrics(trades, _fake_equity(trades))
    assert m["total_pnl"] == pytest.approx(100.0, abs=0.01)
