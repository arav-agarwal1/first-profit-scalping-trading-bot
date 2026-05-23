"""
Tests for src/strategy/indicators.py.

Known-value pairs are derived from hand-verified calculations and cross-checked
against the ta library's documented formulas (Wilder's smoothing for RSI,
standard EWM for EMA with min_periods=window).
"""

import numpy as np
import pandas as pd
import pytest

from src.strategy.indicators import (
    compute_ema,
    compute_rsi,
    rsi_crossed_up,
    volume_is_spike,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_series(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


# ---------------------------------------------------------------------------
# RSI — range and basic properties
# ---------------------------------------------------------------------------


def test_rsi_all_values_in_range():
    prices = make_series([100 + i * 0.5 for i in range(30)])
    rsi = compute_rsi(prices, period=14)
    valid = rsi.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_rsi_monotone_up_approaches_100():
    prices = make_series([100 + i for i in range(30)])
    rsi = compute_rsi(prices, period=14)
    last_rsi = rsi.dropna().iloc[-1]
    assert last_rsi > 90, f"Expected RSI > 90 for monotone-up series, got {last_rsi:.2f}"


def test_rsi_monotone_down_approaches_0():
    prices = make_series([100 - i for i in range(30)])
    rsi = compute_rsi(prices, period=14)
    last_rsi = rsi.dropna().iloc[-1]
    assert last_rsi < 10, f"Expected RSI < 10 for monotone-down series, got {last_rsi:.2f}"


def test_rsi_returns_nan_for_first_period_minus_one_bars():
    prices = make_series(list(range(1, 20)))
    period = 14
    rsi = compute_rsi(prices, period=period)
    # ta's EWM (adjust=False) starts accumulating from index 0 and treats the
    # leading NaN from diff() as 0, so min_periods=period is satisfied at index
    # period-1 — the first period-1 entries are NaN.
    assert rsi.iloc[: period - 1].isna().all(), "Expected NaN for first period-1 bars"
    assert not pd.isna(rsi.iloc[period - 1]), "Expected first valid RSI at index period-1"


def test_rsi_raises_on_empty_series():
    with pytest.raises(Exception):
        compute_rsi(pd.Series([], dtype=float), period=14)


# ---------------------------------------------------------------------------
# RSI — hand-verified crossup series (period=3)
#
# Series: [10, 11, 12, 11, 10, 9, 10, 11]
# ta uses ewm(com=2, adjust=False, min_periods=3). Because adjust=False starts
# from index 0 and diff() produces NaN there, that NaN is treated as 0 by the
# EWM recursion (alpha=1/3). Verified by tracing the recursion manually:
#
#   diff  = [NaN,  1,  1, -1, -1, -1, 1, 1]
#   up    = [  0,  1,  1,  0,  0,  0, 1, 1]  (NaN → 0 in EWM)
#   down  = [  0,  0,  0,  1,  1,  1, 0, 0]
#
#   EWM_up:   0, 1/3, 5/9, 10/27, 20/81, 40/243, 323/729, ...
#   EWM_down: 0,   0,   0,   1/3,   5/9,  19/27,   38/81, ...
#
#   bar[2] RSI = 100.00  (only gains so far)
#   bar[3] RSI ≈  52.63  (RS = 10/9)
#   bar[4] RSI ≈  30.77  (RS = 4/9)
#   bar[5] RSI ≈  18.96  ← below 30
#   bar[6] RSI ≈  48.57  ← crossed up through 30
# ---------------------------------------------------------------------------


CROSSUP_PRICES = make_series([10, 11, 12, 11, 10, 9, 10, 11])
RSI_PERIOD_3 = 3


def test_rsi_crossup_series_bar5_below_30():
    rsi = compute_rsi(CROSSUP_PRICES, period=RSI_PERIOD_3)
    bar5_rsi = rsi.iloc[5]
    assert bar5_rsi < 30, f"Expected RSI < 30 at bar 5, got {bar5_rsi:.4f}"


def test_rsi_crossup_series_bar6_above_30():
    rsi = compute_rsi(CROSSUP_PRICES, period=RSI_PERIOD_3)
    bar6_rsi = rsi.iloc[6]
    assert bar6_rsi > 30, f"Expected RSI > 30 at bar 6, got {bar6_rsi:.4f}"


def test_rsi_approximate_values_hand_verified():
    rsi = compute_rsi(CROSSUP_PRICES, period=RSI_PERIOD_3)
    assert abs(rsi.iloc[2] - 100.00) < 0.5, f"bar2 RSI off: {rsi.iloc[2]:.4f}"
    assert abs(rsi.iloc[3] -  52.63) < 0.5, f"bar3 RSI off: {rsi.iloc[3]:.4f}"
    assert abs(rsi.iloc[4] -  30.77) < 0.5, f"bar4 RSI off: {rsi.iloc[4]:.4f}"
    assert abs(rsi.iloc[5] -  18.96) < 0.5, f"bar5 RSI off: {rsi.iloc[5]:.4f}"
    assert abs(rsi.iloc[6] -  48.57) < 0.5, f"bar6 RSI off: {rsi.iloc[6]:.4f}"


# ---------------------------------------------------------------------------
# rsi_crossed_up
# ---------------------------------------------------------------------------


def test_rsi_crossed_up_detects_crossup():
    rsi = compute_rsi(CROSSUP_PRICES, period=RSI_PERIOD_3)
    # Slice to bar 6 (inclusive) — RSI was ~18.96 at bar5, ~48.57 at bar6
    assert rsi_crossed_up(rsi.iloc[:7], level=30)


def test_rsi_crossed_up_no_false_positive_when_already_above():
    # RSI stays above 30 the whole time — no crossup
    prices = make_series([95, 96, 97, 98, 99, 100, 101])
    rsi = compute_rsi(prices, period=RSI_PERIOD_3)
    assert not rsi_crossed_up(rsi, level=30)


def test_rsi_crossed_up_no_false_positive_when_below_and_stays_below():
    # Slice to bar 5 (RSI ~18.96, still below 30 — hasn't crossed yet)
    rsi = compute_rsi(CROSSUP_PRICES, period=RSI_PERIOD_3)
    assert not rsi_crossed_up(rsi.iloc[:6], level=30)


def test_rsi_crossed_up_false_when_insufficient_data():
    rsi = make_series([np.nan, np.nan, 25.0])
    assert not rsi_crossed_up(rsi, level=30)


def test_rsi_crossed_up_false_when_all_nan():
    rsi = make_series([np.nan, np.nan])
    assert not rsi_crossed_up(rsi, level=30)


# ---------------------------------------------------------------------------
# EMA — constant series (hand-verifiable: EMA of constant = constant)
# ---------------------------------------------------------------------------


def test_ema_constant_series_equals_constant():
    constant = 50.0
    prices = make_series([constant] * 30)
    ema = compute_ema(prices, period=20)
    valid = ema.dropna()
    assert len(valid) > 0
    for value in valid:
        assert abs(value - constant) < 1e-9, f"EMA of constant {constant} was {value}"


def test_ema_returns_nan_for_first_period_minus_one_bars():
    prices = make_series(list(range(1, 31)))
    period = 20
    ema = compute_ema(prices, period=period)
    # First (period-1) values must be NaN
    assert ema.iloc[: period - 1].isna().all()
    # Bar at index (period-1) must be the first valid EMA
    assert not pd.isna(ema.iloc[period - 1])


def test_ema_tracks_rising_prices():
    prices = make_series([100 + i for i in range(30)])
    ema = compute_ema(prices, period=10)
    valid = ema.dropna()
    # EMA should be monotonically increasing for a monotone-up price series
    diffs = valid.diff().dropna()
    assert (diffs > 0).all(), "EMA should increase with monotone-up prices"


def test_ema_length_matches_input():
    prices = make_series(list(range(25)))
    ema = compute_ema(prices, period=10)
    assert len(ema) == len(prices)


def test_rsi_length_matches_input():
    prices = make_series(list(range(1, 31)))
    rsi = compute_rsi(prices, period=14)
    assert len(rsi) == len(prices)


# ---------------------------------------------------------------------------
# volume_is_spike
# ---------------------------------------------------------------------------


def test_volume_spike_detected():
    # 20 bars of baseline volume = 1000, last bar = 2000 (2× > 1.5×)
    volumes = make_series([1000.0] * 20 + [2000.0])
    assert volume_is_spike(volumes, avg_period=20, multiplier=1.5)


def test_volume_no_spike_when_normal():
    volumes = make_series([1000.0] * 21)
    assert not volume_is_spike(volumes, avg_period=20, multiplier=1.5)


def test_volume_spike_insufficient_data_returns_false():
    volumes = make_series([2000.0] * 5)
    assert not volume_is_spike(volumes, avg_period=20, multiplier=1.5)


def test_volume_spike_exact_threshold_not_triggered():
    # Last bar equals exactly multiplier × avg — should NOT trigger (must exceed)
    volumes = make_series([1000.0] * 20 + [1500.0])
    assert not volume_is_spike(volumes, avg_period=20, multiplier=1.5)
