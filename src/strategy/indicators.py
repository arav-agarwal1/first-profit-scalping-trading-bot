"""
Thin wrappers around the `ta` library for RSI and EMA.

We delegate all math to `ta` rather than hand-rolling to avoid subtle bugs in
Wilder's smoothing and EWM initialization. The functions here add:
  - a consistent, typed interface used by the strategy
  - signal-detection helpers (crossup, volume spike) used by the entry logic
"""

import pandas as pd
import ta.momentum
import ta.trend


def compute_rsi(prices: pd.Series, period: int) -> pd.Series:
    """Return the RSI series for the given close-price series.

    First `period` values will be NaN (Wilder's smoothing requires period bars
    of differences before the first estimate is valid).
    """
    if prices.empty:
        raise ValueError("prices series must not be empty")
    rsi_indicator = ta.momentum.RSIIndicator(close=prices, window=period)
    return rsi_indicator.rsi()


def compute_ema(prices: pd.Series, period: int) -> pd.Series:
    """Return the EMA series for the given close-price series.

    First `period - 1` values will be NaN (ta uses min_periods=window).
    """
    if prices.empty:
        raise ValueError("prices series must not be empty")
    ema_indicator = ta.trend.EMAIndicator(close=prices, window=period)
    return ema_indicator.ema_indicator()


def rsi_crossed_up(rsi: pd.Series, level: float) -> bool:
    """Return True if the most recent bar crossed RSI upward through `level`.

    Requires at least two non-NaN values. Returns False when data is
    insufficient rather than raising, so callers can treat it as a failed
    signal check.
    """
    valid = rsi.dropna()
    if len(valid) < 2:
        return False
    prev = valid.iloc[-2]
    curr = valid.iloc[-1]
    crossed = prev < level and curr >= level
    return bool(crossed)


def volume_is_spike(volumes: pd.Series, avg_period: int, multiplier: float) -> bool:
    """Return True if the last bar's volume strictly exceeds multiplier × rolling mean.

    Uses the `avg_period` bars immediately before the last bar to compute the
    baseline average (look-ahead safe: the signal bar itself is excluded).
    Returns False when there are fewer than avg_period + 1 bars.
    """
    if len(volumes) < avg_period + 1:
        return False
    baseline_window = volumes.iloc[-(avg_period + 1):-1]
    rolling_avg = baseline_window.mean()
    last_volume = volumes.iloc[-1]
    return bool(last_volume > multiplier * rolling_avg)
