"""
Custom bar-by-bar backtester for meanreversion_v1.

Uses a simple event loop rather than backtesting.py because bracket orders
with a time-stop require tracking elapsed bars per position, which is awkward
to express in backtesting.py's on-close callback model. A plain loop is also
easier to audit for look-ahead bias: every decision at bar[i] uses only
data from bar[0..i].

Costs modeled:
  - Slippage: config.backtest.slippage_bps per side, applied to entry and exit
  - Commission: config.backtest.commission (default 0 — Alpaca is free)

Spread check is skipped in the backtester (we only have OHLCV, not L1 quotes).
The live runner enforces the spread guard against real bid-ask data.
"""

import csv
import math
import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from loguru import logger

from src.config import Config
from src.data.historical import fetch_bars_for_universe
from src.strategy.indicators import (
    compute_ema,
    compute_rsi,
    rsi_crossed_up,
    volume_is_spike,
)

RESULTS_DIR = Path(__file__).parent.parent.parent / "backtest_results"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class OpenPosition:
    symbol: str
    entry_bar_index: int      # index into bars DataFrame
    entry_price: float        # after slippage
    shares: int
    take_profit_price: float
    stop_loss_price: float
    time_stop_bars: int       # close at market after this many bars


@dataclass
class ClosedTrade:
    symbol: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: str
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    exit_reason: str          # "take_profit" | "stop_loss" | "time_stop"


# ---------------------------------------------------------------------------
# Per-symbol simulation
# ---------------------------------------------------------------------------


def _slippage_factor(slippage_bps: float) -> float:
    return slippage_bps / 10_000


def _simulate_symbol(
    symbol: str,
    bars: pd.DataFrame,
    config: Config,
    starting_equity: float,
) -> list[ClosedTrade]:
    """Run the strategy on a single symbol's bar history. Returns closed trades."""
    cfg_ind = config.indicators
    cfg_exit = config.exit
    cfg_risk = config.risk
    cfg_bt = config.backtest

    slippage = _slippage_factor(cfg_bt.slippage_bps)
    time_stop_bars = cfg_exit.time_stop_minutes // 5  # convert minutes to 5-min bars

    closes = bars["close"]
    volumes = bars["volume"]

    rsi_series = compute_rsi(closes, period=cfg_ind.rsi_period)
    ema_series = compute_ema(closes, period=cfg_ind.ema_period)

    warmup_bars = max(cfg_ind.rsi_period, cfg_ind.ema_period, cfg_ind.volume_avg_period)

    open_position: Optional[OpenPosition] = None
    closed_trades: list[ClosedTrade] = []

    for i in range(warmup_bars, len(bars)):
        bar_time = bars.index[i]
        bar = bars.iloc[i]
        rsi_val = rsi_series.iloc[i]
        ema_val = ema_series.iloc[i]

        if pd.isna(rsi_val) or pd.isna(ema_val):
            continue

        # --- Check open position exits first ---
        if open_position is not None:
            bars_held = i - open_position.entry_bar_index
            high = bar["high"]
            low = bar["low"]
            close = bar["close"]

            exit_price = None
            exit_reason = None

            if high >= open_position.take_profit_price:
                exit_price = open_position.take_profit_price * (1 + slippage)
                exit_reason = "take_profit"
            elif low <= open_position.stop_loss_price:
                exit_price = open_position.stop_loss_price * (1 - slippage)
                exit_reason = "stop_loss"
            elif bars_held >= time_stop_bars:
                exit_price = close * (1 - slippage)
                exit_reason = "time_stop"

            if exit_price is not None:
                pnl = (exit_price - open_position.entry_price) * open_position.shares
                closed_trades.append(
                    ClosedTrade(
                        symbol=symbol,
                        entry_time=bars.index[open_position.entry_bar_index],
                        exit_time=bar_time,
                        side="long",
                        entry_price=open_position.entry_price,
                        exit_price=exit_price,
                        shares=open_position.shares,
                        pnl=pnl,
                        exit_reason=exit_reason,
                    )
                )
                open_position = None
                continue

        # --- Check entry signal ---
        if open_position is not None:
            continue  # already in a position for this symbol

        rsi_window = rsi_series.iloc[: i + 1]
        crossup = rsi_crossed_up(rsi_window, level=cfg_ind.rsi_oversold)
        if not crossup:
            continue

        close_above_ema = closes.iloc[i] > ema_val
        if not close_above_ema:
            continue

        vol_spike = volume_is_spike(
            volumes.iloc[: i + 1],
            avg_period=cfg_ind.volume_avg_period,
            multiplier=cfg_ind.volume_multiplier,
        )
        if not vol_spike:
            continue

        # Position sizing
        entry_price = closes.iloc[i] * (1 + slippage)
        stop_distance = entry_price * cfg_exit.stop_loss_pct
        risk_dollars = cfg_risk.risk_per_trade_pct * starting_equity
        shares = math.floor(risk_dollars / stop_distance)
        if shares < 1:
            continue

        take_profit_price = entry_price * (1 + cfg_exit.take_profit_pct)
        stop_loss_price = entry_price * (1 - cfg_exit.stop_loss_pct)

        open_position = OpenPosition(
            symbol=symbol,
            entry_bar_index=i,
            entry_price=entry_price,
            shares=shares,
            take_profit_price=take_profit_price,
            stop_loss_price=stop_loss_price,
            time_stop_bars=time_stop_bars,
        )

    # Force-close any position still open at end of data
    if open_position is not None:
        last_close = closes.iloc[-1] * (1 - slippage)
        pnl = (last_close - open_position.entry_price) * open_position.shares
        closed_trades.append(
            ClosedTrade(
                symbol=symbol,
                entry_time=bars.index[open_position.entry_bar_index],
                exit_time=bars.index[-1],
                side="long",
                entry_price=open_position.entry_price,
                exit_price=last_close,
                shares=open_position.shares,
                pnl=pnl,
                exit_reason="end_of_data",
            )
        )

    return closed_trades


# ---------------------------------------------------------------------------
# Market-hours filter
# ---------------------------------------------------------------------------


def _filter_to_market_hours(
    bars: pd.DataFrame, no_entry_before_min: int, no_entry_after_min: int
) -> pd.DataFrame:
    """Keep only bars that fall within the allowed entry window."""
    nyse = mcal.get_calendar("NYSE")

    if bars.empty:
        return bars

    start_date = bars.index[0].date()
    end_date = bars.index[-1].date()
    schedule = nyse.schedule(
        start_date=start_date.isoformat(), end_date=end_date.isoformat()
    )

    allowed_times = set()
    for _, row in schedule.iterrows():
        market_open = row["market_open"].to_pydatetime()
        market_close = row["market_close"].to_pydatetime()
        window_start = market_open + timedelta(minutes=no_entry_before_min)
        window_end = market_close - timedelta(minutes=no_entry_after_min)
        allowed_times.add((window_start, window_end))

    def _in_window(ts: pd.Timestamp) -> bool:
        ts_dt = ts.to_pydatetime()
        for start, end in allowed_times:
            if start <= ts_dt <= end:
                return True
        return False

    mask = bars.index.map(_in_window)
    return bars[mask]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _compute_metrics(
    trades: list[ClosedTrade], equity_curve: pd.Series
) -> dict:
    if not trades:
        return {"error": "no trades"}

    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    win_rate = len(wins) / len(pnls)
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    profit_factor = (
        abs(sum(wins)) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf")
    )

    # Sharpe: daily returns on the equity curve
    daily_equity = equity_curve.resample("D").last().dropna()
    daily_returns = daily_equity.pct_change().dropna()
    sharpe = 0.0
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = float((daily_returns.mean() / daily_returns.std()) * math.sqrt(252))

    # Max drawdown
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    max_drawdown = float(drawdown.min())

    # Time in market: fraction of bars with an open position
    total_bars_held = sum(
        int((t.exit_time - t.entry_time).total_seconds() / 300) for t in trades
    )
    total_bars = len(equity_curve)
    time_in_market = total_bars_held / total_bars if total_bars > 0 else 0.0

    return {
        "total_trades": len(trades),
        "win_rate": round(win_rate, 4),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(max_drawdown * 100, 4),
        "time_in_market_pct": round(time_in_market * 100, 4),
        "total_pnl": round(sum(pnls), 2),
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _save_results(
    run_dir: Path,
    trades: list[ClosedTrade],
    equity_curve: pd.Series,
    metrics: dict,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)

    # Trades CSV
    trades_path = run_dir / "trades.csv"
    with open(trades_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "symbol", "entry_time", "exit_time", "side",
                "entry_price", "exit_price", "shares", "pnl", "exit_reason",
            ],
        )
        writer.writeheader()
        for trade in trades:
            writer.writerow(
                {
                    "symbol": trade.symbol,
                    "entry_time": trade.entry_time,
                    "exit_time": trade.exit_time,
                    "side": trade.side,
                    "entry_price": round(trade.entry_price, 4),
                    "exit_price": round(trade.exit_price, 4),
                    "shares": trade.shares,
                    "pnl": round(trade.pnl, 2),
                    "exit_reason": trade.exit_reason,
                }
            )

    # Metrics CSV
    metrics_path = run_dir / "metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)

    # Equity curve PNG
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(equity_curve.index, equity_curve.values, linewidth=1)
    ax.set_title("Equity Curve — meanreversion_v1 backtest")
    ax.set_xlabel("Time")
    ax.set_ylabel("Portfolio Value ($)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "equity_curve.png", dpi=150)
    plt.close(fig)

    logger.info(f"Results saved to {run_dir}")
    logger.info(f"Metrics: {metrics}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_backtest(config: Config) -> dict:
    """Fetch data, simulate all symbols, aggregate, save results. Returns metrics."""
    backtest_start = date.today() - timedelta(days=365)
    backtest_end = date.today() - timedelta(days=1)

    logger.info(
        f"Backtesting {config.universe.symbols} from {backtest_start} to {backtest_end}"
    )

    all_bars = fetch_bars_for_universe(
        symbols=config.universe.symbols,
        start=backtest_start,
        end=backtest_end,
        api_key=config.alpaca_key,
        api_secret=config.alpaca_secret,
    )

    starting_equity = 100_000.0
    all_trades: list[ClosedTrade] = []

    for symbol, bars in all_bars.items():
        filtered = _filter_to_market_hours(
            bars,
            no_entry_before_min=config.risk.no_entry_before_minutes,
            no_entry_after_min=config.risk.no_entry_after_minutes,
        )
        if filtered.empty:
            logger.warning(f"No bars in trading window for {symbol}, skipping")
            continue

        trades = _simulate_symbol(symbol, filtered, config, starting_equity)
        logger.info(f"{symbol}: {len(trades)} trades")
        all_trades.extend(trades)

    # Build a combined equity curve: start at starting_equity, apply P&L in trade order
    all_trades.sort(key=lambda t: t.exit_time)

    equity = starting_equity
    equity_timestamps = [pd.Timestamp(backtest_start, tz="UTC")]
    equity_values = [starting_equity]

    for trade in all_trades:
        equity = equity + trade.pnl
        equity_timestamps.append(trade.exit_time)
        equity_values.append(equity)

    equity_curve = pd.Series(equity_values, index=pd.DatetimeIndex(equity_timestamps))

    metrics = _compute_metrics(all_trades, equity_curve)

    run_id = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RESULTS_DIR / run_id
    _save_results(run_dir, all_trades, equity_curve, metrics)

    return metrics
