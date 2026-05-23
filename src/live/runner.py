"""
Live and paper trading loop for meanreversion_v1.

Start-up sequence:
  1. Fetch historical warmup bars (5 days) for all symbols so indicators
     have enough history before the first live bar arrives.
  2. Load current open positions from Alpaca (restart-safe reconciliation).
  3. Record start-of-day equity for the daily-loss-limit guard.
  4. Send a startup Discord heartbeat.
  5. Subscribe to Alpaca's 5-min bar websocket for the universe.
  6. Run the async event loop (blocks until crash or keyboard interrupt).

On each closed bar:
  - Append bar to the symbol's rolling history (last MAX_BARS kept).
  - Check if an open position's time stop has elapsed → close at market.
  - Detect position exits since last bar → update last_loss_times.
  - Evaluate entry signal (RSI crossup, close > EMA, volume spike).
  - Run all risk guards.
  - If all pass: size the position, submit a bracket order.
  - Send hourly heartbeat if due.

On any unhandled exception:
  - Alert Discord immediately.
  - Close all open positions via Alpaca's close-all endpoint.
  - Re-raise so the process exits with a non-zero code.
"""

import asyncio
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import pandas_market_calendars as mcal
from alpaca.data.live import StockDataStream
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from loguru import logger

from src.config import Config
from src.data.historical import fetch_bars
from src.execution.order_manager import (
    build_bracket_request,
    calculate_position_size,
    make_client_order_id,
    submit_bracket_order,
)
from src.logging.alerts import send_discord
from src.risk.guards import check_all_guards
from src.strategy.indicators import (
    compute_ema,
    compute_rsi,
    rsi_crossed_up,
    volume_is_spike,
)

MAX_BARS = 500          # rolling per-symbol bar buffer (~2 trading days of 5-min bars)
WARMUP_CALENDAR_DAYS = 14  # look back this many calendar days to get ~5 trading days


# ---------------------------------------------------------------------------
# State tracking for open positions
# ---------------------------------------------------------------------------


@dataclass
class TrackedPosition:
    symbol: str
    entry_time: datetime
    entry_price: float
    shares: int
    alpaca_order_id: str


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class LiveRunner:
    def __init__(self, config: Config) -> None:
        self.config = config
        is_paper = config.mode != "live"

        self.trading_client = TradingClient(
            api_key=config.alpaca_key,
            api_secret=config.alpaca_secret,
            paper=is_paper,
        )
        self.data_stream = StockDataStream(
            api_key=config.alpaca_key,
            api_secret=config.alpaca_secret,
        )

        self.bars: dict[str, list[dict]] = {s: [] for s in config.universe.symbols}
        self.tracked_positions: dict[str, TrackedPosition] = {}
        self.last_loss_times: dict[str, datetime] = {}
        self.start_of_day_equity: float = 0.0
        self.last_heartbeat_time: datetime = datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # Alpaca account helpers
    # ------------------------------------------------------------------

    def _get_equity(self) -> float:
        account = self.trading_client.get_account()
        return float(account.equity)

    def _get_alpaca_positions(self) -> list:
        return self.trading_client.get_all_positions()

    def _get_market_schedule(self, trading_date: date) -> tuple[datetime, datetime]:
        nyse = mcal.get_calendar("NYSE")
        schedule = nyse.schedule(
            start_date=trading_date.isoformat(),
            end_date=trading_date.isoformat(),
        )
        if schedule.empty:
            raise ValueError(f"NYSE is closed on {trading_date}")
        row = schedule.iloc[0]
        market_open = row["market_open"].to_pydatetime()
        market_close = row["market_close"].to_pydatetime()
        return market_open, market_close

    # ------------------------------------------------------------------
    # Start-up helpers
    # ------------------------------------------------------------------

    def _fetch_warmup_bars(self) -> None:
        start = date.today() - timedelta(days=WARMUP_CALENDAR_DAYS)
        end = date.today()
        for symbol in self.config.universe.symbols:
            try:
                df = fetch_bars(
                    symbol, start, end,
                    api_key=self.config.alpaca_key,
                    api_secret=self.config.alpaca_secret,
                )
                for ts, row in df.iterrows():
                    self.bars[symbol].append(
                        {
                            "timestamp": ts,
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "volume": float(row["volume"]),
                        }
                    )
                # Trim to MAX_BARS immediately
                self.bars[symbol] = self.bars[symbol][-MAX_BARS:]
                logger.info(f"Loaded {len(self.bars[symbol])} warmup bars for {symbol}")
            except Exception as exc:
                logger.warning(f"Could not fetch warmup bars for {symbol}: {exc}")

    def _reconcile_positions(self) -> None:
        """Load any positions that were open before this run (restart-safe)."""
        positions = self._get_alpaca_positions()
        logger.info(f"Startup: {len(positions)} open position(s) already on Alpaca")
        for pos in positions:
            symbol = pos.symbol
            logger.info(
                f"  Reconciled: {symbol} qty={pos.qty} "
                f"avg_entry=${float(pos.avg_entry_price):.2f}"
            )
            # Record so we don't re-enter while already holding this symbol
            self.tracked_positions[symbol] = TrackedPosition(
                symbol=symbol,
                entry_time=datetime.now(timezone.utc),  # approximate for reconciled positions
                entry_price=float(pos.avg_entry_price),
                shares=int(pos.qty),
                alpaca_order_id="reconciled",
            )

    # ------------------------------------------------------------------
    # Time-stop enforcement
    # ------------------------------------------------------------------

    def _check_time_stops(self, bar_time: datetime) -> None:
        """Close any positions that have been open beyond time_stop_minutes."""
        time_stop_delta = timedelta(minutes=self.config.exit.time_stop_minutes)
        symbols_to_close = []
        for symbol, pos in self.tracked_positions.items():
            elapsed = bar_time - pos.entry_time
            if elapsed >= time_stop_delta:
                symbols_to_close.append(symbol)

        for symbol in symbols_to_close:
            pos = self.tracked_positions[symbol]
            logger.info(
                f"Time stop: closing {symbol} after "
                f"{self.config.exit.time_stop_minutes} min"
            )
            try:
                self.trading_client.close_position(symbol)
                logger.info(f"Time-stop close submitted for {symbol}")
            except Exception as exc:
                logger.error(f"Failed to close {symbol} for time stop: {exc}")

    # ------------------------------------------------------------------
    # Exit detection (TP/SL filled by Alpaca)
    # ------------------------------------------------------------------

    def _detect_closed_positions(self) -> None:
        """Compare tracked positions against live Alpaca positions.

        If a tracked position no longer exists on Alpaca, it was closed by a
        bracket leg (TP or SL) or the time stop. We record a loss time if the
        exit was below the entry price so the cooldown guard fires correctly.
        """
        live_symbols = {p.symbol for p in self._get_alpaca_positions()}
        closed_symbols = [s for s in self.tracked_positions if s not in live_symbols]

        for symbol in closed_symbols:
            pos = self.tracked_positions.pop(symbol)
            # Fetch the most recent closed order to determine exit price
            try:
                orders = self.trading_client.get_orders(
                    filter={"status": "closed", "symbols": [symbol], "limit": 5}
                )
                exit_price = None
                for order in orders:
                    if order.filled_avg_price is not None:
                        exit_price = float(order.filled_avg_price)
                        break

                if exit_price is not None and exit_price < pos.entry_price:
                    self.last_loss_times[symbol] = datetime.now(timezone.utc)
                    logger.info(
                        f"Loss recorded for {symbol}: "
                        f"entry={pos.entry_price:.2f} exit={exit_price:.2f}"
                    )
                else:
                    logger.info(f"Position closed for {symbol} (TP or flat)")
            except Exception as exc:
                logger.warning(f"Could not determine exit price for {symbol}: {exc}")

    # ------------------------------------------------------------------
    # Bar handler
    # ------------------------------------------------------------------

    async def _on_bar(self, bar) -> None:
        symbol = bar.symbol

        if symbol not in self.bars:
            self.bars[symbol] = []

        self.bars[symbol].append(
            {
                "timestamp": bar.timestamp,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": float(bar.volume),
            }
        )
        # Keep buffer bounded
        if len(self.bars[symbol]) > MAX_BARS:
            self.bars[symbol] = self.bars[symbol][-MAX_BARS:]

        bar_time: datetime = bar.timestamp
        if bar_time.tzinfo is None:
            bar_time = bar_time.replace(tzinfo=timezone.utc)

        self._check_time_stops(bar_time)
        self._detect_closed_positions()
        await self._process_bar(symbol, bar_time)
        await self._maybe_heartbeat()

    async def _process_bar(self, symbol: str, bar_time: datetime) -> None:
        """Evaluate entry signal, run guards, submit order if all pass."""
        bars_list = self.bars[symbol]
        cfg_ind = self.config.indicators
        warmup_needed = max(cfg_ind.rsi_period, cfg_ind.ema_period, cfg_ind.volume_avg_period)

        if len(bars_list) < warmup_needed + 1:
            return

        df = pd.DataFrame(bars_list).set_index("timestamp")
        closes = df["close"]
        volumes = df["volume"]

        rsi = compute_rsi(closes, cfg_ind.rsi_period)
        ema = compute_ema(closes, cfg_ind.ema_period)

        if pd.isna(rsi.iloc[-1]) or pd.isna(ema.iloc[-1]):
            return

        # --- Entry signal ---
        if not rsi_crossed_up(rsi, level=cfg_ind.rsi_oversold):
            return
        if closes.iloc[-1] <= ema.iloc[-1]:
            return
        if not volume_is_spike(volumes, cfg_ind.volume_avg_period, cfg_ind.volume_multiplier):
            return

        # --- Account state ---
        try:
            current_equity = self._get_equity()
            open_position_count = len(self._get_alpaca_positions())
            market_open, market_close = self._get_market_schedule(bar_time.date())
        except Exception as exc:
            logger.error(f"Failed to fetch account state for {symbol}: {exc}")
            return

        # --- Guards ---
        allowed, reason = check_all_guards(
            symbol=symbol,
            current_time=bar_time,
            open_position_count=open_position_count,
            start_of_day_equity=self.start_of_day_equity,
            current_equity=current_equity,
            last_loss_times=self.last_loss_times,
            market_open=market_open,
            market_close=market_close,
            risk_config=self.config.risk,
        )
        if not allowed:
            logger.debug(f"Guard blocked {symbol}: {reason}")
            return

        # --- Position sizing ---
        entry_price = closes.iloc[-1]
        shares = calculate_position_size(
            entry_price=entry_price,
            stop_loss_pct=self.config.exit.stop_loss_pct,
            risk_per_trade_pct=self.config.risk.risk_per_trade_pct,
            equity=current_equity,
        )
        if shares < 1:
            logger.debug(f"Position size < 1 for {symbol} at ${entry_price:.2f}, skipping")
            return

        # --- Build and submit bracket ---
        tp_price = entry_price * (1 + self.config.exit.take_profit_pct)
        sl_price = entry_price * (1 - self.config.exit.stop_loss_pct)
        client_order_id = make_client_order_id(
            self.config.strategy.name, symbol, bar_time
        )
        request = build_bracket_request(
            symbol=symbol,
            qty=shares,
            take_profit_price=tp_price,
            stop_loss_price=sl_price,
            client_order_id=client_order_id,
        )

        order = submit_bracket_order(self.trading_client, request, symbol)

        if order is not None:
            self.tracked_positions[symbol] = TrackedPosition(
                symbol=symbol,
                entry_time=bar_time,
                entry_price=entry_price,
                shares=shares,
                alpaca_order_id=str(order.id),
            )
            await send_discord(
                self.config.discord_webhook_url,
                f"Entry: {symbol} {shares} shares @ ~${entry_price:.2f} | "
                f"TP: ${tp_price:.2f} | SL: ${sl_price:.2f} | "
                f"order_id: {client_order_id}",
            )

    # ------------------------------------------------------------------
    # Heartbeat
    # ------------------------------------------------------------------

    async def _maybe_heartbeat(self) -> None:
        now = datetime.now(timezone.utc)
        elapsed = (now - self.last_heartbeat_time).total_seconds()
        if elapsed < 3600:
            return

        try:
            equity = self._get_equity()
            positions = self._get_alpaca_positions()
            pnl_today = equity - self.start_of_day_equity
            await send_discord(
                self.config.discord_webhook_url,
                f"Bot alive | {len(positions)} open position(s) | "
                f"P&L today: ${pnl_today:+.2f} | equity: ${equity:.2f}",
            )
        except Exception as exc:
            logger.warning(f"Heartbeat failed: {exc}")

        self.last_heartbeat_time = now

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Fetch warmup data, reconcile, subscribe to bars, run stream."""
        logger.info(f"Starting bot in {self.config.mode.upper()} mode")

        self._fetch_warmup_bars()
        self._reconcile_positions()

        try:
            self.start_of_day_equity = self._get_equity()
        except Exception as exc:
            logger.error(f"Cannot fetch account equity: {exc}")
            raise

        logger.info(f"Start-of-day equity: ${self.start_of_day_equity:.2f}")

        # Startup Discord message
        asyncio.run(
            send_discord(
                self.config.discord_webhook_url,
                f"Bot started ({self.config.mode.upper()}) | "
                f"equity: ${self.start_of_day_equity:.2f} | "
                f"universe: {', '.join(self.config.universe.symbols)}",
            )
        )

        # Subscribe bar handler for all symbols at once
        self.data_stream.subscribe_bars(
            self._on_bar,
            *self.config.universe.symbols,
        )

        try:
            self.data_stream.run()
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received — shutting down cleanly")
        except Exception as exc:
            logger.error(f"Unhandled exception in stream: {exc}")
            asyncio.run(
                send_discord(
                    self.config.discord_webhook_url,
                    f"CRASH: {type(exc).__name__}: {exc} — closing all positions now",
                )
            )
            try:
                self.trading_client.close_all_positions(cancel_orders=True)
                logger.info("Emergency close: all positions closed")
            except Exception as close_exc:
                logger.error(f"Emergency close failed: {close_exc}")
            raise


def run_live(config: Config) -> None:
    """Module-level entry point called by src/main.py."""
    runner = LiveRunner(config)
    runner.run()
