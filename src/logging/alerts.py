"""
Discord webhook alerts with rate-limiting and guard-rejection batching.

AlertsManager is the main interface. It provides typed methods for every
alert category and enforces two policies:

  1. Rate limit — immediate alerts (entry, exit, error, end-of-day) are
     capped at MAX_PER_MINUTE messages per 60-second window. When the
     cap is hit the message is logged locally but not POSTed to Discord,
     preventing webhook spam during fast-moving markets.

  2. Batching — guard rejections are buffered in memory and flushed as a
     single message by the caller (usually the hourly heartbeat). This
     avoids a Discord message for every blocked bar across 12 symbols.

The module-level `send_discord` function is kept for lightweight callers
(startup / crash) that don't need the full manager.
"""

from collections import deque
from datetime import datetime, timezone
from typing import Optional

import httpx
from loguru import logger

_MAX_MESSAGE_LEN = 1900   # Discord hard limit is 2000; leave headroom
MAX_PER_MINUTE = 10       # immediate-alert rate cap


# ---------------------------------------------------------------------------
# Low-level send
# ---------------------------------------------------------------------------


async def send_discord(webhook_url: str, message: str) -> None:
    """POST a single message to the Discord webhook.

    Silently skips when the URL is empty.
    Logs a warning on network failure rather than raising — alert delivery
    is best-effort and must never crash the trading loop.
    """
    if not webhook_url:
        logger.debug("Discord webhook not configured, skipping alert")
        return

    payload = message[:_MAX_MESSAGE_LEN]
    if len(message) > _MAX_MESSAGE_LEN:
        payload = payload + " …[truncated]"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(webhook_url, json={"content": payload})
            response.raise_for_status()
    except Exception as exc:
        logger.warning(f"Discord alert failed (non-fatal): {exc}")


# ---------------------------------------------------------------------------
# AlertsManager
# ---------------------------------------------------------------------------


class AlertsManager:
    """Typed Discord alerts with rate-limiting and guard-rejection batching."""

    def __init__(
        self,
        webhook_url: str,
        max_per_minute: int = MAX_PER_MINUTE,
    ) -> None:
        self._webhook_url = webhook_url
        self._max_per_minute = max_per_minute
        # Timestamps of recent immediate sends (used for rate limiting)
        self._send_times: deque[datetime] = deque()
        # Buffered guard-rejection lines, flushed hourly
        self._rejection_buffer: list[str] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_rate_limited(self) -> bool:
        """Return True if the rate cap for immediate messages is reached."""
        now = datetime.now(timezone.utc)
        cutoff = now.timestamp() - 60.0
        # Evict sends older than one minute
        while self._send_times and self._send_times[0].timestamp() < cutoff:
            self._send_times.popleft()
        return len(self._send_times) >= self._max_per_minute

    async def _send_immediate(self, message: str) -> None:
        """Send now unless rate-limited; always log locally."""
        if self._is_rate_limited():
            logger.warning(f"Discord rate-limit hit, dropping: {message[:120]}")
            return
        self._send_times.append(datetime.now(timezone.utc))
        await send_discord(self._webhook_url, message)

    # ------------------------------------------------------------------
    # Typed alert methods
    # ------------------------------------------------------------------

    async def send_entry(
        self,
        symbol: str,
        shares: int,
        entry_price: float,
        tp_price: float,
        sl_price: float,
        order_id: str,
    ) -> None:
        """Immediate alert when a bracket order is submitted."""
        message = (
            f"ENTRY {symbol} | {shares} shares @ ~${entry_price:.2f} | "
            f"TP ${tp_price:.2f} | SL ${sl_price:.2f} | id: {order_id}"
        )
        logger.info(message)
        await self._send_immediate(message)

    async def send_exit(
        self,
        symbol: str,
        shares: int,
        entry_price: float,
        exit_price: float,
        pnl: float,
        exit_reason: str,
    ) -> None:
        """Immediate alert when a position closes (TP, SL, or time stop)."""
        direction = "+" if pnl >= 0 else ""
        message = (
            f"EXIT {symbol} | {shares} shares | "
            f"entry ${entry_price:.2f} → exit ${exit_price:.2f} | "
            f"P&L: {direction}${pnl:.2f} | reason: {exit_reason}"
        )
        logger.info(message)
        await self._send_immediate(message)

    async def send_error(self, error_message: str) -> None:
        """Immediate alert for exceptions and critical failures."""
        message = f"ERROR: {error_message}"
        logger.error(error_message)
        await self._send_immediate(message)

    def buffer_guard_rejection(self, symbol: str, reason: str) -> None:
        """Add a guard rejection to the hourly batch buffer (no Discord POST)."""
        ts = datetime.now(timezone.utc).strftime("%H:%M")
        self._rejection_buffer.append(f"  {ts} {symbol}: {reason}")
        logger.debug(f"Guard blocked {symbol}: {reason}")

    async def flush_guard_rejections(self) -> None:
        """Send all buffered rejections as one message and clear the buffer.

        Called by the hourly heartbeat. Does nothing if the buffer is empty.
        """
        if not self._rejection_buffer:
            return
        lines = self._rejection_buffer.copy()
        self._rejection_buffer.clear()
        header = f"Guard rejections (last hour, {len(lines)} total):"
        body = "\n".join(lines)
        full_message = f"{header}\n{body}"
        await send_discord(self._webhook_url, full_message)

    async def send_end_of_day(
        self,
        total_trades: int,
        winning_trades: int,
        total_pnl: float,
        ending_equity: float,
        start_equity: float,
    ) -> None:
        """End-of-day summary — sent once when the trading window closes."""
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0
        pnl_sign = "+" if total_pnl >= 0 else ""
        equity_change = ending_equity - start_equity
        change_sign = "+" if equity_change >= 0 else ""
        message = (
            f"End of day summary\n"
            f"  Trades: {total_trades} | Wins: {winning_trades} "
            f"({win_rate:.1f}%)\n"
            f"  P&L: {pnl_sign}${total_pnl:.2f}\n"
            f"  Equity: ${ending_equity:.2f} ({change_sign}${equity_change:.2f})"
        )
        logger.info(message)
        await self._send_immediate(message)

    async def send_heartbeat(
        self,
        open_positions: int,
        pnl_today: float,
        equity: float,
    ) -> None:
        """Hourly heartbeat — includes flushing buffered guard rejections."""
        sign = "+" if pnl_today >= 0 else ""
        message = (
            f"Bot alive | {open_positions} open position(s) | "
            f"P&L today: {sign}${pnl_today:.2f} | equity: ${equity:.2f}"
        )
        logger.info(message)
        await self._send_immediate(message)
        await self.flush_guard_rejections()
