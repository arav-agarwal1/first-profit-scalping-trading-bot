"""
Risk guards for the live/paper runner.

Every guard is a pure function:
    (state...) -> (allowed: bool, reason: str)

A non-empty reason string is always provided when allowed=False so the
caller can log exactly why a trade was blocked. The live runner must call
check_all_guards before every order submission; a single False blocks the trade.
"""

from datetime import datetime, timedelta, timezone

from src.config import RiskConfig


def check_max_positions(
    open_position_count: int,
    max_concurrent_positions: int,
) -> tuple[bool, str]:
    """Block new entries when already at the maximum number of open positions."""
    if open_position_count >= max_concurrent_positions:
        return (
            False,
            f"Max concurrent positions reached "
            f"({open_position_count}/{max_concurrent_positions})",
        )
    return (True, "")


def check_daily_loss_limit(
    start_of_day_equity: float,
    current_equity: float,
    daily_loss_limit_pct: float,
) -> tuple[bool, str]:
    """Block all new entries for the rest of the day when the daily loss limit is hit.

    Loss is measured as (start_of_day_equity - current_equity) / start_of_day_equity.
    The guard triggers when loss >= daily_loss_limit_pct (i.e. boundary is inclusive).
    """
    loss_fraction = (start_of_day_equity - current_equity) / start_of_day_equity
    if loss_fraction >= daily_loss_limit_pct:
        loss_pct = round(loss_fraction * 100, 2)
        limit_pct = round(daily_loss_limit_pct * 100, 2)
        return (
            False,
            f"Daily loss limit hit: down {loss_pct}% (limit {limit_pct}%)",
        )
    return (True, "")


def check_symbol_cooldown(
    symbol: str,
    last_loss_times: dict[str, datetime],
    cooldown_minutes: int,
    current_time: datetime,
) -> tuple[bool, str]:
    """Block re-entry on a symbol within cooldown_minutes after a loss on that symbol.

    last_loss_times maps symbol → timestamp of most recent losing exit.
    If the symbol has no recorded loss, the guard passes immediately.
    """
    last_loss = last_loss_times.get(symbol)
    if last_loss is None:
        return (True, "")

    cooldown_delta = timedelta(minutes=cooldown_minutes)
    elapsed = current_time - last_loss
    if elapsed < cooldown_delta:
        remaining = int((cooldown_delta - elapsed).total_seconds() / 60)
        return (
            False,
            f"{symbol} is on cooldown for {remaining} more minute(s) after a loss",
        )
    return (True, "")


def check_market_hours(
    current_time: datetime,
    no_entry_before_minutes: int,
    no_entry_after_minutes: int,
    market_open: datetime,
    market_close: datetime,
) -> tuple[bool, str]:
    """Block entries outside the allowed intraday window.

    No entries during the first no_entry_before_minutes after market open
    (avoids opening auction noise) or during the final no_entry_after_minutes
    before market close (avoids end-of-day risk).

    The allowed window is:
        [market_open + no_entry_before_minutes, market_close - no_entry_after_minutes)
    Both boundaries are strict: entries at exactly the cutoff times are blocked.
    """
    window_start = market_open + timedelta(minutes=no_entry_before_minutes)
    window_end = market_close - timedelta(minutes=no_entry_after_minutes)

    if current_time < window_start:
        return (
            False,
            f"Too early: {current_time.strftime('%H:%M')} is before "
            f"open buffer ends at {window_start.strftime('%H:%M')}",
        )
    if current_time >= window_end:
        return (
            False,
            f"Too late: {current_time.strftime('%H:%M')} is at or after "
            f"close buffer starts at {window_end.strftime('%H:%M')}",
        )
    return (True, "")


def check_all_guards(
    symbol: str,
    current_time: datetime,
    open_position_count: int,
    start_of_day_equity: float,
    current_equity: float,
    last_loss_times: dict[str, datetime],
    market_open: datetime,
    market_close: datetime,
    risk_config: RiskConfig,
) -> tuple[bool, str]:
    """Run every guard in order. Returns on the first failure.

    Order: market hours → daily loss → max positions → symbol cooldown.
    Market hours and daily loss are checked first because they apply globally
    and are cheaper than the position/cooldown lookups.
    """
    guards = [
        lambda: check_market_hours(
            current_time,
            risk_config.no_entry_before_minutes,
            risk_config.no_entry_after_minutes,
            market_open,
            market_close,
        ),
        lambda: check_daily_loss_limit(
            start_of_day_equity,
            current_equity,
            risk_config.daily_loss_limit_pct,
        ),
        lambda: check_max_positions(
            open_position_count,
            risk_config.max_concurrent_positions,
        ),
        lambda: check_symbol_cooldown(
            symbol,
            last_loss_times,
            risk_config.cooldown_after_loss_minutes,
            current_time,
        ),
    ]

    for guard in guards:
        allowed, reason = guard()
        if not allowed:
            return (False, reason)

    return (True, "")
