"""
Tests for src/risk/guards.py.

Each guard is a pure function → (allowed: bool, reason: str).
Tests cover every blocking condition and the corresponding allow path.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.risk.guards import (
    check_all_guards,
    check_daily_loss_limit,
    check_market_hours,
    check_max_positions,
    check_symbol_cooldown,
)
from src.config import load_config

CONFIG_PATH = __import__("pathlib").Path(__file__).parent.parent / "config.yaml"


def _cfg():
    import os
    os.environ.setdefault("MODE", "paper")
    os.environ.setdefault("APCA_API_KEY_ID_PAPER", "k")
    os.environ.setdefault("APCA_API_SECRET_KEY_PAPER", "s")
    return load_config(CONFIG_PATH).risk


# ---------------------------------------------------------------------------
# Helpers — fixed market open/close for a representative trading day (ET → UTC)
# ---------------------------------------------------------------------------

MARKET_OPEN  = datetime(2024, 6, 3,  9, 30, tzinfo=timezone.utc)   # 9:30 ET (as UTC stand-in)
MARKET_CLOSE = datetime(2024, 6, 3, 16,  0, tzinfo=timezone.utc)   # 4:00 ET


def _time(hour: int, minute: int) -> datetime:
    return datetime(2024, 6, 3, hour, minute, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# check_max_positions
# ---------------------------------------------------------------------------


def test_max_positions_blocks_when_at_limit():
    cfg = _cfg()
    allowed, reason = check_max_positions(
        open_position_count=cfg.max_concurrent_positions,
        max_concurrent_positions=cfg.max_concurrent_positions,
    )
    assert allowed is False
    assert reason != ""


def test_max_positions_blocks_when_over_limit():
    cfg = _cfg()
    allowed, reason = check_max_positions(
        open_position_count=cfg.max_concurrent_positions + 1,
        max_concurrent_positions=cfg.max_concurrent_positions,
    )
    assert allowed is False


def test_max_positions_allows_when_below_limit():
    cfg = _cfg()
    allowed, reason = check_max_positions(
        open_position_count=cfg.max_concurrent_positions - 1,
        max_concurrent_positions=cfg.max_concurrent_positions,
    )
    assert allowed is True


def test_max_positions_allows_zero_open():
    allowed, reason = check_max_positions(open_position_count=0, max_concurrent_positions=2)
    assert allowed is True


# ---------------------------------------------------------------------------
# check_daily_loss_limit
# ---------------------------------------------------------------------------


def test_daily_loss_limit_blocks_when_exactly_at_limit():
    # Loss of exactly 3 % → blocked
    allowed, reason = check_daily_loss_limit(
        start_of_day_equity=100_000.0,
        current_equity=97_000.0,
        daily_loss_limit_pct=0.03,
    )
    assert allowed is False
    assert reason != ""


def test_daily_loss_limit_blocks_when_beyond_limit():
    allowed, reason = check_daily_loss_limit(
        start_of_day_equity=100_000.0,
        current_equity=96_000.0,
        daily_loss_limit_pct=0.03,
    )
    assert allowed is False


def test_daily_loss_limit_allows_when_just_below_limit():
    # Loss of 2.99 % → allowed
    allowed, reason = check_daily_loss_limit(
        start_of_day_equity=100_000.0,
        current_equity=97_001.0,
        daily_loss_limit_pct=0.03,
    )
    assert allowed is True


def test_daily_loss_limit_allows_when_equity_is_up():
    allowed, reason = check_daily_loss_limit(
        start_of_day_equity=100_000.0,
        current_equity=101_000.0,
        daily_loss_limit_pct=0.03,
    )
    assert allowed is True


# ---------------------------------------------------------------------------
# check_symbol_cooldown
# ---------------------------------------------------------------------------


def test_cooldown_blocks_within_window():
    now = _time(12, 0)
    last_loss = now - timedelta(minutes=30)   # 30 min ago, cooldown = 60 min
    allowed, reason = check_symbol_cooldown(
        symbol="AAPL",
        last_loss_times={"AAPL": last_loss},
        cooldown_minutes=60,
        current_time=now,
    )
    assert allowed is False
    assert reason != ""


def test_cooldown_blocks_immediately_after_loss():
    now = _time(12, 0)
    allowed, reason = check_symbol_cooldown(
        symbol="AAPL",
        last_loss_times={"AAPL": now},
        cooldown_minutes=60,
        current_time=now,
    )
    assert allowed is False


def test_cooldown_allows_after_window_expires():
    now = _time(12, 0)
    last_loss = now - timedelta(minutes=61)   # 61 min ago, cooldown = 60 min
    allowed, reason = check_symbol_cooldown(
        symbol="AAPL",
        last_loss_times={"AAPL": last_loss},
        cooldown_minutes=60,
        current_time=now,
    )
    assert allowed is True


def test_cooldown_allows_symbol_with_no_prior_loss():
    allowed, reason = check_symbol_cooldown(
        symbol="AAPL",
        last_loss_times={},        # no loss recorded for AAPL
        cooldown_minutes=60,
        current_time=_time(12, 0),
    )
    assert allowed is True


def test_cooldown_only_blocks_the_symbol_that_lost():
    now = _time(12, 0)
    last_loss = now - timedelta(minutes=10)
    # AAPL is on cooldown; MSFT has no loss
    aapl_allowed, _ = check_symbol_cooldown("AAPL", {"AAPL": last_loss}, 60, now)
    msft_allowed, _ = check_symbol_cooldown("MSFT", {"AAPL": last_loss}, 60, now)
    assert aapl_allowed is False
    assert msft_allowed is True


# ---------------------------------------------------------------------------
# check_market_hours
# ---------------------------------------------------------------------------


def test_market_hours_blocks_before_open_buffer():
    # 9:30 + 0 min (before the 15-min buffer ends at 9:45)
    allowed, reason = check_market_hours(
        current_time=_time(9, 30),
        no_entry_before_minutes=15,
        no_entry_after_minutes=15,
        market_open=MARKET_OPEN,
        market_close=MARKET_CLOSE,
    )
    assert allowed is False
    assert reason != ""


def test_market_hours_blocks_at_open_buffer_boundary():
    # Exactly at 9:44 → still in buffer (buffer ends at 9:45)
    allowed, reason = check_market_hours(
        current_time=_time(9, 44),
        no_entry_before_minutes=15,
        no_entry_after_minutes=15,
        market_open=MARKET_OPEN,
        market_close=MARKET_CLOSE,
    )
    assert allowed is False


def test_market_hours_blocks_after_close_buffer():
    # 3:46 (close is 4:00, buffer = 15 min → no entries after 3:45)
    allowed, reason = check_market_hours(
        current_time=_time(15, 46),
        no_entry_before_minutes=15,
        no_entry_after_minutes=15,
        market_open=MARKET_OPEN,
        market_close=MARKET_CLOSE,
    )
    assert allowed is False


def test_market_hours_blocks_at_close_buffer_boundary():
    # Exactly at 3:45 → blocked (cutoff is strict)
    allowed, reason = check_market_hours(
        current_time=_time(15, 45),
        no_entry_before_minutes=15,
        no_entry_after_minutes=15,
        market_open=MARKET_OPEN,
        market_close=MARKET_CLOSE,
    )
    assert allowed is False


def test_market_hours_allows_during_normal_session():
    # 12:00 PM — well within allowed window
    allowed, reason = check_market_hours(
        current_time=_time(12, 0),
        no_entry_before_minutes=15,
        no_entry_after_minutes=15,
        market_open=MARKET_OPEN,
        market_close=MARKET_CLOSE,
    )
    assert allowed is True


def test_market_hours_allows_right_after_open_buffer():
    # 9:45 exactly → just past the buffer, allowed
    allowed, reason = check_market_hours(
        current_time=_time(9, 45),
        no_entry_before_minutes=15,
        no_entry_after_minutes=15,
        market_open=MARKET_OPEN,
        market_close=MARKET_CLOSE,
    )
    assert allowed is True


# ---------------------------------------------------------------------------
# check_all_guards — integration: any single failing guard blocks the trade
# ---------------------------------------------------------------------------


def _passing_kwargs(cfg) -> dict:
    """Keyword args that pass every guard."""
    return dict(
        symbol="SPY",
        current_time=_time(12, 0),
        open_position_count=0,
        start_of_day_equity=100_000.0,
        current_equity=100_000.0,
        last_loss_times={},
        market_open=MARKET_OPEN,
        market_close=MARKET_CLOSE,
        risk_config=cfg,
    )


def test_all_guards_pass_when_conditions_are_clear():
    cfg = _cfg()
    allowed, reason = check_all_guards(**_passing_kwargs(cfg))
    assert allowed is True


def test_all_guards_blocked_by_max_positions():
    cfg = _cfg()
    kwargs = _passing_kwargs(cfg)
    kwargs["open_position_count"] = cfg.max_concurrent_positions
    allowed, reason = check_all_guards(**kwargs)
    assert allowed is False


def test_all_guards_blocked_by_daily_loss():
    cfg = _cfg()
    kwargs = _passing_kwargs(cfg)
    kwargs["current_equity"] = 96_000.0   # −4 % > −3 % limit
    allowed, reason = check_all_guards(**kwargs)
    assert allowed is False


def test_all_guards_blocked_by_cooldown():
    cfg = _cfg()
    kwargs = _passing_kwargs(cfg)
    now = _time(12, 0)
    kwargs["last_loss_times"] = {"SPY": now - timedelta(minutes=10)}
    allowed, reason = check_all_guards(**kwargs)
    assert allowed is False


def test_all_guards_blocked_by_time_of_day():
    cfg = _cfg()
    kwargs = _passing_kwargs(cfg)
    kwargs["current_time"] = _time(9, 30)   # before open buffer
    allowed, reason = check_all_guards(**kwargs)
    assert allowed is False
