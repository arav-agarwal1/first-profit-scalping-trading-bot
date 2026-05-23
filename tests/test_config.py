"""Tests for src/config.py — validates that the Pydantic model enforces constraints."""

import os
from pathlib import Path

import pytest
import yaml

from src.config import Config, load_config

CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def _base_raw() -> dict:
    """Load the real config.yaml as a starting point for mutation tests."""
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_load_config_paper_mode(monkeypatch):
    monkeypatch.setenv("MODE", "paper")
    monkeypatch.setenv("APCA_API_KEY_ID_PAPER", "fake-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY_PAPER", "fake-secret")
    monkeypatch.setenv("I_UNDERSTAND_REAL_MONEY", "no")

    config = load_config(CONFIG_PATH)
    assert config.mode == "paper"
    assert config.alpaca_key == "fake-key"
    assert config.alpaca_secret == "fake-secret"


def test_config_universe_has_symbols():
    config = load_config(CONFIG_PATH)
    assert len(config.universe.symbols) > 0
    assert "SPY" in config.universe.symbols


def test_config_take_profit_exceeds_stop_loss():
    config = load_config(CONFIG_PATH)
    assert config.exit.take_profit_pct > config.exit.stop_loss_pct


# ---------------------------------------------------------------------------
# Live mode gate: must refuse without both flags
# ---------------------------------------------------------------------------


def test_live_mode_requires_i_understand_flag(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("I_UNDERSTAND_REAL_MONEY", "no")
    monkeypatch.setenv("APCA_API_KEY_ID_LIVE", "live-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY_LIVE", "live-secret")

    with pytest.raises(ValueError, match="I_UNDERSTAND_REAL_MONEY=yes"):
        load_config(CONFIG_PATH)


def test_live_mode_requires_live_credentials(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("I_UNDERSTAND_REAL_MONEY", "yes")
    monkeypatch.delenv("APCA_API_KEY_ID_LIVE", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY_LIVE", raising=False)

    with pytest.raises(ValueError, match="APCA_API_KEY_ID_LIVE"):
        load_config(CONFIG_PATH)


def test_live_mode_passes_when_both_flags_present(monkeypatch):
    monkeypatch.setenv("MODE", "live")
    monkeypatch.setenv("I_UNDERSTAND_REAL_MONEY", "yes")
    monkeypatch.setenv("APCA_API_KEY_ID_LIVE", "live-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY_LIVE", "live-secret")

    config = load_config(CONFIG_PATH)
    assert config.mode == "live"


# ---------------------------------------------------------------------------
# Pydantic validation: invalid values must be rejected
# ---------------------------------------------------------------------------


def test_negative_take_profit_rejected():
    raw = _base_raw()
    raw["exit"]["take_profit_pct"] = -0.005

    with pytest.raises(Exception):
        Config(**raw)


def test_take_profit_below_stop_loss_rejected():
    raw = _base_raw()
    raw["exit"]["take_profit_pct"] = 0.001
    raw["exit"]["stop_loss_pct"] = 0.005

    with pytest.raises(ValueError, match="must exceed"):
        Config(**raw)


def test_rsi_period_must_be_positive():
    raw = _base_raw()
    raw["indicators"]["rsi_period"] = 0

    with pytest.raises(Exception):
        Config(**raw)


def test_risk_per_trade_cannot_exceed_one():
    raw = _base_raw()
    raw["risk"]["risk_per_trade_pct"] = 1.5

    with pytest.raises(Exception):
        Config(**raw)


def test_empty_universe_rejected():
    raw = _base_raw()
    raw["universe"]["symbols"] = []

    with pytest.raises(Exception):
        Config(**raw)
