"""
Loads config.yaml and validates it with Pydantic. Import `load_config` once at
startup; every other module receives the resulting Config object.
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field, model_validator

load_dotenv()

# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class StrategyConfig(BaseModel):
    name: str
    bar_size: str


class UniverseConfig(BaseModel):
    symbols: list[str] = Field(min_length=1)


class IndicatorsConfig(BaseModel):
    rsi_period: int = Field(gt=0)
    ema_period: int = Field(gt=0)
    volume_avg_period: int = Field(gt=0)
    volume_multiplier: float = Field(gt=0)
    rsi_oversold: float = Field(ge=0, le=100)


class EntryConfig(BaseModel):
    max_spread_pct: float = Field(gt=0)


class ExitConfig(BaseModel):
    take_profit_pct: float = Field(gt=0)
    stop_loss_pct: float = Field(gt=0)
    time_stop_minutes: int = Field(gt=0)

    @model_validator(mode="after")
    def tp_must_exceed_sl(self) -> "ExitConfig":
        if self.take_profit_pct <= self.stop_loss_pct:
            raise ValueError(
                f"take_profit_pct ({self.take_profit_pct}) must exceed "
                f"stop_loss_pct ({self.stop_loss_pct})"
            )
        return self


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = Field(gt=0, le=1)
    max_concurrent_positions: int = Field(ge=1)
    daily_loss_limit_pct: float = Field(gt=0, le=1)
    cooldown_after_loss_minutes: int = Field(ge=0)
    no_entry_before_minutes: int = Field(ge=0)
    no_entry_after_minutes: int = Field(ge=0)


class BacktestConfig(BaseModel):
    slippage_bps: float = Field(ge=0)
    commission: float = Field(ge=0)


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------


class Config(BaseModel):
    strategy: StrategyConfig
    universe: UniverseConfig
    indicators: IndicatorsConfig
    entry: EntryConfig
    exit: ExitConfig
    risk: RiskConfig
    backtest: BacktestConfig

    # Secrets loaded from environment (not from config.yaml)
    alpaca_key: str = Field(default="")
    alpaca_secret: str = Field(default="")
    discord_webhook_url: str = Field(default="")
    mode: str = Field(default="paper")
    i_understand_real_money: str = Field(default="no")

    @model_validator(mode="after")
    def validate_live_mode_gates(self) -> "Config":
        if self.mode == "live":
            if self.i_understand_real_money != "yes":
                raise ValueError(
                    "MODE=live requires I_UNDERSTAND_REAL_MONEY=yes. "
                    "Set both environment variables explicitly to trade real money."
                )
            if not self.alpaca_key or not self.alpaca_secret:
                raise ValueError(
                    "Live mode requires APCA_API_KEY_ID_LIVE and "
                    "APCA_API_SECRET_KEY_LIVE to be set."
                )
        return self


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_config(config_path: Path | None = None) -> Config:
    """Parse config.yaml and merge in secrets from environment."""
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    mode = os.environ.get("MODE", "paper").lower()
    i_understand = os.environ.get("I_UNDERSTAND_REAL_MONEY", "no").lower()

    if mode == "live":
        alpaca_key = os.environ.get("APCA_API_KEY_ID_LIVE", "")
        alpaca_secret = os.environ.get("APCA_API_SECRET_KEY_LIVE", "")
    else:
        alpaca_key = os.environ.get("APCA_API_KEY_ID_PAPER", "")
        alpaca_secret = os.environ.get("APCA_API_SECRET_KEY_PAPER", "")

    discord_webhook_url = os.environ.get("DISCORD_WEBHOOK_URL", "")

    config = Config(
        **raw,
        alpaca_key=alpaca_key,
        alpaca_secret=alpaca_secret,
        discord_webhook_url=discord_webhook_url,
        mode=mode,
        i_understand_real_money=i_understand,
    )

    logger.info(f"Config loaded: mode={config.mode}, symbols={config.universe.symbols}")
    return config
