"""
Fetches 5-minute bars from Alpaca's historical data API and caches to parquet.
Re-runs load from disk instead of hitting the API again.
"""

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from loguru import logger

CACHE_DIR = Path(__file__).parent.parent.parent / "data"


def _cache_path(symbol: str, start: date, end: date) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{symbol}_{start}_{end}_5min.parquet"
    return CACHE_DIR / filename


def fetch_bars(
    symbol: str,
    start: date,
    end: date,
    api_key: str,
    api_secret: str,
) -> pd.DataFrame:
    """Return a DataFrame of 5-min OHLCV bars for `symbol` between start and end.

    Columns: open, high, low, close, volume, trade_count, vwap.
    Index: DatetimeTZAware UTC timestamps.
    Loads from parquet cache if available; fetches and caches otherwise.
    """
    cache_file = _cache_path(symbol, start, end)

    if cache_file.exists():
        logger.info(f"Loading cached bars for {symbol} from {cache_file.name}")
        bars = pd.read_parquet(cache_file)
        return bars

    logger.info(f"Fetching 5-min bars for {symbol} {start} → {end} from Alpaca")

    client = StockHistoricalDataClient(api_key=api_key, api_secret=api_secret)

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(amount=5, unit=TimeFrameUnit.Minute),
        start=datetime(start.year, start.month, start.day, tzinfo=timezone.utc),
        end=datetime(end.year, end.month, end.day, tzinfo=timezone.utc),
        adjustment="raw",
    )

    response = client.get_stock_bars(request)
    bars_df = response.df

    if bars_df.empty:
        raise ValueError(f"No bars returned for {symbol} between {start} and {end}")

    # Drop the symbol level from the MultiIndex so callers get a plain DatetimeIndex
    if isinstance(bars_df.index, pd.MultiIndex):
        bars_df = bars_df.xs(symbol, level="symbol")

    bars_df.index = pd.to_datetime(bars_df.index, utc=True)
    bars_df = bars_df.sort_index()

    bars_df.to_parquet(cache_file)
    logger.info(f"Cached {len(bars_df)} bars for {symbol} to {cache_file.name}")

    return bars_df


def fetch_bars_for_universe(
    symbols: list[str],
    start: date,
    end: date,
    api_key: str,
    api_secret: str,
) -> dict[str, pd.DataFrame]:
    """Fetch bars for every symbol in the universe. Returns {symbol: DataFrame}."""
    result = {}
    for symbol in symbols:
        try:
            result[symbol] = fetch_bars(symbol, start, end, api_key, api_secret)
        except Exception as exc:
            logger.warning(f"Skipping {symbol}: {exc}")
    return result
