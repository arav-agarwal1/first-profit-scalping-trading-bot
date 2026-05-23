"""Entry point. Reads MODE from environment, validates config, dispatches."""

import sys

from loguru import logger

from src.config import load_config


def main() -> None:
    try:
        config = load_config()
    except (ValueError, FileNotFoundError) as exc:
        logger.error(f"Configuration error: {exc}")
        sys.exit(1)

    if config.mode == "live":
        logger.warning("LIVE TRADING MODE — real money is at risk.")
        from src.live.runner import run_live
        run_live(config)
    elif config.mode == "paper":
        logger.info("Paper trading mode.")
        from src.live.runner import run_live
        run_live(config)
    elif config.mode == "backtest":
        from src.backtest.runner import run_backtest
        run_backtest(config)
    else:
        logger.error(f"Unknown MODE '{config.mode}'. Valid values: paper, live, backtest.")
        sys.exit(1)


if __name__ == "__main__":
    main()
