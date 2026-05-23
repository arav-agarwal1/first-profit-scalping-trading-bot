.PHONY: install test backtest paper live

install:
	pip install -e ".[dev]"

test:
	pytest --cov=src --cov-report=term-missing -v

backtest:
	MODE=backtest python -m src.main

paper:
	MODE=paper python -m src.main

live:
	@echo "Running in LIVE mode. This uses real money."
	MODE=live python -m src.main
