# meanreversion_v1 — Paper-First US Equity Scalping Bot

> **RISK DISCLAIMER — READ FIRST**
>
> This is **educational software**. It is not financial advice, and it is not a
> recommendation to buy or sell any security. Algorithmic trading involves
> substantial risk of loss. Past backtest results do not guarantee future
> returns. You may lose some or all of your capital. Only trade with money you
> can afford to lose entirely. The author(s) accept no liability for trading
> losses incurred while using this software. This project is shared for
> learning purposes only.

---

## What this is

A mean-reversion scalper that trades 5-minute bars on a fixed universe of
liquid US equities. The strategy enters when RSI crosses up from oversold,
price is above the short-term trend, and volume confirms the move. Exits use
bracket orders (take-profit + stop-loss submitted atomically) with a 30-minute
time stop as a backstop.

**Default mode is paper trading.** The bot will refuse to trade real money
unless you explicitly set two environment variables — this is intentional.

---

## Strategy at a glance

| Parameter | Default | Config key |
|---|---|---|
| Universe | SPY, QQQ, IWM, AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AMD, JPM | `universe.symbols` |
| Bar size | 5 minutes | `strategy.bar_size` |
| RSI period | 14 | `indicators.rsi_period` |
| EMA period | 20 | `indicators.ema_period` |
| RSI oversold threshold | 30 | `indicators.rsi_oversold` |
| Volume spike multiplier | 1.5× 20-bar avg | `indicators.volume_multiplier` |
| Take-profit | +0.5% from entry | `exit.take_profit_pct` |
| Stop-loss | −0.3% from entry | `exit.stop_loss_pct` |
| Time stop | 30 minutes | `exit.time_stop_minutes` |
| Risk per trade | 1% of equity | `risk.risk_per_trade_pct` |
| Max concurrent positions | 2 | `risk.max_concurrent_positions` |
| Daily loss limit | −3% of start equity | `risk.daily_loss_limit_pct` |
| Symbol cooldown after loss | 60 minutes | `risk.cooldown_after_loss_minutes` |
| No-entry window: open | First 15 min | `risk.no_entry_before_minutes` |
| No-entry window: close | Last 15 min | `risk.no_entry_after_minutes` |

Entry fires when **all** of the following are true on the just-closed bar:

1. RSI(14) crossed up from below 30 (was below, now at-or-above)
2. Close > EMA(20)
3. Bar volume > 1.5 × average of the prior 20 bars' volume
4. All risk guards pass (market hours, daily loss limit, max positions, cooldown)

---

## Prerequisites

- Python 3.11 or later
- A free [Alpaca](https://alpaca.markets) account (paper trading is free,
  no minimums)
- Optional: a Discord server to receive trade alerts

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/arav-agarwal1/first-profit-scalping-trading-bot
cd first-profit-scalping-trading-bot
make install
```

This installs the package and all dependencies in editable mode.

### 2. Create an Alpaca account and get paper API keys

1. Sign up at [https://alpaca.markets](https://alpaca.markets) — it is free
   and requires no deposit for paper trading.
2. Once logged in, click **Paper Trading** in the left sidebar to switch to
   the paper environment.
3. Go to **Overview → API Keys** and click **Generate New Key**.
4. Copy the **Key ID** and **Secret Key** — the secret is shown only once.

### 3. (Optional) Create a Discord webhook

1. Open your Discord server, go to a channel's settings → **Integrations →
   Webhooks → New Webhook**.
2. Name it (e.g. "Trading Bot"), copy the webhook URL.

### 4. Configure secrets

Copy the example env file and fill in your values:

```bash
cp .env.example .env
```

Edit `.env`:

```
APCA_API_KEY_ID_PAPER=your_paper_key_id
APCA_API_SECRET_KEY_PAPER=your_paper_secret
APCA_API_KEY_ID_LIVE=           # leave blank until Phase 3
APCA_API_SECRET_KEY_LIVE=       # leave blank until Phase 3
DISCORD_WEBHOOK_URL=your_discord_webhook_url_or_leave_blank
MODE=paper
I_UNDERSTAND_REAL_MONEY=no
```

`.env` is in `.gitignore` and will never be committed.

### 5. Review config.yaml

All strategy parameters live in `config.yaml`. You should not need to change
anything to get started, but read through it so you understand what each
threshold controls.

---

## Running the bot

### Run tests

```bash
make test
```

All tests should pass. Coverage on the core modules (`src/strategy/`,
`src/risk/`, `src/execution/`) is above 80%.

### Run the backtester

```bash
make backtest
```

This fetches 12 months of 5-minute bars from Alpaca's free historical data
API, runs the strategy bar-by-bar, and writes results to
`backtest_results/<timestamp>/`:

- `metrics.csv` — aggregate statistics
- `trades.csv` — every trade with entry/exit/P&L/reason
- `equity_curve.png` — cumulative P&L chart

The first run takes a few minutes to download data; subsequent runs use cached
Parquet files under `data/` and finish quickly.

### Run in paper mode

```bash
make paper
```

Connects to Alpaca's paper trading websocket. The bot will:

1. Fetch 14 calendar days of warmup bars for all symbols so indicators start
   with a valid history.
2. Reconcile any positions already open on Alpaca (restart-safe).
3. Snapshot the current equity as the start-of-day baseline.
4. Send a startup message to Discord (if configured).
5. Subscribe to the 5-minute bar stream and begin processing bars as they
   arrive.

To stop the bot, press `Ctrl+C`. It shuts down cleanly.

---

## Interpreting backtest output

### metrics.csv

| Column | What it means |
|---|---|
| `total_trades` | Number of completed round-trip trades |
| `win_rate` | Fraction of trades that closed at take-profit |
| `avg_win` | Average P&L of winning trades (dollars) |
| `avg_loss` | Average P&L of losing trades (dollars, negative) |
| `profit_factor` | `total_gross_wins / total_gross_losses` — above 1.0 means net positive |
| `sharpe` | Annualized Sharpe ratio of daily P&L, risk-free rate = 0 |
| `max_drawdown_pct` | Largest peak-to-trough decline in equity as a percentage |
| `total_pnl` | Net P&L over the period (dollars) |
| `time_in_market_pct` | Fraction of bars where a position was open |

### What to look for before going to paper

There are no guarantees, but these are reasonable sanity checks:

- Win rate above 40% with a profit factor above 1.2 suggests the edge is
  real rather than luck.
- Max drawdown below 10% means the risk controls are working.
- At least 100 total trades gives the statistics meaning — fewer trades are
  not statistically reliable.
- If the equity curve only rises in one specific market regime (e.g., only
  during a strong bull run), the strategy may not generalize.

### trades.csv columns

`symbol`, `entry_time`, `exit_time`, `entry_price`, `exit_price`, `shares`,
`pnl`, `exit_reason` (`take_profit` / `stop_loss` / `time_stop` /
`end_of_data`).

---

## Four-phase deployment plan

Follow this sequence. Do not skip phases.

### Phase 1 — Backtest (now)

Run `make backtest` on at least 12 months of data. Examine the metrics. If
the strategy does not show a positive profit factor with reasonable drawdown,
do not proceed. Adjust parameters in `config.yaml` — but resist the urge to
overfit: change one parameter at a time and understand _why_ it helps.

### Phase 2 — Paper trading (30+ calendar days)

Run `make paper` continuously during NYSE market hours for at least 30 calendar
days (roughly 20 trading days). Compare paper results to backtest expectations.

Things to watch:
- Are fills happening when the strategy expects them? Paper fills are
  simulated, but they give you a sense of order mechanics.
- Are the guards firing at the right times? Check Discord messages against
  your own manual inspection.
- Is the bot stable over restarts? It should reconcile open positions cleanly.
- Is Discord noise acceptable? Tune `max_per_minute` and guard rejection
  batching if needed.

Only move to Phase 3 after at least 30 days of clean paper operation with
no bugs or unexpected behavior.

### Phase 3 — Live trading, tiny size

When you are confident in the paper results and the bot's stability:

1. Fund your Alpaca live account with a small amount you are comfortable
   losing entirely (we suggest starting with $1,000–$2,000).
2. Get live API keys from Alpaca's **Live Trading** environment (separate
   keys from paper).
3. Edit `.env`:

```
APCA_API_KEY_ID_LIVE=your_live_key_id
APCA_API_SECRET_KEY_LIVE=your_live_secret
MODE=live
I_UNDERSTAND_REAL_MONEY=yes
```

4. Run `make live`.

The bot will refuse to start in live mode unless `I_UNDERSTAND_REAL_MONEY` is set
to `yes` (case-insensitive). This is intentional.

Monitor closely for the first two weeks. Check fills, slippage, and Discord
alerts daily.

### Phase 4 — Scale (optional, later)

After at least 60 live trading days with consistent behavior, you may consider
increasing position size or expanding the universe. Before doing so:

- Conduct walk-forward validation: re-run the backtest on out-of-sample data
  that was not used during parameter selection.
- Do not change multiple parameters at once.
- Keep the daily loss limit in place regardless of account size.

---

## Live trading safety checklist

Before your first live run, verify:

- [ ] `.env` is in `.gitignore` (check: `git check-ignore -v .env` should
  return a match)
- [ ] `make test` passes 100%
- [ ] You ran `make paper` for at least 30 days without errors
- [ ] You can afford to lose the entire account balance
- [ ] You have a Discord webhook configured so you receive all alerts
- [ ] You have read and understood the risk disclaimer at the top of this
  file

---

## Project structure

```
first-profit-scalping-trading-bot/
├── config.yaml              # all strategy parameters — edit here, not in code
├── .env                     # secrets (gitignored, never committed)
├── .env.example             # template for .env
├── Makefile                 # install / test / backtest / paper / live
├── pyproject.toml           # dependencies and build config
├── src/
│   ├── config.py            # pydantic Config model, validated at startup
│   ├── main.py              # entry point, dispatches by MODE
│   ├── strategy/
│   │   └── indicators.py    # RSI, EMA, volume spike (wraps ta library)
│   ├── risk/
│   │   └── guards.py        # pure guard functions, all return (bool, reason)
│   ├── execution/
│   │   └── order_manager.py # bracket order construction, idempotent IDs
│   ├── backtest/
│   │   └── runner.py        # bar-by-bar simulator, no look-ahead
│   ├── data/
│   │   └── historical.py    # Alpaca historical bars with Parquet cache
│   ├── live/
│   │   └── runner.py        # websocket loop, position reconciliation
│   └── logging/
│       └── alerts.py        # Discord alerts with rate limiting
└── tests/
    ├── test_indicators.py
    ├── test_config.py
    ├── test_risk_guards.py
    ├── test_order_manager.py
    ├── test_backtest.py
    └── test_alerts.py
```

---

## Frequently asked questions

**Why does the bot use paper mode by default?**

Because losing real money on a bug is irreversible. Paper trading lets you
validate the full system — including fills, reconciliation, and Discord alerts
— before any real capital is at risk.

**Can I change the symbol universe?**

Yes — edit `universe.symbols` in `config.yaml`. Stick to liquid, large-cap
US equities. Illiquid stocks have wide spreads that eat into the small
take-profit targets. (`entry.max_spread_pct` exists in the config for a
future spread filter but is not enforced yet.)

**The backtest shows a great Sharpe ratio. Should I trust it?**

Be skeptical. Backtests do not account for: liquidity constraints at scale,
regime changes, live slippage vs. simulated slippage, and the psychological
difficulty of holding through drawdowns. A good backtest is a necessary but
not sufficient condition for a good live strategy.

**What happens if the bot crashes mid-trade?**

On an unhandled exception, the bot sends a Discord alert and calls Alpaca's
close-all-positions endpoint before exiting. On restart, the reconciliation
step reloads any positions that are still open on Alpaca, so you will not
enter duplicate positions.

**Can I run multiple instances?**

No. Running two instances against the same Alpaca account will cause them to
fight over position state. Use one instance per account.

---

## Acknowledgements

Built as an educational project. Strategy logic is intentionally simple —
the goal is to learn the full pipeline from backtest to live, not to discover
alpha.

## License

[MIT](LICENSE)
