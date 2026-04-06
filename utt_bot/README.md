# UTT Bot

Python trading bot scaffold for the University Trading Tournament 2026 simulated competition.

## Structure

- `config/`: Competition constants, environment loading, and ticker metadata.
- `data/`: Historical and live market data fetching plus parquet storage utilities.
- `signals/`: Technical, sentiment, and ensemble signal modules.
- `risk/`: Volatility estimation and trading risk controls.
- `execution/`: Execution adapter layer for browser automation.
- `optimization/`: Backtesting and parameter tuning utilities.
- `main.py`: Entry point for orchestrating the bot.

## Setup

Use Python 3.12 or 3.13 for this project. The `pandas-ta` dependency currently does not install cleanly on Python 3.14 in this environment.

Create a local `.env` file from `.env.example` and populate only your local secrets and broker endpoint there. Do not commit provider-specific URLs, browser profiles, state files, screenshots, or logs.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.fetcher
```

Run commands from the `utt_bot/` directory.

## Notes

- Historical data is saved under `data/historical/` as parquet files.
- `USDJPY` uses `JPY=X` from yfinance. That series is inverted relative to the competition symbol and is intentionally left unchanged for later signal handling.
- If a ticker returns empty data, the fetcher logs the failure and keeps the pipeline moving.
- The sentiment module uses `ProsusAI/finbert` from Hugging Face and downloads the model locally on first use.
- Live browser execution requires `BOT_BROKER_BASE_URL` in the local environment. The repository intentionally does not store the real provider URL.

## Live Operations

Recommended live flow from `utt_bot/`:

```powershell
.\.venv\Scripts\python.exe monitoring\verify_deployment.py
.\.venv\Scripts\python.exe monitoring\controlled_live_test.py --ticker BTCUSD
.\.venv\Scripts\python.exe monitoring\live_supervisor.py --headless
```

Use the controlled round-trip test only when you explicitly want to place a tiny real order for validation:

```powershell
.\.venv\Scripts\python.exe monitoring\controlled_live_test.py --ticker BTCUSD --round-trip
```

## Reports

The live bot writes the following operational reports under `state/`:

- `dashboard.md`: quick operational dashboard.
- `performance_report.md`: human-readable live performance report with points and P&L.
- `performance_snapshot.json`: machine-readable performance snapshot.
- `bot_status.json`: latest health status and checks.
- `gemini_report.txt`: narrative status summary.
- `live_supervisor_status.json`: current supervised-live launcher state, restart info, and startup gate status.

## Contingencies

- Startup deployment verification blocks live launch if core dependencies or broker scraping fail.
- Startup reconciliation clears stale internal state if the platform portfolio is empty.
- Portfolio mismatches pause the bot instead of letting it trade with inconsistent holdings.
- Consecutive runtime errors trigger watchdog pause logic and health re-checks.
- The live supervisor can restart the bot with bounded backoff if the process exits unexpectedly.
- Scheduler jobs use coalescing and misfire grace windows to reduce missed-cycle damage after transient blockers.