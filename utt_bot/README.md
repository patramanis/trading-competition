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