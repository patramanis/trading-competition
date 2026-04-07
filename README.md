# UTT Bot

Autonomous trading bot for the **University Trading Tournament 2026** — a 30-day simulated competition on [finance-virtual.com](https://finance-virtual.com) with $10,000 starting capital.

The bot runs a modular signal pipeline (Technical Analysis + Sentiment + GARCH Volatility), makes position-sizing decisions through risk management, and executes trades via browser automation on the competition platform.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                     main.py (TradingBot)                 │
│            APScheduler: 1-min cycle, 1-hr health         │
├──────────┬───────────┬────────────┬──────────────────────┤
│ signals/ │   risk/   │ execution/ │     monitoring/      │
│          │           │            │                      │
│ TA       │ Manager   │ Playwright │ Watchdog             │
│ Sentiment│ GARCH     │ Broker     │ Live Supervisor      │
│ Ensemble │           │            │ Dashboard            │
├──────────┴───────────┴────────────┴──────────────────────┤
│  config/          data/          optimization/           │
│  Settings         Fetcher        Optuna Backtester       │
│  Params JSON      Storage        OOF Validation          │
└──────────────────────────────────────────────────────────┘
```

### Module Responsibilities

| Module | Purpose |
|---|---|
| `config/` | Competition constants, ticker metadata (25 tickers), price scale divisors, strategy profiles |
| `data/` | Historical & live market data via yfinance, parquet storage, rate-limited fetching |
| `signals/` | Technical analysis (7 indicators), FinBERT sentiment (8 RSS feeds), ensemble combiner |
| `risk/` | Position sizing, GARCH volatility, stop-loss/take-profit, daily limits, scoring, encrypted state |
| `execution/` | Playwright browser automation for buy/sell on finance-virtual.com |
| `optimization/` | Optuna hyperparameter search, walk-forward backtesting, OOF validation |
| `monitoring/` | Health checks, watchdog pause logic, live supervisor with auto-restart |
| `main.py` | Orchestrates the full trading cycle, scheduler, circuit breaker, state reconciliation |

---

## Ticker Universe (25 Instruments)

| Category | Tickers | Market Hours | Profile |
|---|---|---|---|
| Crypto | BTCUSD, SOL | 24/7 | momentum |
| Forex | EURUSD, GBPUSD, USD, USDJPY | 24/7 | mean_reversion |
| Commodities | GOLD, SILVER, OIL | ~24h | safe_haven / momentum |
| Equity ETFs | SPY, QQQ, EWG, EWJ | US Market | broad_market |
| Stocks | AMD, NVDA, PLTR, TSLA | US Market | tech_stock |
| Leveraged Bull | TQQQ, UPRO, UCO | US Market | leveraged_bull |
| Leveraged Bear | SQQQ, SPXU, SCO | US Market | leveraged_bear |
| Volatility | VIXY, SVXY | US Market | vol_product / vol_product_inverse |

**Price Scaling**: The platform uses multiplied prices for some assets (BTCUSD ×100, SPY ×10, QQQ ×10). The bot fetches real market prices from yfinance and converts them using `PRICE_SCALE_DIVISORS` for correct execution.

**USDJPY**: yfinance provides `JPY=X` (yen per dollar). The bot inverts this to match the platform's USDJPY convention.

**USD**: Mapped to `UUP` (dollar bull ETF) instead of `DX-Y.NYB` (Dollar Index) to match platform pricing (~$28 vs ~$100).

---

## Trading Strategy

### How It Works (Every 1 Minute)

The bot evaluates all 25 tickers each cycle through this pipeline:

```
Live Prices → Technical Analysis → Sentiment Analysis → Ensemble Combiner
    │                                                          │
    │         Volatility Regime (GARCH) ───────────────────────┤
    │                                                          │
    │                                          ┌───────────────▼──────────────┐
    │                                          │     Entry Decision Pipeline  │
    │                                          │  1. Portfolio gate (limits)  │
    │                                          │  2. Min confidence check     │
    │                                          │  3. Buy threshold check      │
    │                                          │  4. Correlation constraints  │
    │                                          │  5. Market hours filter      │
    │                                          │  6. Position sizing (GARCH)  │
    │                                          │  7. Share minimum (≥ 1)      │
    │                                          └──────────────┬──────────────┘
    │                                                         │
    ▼                                                         ▼
Exit Checks ────────────────────────────────────────────► Execute via Browser
  • Stop-Loss / Take-Profit (price)
  • Signal Reversal (< -0.35)
  • Max Holding Hours (10-48h)
  • Daily P&L Limits
```

The bot is **long-only** — the platform does not support short selling. Bearish signals are handled through inverse ETFs (SQQQ, SPXU, SCO).

---

### Signal Generation

#### Technical Analysis (28.2% weight)

Seven indicators computed on intraday (1h) data using `pandas-ta`:

| Indicator | Parameters | Role |
|---|---|---|
| RSI | 14-period | Overbought/oversold detection |
| MACD | 12/26/9 | Trend direction & momentum |
| Bollinger Bands | 20-period, 2σ | Mean reversion zones |
| EMA Crossover | 9/21-period | Momentum confirmation |
| ADX | 14-period | Trend strength multiplier |
| Stochastic | 14/3/3 (%K/%D) | Short-term reversal signals |
| Volume Ratio | 20-day rolling | Confirmation multiplier (0.7–1.3×) |

Each indicator produces a signal in [-1, +1]. They are combined using **profile-specific weights**:

- **Momentum** (crypto, OIL): MACD 30%, EMA 25%, RSI 15%, BB 15%, Stoch 15%
- **Mean Reversion** (forex): RSI 30%, BB 30%, Stoch 20%, MACD 10%, EMA 10%
- **Tech Stock** (AMD, NVDA, PLTR, TSLA): EMA 30%, MACD 25%, Stoch 20%, RSI 15%, BB 10%
- **Leveraged**: MACD 30%, EMA 30%, RSI 15%, Stoch 15%, BB 10%

ADX acts as a confidence multiplier: <20 → 0.3×, 20–40 → 0.7×, >40 → 1.0×.

#### Sentiment Analysis (71.8% weight)

Uses **FinBERT** (`ProsusAI/finbert`) to classify financial news headlines into positive/negative/neutral with confidence scores.

**Data Sources** (8 RSS feeds refreshed every 30 min):
- ForexLive, Yahoo Finance (SPY/QQQ/GLD + NVDA/TSLA/AMD/PLTR/BTC/SOL)
- Investing.com, CNBC, BBC Business, MarketWatch, Cointelegraph

**Headline → Ticker Matching**: 80+ keyword rules map each headline to relevant tickers. Examples:
- "bitcoin" → BTCUSD
- "Fed" → USD, SPY, QQQ, GOLD, BTCUSD
- "tariff" → SPY, QQQ, EWG, EWJ

**Special Adjustments**:
- **Risk-off keywords** ("recession", "trade war", "geopolitical"): Invert sentiment for risk assets (SPY, QQQ, BTCUSD)
- **Hawkish/Dovish policy** ("rate hike" vs "rate cut"): Adjust USD, equities, gold accordingly
- **Leveraged/Inverse ETFs**: Derive sentiment from base asset (e.g., SQQQ = −QQQ × leverage)
- **Staleness decay**: Headlines older than 6 hours gradually lose weight (0.5^hours)

#### Ensemble Combiner

Combines TA and Sentiment into a single signal per ticker:

$$\text{Signal} = \frac{0.282 \times \text{TA} + 0.718 \times \text{Sentiment}}{0.282 + 0.718}$$

**Volatility Regime Filtering** (GARCH-based):

| Regime | Percentile | Signal Multiplier |
|---|---|---|
| Low Vol | < 30th | 1.169× (boost) |
| Normal Vol | 30–70th | 0.901× |
| High Vol | 70–90th | 0.941× (floor 0.4) |
| Extreme Vol | > 90th | 0.918× (floor 0.45) |

In high/extreme vol with strong signals (|signal| > 0.25), the bot applies an opportunity boost toward 1.0 rather than dampening.

**Pair Confirmation**: Correlated/inverse pairs confirm each other. Each confirmation adds a 25% boost (e.g., if SQQQ is bearish and QQQ is bullish, both get confirmed).

---

### Entry Decision Pipeline

Tickers are ranked by signal strength and evaluated in order:

1. **Portfolio Gate** — Max 12 simultaneous open trades; daily loss/profit limits not hit
2. **Min Confidence** — |signal| ≥ 0.072
3. **Buy Threshold** — |signal| ≥ profile-specific threshold (after inactivity reduction)
4. **Direction** — Signal must be positive (long-only)
5. **Correlation Check** — Max 5 positions in the same asset class; no base + leveraged bull conflicts (inverse/bear ETFs are allowed as hedge proxies)
6. **Market Hours** — Ticker's market must be open
7. **Position Sizing** — Capital × max_position_pct (40.25%), constrained by GARCH volatility
8. **Share Minimum** — Must buy ≥ 1 whole share

**Profile-Specific Buy Thresholds** (optimized):

| Profile | Threshold | Max Holding |
|---|---|---|
| Momentum (crypto, OIL) | 0.204 | 48h |
| Mean Reversion (forex) | 0.202 | 24h |
| Safe Haven (GOLD, SILVER) | 0.261 | 48h |
| Broad Market (SPY, QQQ, EWG, EWJ) | 0.203 | 36h |
| Tech Stock (AMD, NVDA, PLTR, TSLA) | 0.236 | 24h |
| Leveraged Bull (TQQQ, UPRO, UCO) | 0.132 | 12h |
| Leveraged Bear (SQQQ, SPXU, SCO) | 0.258 | 12h |
| Vol Product (VIXY) | 0.182 | 10h |
| Vol Product Inverse (SVXY) | 0.279 | 16h |

**Inactivity Boost**: After 1.4 hours without any new trade, thresholds progressively reduce (up to 67.6% reduction) to encourage activity, essential for reaching the 10 active-day minimum.

---

### Exit Logic (4 Independent Mechanisms)

| Mechanism | Trigger | Scope |
|---|---|---|
| **Stop-Loss / Take-Profit** | Price hits SL/TP levels (per-trade: −$100 / +$150) | Per position |
| **Signal Reversal** | Combined signal drops below −0.35 for a long position | Per position |
| **Max Holding Hours** | Position held beyond profile timeout (10–48 hours) | Per position |
| **Daily P&L Limits** | Daily loss ≥ $289.38 or profit ≥ $996.90 | Portfolio-wide (blocks new entries only) |

Exit checks run **every cycle** (1 min). Stop-loss/take-profit checks are evaluated first, then signal-based and time-based exits.

---

## Risk Management

### Position Sizing (GARCH)

The bot uses a **GARCH(1,1)** model with Student-t distribution to forecast next-day volatility for each ticker.

- Model is re-fit every 6 hours on 252 days of daily returns
- Volatility percentile determines the regime (low/normal/high/extreme)
- Position size = min(capital × 40.25%, GARCH-adjusted allocation, remaining allocatable capital)
- Fallback to 20-day rolling historical volatility if GARCH fitting fails

### Portfolio Limits

| Parameter | Value |
|---|---|
| Max open trades | 12 |
| Max position % of capital | 40.25% |
| Daily stop loss | −$289.38 |
| Daily take profit | +$996.90 |
| Per-trade stop loss | −$100 |
| Per-trade take profit | +$150 |
| Max correlated positions per class | 5 |

### Competition Scoring

Points are calculated from daily P&L using a **piecewise asymmetric** formula. Losses are penalized much more heavily than gains are rewarded:

| Daily P&L | Points |
|---|---|
| −$1,000 | −8,310 |
| −$600 | −1,100 |
| −$100 to +$100 | 0 |
| +$200 | +500 |
| +$500 | +1,390 |
| +$1,000 | +1,864 |
| +$2,000 | +1,993 (ceiling) |

A day counts as **active** if |P&L| ≥ $100. The competition requires at least **10 active days** in 30 days.

### State Persistence

All state is saved to `state/bot_state.json` encrypted with **Fernet (AES-128-CBC)**:
- Capital, daily/total P&L, points, active days
- Open positions with entry prices and SL/TP levels
- Share inventory (per-ticker share count + average entry price)
- Trade history and daily summaries

The encryption key is stored in `BOT_STATE_ENCRYPTION_KEY` env var or `state/.state.key`.

---

## Execution Layer

The bot trades on the competition platform via **Playwright** (headless Chromium) browser automation:

1. Navigate to the asset's live page
2. Click Buy/Sell → modal dialog opens
3. Type share quantity (with human-realistic 120ms/char delay)
4. Review order (1.5–2.5s pause)
5. Submit order
6. **Verify**: Re-fetch position info, confirm share count changed by exact amount

**Rate Limits**: Min 3 seconds between broker actions, max 60 actions per 15 minutes.

Every execution is logged to `state/execution_log.jsonl`. Screenshots are saved on both success and failure to `screenshots/`.

---

## Optimization

### Optuna Hyperparameter Search

Parameters are optimized using Optuna with walk-forward backtesting:

**Training Windows**: 2022 (full year), 2020-02 to 2020-06 (COVID), 2018-10 to 2019-06

**Validation**: 2026-01 to 2026-03 (pre-competition quarter)

**Search Space** (key parameters):
- TA/Sentiment weights, min confidence, vol regime multipliers
- Per-profile threshold scales (0.40–1.15×) and size scales (0.70–3.0×)
- Risk limits: daily SL (−$150 to −$600), daily TP ($300–$1,500), max position % (8–40%)
- Inactivity params: start hours (1–6h), reduction rate, max reduction (25–80%)

**Objective**: Maximize deployment score = total points − active day penalty − catastrophic day penalty − drawdown penalty + win rate bonus.

**Sentiment Proxy**: During backtesting, live FinBERT is replaced with a momentum-based proxy: `tanh(momentum × 8) × 0.55 + contrarian + uncertainty` — much faster to evaluate across thousands of trials.

Current deployed parameters are stored in `config/optimized_params.json`.

---

## Monitoring & Health

### Watchdog

Health checks run every hour and verify:
- Broker login status (Playwright session alive)
- Data feed (SPY live price reachable)
- Sentiment model (FinBERT inference test)
- Capital levels (warning < $5,000, critical < $3,000 → pause)
- Active day pace (on track for 10/30)

After 5 consecutive errors the bot pauses and re-checks. Auto-resume if health clears.

### Circuit Breaker

External failures (yfinance, RSS, broker) trigger a circuit breaker:
- **Closed** → 3 failures within 15 min → **Open** (30-min cooldown, skip all external calls)
- After cooldown → **Half-Open** (probe single request) → success → **Closed**

### Live Supervisor

`monitoring/live_supervisor.py` wraps the bot process with:
- Automatic restart on unexpected exit (bounded backoff)
- Pre-launch deployment gates (dependency verification)
- Process health monitoring

---

## Setup

Requires **Python 3.12 or 3.13**. (`pandas-ta` does not install on 3.14.)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.fetcher   # download historical data
```

Create a `.env` file with:

Run all commands from the `utt_bot/` directory.

---

## Live Operations

### Deployment Verification

```powershell
.\.venv\Scripts\python.exe monitoring\verify_deployment.py
```

### Controlled Live Test (single trade)

```powershell
.\.venv\Scripts\python.exe monitoring\controlled_live_test.py --ticker BTCUSD --round-trip
```

### Start Bot

```powershell
.\.venv\Scripts\python.exe main.py
```

### Supervised Mode (auto-restart)

```powershell
.\.venv\Scripts\python.exe monitoring\live_supervisor.py --headless
```

---

## Reports

The bot writes operational reports under `state/`:

| File | Description |
|---|---|
| `dashboard.md` | Quick operational dashboard |
| `performance_report.md` | Human-readable P&L and points report |
| `performance_snapshot.json` | Machine-readable performance data |
| `bot_status.json` | Latest health check results |
| `gemini_report.txt` | AI-generated narrative summary (Gemini) |
| `live_supervisor_status.json` | Supervisor state, restart info, startup gates |
| `execution_log.jsonl` | Every buy/sell execution with verification |

---

## Contingencies

- Startup deployment gate blocks launch if core dependencies or broker scraping fail.
- Startup reconciliation scans all 25 tickers on the platform for untracked positions and auto-recovers them.
- Portfolio mismatches pause the bot instead of trading with inconsistent holdings.
- Consecutive runtime errors trigger watchdog pause with bounded backoff.
- The live supervisor restarts the bot process on unexpected exit.
- Scheduler uses coalescing and misfire grace windows to handle transient blockers.
- Circuit breaker isolates external failures without crashing the trading loop.
- Encrypted state persistence survives crashes — the bot resumes from its last saved state.