from __future__ import annotations

from datetime import UTC, datetime, time
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE)

TICKER_MAP: dict[str, dict[str, str]] = {
    "BTCUSD": {
        "yfinance": "BTC-USD",
        "asset_class": "crypto",
    },
    "EURUSD": {
        "yfinance": "EURUSD=X",
        "asset_class": "forex",
    },
    "EWG": {
        "yfinance": "EWG",
        "asset_class": "equity_etf",
    },
    "EWJ": {
        "yfinance": "EWJ",
        "asset_class": "equity_etf",
    },
    "GBPUSD": {
        "yfinance": "GBPUSD=X",
        "asset_class": "forex",
    },
    "GOLD": {
        "yfinance": "GC=F",
        "asset_class": "commodity",
    },
    "OIL": {
        "yfinance": "CL=F",
        "asset_class": "commodity",
    },
    "QQQ": {
        "yfinance": "QQQ",
        "asset_class": "equity_etf",
    },
    "SILVER": {
        "yfinance": "SI=F",
        "asset_class": "commodity",
    },
    "SPY": {
        "yfinance": "SPY",
        "asset_class": "equity_etf",
    },
    "USD": {
        "yfinance": "DX-Y.NYB",
        "asset_class": "forex",
    },
    "USDJPY": {
        "yfinance": "JPY=X",
        "asset_class": "forex",
    },
}

PRICE_SCALE_DIVISORS: dict[str, float] = {
    "BTCUSD": 100.0,
    "SPY": 10.0,
    "QQQ": 10.0,
}

TRADING_TIMEZONE = ZoneInfo("Europe/Zagreb")
GREECE_TIMEZONE = ZoneInfo("Europe/Athens")
MARKET_OPEN_TIME = time(hour=2, minute=0)
MARKET_CLOSE_TIME = time(hour=23, minute=0)

ALL_TICKERS: tuple[str, ...] = tuple(TICKER_MAP.keys())
TOTAL_TICKERS = len(ALL_TICKERS)

INITIAL_CAPITAL = 10_000
COMPETITION_DAYS = 30
ACTIVE_DAY_THRESHOLD = 100
DAILY_STOP_LOSS = -350
DAILY_TAKE_PROFIT = 350
PER_TRADE_STOP_LOSS = -100
PER_TRADE_TAKE_PROFIT = 150
MAX_POSITION_PCT = 0.15
MIN_ACTIVE_DAYS = 10

# Live calibration multipliers (adjust without re-optimizing)
SENTIMENT_LIVE_MULTIPLIER = 0.6
TA_LIVE_MULTIPLIER = 1.0

LOG_ROTATION = os.getenv("BOT_LOG_ROTATION", "25 MB")
LOG_RETENTION = os.getenv("BOT_LOG_RETENTION", "14 days")
LOG_COMPRESSION = os.getenv("BOT_LOG_COMPRESSION", "zip")
MAX_LOCAL_LOG_BYTES = int(os.getenv("BOT_MAX_LOCAL_LOG_BYTES", str(2 * 1024 * 1024)))

STATE_ENCRYPTION_KEY = os.getenv("BOT_STATE_ENCRYPTION_KEY", "")
STATE_KEY_PATH = PROJECT_ROOT / "state" / ".state.key"

NOTIFICATION_COOLDOWN_SECONDS = int(os.getenv("BOT_NOTIFICATION_COOLDOWN_SECONDS", "900"))
NOTIFICATION_MAX_PER_HOUR = int(os.getenv("BOT_NOTIFICATION_MAX_PER_HOUR", "10"))

MARKET_DATA_MIN_INTERVAL_SECONDS = float(os.getenv("BOT_MARKET_DATA_MIN_INTERVAL_SECONDS", "8"))
MARKET_DATA_MAX_REQUESTS_PER_5M = int(os.getenv("BOT_MARKET_DATA_MAX_REQUESTS_PER_5M", "24"))
RSS_FETCH_MIN_INTERVAL_SECONDS = float(os.getenv("BOT_RSS_FETCH_MIN_INTERVAL_SECONDS", "12"))
RSS_MAX_REQUESTS_PER_HOUR = int(os.getenv("BOT_RSS_MAX_REQUESTS_PER_HOUR", "12"))
BROKER_MIN_ACTION_INTERVAL_SECONDS = float(os.getenv("BOT_BROKER_MIN_ACTION_INTERVAL_SECONDS", "45"))
BROKER_MAX_ACTIONS_PER_15M = int(os.getenv("BOT_BROKER_MAX_ACTIONS_PER_15M", "18"))
BROKER_BASE_URL = os.getenv("BOT_BROKER_BASE_URL", "").strip()
CIRCUIT_BREAKER_FAILURE_THRESHOLD = int(os.getenv("BOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3"))
CIRCUIT_BREAKER_WINDOW_SECONDS = int(os.getenv("BOT_CIRCUIT_BREAKER_WINDOW_SECONDS", "900"))
CIRCUIT_BREAKER_COOLDOWN_SECONDS = int(os.getenv("BOT_CIRCUIT_BREAKER_COOLDOWN_SECONDS", "1800"))

DATA_DIR = PROJECT_ROOT / "data"
HISTORICAL_DATA_DIR = DATA_DIR / "historical"

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
PLAYWRIGHT_USERNAME = os.getenv("PLAYWRIGHT_USERNAME", "")
PLAYWRIGHT_PASSWORD = os.getenv("PLAYWRIGHT_PASSWORD", "")


def get_yfinance_symbol(ticker: str) -> str:
    try:
        return TICKER_MAP[ticker]["yfinance"]
    except KeyError as exc:
        raise KeyError(f"Unknown competition ticker: {ticker}") from exc


def _coerce_reference_time(reference_time: datetime | None = None) -> datetime:
    if reference_time is None:
        return datetime.now(UTC)
    if reference_time.tzinfo is None:
        return reference_time.replace(tzinfo=UTC)
    return reference_time.astimezone(UTC)


def get_zagreb_time(reference_time: datetime | None = None) -> datetime:
    return _coerce_reference_time(reference_time).astimezone(TRADING_TIMEZONE)


def get_greece_time(reference_time: datetime | None = None) -> datetime:
    return _coerce_reference_time(reference_time).astimezone(GREECE_TIMEZONE)


def is_market_open(ticker: str, reference_time: datetime | None = None) -> bool:
    if ticker == "BTCUSD":
        return True

    zagreb_now = get_zagreb_time(reference_time)
    if zagreb_now.weekday() >= 5:
        return False

    current_time = zagreb_now.timetz().replace(tzinfo=None)
    return MARKET_OPEN_TIME <= current_time < MARKET_CLOSE_TIME


def get_tradeable_tickers(reference_time: datetime | None = None) -> tuple[str, ...]:
    return tuple(ticker for ticker in ALL_TICKERS if is_market_open(ticker, reference_time))


def get_price_scale_divisor(ticker: str) -> float:
    return float(PRICE_SCALE_DIVISORS.get(ticker, 1.0))


def get_execution_price(ticker: str, market_price: float) -> float:
    divisor = get_price_scale_divisor(ticker)
    if divisor <= 0:
        raise ValueError(f"Invalid price scale divisor for {ticker}: {divisor}")
    return float(market_price) / divisor