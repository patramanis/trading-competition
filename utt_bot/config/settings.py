from __future__ import annotations

from datetime import UTC, datetime, time
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
import pytz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE)

TICKER_MAP: dict[str, dict[str, str | float]] = {
    # --- CRYPTO ---
    "BTCUSD": {
        "yfinance": "BTC-USD",
        "asset_class": "crypto",
        "strategy_profile": "momentum",
        "leverage": 1.0,
        "market_hours": "24/7",
        "platform_url": "https://finance-virtual.com/asset/BTCUSD/live",
    },
    "SOL": {
        "yfinance": "SOL-USD",
        "asset_class": "crypto",
        "strategy_profile": "momentum",
        "leverage": 1.0,
        "market_hours": "24/7",
        "platform_url": "https://finance-virtual.com/asset/SOL/live",
    },

    # --- FOREX ---
    "EURUSD": {
        "yfinance": "EURUSD=X",
        "asset_class": "forex",
        "strategy_profile": "mean_reversion",
        "leverage": 1.0,
        "market_hours": "forex",
        "platform_url": "https://finance-virtual.com/asset/EURUSD/live",
    },
    "GBPUSD": {
        "yfinance": "GBPUSD=X",
        "asset_class": "forex",
        "strategy_profile": "mean_reversion",
        "leverage": 1.0,
        "market_hours": "forex",
        "platform_url": "https://finance-virtual.com/asset/GBPUSD/live",
    },
    "USD": {
        "yfinance": "DX-Y.NYB",
        "asset_class": "forex",
        "strategy_profile": "mean_reversion",
        "leverage": 1.0,
        "market_hours": "forex",
        "platform_url": "https://finance-virtual.com/asset/USD/live",
    },
    "USDJPY": {
        "yfinance": "JPY=X",
        "asset_class": "forex",
        "strategy_profile": "mean_reversion",
        "leverage": 1.0,
        "market_hours": "forex",
        "platform_url": "https://finance-virtual.com/asset/USDJPY/live",
    },

    # --- COMMODITIES ---
    "GOLD": {
        "yfinance": "GC=F",
        "asset_class": "commodity",
        "strategy_profile": "safe_haven",
        "leverage": 1.0,
        "market_hours": "forex",
        "platform_url": "https://finance-virtual.com/asset/GOLD/live",
    },
    "SILVER": {
        "yfinance": "SI=F",
        "asset_class": "commodity",
        "strategy_profile": "safe_haven",
        "leverage": 1.0,
        "market_hours": "forex",
        "platform_url": "https://finance-virtual.com/asset/SILVER/live",
    },
    "OIL": {
        "yfinance": "CL=F",
        "asset_class": "commodity",
        "strategy_profile": "momentum",
        "leverage": 1.0,
        "market_hours": "forex",
        "platform_url": "https://finance-virtual.com/asset/OIL/live",
    },

    # --- EQUITY ETFs (unleveraged) ---
    "SPY": {
        "yfinance": "SPY",
        "asset_class": "equity_etf",
        "strategy_profile": "broad_market",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/SPY/live",
    },
    "QQQ": {
        "yfinance": "QQQ",
        "asset_class": "equity_etf",
        "strategy_profile": "broad_market",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/QQQ/live",
    },
    "EWG": {
        "yfinance": "EWG",
        "asset_class": "equity_etf",
        "strategy_profile": "broad_market",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/EWG/live",
    },
    "EWJ": {
        "yfinance": "EWJ",
        "asset_class": "equity_etf",
        "strategy_profile": "broad_market",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/EWJ/live",
    },

    # --- INDIVIDUAL STOCKS ---
    "AMD": {
        "yfinance": "AMD",
        "asset_class": "individual_stock",
        "strategy_profile": "tech_stock",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/AMD/live",
    },
    "NVDA": {
        "yfinance": "NVDA",
        "asset_class": "individual_stock",
        "strategy_profile": "tech_stock",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/NVDA/live",
    },
    "PLTR": {
        "yfinance": "PLTR",
        "asset_class": "individual_stock",
        "strategy_profile": "tech_stock",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/PLTR/live",
    },
    "TSLA": {
        "yfinance": "TSLA",
        "asset_class": "individual_stock",
        "strategy_profile": "tech_stock",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/TSLA/live",
    },

    # --- LEVERAGED BULL ETFs ---
    "TQQQ": {
        "yfinance": "TQQQ",
        "asset_class": "leveraged_etf",
        "strategy_profile": "leveraged_bull",
        "leverage": 3.0,
        "base_ticker": "QQQ",
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/TQQQ/live",
    },
    "UPRO": {
        "yfinance": "UPRO",
        "asset_class": "leveraged_etf",
        "strategy_profile": "leveraged_bull",
        "leverage": 3.0,
        "base_ticker": "SPY",
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/UPRO/live",
    },
    "UCO": {
        "yfinance": "UCO",
        "asset_class": "leveraged_etf",
        "strategy_profile": "leveraged_bull",
        "leverage": 2.0,
        "base_ticker": "OIL",
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/UCO/live",
    },

    # --- LEVERAGED BEAR / INVERSE ETFs ---
    "SQQQ": {
        "yfinance": "SQQQ",
        "asset_class": "inverse_etf",
        "strategy_profile": "leveraged_bear",
        "leverage": -3.0,
        "base_ticker": "QQQ",
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/SQQQ/live",
    },
    "SPXU": {
        "yfinance": "SPXU",
        "asset_class": "inverse_etf",
        "strategy_profile": "leveraged_bear",
        "leverage": -3.0,
        "base_ticker": "SPY",
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/SPXU/live",
    },
    "SCO": {
        "yfinance": "SCO",
        "asset_class": "inverse_etf",
        "strategy_profile": "leveraged_bear",
        "leverage": -2.0,
        "base_ticker": "OIL",
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/SCO/live",
    },

    # --- VOLATILITY PRODUCTS ---
    "VIXY": {
        "yfinance": "VIXY",
        "asset_class": "volatility",
        "strategy_profile": "vol_product",
        "leverage": 1.0,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/VIXY/live",
    },
    "SVXY": {
        "yfinance": "SVXY",
        "asset_class": "volatility",
        "strategy_profile": "vol_product_inverse",
        "leverage": -0.5,
        "market_hours": "us_market",
        "platform_url": "https://finance-virtual.com/asset/SVXY/live",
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

STRATEGY_PROFILES: dict[str, dict[str, object]] = {
    "momentum": {
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "ta_weights": {"rsi": 0.15, "macd": 0.30, "bb": 0.15, "ema": 0.25, "stoch": 0.15},
        "signal_threshold_buy": 0.25,
        "max_position_pct": 0.08,
        "stop_loss_pct": -0.05,
        "take_profit_pct": 0.08,
        "max_holding_hours": 48,
    },
    "mean_reversion": {
        "rsi_oversold": 25,
        "rsi_overbought": 75,
        "ta_weights": {"rsi": 0.30, "macd": 0.10, "bb": 0.30, "ema": 0.10, "stoch": 0.20},
        "signal_threshold_buy": 0.35,
        "max_position_pct": 0.10,
        "stop_loss_pct": -0.02,
        "take_profit_pct": 0.03,
        "max_holding_hours": 24,
    },
    "safe_haven": {
        "rsi_oversold": 30,
        "rsi_overbought": 75,
        "ta_weights": {"rsi": 0.20, "macd": 0.20, "bb": 0.20, "ema": 0.20, "stoch": 0.20},
        "signal_threshold_buy": 0.30,
        "max_position_pct": 0.10,
        "stop_loss_pct": -0.03,
        "take_profit_pct": 0.05,
        "max_holding_hours": 48,
    },
    "broad_market": {
        "rsi_oversold": 28,
        "rsi_overbought": 72,
        "ta_weights": {"rsi": 0.20, "macd": 0.25, "bb": 0.15, "ema": 0.25, "stoch": 0.15},
        "signal_threshold_buy": 0.30,
        "max_position_pct": 0.10,
        "stop_loss_pct": -0.03,
        "take_profit_pct": 0.05,
        "max_holding_hours": 36,
    },
    "tech_stock": {
        "rsi_oversold": 25,
        "rsi_overbought": 75,
        "ta_weights": {"rsi": 0.15, "macd": 0.25, "bb": 0.10, "ema": 0.30, "stoch": 0.20},
        "signal_threshold_buy": 0.35,
        "max_position_pct": 0.06,
        "stop_loss_pct": -0.04,
        "take_profit_pct": 0.06,
        "max_holding_hours": 24,
    },
    "leveraged_bull": {
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "ta_weights": {"rsi": 0.15, "macd": 0.30, "bb": 0.10, "ema": 0.30, "stoch": 0.15},
        "signal_threshold_buy": 0.25,
        "max_position_pct": 0.07,
        "stop_loss_pct": -0.03,
        "take_profit_pct": 0.06,
        "max_holding_hours": 12,
    },
    "leveraged_bear": {
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "ta_weights": {"rsi": 0.15, "macd": 0.30, "bb": 0.10, "ema": 0.30, "stoch": 0.15},
        "signal_threshold_buy": 0.25,
        "max_position_pct": 0.07,
        "stop_loss_pct": -0.03,
        "take_profit_pct": 0.06,
        "max_holding_hours": 12,
    },
    "vol_product": {
        "rsi_oversold": 20,
        "rsi_overbought": 80,
        "ta_weights": {"rsi": 0.25, "macd": 0.15, "bb": 0.25, "ema": 0.15, "stoch": 0.20},
        "signal_threshold_buy": 0.30,
        "max_position_pct": 0.06,
        "stop_loss_pct": -0.04,
        "take_profit_pct": 0.07,
        "max_holding_hours": 10,
    },
    "vol_product_inverse": {
        "rsi_oversold": 25,
        "rsi_overbought": 75,
        "ta_weights": {"rsi": 0.20, "macd": 0.20, "bb": 0.20, "ema": 0.20, "stoch": 0.20},
        "signal_threshold_buy": 0.25,
        "max_position_pct": 0.07,
        "stop_loss_pct": -0.03,
        "take_profit_pct": 0.06,
        "max_holding_hours": 16,
    },
}

PAIR_RELATIONSHIPS: dict[str, dict[str, object]] = {
    "GOLD": {"correlated": ["SILVER"], "inverse": ["USD"]},
    "SILVER": {"correlated": ["GOLD"], "inverse": ["USD"]},
    "SPY": {"correlated": ["QQQ", "EWG"], "inverse": ["SPXU", "VIXY"]},
    "QQQ": {"correlated": ["SPY"], "inverse": ["SQQQ", "VIXY"]},
    "OIL": {"correlated": ["UCO"], "inverse": ["SCO"]},
    "TQQQ": {"base": "QQQ", "leverage": 3.0, "direction": "bull"},
    "SQQQ": {"base": "QQQ", "leverage": 3.0, "direction": "bear"},
    "UPRO": {"base": "SPY", "leverage": 3.0, "direction": "bull"},
    "SPXU": {"base": "SPY", "leverage": 3.0, "direction": "bear"},
    "UCO": {"base": "OIL", "leverage": 2.0, "direction": "bull"},
    "SCO": {"base": "OIL", "leverage": 2.0, "direction": "bear"},
    "VIXY": {"inverse": ["SPY", "QQQ"], "correlated": []},
    "SVXY": {"correlated": ["SPY", "QQQ"], "inverse": ["VIXY"]},
    "NVDA": {"correlated": ["AMD", "QQQ"], "inverse": []},
    "AMD": {"correlated": ["NVDA", "QQQ"], "inverse": []},
    "TSLA": {"correlated": [], "inverse": []},
    "PLTR": {"correlated": [], "inverse": []},
}

COMPETITION_START = "2026-04-01T00:00:00"
COMPETITION_END = "2026-05-01T06:00:00"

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
SENTIMENT_LIVE_MULTIPLIER = 0.85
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
RSS_MAX_REQUESTS_PER_HOUR = int(os.getenv("BOT_RSS_MAX_REQUESTS_PER_HOUR", "24"))
RSS_HEADLINE_CACHE_MINUTES = int(os.getenv("BOT_RSS_HEADLINE_CACHE_MINUTES", "30"))
RSS_SCORE_CACHE_MINUTES = int(os.getenv("BOT_RSS_SCORE_CACHE_MINUTES", "30"))
RSS_STALE_SCORE_MAX_HOURS = float(os.getenv("BOT_RSS_STALE_SCORE_MAX_HOURS", "6"))
RSS_INTER_FEED_DELAY_SECONDS = float(os.getenv("BOT_RSS_INTER_FEED_DELAY_SECONDS", "1"))
BROKER_MIN_ACTION_INTERVAL_SECONDS = float(os.getenv("BOT_BROKER_MIN_ACTION_INTERVAL_SECONDS", "45"))
BROKER_MAX_ACTIONS_PER_15M = int(os.getenv("BOT_BROKER_MAX_ACTIONS_PER_15M", "18"))
BROKER_BASE_URL = os.getenv("BOT_BROKER_BASE_URL", "").strip()
CIRCUIT_BREAKER_FAILURE_THRESHOLD = int(os.getenv("BOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3"))
CIRCUIT_BREAKER_WINDOW_SECONDS = int(os.getenv("BOT_CIRCUIT_BREAKER_WINDOW_SECONDS", "900"))
CIRCUIT_BREAKER_COOLDOWN_SECONDS = int(os.getenv("BOT_CIRCUIT_BREAKER_COOLDOWN_SECONDS", "1800"))
LIVE_VOL_SIGNAL_MULTIPLIER_HIGH_FLOOR = float(os.getenv("BOT_LIVE_VOL_SIGNAL_MULTIPLIER_HIGH_FLOOR", "0.75"))
LIVE_VOL_SIGNAL_MULTIPLIER_EXTREME_FLOOR = float(os.getenv("BOT_LIVE_VOL_SIGNAL_MULTIPLIER_EXTREME_FLOOR", "0.60"))
LIVE_VOL_SIGNAL_MULTIPLIER_UNKNOWN_FLOOR = float(os.getenv("BOT_LIVE_VOL_SIGNAL_MULTIPLIER_UNKNOWN_FLOOR", "0.70"))

DATA_DIR = PROJECT_ROOT / "data"
HISTORICAL_DATA_DIR = DATA_DIR / "historical"

EASTERN_TIMEZONE = pytz.timezone("US/Eastern")

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
PLAYWRIGHT_USERNAME = os.getenv("PLAYWRIGHT_USERNAME", "")
PLAYWRIGHT_PASSWORD = os.getenv("PLAYWRIGHT_PASSWORD", "")


def get_yfinance_symbol(ticker: str) -> str:
    try:
        return str(TICKER_MAP[ticker]["yfinance"])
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


def get_eastern_time(reference_time: datetime | None = None) -> datetime:
    if reference_time is None:
        return datetime.now(EASTERN_TIMEZONE)
    return _coerce_reference_time(reference_time).astimezone(EASTERN_TIMEZONE)


def is_market_open(ticker: str, reference_time: datetime | None = None) -> bool:
    info = TICKER_MAP.get(ticker, {})
    hours = str(info.get("market_hours", "us_market"))

    if hours == "24/7":
        return True

    if hours == "always":
        return True

    now_et = get_eastern_time(reference_time)
    weekday = now_et.weekday()
    minutes_since_midnight = now_et.hour * 60 + now_et.minute

    if hours == "forex":
        if weekday == 6:
            return minutes_since_midnight >= (17 * 60)
        if weekday == 5:
            return False
        if weekday == 4:
            return minutes_since_midnight < (17 * 60)
        return 0 <= weekday <= 3

    if hours == "us_market":
        if weekday >= 5:
            return False
        return (4 * 60) <= minutes_since_midnight <= (20 * 60)

    return True


def get_tradeable_tickers(reference_time: datetime | None = None) -> tuple[str, ...]:
    return tuple(ticker for ticker in ALL_TICKERS if is_market_open(ticker, reference_time))


def get_price_scale_divisor(ticker: str) -> float:
    return float(PRICE_SCALE_DIVISORS.get(ticker, 1.0))


def get_execution_price(ticker: str, market_price: float) -> float:
    divisor = get_price_scale_divisor(ticker)
    if divisor <= 0:
        raise ValueError(f"Invalid price scale divisor for {ticker}: {divisor}")
    return float(market_price) / divisor