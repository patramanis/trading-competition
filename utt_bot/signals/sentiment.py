from __future__ import annotations

from collections import defaultdict
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
import time
from typing import Any, TypedDict
from urllib.parse import urlparse

import feedparser
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from config.settings import (
    ALL_TICKERS,
    RSS_FETCH_MIN_INTERVAL_SECONDS,
    RSS_HEADLINE_CACHE_MINUTES,
    RSS_INTER_FEED_DELAY_SECONDS,
    RSS_MAX_REQUESTS_PER_HOUR,
    RSS_SCORE_CACHE_MINUTES,
    RSS_STALE_SCORE_MAX_HOURS,
    TICKER_MAP,
)

KEYWORD_TO_TICKER: dict[str, str | list[str]] = {
    "bitcoin": "BTCUSD",
    "btc": "BTCUSD",
    "crypto": "BTCUSD",
    "cryptocurrency": "BTCUSD",
    "solana": "SOL",
    "sol": "SOL",
    "euro": "EURUSD",
    "eur/usd": "EURUSD",
    "eurusd": "EURUSD",
    "ecb": "EURUSD",
    "european central bank": "EURUSD",
    "eurozone": "EURUSD",
    "lagarde": "EURUSD",
    "germany": "EWG",
    "german": "EWG",
    "dax": "EWG",
    "bundesbank": "EWG",
    "japan": "EWJ",
    "japanese": "EWJ",
    "nikkei": "EWJ",
    "boj": "EWJ",
    "bank of japan": "EWJ",
    "yen": "EWJ",
    "pound": "GBPUSD",
    "sterling": "GBPUSD",
    "gbp": "GBPUSD",
    "gbp/usd": "GBPUSD",
    "bank of england": "GBPUSD",
    "boe": "GBPUSD",
    "uk economy": "GBPUSD",
    "gold": "GOLD",
    "xau": "GOLD",
    "bullion": "GOLD",
    "precious metal": "GOLD",
    "oil": "OIL",
    "crude": "OIL",
    "brent": "OIL",
    "wti": "OIL",
    "opec": "OIL",
    "petroleum": "OIL",
    "nasdaq": "QQQ",
    "tech stocks": "QQQ",
    "qqq": "QQQ",
    "big tech": "QQQ",
    "nvidia": "NVDA",
    "nvda": "NVDA",
    "jensen huang": "NVDA",
    "gpu": "NVDA",
    "amd": "AMD",
    "lisa su": "AMD",
    "ryzen": "AMD",
    "radeon": "AMD",
    "tesla": "TSLA",
    "tsla": "TSLA",
    "elon musk": "TSLA",
    "elon": "TSLA",
    "palantir": "PLTR",
    "pltr": "PLTR",
    "karp": "PLTR",
    "silver": "SILVER",
    "xag": "SILVER",
    "s&p": "SPY",
    "s&p 500": "SPY",
    "spy": "SPY",
    "wall street": "SPY",
    "us stocks": "SPY",
    "us equities": "SPY",
    "dow": "SPY",
    "dollar index": "USD",
    "dxy": "USD",
    "greenback": "USD",
    "us dollar": "USD",
    "usd/jpy": "USDJPY",
    "usdjpy": "USDJPY",
    "dollar yen": "USDJPY",
    "fed": ["USD", "SPY", "QQQ", "GOLD"],
    "federal reserve": ["USD", "SPY", "QQQ", "GOLD"],
    "interest rate": ["USD", "SPY", "QQQ", "GOLD", "BTCUSD"],
    "inflation": ["USD", "SPY", "GOLD"],
    "tariff": ["SPY", "QQQ", "EWG", "EWJ", "EURUSD"],
    "trade war": ["SPY", "QQQ", "EWG", "EWJ"],
    "geopolitical": ["GOLD", "OIL", "USD"],
    "recession": ["SPY", "QQQ", "GOLD", "USD"],
    "risk off": ["GOLD", "USD", "SPY", "QQQ"],
    "safe haven": ["GOLD", "USD", "USDJPY"],
    "semiconductor": ["NVDA", "AMD"],
    "ai chips": ["NVDA", "AMD"],
    "artificial intelligence": ["NVDA", "AMD", "PLTR", "QQQ", "TQQQ"],
    "ev": ["TSLA"],
    "electric vehicle": ["TSLA"],
    "autonomous": ["TSLA"],
    "data analytics": ["PLTR"],
    "government contract": ["PLTR"],
    "earnings": ["NVDA", "AMD", "TSLA", "PLTR"],
    "volatility": ["VIXY", "SVXY"],
    "vix": ["VIXY", "SVXY"],
}

RISK_OFF_INVERT = {"SPY", "QQQ", "EWG", "EWJ", "BTCUSD"}
RISK_KEYWORDS = {"geopolitical", "risk off", "safe haven", "recession", "trade war", "tariff"}

RSS_FEEDS = [
    "https://www.forexlive.com/feed/news",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=SPY,QQQ,GLD&region=US&lang=en-US",
    "https://www.investing.com/rss/news.rss",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NVDA,TSLA,AMD,PLTR,BTC-USD,SOL-USD&region=US&lang=en-US",
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
    "https://feeds.marketwatch.com/marketwatch/topstories/",
    "https://cointelegraph.com/rss",
]

HAWKISH_TERMS = {"raise", "raises", "raised", "hike", "hikes", "higher", "increase", "tightening"}
DOVISH_TERMS = {"cut", "cuts", "lower", "lowers", "decrease", "decreases", "easing"}
HAWKISH_POSITIVE_TICKERS = {"USD"}
HAWKISH_NEGATIVE_TICKERS = {"SPY", "QQQ", "GOLD", "BTCUSD", "EWG", "EWJ"}


class HeadlineRecord(TypedDict):
    title: str
    published: datetime
    source: str


class HeadlineSentiment(TypedDict):
    headline: str
    sentiment: float
    confidence: float


class SentimentAnalyzer:
    def __init__(self) -> None:
        self.model_name = "ProsusAI/finbert"
        self._headline_cache: set[str] = set()
        self._cached_headlines: list[HeadlineRecord] = []
        self._cached_scores: dict[str, float] = {}
        self._cached_scores_time: datetime | None = None
        self.last_fetch_time: datetime | None = None
        self.sentiment_pipeline: Any | None = None
        self._last_feed_fetch_at = 0.0
        self._feed_request_window: deque[float] = deque()

        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=model,
                tokenizer=tokenizer,
            )
        except Exception as exc:
            logger.exception("Failed to load FinBERT model: {}", exc)
            self.sentiment_pipeline = None

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(UTC)

    @staticmethod
    def _parse_entry_time(entry: Any) -> datetime | None:
        for field_name in ("published_parsed", "updated_parsed", "created_parsed"):
            parsed_value = getattr(entry, field_name, None)
            if parsed_value is not None:
                return datetime(*parsed_value[:6], tzinfo=UTC)
        return None

    @staticmethod
    def _all_zero_scores() -> dict[str, float]:
        return {ticker: 0.0 for ticker in ALL_TICKERS}

    @staticmethod
    def _clamp_score(score: float) -> float:
        return max(-1.0, min(1.0, score))

    @staticmethod
    def _truncate_headline(headline: str) -> str:
        return headline[:400] if len(headline) > 400 else headline

    def _headline_cache_age_minutes(self, now: datetime | None = None) -> float | None:
        if self.last_fetch_time is None:
            return None
        reference = now or self._utc_now()
        return (reference - self.last_fetch_time).total_seconds() / 60.0

    def _score_cache_age_minutes(self, now: datetime | None = None) -> float | None:
        if self._cached_scores_time is None:
            return None
        reference = now or self._utc_now()
        return (reference - self._cached_scores_time).total_seconds() / 60.0

    def get_cache_status(self) -> dict[str, Any]:
        now = self._utc_now()
        return {
            "pipeline_loaded": self.sentiment_pipeline is not None,
            "headline_cache_age_minutes": self._headline_cache_age_minutes(now),
            "score_cache_age_minutes": self._score_cache_age_minutes(now),
            "cached_headline_count": len(self._cached_headlines),
            "cached_score_count": len(self._cached_scores),
            "feed_budget_used": len(self._feed_request_window),
            "feed_budget_max": RSS_MAX_REQUESTS_PER_HOUR,
        }

    def _request_budget_state(self) -> tuple[bool, float]:
        now = time.monotonic()
        while self._feed_request_window and now - self._feed_request_window[0] > 3600:
            self._feed_request_window.popleft()

        if len(self._feed_request_window) >= RSS_MAX_REQUESTS_PER_HOUR:
            sleep_for = (3600 - (now - self._feed_request_window[0])) + 5.0
            return False, max(sleep_for, 0.0)

        return True, 0.0

    def _throttle_feed_fetches(self, enforce_round_interval: bool = False) -> bool:
        can_request, cooldown_seconds = self._request_budget_state()
        if not can_request:
            logger.warning(
                "RSS request budget reached. Reusing cache instead of blocking for {:.1f}s",
                cooldown_seconds,
            )
            return False

        if enforce_round_interval:
            now = time.monotonic()
            elapsed = now - self._last_feed_fetch_at
            if elapsed < RSS_FETCH_MIN_INTERVAL_SECONDS:
                time.sleep(RSS_FETCH_MIN_INTERVAL_SECONDS - elapsed)
            self._last_feed_fetch_at = time.monotonic()

        request_at = time.monotonic()
        self._feed_request_window.append(request_at)
        return True

    def fetch_headlines(self) -> list[HeadlineRecord]:
        now = self._utc_now()
        if self.last_fetch_time is not None and now - self.last_fetch_time < timedelta(minutes=RSS_HEADLINE_CACHE_MINUTES):
            cache_age = self._headline_cache_age_minutes(now)
            logger.info(
                "Using cached RSS headlines (age={:.1f}m, count={})",
                cache_age or 0.0,
                len(self._cached_headlines),
            )
            return list(self._cached_headlines)

        fresh_headlines: list[HeadlineRecord] = []
        cutoff = now - timedelta(hours=6)

        # Rotate feed order so no source is systematically budget-starved
        rotation = getattr(self, "_feed_rotation_offset", 0)
        rotated_feeds = RSS_FEEDS[rotation:] + RSS_FEEDS[:rotation]
        self._feed_rotation_offset = (rotation + 1) % len(RSS_FEEDS)

        for index, feed_url in enumerate(rotated_feeds, start=1):
            fetched_for_source = 0
            try:
                if not self._throttle_feed_fetches(enforce_round_interval=index == 1):
                    continue

                parsed_url = urlparse(feed_url)
                logger.info(
                    "RSS REQUEST: feed {} -> {}{}",
                    index,
                    parsed_url.netloc,
                    parsed_url.path,
                )
                parsed_feed = feedparser.parse(
                    feed_url,
                    agent="Mozilla/5.0 (compatible; UTTBot/1.0; +https://localhost)",
                )
                for entry in parsed_feed.entries:
                    title = str(getattr(entry, "title", "")).strip()
                    if not title or title in self._headline_cache:
                        continue

                    published = self._parse_entry_time(entry)
                    if published is None or published < cutoff:
                        continue

                    headline: HeadlineRecord = {
                        "title": title,
                        "published": published,
                        "source": f"feed_{index}",
                    }
                    fresh_headlines.append(headline)
                    self._headline_cache.add(title)
                    fetched_for_source += 1

                logger.info("Fetched {} new headlines from feed {}", fetched_for_source, index)
            except Exception as exc:
                logger.error("Failed to fetch RSS feed {}: {}", index, exc.__class__.__name__)

            if index < len(RSS_FEEDS):
                time.sleep(RSS_INTER_FEED_DELAY_SECONDS)

        if fresh_headlines:
            self._cached_headlines = fresh_headlines
            self.last_fetch_time = now
            return list(fresh_headlines)

        if self._cached_headlines:
            self.last_fetch_time = now
            logger.info(
                "No new RSS headlines. Reusing cached set (count={}, age={:.1f}m)",
                len(self._cached_headlines),
                self._headline_cache_age_minutes(now) or 0.0,
            )
            return list(self._cached_headlines)

        self.last_fetch_time = now
        return []

    def analyze_headline(self, headline: str) -> HeadlineSentiment:
        truncated_headline = self._truncate_headline(headline)
        if self.sentiment_pipeline is None:
            return {
                "headline": truncated_headline,
                "sentiment": 0.0,
                "confidence": 0.0,
            }

        result = self.sentiment_pipeline(truncated_headline)[0]
        label = str(result["label"]).lower()
        confidence = float(result["score"])

        if label == "positive":
            sentiment = confidence
        elif label == "negative":
            sentiment = -confidence
        else:
            sentiment = 0.0

        return {
            "headline": truncated_headline,
            "sentiment": sentiment,
            "confidence": confidence,
        }

    def map_headline_to_tickers(self, headline: str) -> list[str]:
        headline_lower = headline.lower()
        matched_tickers: set[str] = set()

        for keyword, target in KEYWORD_TO_TICKER.items():
            if keyword not in headline_lower:
                continue

            if isinstance(target, str):
                matched_tickers.add(target)
            else:
                matched_tickers.update(target)

        return sorted(matched_tickers)

    def _headline_risk_keywords(self, headline: str) -> set[str]:
        headline_lower = headline.lower()
        return {keyword for keyword in RISK_KEYWORDS if keyword in headline_lower}

    @staticmethod
    def _baseline_magnitude(sentiment: float, confidence: float) -> float:
        if sentiment != 0.0:
            return abs(sentiment)
        return max(0.35, min(confidence * 0.5, 0.6))

    def _apply_risk_keyword_adjustment(
        self,
        ticker: str,
        sentiment: float,
        confidence: float,
        risk_keywords: set[str],
    ) -> float:
        if not risk_keywords:
            return sentiment

        magnitude = self._baseline_magnitude(sentiment, confidence)
        if ticker in RISK_OFF_INVERT:
            return -magnitude

        return magnitude

    def _apply_macro_policy_adjustment(
        self,
        headline: str,
        ticker: str,
        sentiment: float,
        confidence: float,
    ) -> float:
        headline_lower = headline.lower()
        if not any(keyword in headline_lower for keyword in ("fed", "federal reserve", "interest rate", "rates")):
            return sentiment

        hawkish = any(term in headline_lower for term in HAWKISH_TERMS)
        dovish = any(term in headline_lower for term in DOVISH_TERMS)
        if not hawkish and not dovish:
            return sentiment

        magnitude = self._baseline_magnitude(sentiment, confidence)
        direction = 1.0 if hawkish else -1.0

        if ticker in HAWKISH_POSITIVE_TICKERS:
            return magnitude * direction
        if ticker in HAWKISH_NEGATIVE_TICKERS:
            return -magnitude * direction
        return sentiment

    def _adjust_sentiment_for_ticker(
        self,
        headline: str,
        ticker: str,
        sentiment: float,
        confidence: float,
        risk_keywords: set[str],
    ) -> float:
        adjusted = self._apply_risk_keyword_adjustment(ticker, sentiment, confidence, risk_keywords)
        adjusted = self._apply_macro_policy_adjustment(headline, ticker, adjusted, confidence)
        return self._clamp_score(adjusted)

    def _derive_leveraged_sentiment(self, base_scores: dict[str, float]) -> dict[str, float]:
        """Derive sentiment for leveraged/inverse ETFs from their base tickers."""
        derived: dict[str, float] = {}
        for ticker, info in TICKER_MAP.items():
            base = info.get("base_ticker")
            if not isinstance(base, str) or base not in base_scores:
                continue

            # Inverse (bear) ETFs get negated sentiment from their base.
            # Use strategy_profile rather than leverage value.
            is_bear = info.get("strategy_profile") == "leveraged_bear"
            if is_bear:
                derived[ticker] = -base_scores[base]
            else:
                derived[ticker] = base_scores[base]

        return derived

    def get_sentiment_scores(self) -> dict[str, float]:
        now = self._utc_now()
        if self.sentiment_pipeline is None:
            logger.error("FinBERT pipeline unavailable. Returning neutral sentiment for all tickers.")
            return self._all_zero_scores()

        if self._cached_scores and self._cached_scores_time is not None:
            age = now - self._cached_scores_time
            if age < timedelta(minutes=RSS_SCORE_CACHE_MINUTES):
                logger.info(
                    "Using cached sentiment scores (age={:.1f}m, tickers={})",
                    age.total_seconds() / 60.0,
                    len(self._cached_scores),
                )
                return dict(self._cached_scores)

        headlines = self.fetch_headlines()
        if not headlines:
            if self._cached_scores and self._cached_scores_time is not None:
                hours_elapsed = (now - self._cached_scores_time).total_seconds() / 3600
                if hours_elapsed > RSS_STALE_SCORE_MAX_HOURS:
                    logger.warning(
                        "Cached sentiment is too old ({:.1f}h). Returning neutral scores.",
                        hours_elapsed,
                    )
                    return self._all_zero_scores()
                decay_factor = max(0.1, 0.5 ** hours_elapsed)
                decayed = {ticker: score * decay_factor for ticker, score in self._cached_scores.items()}
                for ticker in ALL_TICKERS:
                    decayed.setdefault(ticker, 0.0)
                logger.info("Using decayed sentiment (decay={:.2f}, age={:.1f}h)", decay_factor, hours_elapsed)
                return decayed

            logger.warning("No fresh headlines available. Returning neutral sentiment for all tickers.")
            return self._all_zero_scores()

        weighted_sentiment_sum: dict[str, float] = defaultdict(float)
        confidence_sum: dict[str, float] = defaultdict(float)
        headline_count: dict[str, int] = defaultdict(int)

        for item in headlines:
            analysis = self.analyze_headline(item["title"])
            tickers = self.map_headline_to_tickers(item["title"])
            if not tickers:
                continue

            risk_keywords = self._headline_risk_keywords(item["title"])
            for ticker in tickers:
                adjusted_sentiment = self._adjust_sentiment_for_ticker(
                    item["title"],
                    ticker,
                    analysis["sentiment"],
                    analysis["confidence"],
                    risk_keywords,
                )

                weighted_sentiment_sum[ticker] += adjusted_sentiment * analysis["confidence"]
                confidence_sum[ticker] += analysis["confidence"]
                headline_count[ticker] += 1

        scores = self._all_zero_scores()
        for ticker in ALL_TICKERS:
            if confidence_sum[ticker] > 0:
                scores[ticker] = self._clamp_score(weighted_sentiment_sum[ticker] / confidence_sum[ticker])

        derived = self._derive_leveraged_sentiment(scores)
        for ticker, score in derived.items():
            if ticker not in scores or scores[ticker] == 0.0:
                scores[ticker] = score

        for ticker in ALL_TICKERS:
            logger.info("Sentiment for {}: {:.3f} ({} headlines)", ticker, scores[ticker], headline_count[ticker])

        self._cached_scores = dict(scores)
        self._cached_scores_time = now

        return scores


def score_headlines(headlines: Iterable[str]) -> float:
    analyzer = SentimentAnalyzer()
    weighted_sum = 0.0
    confidence_sum = 0.0

    for headline in headlines:
        analysis = analyzer.analyze_headline(headline)
        weighted_sum += analysis["sentiment"] * analysis["confidence"]
        confidence_sum += analysis["confidence"]

    if confidence_sum == 0:
        return 0.0

    return max(-1.0, min(1.0, weighted_sum / confidence_sum))