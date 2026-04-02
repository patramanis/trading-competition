from __future__ import annotations

from collections import defaultdict
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
import time
from typing import Any, TypedDict

import feedparser
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from config.settings import ALL_TICKERS, RSS_FETCH_MIN_INTERVAL_SECONDS, RSS_MAX_REQUESTS_PER_HOUR

KEYWORD_TO_TICKER: dict[str, str | list[str]] = {
    "bitcoin": "BTCUSD",
    "btc": "BTCUSD",
    "crypto": "BTCUSD",
    "cryptocurrency": "BTCUSD",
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
}

RISK_OFF_INVERT = {"SPY", "QQQ", "EWG", "EWJ", "BTCUSD"}
RISK_KEYWORDS = {"geopolitical", "risk off", "safe haven", "recession", "trade war", "tariff"}

RSS_FEEDS = [
    "https://www.forexlive.com/feed/news",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=SPY,QQQ,GLD&region=US&lang=en-US",
    "https://www.investing.com/rss/news.rss",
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

    def _throttle_feed_fetches(self) -> None:
        now = time.monotonic()
        while self._feed_request_window and now - self._feed_request_window[0] > 3600:
            self._feed_request_window.popleft()

        if len(self._feed_request_window) >= RSS_MAX_REQUESTS_PER_HOUR:
            sleep_for = (3600 - (now - self._feed_request_window[0])) + 5.0
            logger.warning("RSS request budget reached. Cooling down for {:.1f}s", sleep_for)
            time.sleep(max(sleep_for, 0.0))
            now = time.monotonic()
            while self._feed_request_window and now - self._feed_request_window[0] > 3600:
                self._feed_request_window.popleft()

        elapsed = now - self._last_feed_fetch_at
        if elapsed < RSS_FETCH_MIN_INTERVAL_SECONDS:
            time.sleep(RSS_FETCH_MIN_INTERVAL_SECONDS - elapsed)

        request_at = time.monotonic()
        self._last_feed_fetch_at = request_at
        self._feed_request_window.append(request_at)

    def fetch_headlines(self) -> list[HeadlineRecord]:
        now = self._utc_now()
        if self.last_fetch_time is not None and now - self.last_fetch_time < timedelta(minutes=10):
            return list(self._cached_headlines)

        fresh_headlines: list[HeadlineRecord] = []
        cutoff = now - timedelta(hours=2)

        for index, feed_url in enumerate(RSS_FEEDS, start=1):
            fetched_for_source = 0
            try:
                self._throttle_feed_fetches()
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
                time.sleep(2)

        self.last_fetch_time = now
        self._cached_headlines = fresh_headlines
        return list(fresh_headlines)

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

    def get_sentiment_scores(self) -> dict[str, float]:
        if self.sentiment_pipeline is None:
            logger.error("FinBERT pipeline unavailable. Returning neutral sentiment for all tickers.")
            return self._all_zero_scores()

        headlines = self.fetch_headlines()
        if not headlines:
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
            logger.info("Sentiment for {}: {:.3f} ({} headlines)", ticker, scores[ticker], headline_count[ticker])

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


if __name__ == "__main__":
    analyzer = SentimentAnalyzer()

    print("Current RSS-based sentiment:")
    scores = analyzer.get_sentiment_scores()
    for ticker, score in scores.items():
        print(f"{ticker}: {score:.3f}")

    print("\nHardcoded headline tests:")
    test_headlines = [
        "Fed raises interest rates by 50 basis points",
        "Gold surges to record high amid geopolitical tensions",
        "S&P 500 crashes 5% on recession fears",
    ]

    for headline in test_headlines:
        analysis = analyzer.analyze_headline(headline)
        tickers = analyzer.map_headline_to_tickers(headline)
        risk_keywords = analyzer._headline_risk_keywords(headline)
        adjusted_scores: dict[str, float] = {}
        for ticker in tickers:
            adjusted_scores[ticker] = analyzer._adjust_sentiment_for_ticker(
                headline,
                ticker,
                analysis["sentiment"],
                analysis["confidence"],
                risk_keywords,
            )

        print(f"Headline: {headline}")
        print(f"  FinBERT: sentiment={analysis['sentiment']:.3f}, confidence={analysis['confidence']:.3f}")
        print(f"  Tickers: {tickers}")
        print(f"  Adjusted: {adjusted_scores}")