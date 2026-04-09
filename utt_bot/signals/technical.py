from __future__ import annotations

from datetime import datetime
from typing import TypedDict

import pandas as pd
import pandas_ta as ta
from loguru import logger

from config.settings import HISTORICAL_DATA_DIR
from data.storage import load_historical


class TechnicalSignal(TypedDict):
    ticker: str
    signal: float
    rsi: float
    macd_hist: float
    adx: float
    atr: float
    timestamp: datetime


class TechnicalAnalyzer:
    def __init__(
        self,
        rsi_oversold: float = 25,
        rsi_overbought: float = 75,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.weights = weights or {
            "rsi": 0.20,
            "macd": 0.25,
            "bb": 0.20,
            "ema": 0.20,
            "stoch": 0.15,
            "adx": 0.15,
        }

    @staticmethod
    def _clamp_signal(value: float) -> float:
        return max(-1.0, min(1.0, value))

    @staticmethod
    def _last_timestamp(df: pd.DataFrame) -> datetime:
        timestamp = df.index[-1]
        if isinstance(timestamp, pd.Timestamp):
            return timestamp.to_pydatetime()
        if isinstance(timestamp, datetime):
            return timestamp
        return datetime.utcnow()

    @staticmethod
    def _nan_series(index: pd.Index) -> pd.Series:
        return pd.Series(index=index, dtype=float)

    @staticmethod
    def _extract_indicator_column(
        indicator_frame: pd.DataFrame | None,
        prefix: str,
        index: pd.Index,
    ) -> pd.Series:
        if indicator_frame is None or indicator_frame.empty:
            return TechnicalAnalyzer._nan_series(index)

        matching_columns = [column for column in indicator_frame.columns if column.startswith(prefix)]
        if not matching_columns:
            return TechnicalAnalyzer._nan_series(index)

        return indicator_frame[matching_columns[0]].reindex(index)

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()

        indicator_df = df.copy()
        close = indicator_df["Close"]
        high = indicator_df["High"]
        low = indicator_df["Low"]

        indicator_df["RSI_14"] = ta.rsi(close, length=14)

        macd = ta.macd(close, fast=12, slow=26, signal=9)
        macd_hist = self._extract_indicator_column(macd, "MACDh_12_26_9", indicator_df.index)
        indicator_df["MACD_12_26_9"] = macd_hist
        indicator_df["MACDh_12_26_9"] = macd_hist

        bollinger = ta.bbands(close, length=20, std=2)
        indicator_df["BBL_20_2"] = self._extract_indicator_column(bollinger, "BBL_20_2", indicator_df.index)
        indicator_df["BBM_20_2"] = self._extract_indicator_column(bollinger, "BBM_20_2", indicator_df.index)
        indicator_df["BBU_20_2"] = self._extract_indicator_column(bollinger, "BBU_20_2", indicator_df.index)

        indicator_df["EMA_9"] = ta.ema(close, length=9)
        indicator_df["EMA_21"] = ta.ema(close, length=21)
        indicator_df["ATR_14"] = ta.atr(high, low, close, length=14)

        adx = ta.adx(high, low, close, length=14)
        indicator_df["ADX_14"] = self._extract_indicator_column(adx, "ADX_14", indicator_df.index)

        stoch = ta.stoch(high, low, close, k=14, d=3)
        indicator_df["STOCH_K"] = self._extract_indicator_column(stoch, "STOCHk_14_3_3", indicator_df.index)
        indicator_df["STOCH_D"] = self._extract_indicator_column(stoch, "STOCHd_14_3_3", indicator_df.index)

        return indicator_df

    def _rsi_signal(self, rsi_value: float) -> float:
        inner_low = self.rsi_oversold + (50 - self.rsi_oversold) * 0.4
        inner_high = 50 + (self.rsi_overbought - 50) * 0.4

        if rsi_value < self.rsi_oversold:
            return 1.0
        if self.rsi_oversold <= rsi_value < inner_low:
            return 0.5
        if inner_low <= rsi_value <= inner_high:
            return 0.0
        if inner_high < rsi_value <= self.rsi_overbought:
            return -0.5
        return -1.0

    @staticmethod
    def _macd_signal(current_hist: float, previous_hist: float) -> float:
        increasing = current_hist > previous_hist
        if current_hist > 0:
            return 1.0 if increasing else 0.3
        if current_hist < 0:
            return -0.3 if increasing else -1.0
        return 0.0

    @staticmethod
    def _bb_signal(close: float, lower_band: float, middle_band: float, upper_band: float) -> float:
        band_width = upper_band - lower_band
        if band_width <= 0:
            return 0.0

        if close <= lower_band:
            return 1.0
        if close >= upper_band:
            return -1.0

        neutral_half_width = band_width * 0.2
        if abs(close - middle_band) <= neutral_half_width:
            return 0.0

        lower_neutral = middle_band - neutral_half_width
        upper_neutral = middle_band + neutral_half_width

        if close < lower_neutral:
            scale = (close - lower_band) / max(lower_neutral - lower_band, 1e-12)
            return float(1.0 - scale)

        scale = (close - upper_neutral) / max(upper_band - upper_neutral, 1e-12)
        return float(-scale)

    @staticmethod
    def _ema_signal(current_gap: float, previous_gap: float) -> float:
        widening = abs(current_gap) > abs(previous_gap)
        if current_gap > 0:
            return 1.0 if widening else 0.3
        if current_gap < 0:
            return -1.0 if widening else -0.3
        return 0.0

    @staticmethod
    def _adx_multiplier(adx_value: float) -> float:
        if adx_value < 20:
            return 0.3
        if adx_value <= 40:
            return 0.7
        return 1.0

    @staticmethod
    def _stoch_signal(stoch_k: float, stoch_d: float) -> float:
        """Stochastic oscillator signal: oversold/overbought with K/D crossover."""
        if stoch_k < 20:
            return 1.0 if stoch_k > stoch_d else 0.6
        if stoch_k > 80:
            return -1.0 if stoch_k < stoch_d else -0.6
        # Neutral zone — use K-D difference as a mild directional bias
        diff = stoch_k - stoch_d
        return max(-0.5, min(0.5, diff / 20.0))

    @staticmethod
    def _volume_multiplier(df: pd.DataFrame) -> float:
        """Volume confirmation: amplify signal when volume is above its 20-period average."""
        if "Volume" not in df.columns or len(df) < 20:
            return 1.0
        vol = df["Volume"]
        avg_vol = vol.iloc[-20:].mean()
        if avg_vol <= 0 or pd.isna(avg_vol):
            return 1.0
        ratio = float(vol.iloc[-1]) / avg_vol
        # Clamp between 0.7 (low volume dampening) and 1.3 (high volume boost)
        return max(0.7, min(1.3, 0.7 + 0.6 * (ratio - 0.5)))

    @staticmethod
    def compute_mean_reversion_signal(df: pd.DataFrame, lookback: int = 20) -> float:
        """Z-score based mean reversion signal for short-term trading.

        When price deviates significantly from its short-term mean, this
        signal predicts reversion.  A large negative z-score (oversold)
        produces a positive (buy) signal, and vice-versa.
        """
        if df.empty or len(df) < lookback + 5 or "Close" not in df.columns:
            return 0.0

        close = df["Close"]
        sma = close.rolling(lookback).mean()
        std = close.rolling(lookback).std(ddof=0)

        if pd.isna(sma.iloc[-1]) or pd.isna(std.iloc[-1]) or std.iloc[-1] <= 0:
            return 0.0

        z_score = float((close.iloc[-1] - sma.iloc[-1]) / std.iloc[-1])

        # Strong mean reversion zones
        if z_score <= -2.0:
            return 1.0   # Deep oversold — strong buy
        if z_score <= -1.5:
            return 0.7
        if z_score <= -1.0:
            return 0.35
        if z_score >= 2.0:
            return -1.0  # Deep overbought — strong sell
        if z_score >= 1.5:
            return -0.7
        if z_score >= 1.0:
            return -0.35
        return 0.0

    def compute_signal(self, df: pd.DataFrame) -> float:
        required_columns = [
            "Close",
            "RSI_14",
            "MACD_12_26_9",
            "BBL_20_2",
            "BBM_20_2",
            "BBU_20_2",
            "EMA_9",
            "EMA_21",
            "ADX_14",
            "STOCH_K",
            "STOCH_D",
        ]

        if len(df) < 2 or any(column not in df.columns for column in required_columns):
            return 0.0

        latest = df.iloc[-1]
        previous = df.iloc[-2]
        values_to_check = [
            latest["Close"],
            latest["RSI_14"],
            latest["MACD_12_26_9"],
            previous["MACD_12_26_9"],
            latest["BBL_20_2"],
            latest["BBM_20_2"],
            latest["BBU_20_2"],
            latest["EMA_9"],
            latest["EMA_21"],
            previous["EMA_9"],
            previous["EMA_21"],
            latest["ADX_14"],
            latest.get("STOCH_K", float("nan")),
            latest.get("STOCH_D", float("nan")),
        ]

        if pd.isna(pd.Series(values_to_check)).any():
            return 0.0

        rsi_component = self._rsi_signal(float(latest["RSI_14"]))
        macd_component = self._macd_signal(
            float(latest["MACD_12_26_9"]),
            float(previous["MACD_12_26_9"]),
        )
        bb_component = self._bb_signal(
            float(latest["Close"]),
            float(latest["BBL_20_2"]),
            float(latest["BBM_20_2"]),
            float(latest["BBU_20_2"]),
        )
        ema_component = self._ema_signal(
            float(latest["EMA_9"] - latest["EMA_21"]),
            float(previous["EMA_9"] - previous["EMA_21"]),
        )
        adx_multiplier = self._adx_multiplier(float(latest["ADX_14"]))
        stoch_component = self._stoch_signal(
            float(latest["STOCH_K"]),
            float(latest["STOCH_D"]),
        )

        directional_weight_sum = sum(self.weights.get(key, 0.0) for key in ("rsi", "macd", "bb", "ema", "stoch"))
        if directional_weight_sum == 0:
            return 0.0

        weighted_sum = (
            (rsi_component * self.weights.get("rsi", 0.0))
            + (macd_component * self.weights.get("macd", 0.0))
            + (bb_component * self.weights.get("bb", 0.0))
            + (ema_component * self.weights.get("ema", 0.0))
            + (stoch_component * self.weights.get("stoch", 0.0))
        ) / directional_weight_sum

        vol_multiplier = self._volume_multiplier(df)
        trend_signal = weighted_sum * adx_multiplier * vol_multiplier

        # Blend in mean reversion for short-term opportunities.
        # Weight: 20% mean-reversion, 80% trend — enough to capture quick
        # reversals without fighting established trends.
        mr_signal = self.compute_mean_reversion_signal(df, lookback=20)
        mr_weight = self.weights.get("mean_reversion", 0.20)
        blended = trend_signal * (1.0 - mr_weight) + mr_signal * mr_weight

        return self._clamp_signal(blended)

    def get_signal(self, ticker: str, df: pd.DataFrame) -> TechnicalSignal:
        indicator_df = df if "RSI_14" in df.columns else self.compute_indicators(df)

        signal = self.compute_signal(indicator_df)
        latest = indicator_df.iloc[-1] if not indicator_df.empty else pd.Series(dtype=float)

        rsi = float(latest.get("RSI_14", 0.0)) if not indicator_df.empty and pd.notna(latest.get("RSI_14")) else 0.0
        macd_hist = (
            float(latest.get("MACD_12_26_9", 0.0))
            if not indicator_df.empty and pd.notna(latest.get("MACD_12_26_9"))
            else 0.0
        )
        adx = float(latest.get("ADX_14", 0.0)) if not indicator_df.empty and pd.notna(latest.get("ADX_14")) else 0.0
        atr = float(latest.get("ATR_14", 0.0)) if not indicator_df.empty and pd.notna(latest.get("ATR_14")) else 0.0
        timestamp = self._last_timestamp(indicator_df) if not indicator_df.empty else datetime.utcnow()

        payload: TechnicalSignal = {
            "ticker": ticker,
            "signal": signal,
            "rsi": rsi,
            "macd_hist": macd_hist,
            "adx": adx,
            "atr": atr,
            "timestamp": timestamp,
        }
        logger.info("TA Signal for {}: {:.3f} (RSI={:.1f}, ADX={:.1f})", ticker, signal, rsi, adx)
        return payload

    def get_signal_for_profile(self, ticker: str, df: pd.DataFrame) -> TechnicalSignal:
        """Get signal using the ticker's strategy profile parameters."""
        from config.settings import STRATEGY_PROFILES, TICKER_MAP

        profile_name = str(TICKER_MAP.get(ticker, {}).get("strategy_profile", "broad_market"))
        profile = STRATEGY_PROFILES.get(profile_name, STRATEGY_PROFILES["broad_market"])

        profile_analyzer = TechnicalAnalyzer(
            rsi_oversold=float(profile["rsi_oversold"]),
            rsi_overbought=float(profile["rsi_overbought"]),
            weights=profile["ta_weights"] if isinstance(profile.get("ta_weights"), dict) else None,
        )
        return profile_analyzer.get_signal(ticker, df)

    def get_all_signals(self, data: dict[str, pd.DataFrame]) -> dict[str, TechnicalSignal]:
        return {ticker: self.get_signal_for_profile(ticker, df) for ticker, df in data.items()}


def generate_technical_signal(price_data: pd.DataFrame) -> pd.Series:
    analyzer = TechnicalAnalyzer()
    indicator_df = analyzer.compute_indicators(price_data)
    signals = []

    for row_number in range(len(indicator_df)):
        if row_number < 1:
            signals.append(0.0)
            continue

        signal = analyzer.compute_signal(indicator_df.iloc[: row_number + 1])
        signals.append(signal)

    return pd.Series(signals, index=indicator_df.index, dtype=float)