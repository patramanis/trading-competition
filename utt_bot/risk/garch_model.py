from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, TypedDict

from arch import arch_model
from loguru import logger
import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

from config.settings import ALL_TICKERS, HISTORICAL_DATA_DIR, INITIAL_CAPITAL, MAX_POSITION_PCT
from data.storage import load_all_historical


class GarchFitSummary(TypedDict):
    ticker: str
    omega: float | None
    alpha: float | None
    beta: float | None
    persistence: float | None
    log_likelihood: float | None
    fallback: bool


class VolatilityForecast(TypedDict):
    ticker: str
    daily_vol: float
    annual_vol: float
    vol_percentile: float
    regime: str
    timestamp: datetime


class PositionSizingResult(TypedDict):
    ticker: str
    position_dollars: float
    risk_dollars: float
    regime: str
    daily_vol: float


class GARCHRiskModel:
    def __init__(self, lookback_days: int = 252, refit_hours: int = 6) -> None:
        self.lookback_days = lookback_days
        self.refit_hours = refit_hours
        self.models: dict[str, Any] = {}
        self.last_fit_time: dict[str, datetime] = {}
        self.vol_history: dict[str, list[float]] = {}
        self.returns_history: dict[str, pd.Series] = {}
        self.fallback_volatility: dict[str, float] = {}

    @staticmethod
    def _utcnow() -> datetime:
        return datetime.now()

    @staticmethod
    def _clean_returns(returns: pd.Series) -> pd.Series:
        return pd.to_numeric(returns, errors="coerce").dropna()

    @staticmethod
    def _annualize_volatility(daily_vol: float) -> float:
        return float(daily_vol * np.sqrt(252))

    @staticmethod
    def _determine_regime(percentile: float) -> str:
        if percentile > 90:
            return "extreme_vol"
        if percentile > 70:
            return "high_vol"
        if percentile < 30:
            return "low_vol"
        return "normal_vol"

    @staticmethod
    def _unknown_forecast(ticker: str) -> VolatilityForecast:
        return {
            "ticker": ticker,
            "daily_vol": 0.0,
            "annual_vol": 0.0,
            "vol_percentile": 0.0,
            "regime": "unknown",
            "timestamp": datetime.now(),
        }

    def _historical_daily_vol(self, returns: pd.Series) -> float:
        clean_returns = self._clean_returns(returns)
        if clean_returns.empty:
            return 0.0
        return float(clean_returns.std(ddof=0))

    def _cache_returns(self, ticker: str, returns: pd.Series) -> pd.Series:
        clean_returns = self._clean_returns(returns).tail(self.lookback_days)
        self.returns_history[ticker] = clean_returns
        if ticker not in self.vol_history or not self.vol_history[ticker]:
            rolling_vol = clean_returns.rolling(window=20).std(ddof=0).dropna().tail(252)
            self.vol_history[ticker] = [float(value) for value in rolling_vol.tolist() if pd.notna(value)]
        return clean_returns

    def _needs_refit(self, ticker: str) -> bool:
        if ticker not in self.last_fit_time:
            return True
        return self._utcnow() - self.last_fit_time[ticker] > timedelta(hours=self.refit_hours)

    def fit_garch(self, returns: pd.Series, ticker: str) -> GarchFitSummary:
        clean_returns = self._cache_returns(ticker, returns)
        if len(clean_returns) < 100:
            logger.warning("Not enough return history to fit GARCH for {}: {} rows", ticker, len(clean_returns))
            self.models.pop(ticker, None)
            self.fallback_volatility[ticker] = self._historical_daily_vol(clean_returns)
            self.last_fit_time[ticker] = self._utcnow()
            return {
                "ticker": ticker,
                "omega": None,
                "alpha": None,
                "beta": None,
                "persistence": None,
                "log_likelihood": None,
                "fallback": True,
            }

        returns_scaled = clean_returns * 100
        try:
            model = arch_model(
                returns_scaled,
                vol="Garch",
                p=1,
                q=1,
                mean="Constant",
                dist="t",
            )
            result = model.fit(disp="off", show_warning=False)
            self.models[ticker] = result
            self.last_fit_time[ticker] = self._utcnow()

            omega = float(result.params.get("omega", np.nan))
            alpha = float(result.params.get("alpha[1]", np.nan))
            beta = float(result.params.get("beta[1]", np.nan))
            persistence = alpha + beta
            return {
                "ticker": ticker,
                "omega": omega,
                "alpha": alpha,
                "beta": beta,
                "persistence": persistence,
                "log_likelihood": float(result.loglikelihood),
                "fallback": False,
            }
        except Exception as exc:
            logger.warning("GARCH fit failed for {}. Falling back to historical volatility: {}", ticker, exc)
            self.models.pop(ticker, None)
            self.fallback_volatility[ticker] = self._historical_daily_vol(clean_returns)
            self.last_fit_time[ticker] = self._utcnow()
            return {
                "ticker": ticker,
                "omega": None,
                "alpha": None,
                "beta": None,
                "persistence": None,
                "log_likelihood": None,
                "fallback": True,
            }

    def forecast_volatility(self, ticker: str, horizon: int = 1) -> VolatilityForecast:
        returns = self.returns_history.get(ticker)
        if returns is None or len(returns) < 100:
            return self._unknown_forecast(ticker)

        if self._needs_refit(ticker):
            self.fit_garch(returns, ticker)

        now = self._utcnow()

        if ticker not in self.models:
            daily_vol = self.fallback_volatility.get(ticker, self._historical_daily_vol(returns))
            annual_vol = self._annualize_volatility(daily_vol)
            history = self.vol_history.setdefault(ticker, [])
            history.append(daily_vol)
            percentile = float(percentileofscore(history[-252:], daily_vol)) if history else 100.0
            return {
                "ticker": ticker,
                "daily_vol": daily_vol,
                "annual_vol": annual_vol,
                "vol_percentile": percentile,
                "regime": "high_vol",
                "timestamp": now,
            }

        forecast = self.models[ticker].forecast(horizon=horizon)
        variance = float(forecast.variance.values[-1, 0])
        daily_vol = float(np.sqrt(max(variance, 0.0)) / 100)
        annual_vol = self._annualize_volatility(daily_vol)

        history = self.vol_history.setdefault(ticker, [])
        history.append(daily_vol)
        percentile = float(percentileofscore(history[-252:], daily_vol)) if history else 100.0
        regime = self._determine_regime(percentile)
        return {
            "ticker": ticker,
            "daily_vol": daily_vol,
            "annual_vol": annual_vol,
            "vol_percentile": percentile,
            "regime": regime,
            "timestamp": now,
        }

    def calculate_position_size(
        self,
        ticker: str,
        capital: float,
        max_risk_pct: float = 0.02,
    ) -> PositionSizingResult:
        from config.settings import TICKER_MAP

        leverage = abs(float(TICKER_MAP.get(ticker, {}).get("leverage", 1.0)))
        forecast = self.forecast_volatility(ticker)
        regime = forecast["regime"]
        max_risk_dollars = capital * max_risk_pct

        if regime == "extreme_vol":
            max_risk_dollars *= 0.25
        elif regime == "high_vol":
            max_risk_dollars *= 0.5
        elif regime == "low_vol":
            max_risk_dollars = min(max_risk_dollars * 1.25, capital * 0.03)

        if leverage > 1.0:
            max_risk_dollars = max_risk_dollars / leverage

        daily_vol = forecast["daily_vol"]
        if daily_vol <= 0:
            position_dollars = 0.0
        else:
            position_dollars = max_risk_dollars / daily_vol

        position_dollars = min(position_dollars, capital * MAX_POSITION_PCT)
        return {
            "ticker": ticker,
            "position_dollars": float(position_dollars),
            "risk_dollars": float(max_risk_dollars),
            "regime": regime,
            "daily_vol": daily_vol,
        }

    def get_all_forecasts(self, data: dict[str, pd.DataFrame]) -> dict[str, VolatilityForecast]:
        forecasts: dict[str, VolatilityForecast] = {}

        for ticker, frame in data.items():
            if "Returns" not in frame.columns:
                logger.warning("Missing Returns column for {}. Skipping GARCH forecast.", ticker)
                forecasts[ticker] = self._unknown_forecast(ticker)
                continue

            returns = self._cache_returns(ticker, frame["Returns"])
            if len(returns) < 100:
                forecasts[ticker] = self._unknown_forecast(ticker)
                continue

            if ticker not in self.models or self._needs_refit(ticker):
                self.fit_garch(returns, ticker)

            forecasts[ticker] = self.forecast_volatility(ticker)

        return forecasts

    def get_correlation_matrix(self, data: dict[str, pd.DataFrame], window: int = 63) -> pd.DataFrame:
        returns_frame: dict[str, pd.Series] = {}

        for ticker, frame in data.items():
            if "Returns" not in frame.columns:
                continue
            returns_frame[ticker] = self._clean_returns(frame["Returns"]).tail(window)

        if not returns_frame:
            return pd.DataFrame(index=ALL_TICKERS, columns=ALL_TICKERS, dtype=float)

        combined = pd.DataFrame(returns_frame)
        correlation_matrix = combined.corr()
        return correlation_matrix.reindex(index=ALL_TICKERS, columns=ALL_TICKERS)


def estimate_rolling_volatility(returns: pd.Series, window: int = 30) -> float:
    clean_returns = pd.to_numeric(returns, errors="coerce").dropna()
    if clean_returns.empty:
        return 0.0

    rolling_std = clean_returns.tail(window).std(ddof=0)
    if pd.isna(rolling_std):
        return 0.0

    return float(rolling_std * np.sqrt(252))


if __name__ == "__main__":
    historical_data = load_all_historical(HISTORICAL_DATA_DIR)
    model = GARCHRiskModel()

    print("GARCH fit summaries:")
    fit_summaries: dict[str, GarchFitSummary] = {}
    for ticker, frame in historical_data.items():
        fit_summaries[ticker] = model.fit_garch(frame.get("Returns", pd.Series(dtype=float)), ticker)
        print(f"{ticker}: {fit_summaries[ticker]}")

    print("\nVolatility forecasts:")
    forecasts = model.get_all_forecasts(historical_data)
    for ticker, forecast in forecasts.items():
        print(f"{ticker}: {forecast}")

    print("\nCorrelation matrix:")
    print(model.get_correlation_matrix(historical_data).round(3))

    print(f"\nPosition sizing for ${INITIAL_CAPITAL:,.0f} capital:")
    for ticker in ALL_TICKERS:
        sizing = model.calculate_position_size(ticker, INITIAL_CAPITAL)
        print(f"{ticker}: {sizing}")