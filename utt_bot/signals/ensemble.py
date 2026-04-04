from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, TypedDict

from loguru import logger
import pandas as pd

from config.settings import ALL_TICKERS, SENTIMENT_LIVE_MULTIPLIER, TA_LIVE_MULTIPLIER, TICKER_MAP


class EnsembleDecision(TypedDict):
    ticker: str
    direction: str
    size_dollars: float
    signal_strength: float
    ta_component: float
    sentiment_component: float
    vol_regime: str
    reason: str
    timestamp: datetime


class ExitDecision(TypedDict):
    position_id: str
    ticker: str
    reason: str
    timestamp: datetime


class EnsembleSignalCombiner:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {
            "ta_weight": 0.45,
            "sentiment_weight": 0.35,
            "signal_threshold_buy": 0.3,
            "signal_threshold_sell": -0.3,
            "min_confidence": 0.2,
            "vol_regime_multipliers": {
                "low_vol": 1.25,
                "normal_vol": 1.0,
                "high_vol": 0.5,
                "extreme_vol": 0.15,
                "unknown": 0.0,
            },
            "correlation_damping": True,
            "max_correlated_positions": 2,
        }
        self.shorting_allowed = False

    @staticmethod
    def _clamp_signal(value: float) -> float:
        return max(-1.0, min(1.0, value))

    @staticmethod
    def _asset_class(ticker: str) -> str:
        return TICKER_MAP.get(ticker, {}).get("asset_class", "unknown")

    def combine_signals(
        self,
        ta_signals: dict[str, float],
        sentiment_signals: dict[str, float],
    ) -> dict[str, float]:
        ta_weight = float(self.config["ta_weight"]) * TA_LIVE_MULTIPLIER
        sentiment_weight = float(self.config["sentiment_weight"]) * SENTIMENT_LIVE_MULTIPLIER
        weight_sum = ta_weight + sentiment_weight
        if weight_sum == 0:
            return {ticker: 0.0 for ticker in ALL_TICKERS}

        combined_signals: dict[str, float] = {}
        for ticker in ALL_TICKERS:
            ta_signal = float(ta_signals.get(ticker, 0.0))
            sentiment_signal = float(sentiment_signals.get(ticker, 0.0))
            combined = ((ta_weight * ta_signal) + (sentiment_weight * sentiment_signal)) / weight_sum
            combined_signals[ticker] = self._clamp_signal(combined)

        return combined_signals

    def apply_vol_filter(
        self,
        combined_signals: dict[str, float],
        garch_forecasts: dict[str, dict[str, Any]],
    ) -> dict[str, float]:
        filtered_signals: dict[str, float] = {}
        multipliers = self.config["vol_regime_multipliers"]

        for ticker, combined_signal in combined_signals.items():
            regime = str(garch_forecasts.get(ticker, {}).get("regime", "unknown"))
            multiplier = float(multipliers.get(regime, multipliers.get("unknown", 0.0)))
            filtered_signals[ticker] = self._clamp_signal(float(combined_signal) * multiplier)

        return filtered_signals

    def check_correlation_constraint(
        self,
        proposed_ticker: str,
        open_positions: list[dict[str, Any]],
        corr_matrix: pd.DataFrame,
    ) -> bool:
        proposed_asset_class = self._asset_class(proposed_ticker)
        asset_class_count = sum(
            1 for position in open_positions if self._asset_class(str(position.get("ticker", ""))) == proposed_asset_class
        )
        if proposed_asset_class == "equity_etf" and asset_class_count >= self.config["max_correlated_positions"]:
            return False

        if not self.config.get("correlation_damping", True):
            return True
        if proposed_ticker not in corr_matrix.index:
            return True

        correlated_positions = 0
        for position in open_positions:
            open_ticker = str(position.get("ticker", ""))
            if open_ticker not in corr_matrix.columns:
                continue
            correlation = corr_matrix.loc[proposed_ticker, open_ticker]
            if pd.notna(correlation) and float(correlation) > 0.7:
                correlated_positions += 1

        return correlated_positions < self.config["max_correlated_positions"]

    def generate_decisions(
        self,
        ta_signals: dict[str, float],
        sentiment_signals: dict[str, float],
        garch_forecasts: dict[str, dict[str, Any]],
        risk_manager: Any,
        corr_matrix: pd.DataFrame,
    ) -> list[EnsembleDecision]:
        combined_signals = self.combine_signals(ta_signals, sentiment_signals)
        filtered_signals = self.apply_vol_filter(combined_signals, garch_forecasts)
        ranked_tickers = sorted(filtered_signals, key=lambda ticker: abs(filtered_signals[ticker]), reverse=True)

        simulated_open_positions = [dict(position) for position in risk_manager.open_positions]
        decisions: list[EnsembleDecision] = []

        for ticker in ranked_tickers:
            can_trade, reason = risk_manager.can_open_trade()
            if not can_trade:
                logger.info("Decision generation stopped: {}", reason)
                break

            signal_strength = float(filtered_signals[ticker])
            if abs(signal_strength) < float(self.config["min_confidence"]):
                continue

            direction: str | None = None
            if signal_strength > float(self.config["signal_threshold_buy"]):
                direction = "long"
            elif signal_strength < float(self.config["signal_threshold_sell"]):
                direction = "short"
            if direction is None:
                continue

            if direction == "short" and not self.shorting_allowed:
                continue

            if not self.check_correlation_constraint(ticker, simulated_open_positions, corr_matrix):
                continue

            garch_size = float(garch_forecasts.get(ticker, {}).get("position_dollars", 0.0))
            if garch_size <= 0:
                continue

            final_size = float(risk_manager.calculate_trade_size(ticker, garch_size))
            if final_size <= 0:
                continue

            vol_regime = str(garch_forecasts.get(ticker, {}).get("regime", "unknown"))
            ta_component = float(ta_signals.get(ticker, 0.0))
            sentiment_component = float(sentiment_signals.get(ticker, 0.0))
            direction_text = "buy" if direction == "long" else "sell"
            reason_text = (
                f"Strong {direction_text}: TA={ta_component:.2f}, Sent={sentiment_component:.2f}, Vol={vol_regime}"
            )

            decision: EnsembleDecision = {
                "ticker": ticker,
                "direction": direction,
                "size_dollars": final_size,
                "signal_strength": signal_strength,
                "ta_component": ta_component,
                "sentiment_component": sentiment_component,
                "vol_regime": vol_regime,
                "reason": reason_text,
                "timestamp": datetime.now(),
            }
            decisions.append(decision)
            simulated_open_positions.append({"ticker": ticker, "size": final_size, "direction": direction})
            logger.info(
                "DECISION: {} {} | Size: ${:.0f} | Signal: {:.3f} (TA={:.2f}, Sent={:.2f}) | Vol: {}",
                direction,
                ticker,
                final_size,
                signal_strength,
                ta_component,
                sentiment_component,
                vol_regime,
            )

        return decisions

    def get_exit_decisions(
        self,
        open_positions: list[dict[str, Any]],
        current_signals: dict[str, float],
        current_time: datetime | None = None,
    ) -> list[ExitDecision]:
        exit_decisions: list[ExitDecision] = []
        now = current_time if current_time is not None else datetime.now()

        for position in open_positions:
            ticker = str(position.get("ticker", ""))
            direction = str(position.get("direction", ""))
            signal = float(current_signals.get(ticker, 0.0))
            entry_time = position.get("entry_time")

            if direction == "long" and signal < -0.2:
                exit_decisions.append(
                    {
                        "position_id": str(position.get("id", "")),
                        "ticker": ticker,
                        "reason": f"Signal reversal: {signal:.3f}",
                        "timestamp": now,
                    }
                )
                continue

            if direction == "short" and signal > 0.2:
                exit_decisions.append(
                    {
                        "position_id": str(position.get("id", "")),
                        "ticker": ticker,
                        "reason": f"Signal reversal: {signal:.3f}",
                        "timestamp": now,
                    }
                )
                continue

            if isinstance(entry_time, datetime) and now - entry_time > timedelta(hours=24):
                exit_decisions.append(
                    {
                        "position_id": str(position.get("id", "")),
                        "ticker": ticker,
                        "reason": "Time stop: open more than 24 hours",
                        "timestamp": now,
                    }
                )

        return exit_decisions


def combine_signals(signal_frame: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    if signal_frame.empty:
        return pd.Series(dtype=float)

    selected_weights = dict(weights or {column: 1.0 for column in signal_frame.columns})
    weight_sum = sum(abs(value) for value in selected_weights.values()) or 1.0
    combined = pd.Series(0.0, index=signal_frame.index, dtype=float)

    for column, weight in selected_weights.items():
        if column in signal_frame:
            combined = combined.add(signal_frame[column].fillna(0.0) * weight, fill_value=0.0)

    return combined / weight_sum


if __name__ == "__main__":
    from risk.manager import CompetitionRiskManager

    combiner = EnsembleSignalCombiner()
    ta_signals = {
        "BTCUSD": 0.8,
        "EURUSD": 0.1,
        "EWG": -0.2,
        "EWJ": -0.1,
        "GBPUSD": 0.05,
        "GOLD": 0.6,
        "OIL": -0.4,
        "QQQ": -0.35,
        "SILVER": 0.25,
        "SPY": -0.3,
        "USD": 0.2,
        "USDJPY": -0.15,
    }
    sentiment_signals = {
        "BTCUSD": 0.2,
        "EURUSD": -0.1,
        "EWG": -0.15,
        "EWJ": -0.05,
        "GBPUSD": 0.0,
        "GOLD": 0.4,
        "OIL": -0.2,
        "QQQ": -0.25,
        "SILVER": 0.1,
        "SPY": -0.5,
        "USD": 0.15,
        "USDJPY": -0.05,
    }
    garch_forecasts = {
        "BTCUSD": {"regime": "high_vol", "position_dollars": 700.0},
        "EURUSD": {"regime": "normal_vol", "position_dollars": 1200.0},
        "EWG": {"regime": "normal_vol", "position_dollars": 1000.0},
        "EWJ": {"regime": "normal_vol", "position_dollars": 1000.0},
        "GBPUSD": {"regime": "low_vol", "position_dollars": 1250.0},
        "GOLD": {"regime": "normal_vol", "position_dollars": 1300.0},
        "OIL": {"regime": "extreme_vol", "position_dollars": 120.0},
        "QQQ": {"regime": "high_vol", "position_dollars": 900.0},
        "SILVER": {"regime": "high_vol", "position_dollars": 250.0},
        "SPY": {"regime": "normal_vol", "position_dollars": 1100.0},
        "USD": {"regime": "normal_vol", "position_dollars": 900.0},
        "USDJPY": {"regime": "normal_vol", "position_dollars": 900.0},
    }
    corr_matrix = pd.DataFrame(0.0, index=ALL_TICKERS, columns=ALL_TICKERS)
    for ticker in ALL_TICKERS:
        corr_matrix.loc[ticker, ticker] = 1.0
    corr_matrix.loc["SPY", "QQQ"] = 0.95
    corr_matrix.loc["QQQ", "SPY"] = 0.95
    corr_matrix.loc["SPY", "EWG"] = 0.82
    corr_matrix.loc["EWG", "SPY"] = 0.82
    corr_matrix.loc["QQQ", "EWG"] = 0.78
    corr_matrix.loc["EWG", "QQQ"] = 0.78
    corr_matrix.loc["QQQ", "EWJ"] = 0.74
    corr_matrix.loc["EWJ", "QQQ"] = 0.74
    corr_matrix.loc["GOLD", "SILVER"] = 0.86
    corr_matrix.loc["SILVER", "GOLD"] = 0.86

    risk_manager = CompetitionRiskManager()
    risk_manager.open_positions = [
        {"id": "pos-1", "ticker": "SPY", "size": 900.0, "direction": "long", "entry_time": datetime.now()},
        {"id": "pos-2", "ticker": "QQQ", "size": 800.0, "direction": "short", "entry_time": datetime.now()},
    ]

    decisions = combiner.generate_decisions(
        ta_signals=ta_signals,
        sentiment_signals=sentiment_signals,
        garch_forecasts=garch_forecasts,
        risk_manager=risk_manager,
        corr_matrix=corr_matrix,
    )

    print("Decisions:")
    for decision in decisions:
        print(decision)

    correlation_allowed = combiner.check_correlation_constraint("EWG", risk_manager.open_positions, corr_matrix)
    print(f"\nEWG allowed with two equity ETF positions already open: {correlation_allowed}")