from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

import joblib
from loguru import logger
import numpy as np
import optuna
import pandas as pd
from scipy.stats import percentileofscore
import vectorbt as vbt

from config.settings import ALL_TICKERS, HISTORICAL_DATA_DIR, INITIAL_CAPITAL, PROJECT_ROOT
from data.storage import load_all_historical
from risk.manager import CompetitionRiskManager
from signals.ensemble import EnsembleSignalCombiner
from signals.technical import TechnicalAnalyzer

TRAIN_PERIODS = [
    ("2022-01-01", "2022-12-31"),
    ("2020-02-01", "2020-06-30"),
    ("2018-10-01", "2019-06-30"),
]

VALIDATION_PERIOD = ("2026-01-01", "2026-03-31")

OPTIMIZED_PARAMS_PATH = PROJECT_ROOT / "config" / "optimized_params.json"
STUDY_OUTPUT_PATH = PROJECT_ROOT / "optimization" / "study.pkl"
VALIDATION_RESULTS_PATH = PROJECT_ROOT / "optimization" / "validation_results.json"
REPORT_OUTPUT_PATH = PROJECT_ROOT / "optimization" / "optimization_report.txt"


class CompetitionBacktester:
    def __init__(self, data: dict[str, pd.DataFrame], use_fast_vol_proxy: bool = True) -> None:
        self.data = {ticker: frame.sort_index().copy() for ticker, frame in data.items()}
        self.use_fast_vol_proxy = use_fast_vol_proxy
        self._indicator_builder = TechnicalAnalyzer()
        self.precomputed_indicators: dict[str, pd.DataFrame] = {}
        self.sentiment_proxy: dict[str, pd.Series] = {}
        self.rolling_vol_proxy: dict[str, pd.Series] = {}
        self.last_validation_results: dict[str, Any] | None = None

        all_dates: set[pd.Timestamp] = set()
        for ticker, frame in self.data.items():
            indicators = self._indicator_builder.compute_indicators(frame)
            self.precomputed_indicators[ticker] = indicators
            close = indicators["Close"] if "Close" in indicators.columns else frame["Close"]
            momentum = np.tanh(close.pct_change(5).fillna(0.0) * 10.0)
            self.sentiment_proxy[ticker] = pd.Series(momentum, index=frame.index, dtype=float)
            self.rolling_vol_proxy[ticker] = frame["Returns"].rolling(window=20).std(ddof=0)
            all_dates.update(pd.Timestamp(index_value) for index_value in frame.index)

        self.available_calendar = pd.DatetimeIndex(sorted(all_dates))
        self.resolved_train_periods = [self._resolve_period_window(period, index) for index, period in enumerate(TRAIN_PERIODS)]
        self.resolved_validation_period = self._resolve_period_window(VALIDATION_PERIOD, None, validation=True)

    def _resolve_period_window(
        self,
        period: tuple[str, str],
        slot_index: int | None,
        validation: bool = False,
    ) -> tuple[str, str]:
        start = pd.Timestamp(period[0])
        end = pd.Timestamp(period[1])
        available = self.available_calendar[(self.available_calendar >= start) & (self.available_calendar <= end)]
        if len(available) >= 20:
            return str(available[0].date()), str(available[-1].date())

        if self.available_calendar.empty:
            return period

        if validation:
            fallback_end = self.available_calendar[-1]
            fallback_start = max(self.available_calendar[0], fallback_end - pd.Timedelta(days=90))
            available = self.available_calendar[(self.available_calendar >= fallback_start) & (self.available_calendar <= fallback_end)]
            logger.warning(
                "Validation period {} to {} unavailable. Using fallback window {} to {}.",
                period[0],
                period[1],
                available[0].date(),
                available[-1].date(),
            )
            return str(available[0].date()), str(available[-1].date())

        gap_days = 30
        pre_validation_end = pd.Timestamp(VALIDATION_PERIOD[0]) - pd.Timedelta(days=gap_days + 1)
        logger.info(
            "Training pool ends at {} ({}d gap before validation start {})",
            pre_validation_end.date(),
            gap_days,
            VALIDATION_PERIOD[0],
        )
        pool = self.available_calendar[self.available_calendar <= pre_validation_end]
        if len(pool) < 20:
            pool = self.available_calendar

        requested_days = max((end - start).days + 1, 30)
        window_observations = min(len(pool), max(20, requested_days))
        max_start_index = max(len(pool) - window_observations, 0)
        if slot_index is None or len(TRAIN_PERIODS) <= 1:
            start_index = 0
        else:
            start_index = int(round(max_start_index * (slot_index / max(len(TRAIN_PERIODS) - 1, 1))))
        window = pool[start_index : start_index + window_observations]
        logger.warning(
            "Training period {} to {} unavailable. Using surrogate window {} to {}.",
            period[0],
            period[1],
            window[0].date(),
            window[-1].date(),
        )
        return str(window[0].date()), str(window[-1].date())

    @staticmethod
    def _normalize_weight_group(weights: dict[str, float]) -> dict[str, float]:
        total = sum(weights.values())
        if total <= 0:
            equal_weight = 1.0 / max(len(weights), 1)
            return {key: equal_weight for key in weights}
        return {key: value / total for key, value in weights.items()}

    @staticmethod
    def _serialize_json(value: Any) -> Any:
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: CompetitionBacktester._serialize_json(item) for key, item in value.items()}
        if isinstance(value, list):
            return [CompetitionBacktester._serialize_json(item) for item in value]
        return value

    def _build_parameter_set(self, raw_params: dict[str, Any]) -> dict[str, Any]:
        ta_weights = self._normalize_weight_group(
            {
                "rsi": float(raw_params["ta_rsi_weight"]),
                "macd": float(raw_params["ta_macd_weight"]),
                "bb": float(raw_params["ta_bb_weight"]),
                "ema": float(raw_params["ta_ema_weight"]),
            }
        )
        ensemble_weights = self._normalize_weight_group(
            {
                "ta_weight": float(raw_params["ta_weight"]),
                "sentiment_weight": float(raw_params["sentiment_weight"]),
            }
        )

        return {
            "rsi_oversold": int(raw_params["rsi_oversold"]),
            "rsi_overbought": int(raw_params["rsi_overbought"]),
            "ta_weights": ta_weights,
            "ensemble_config": {
                "ta_weight": ensemble_weights["ta_weight"],
                "sentiment_weight": ensemble_weights["sentiment_weight"],
                "signal_threshold_buy": float(raw_params["signal_threshold_buy"]),
                "signal_threshold_sell": float(raw_params["signal_threshold_sell"]),
                "min_confidence": 0.2,
                "vol_regime_multipliers": {
                    "low_vol": float(raw_params["vol_mult_low"]),
                    "normal_vol": float(raw_params["vol_mult_normal"]),
                    "high_vol": float(raw_params["vol_mult_high"]),
                    "extreme_vol": float(raw_params["vol_mult_extreme"]),
                    "unknown": 0.0,
                },
                "correlation_damping": True,
                "max_correlated_positions": 2,
            },
            "risk": {
                "daily_stop_loss": float(raw_params["daily_stop_loss"]),
                "daily_take_profit": float(raw_params["daily_take_profit"]),
                "per_trade_stop_loss": float(raw_params["per_trade_stop_loss"]),
                "per_trade_take_profit": float(raw_params["per_trade_take_profit"]),
                "max_position_pct": float(raw_params["max_position_pct"]),
            },
        }

    def _sample_params(self, trial: optuna.Trial) -> dict[str, Any]:
        raw_params = {
            "rsi_oversold": trial.suggest_int("rsi_oversold", 15, 35),
            "rsi_overbought": trial.suggest_int("rsi_overbought", 65, 85),
            "ta_rsi_weight": trial.suggest_float("ta_rsi_weight", 0.1, 0.4),
            "ta_macd_weight": trial.suggest_float("ta_macd_weight", 0.1, 0.4),
            "ta_bb_weight": trial.suggest_float("ta_bb_weight", 0.05, 0.3),
            "ta_ema_weight": trial.suggest_float("ta_ema_weight", 0.05, 0.2),
            "ta_weight": trial.suggest_float("ta_weight", 0.2, 0.7),
            "sentiment_weight": trial.suggest_float("sentiment_weight", 0.2, 0.7),
            "signal_threshold_buy": trial.suggest_float("signal_threshold_buy", 0.15, 0.5),
            "signal_threshold_sell": trial.suggest_float("signal_threshold_sell", -0.5, -0.15),
            "daily_stop_loss": trial.suggest_float("daily_stop_loss", -450, -200),
            "daily_take_profit": trial.suggest_float("daily_take_profit", 200, 500),
            "per_trade_stop_loss": trial.suggest_float("per_trade_stop_loss", -150, -50),
            "per_trade_take_profit": trial.suggest_float("per_trade_take_profit", 100, 300),
            "max_position_pct": trial.suggest_float("max_position_pct", 0.05, 0.20),
            "vol_mult_low": trial.suggest_float("vol_mult_low", 1.0, 1.5),
            "vol_mult_normal": trial.suggest_float("vol_mult_normal", 0.7, 1.2),
            "vol_mult_high": trial.suggest_float("vol_mult_high", 0.2, 0.7),
            "vol_mult_extreme": trial.suggest_float("vol_mult_extreme", 0.05, 0.3),
        }
        return self._build_parameter_set(raw_params)

    def _compute_ta_signals(self, analyzer: TechnicalAnalyzer, current_date: pd.Timestamp) -> dict[str, float]:
        signals: dict[str, float] = {}
        for ticker in ALL_TICKERS:
            history = self.precomputed_indicators[ticker][self.precomputed_indicators[ticker].index < current_date]
            signals[ticker] = float(analyzer.compute_signal(history)) if len(history) >= 2 else 0.0
        return signals

    def _compute_sentiment_proxy(self, current_date: pd.Timestamp) -> dict[str, float]:
        signals: dict[str, float] = {}
        for ticker in ALL_TICKERS:
            history = self.sentiment_proxy[ticker][self.sentiment_proxy[ticker].index < current_date]
            signals[ticker] = float(history.iloc[-1]) if not history.empty else 0.0
        return signals

    def _compute_fast_vol_forecasts(
        self,
        current_date: pd.Timestamp,
        capital: float,
        max_position_pct: float,
        vol_multipliers: dict[str, float],
    ) -> dict[str, dict[str, Any]]:
        forecasts: dict[str, dict[str, Any]] = {}

        for ticker in ALL_TICKERS:
            returns_history = self.data[ticker]["Returns"][self.data[ticker].index < current_date].dropna().tail(252)
            rolling_history = self.rolling_vol_proxy[ticker][self.rolling_vol_proxy[ticker].index < current_date].dropna().tail(252)
            if len(returns_history) < 100:
                forecasts[ticker] = {
                    "ticker": ticker,
                    "daily_vol": 0.0,
                    "annual_vol": 0.0,
                    "vol_percentile": 0.0,
                    "regime": "unknown",
                    "position_dollars": 0.0,
                }
                continue

            daily_vol = float(rolling_history.iloc[-1]) if not rolling_history.empty else float(returns_history.std(ddof=0))
            if not np.isfinite(daily_vol) or daily_vol <= 0:
                daily_vol = float(returns_history.std(ddof=0))

            percentile = float(percentileofscore(rolling_history.tolist(), daily_vol)) if len(rolling_history) >= 5 else 50.0
            if percentile > 90:
                regime = "extreme_vol"
            elif percentile > 70:
                regime = "high_vol"
            elif percentile < 30:
                regime = "low_vol"
            else:
                regime = "normal_vol"

            max_risk_dollars = capital * 0.02

            position_dollars = 0.0 if daily_vol <= 0 else min(max_risk_dollars / daily_vol, capital * max_position_pct)
            forecasts[ticker] = {
                "ticker": ticker,
                "daily_vol": daily_vol,
                "annual_vol": float(daily_vol * np.sqrt(252)),
                "vol_percentile": percentile,
                "regime": regime,
                "position_dollars": float(position_dollars * vol_multipliers.get(regime, 1.0)),
            }

        return forecasts

    def _compute_correlation_matrix(self, current_date: pd.Timestamp, window: int = 60) -> pd.DataFrame:
        returns_frame: dict[str, pd.Series] = {}
        for ticker in ALL_TICKERS:
            returns_history = self.data[ticker]["Returns"][self.data[ticker].index < current_date].dropna().tail(window)
            if not returns_history.empty:
                returns_frame[ticker] = returns_history

        if not returns_frame:
            return pd.DataFrame(index=ALL_TICKERS, columns=ALL_TICKERS, dtype=float)
        combined = pd.DataFrame(returns_frame)
        return combined.corr().reindex(index=ALL_TICKERS, columns=ALL_TICKERS)

    def _apply_intraday_stops(self, risk_manager: CompetitionRiskManager, daily_rows: dict[str, pd.Series]) -> None:
        positions_to_close: list[tuple[str, float, str]] = []
        for position in risk_manager.open_positions:
            ticker = str(position["ticker"])
            if ticker not in daily_rows:
                continue

            row = daily_rows[ticker]
            position["current_price"] = float(row["Close"])
            if position["direction"] == "long":
                if float(row["Low"]) <= float(position["stop_loss_price"]):
                    positions_to_close.append((str(position["id"]), float(position["stop_loss_price"]), "STOP_LOSS_HIT"))
                elif float(row["High"]) >= float(position["take_profit_price"]):
                    positions_to_close.append((str(position["id"]), float(position["take_profit_price"]), "TAKE_PROFIT_HIT"))
            else:
                if float(row["High"]) >= float(position["stop_loss_price"]):
                    positions_to_close.append((str(position["id"]), float(position["stop_loss_price"]), "STOP_LOSS_HIT"))
                elif float(row["Low"]) <= float(position["take_profit_price"]):
                    positions_to_close.append((str(position["id"]), float(position["take_profit_price"]), "TAKE_PROFIT_HIT"))

        for position_id, exit_price, reason in positions_to_close:
            if any(position["id"] == position_id for position in risk_manager.open_positions):
                risk_manager.close_position(position_id, exit_price, reason)

    def simulate_period(self, params: dict[str, Any], start_date: str, end_date: str) -> dict[str, Any]:
        risk_manager = CompetitionRiskManager(INITIAL_CAPITAL)
        risk_manager.daily_stop_loss = float(params["risk"]["daily_stop_loss"])
        risk_manager.daily_take_profit = float(params["risk"]["daily_take_profit"])
        risk_manager.per_trade_stop_loss = float(params["risk"]["per_trade_stop_loss"])
        risk_manager.per_trade_take_profit = float(params["risk"]["per_trade_take_profit"])
        risk_manager.max_position_pct = float(params["risk"]["max_position_pct"])

        technical_analyzer = TechnicalAnalyzer(
            rsi_oversold=float(params["rsi_oversold"]),
            rsi_overbought=float(params["rsi_overbought"]),
            weights=params["ta_weights"],
        )
        ensemble = EnsembleSignalCombiner(config=params["ensemble_config"])

        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        trading_days = self.available_calendar[(self.available_calendar >= start_ts) & (self.available_calendar <= end_ts)]

        equity_curve: list[float] = []
        daily_records: list[dict[str, Any]] = []

        # Sentiment uses a returns-based momentum proxy here because historical FinBERT news is unavailable.
        for current_date in trading_days:
            daily_rows: dict[str, pd.Series] = {}
            for ticker in ALL_TICKERS:
                frame = self.data[ticker]
                if current_date in frame.index:
                    daily_rows[ticker] = frame.loc[current_date]

            if not daily_rows:
                continue

            ta_signals = self._compute_ta_signals(technical_analyzer, current_date)
            sentiment_signals = self._compute_sentiment_proxy(current_date)
            garch_forecasts = self._compute_fast_vol_forecasts(
                current_date,
                capital=risk_manager.capital,
                max_position_pct=risk_manager.max_position_pct,
                vol_multipliers=params["ensemble_config"]["vol_regime_multipliers"],
            )
            corr_matrix = self._compute_correlation_matrix(current_date)

            decisions = ensemble.generate_decisions(
                ta_signals=ta_signals,
                sentiment_signals=sentiment_signals,
                garch_forecasts=garch_forecasts,
                risk_manager=risk_manager,
                corr_matrix=corr_matrix,
            )

            existing_tickers = {str(position["ticker"]) for position in risk_manager.open_positions}
            for decision in decisions:
                ticker = decision["ticker"]
                if ticker in existing_tickers or ticker not in daily_rows:
                    continue
                entry_price = float(daily_rows[ticker]["Open"])
                if entry_price <= 0:
                    continue
                try:
                    position = risk_manager.open_position(ticker, decision["direction"], decision["size_dollars"], entry_price)
                    position["entry_time"] = current_date.to_pydatetime()
                    existing_tickers.add(ticker)
                except ValueError:
                    continue

            self._apply_intraday_stops(risk_manager, daily_rows)

            combined_signals = ensemble.combine_signals(ta_signals, sentiment_signals)
            filtered_signals = ensemble.apply_vol_filter(combined_signals, garch_forecasts)
            exit_decisions = ensemble.get_exit_decisions(
                risk_manager.open_positions,
                filtered_signals,
                current_time=current_date.to_pydatetime(),
            )
            for exit_decision in exit_decisions:
                ticker = exit_decision["ticker"]
                if ticker not in daily_rows:
                    continue
                if any(position["id"] == exit_decision["position_id"] for position in risk_manager.open_positions):
                    risk_manager.close_position(exit_decision["position_id"], float(daily_rows[ticker]["Close"]), exit_decision["reason"])

            for position in risk_manager.open_positions:
                ticker = str(position["ticker"])
                if ticker in daily_rows:
                    position["current_price"] = float(daily_rows[ticker]["Close"])

            summary = risk_manager.end_of_day()
            end_of_day_equity = risk_manager.capital + float(summary["unrealized_pnl"])
            equity_curve.append(end_of_day_equity)
            daily_records.append(summary)

        if not daily_records:
            return {
                "total_points": 0,
                "total_pnl": 0.0,
                "active_days": 0,
                "max_drawdown": 0.0,
                "win_rate": 0.0,
                "avg_daily_pnl": 0.0,
                "worst_day_pnl": 0.0,
                "daily_history": [],
            }

        equity_index = pd.DatetimeIndex([record["date"] for record in daily_records])
        equity_series = pd.Series(equity_curve, index=equity_index, dtype=float)
        try:
            drawdowns = vbt.Drawdowns.from_ts(equity_series)
            max_dd_pct = abs(float(drawdowns.max_drawdown()))
            max_drawdown = max_dd_pct * float(equity_series.max())
        except Exception:
            running_max = equity_series.cummax()
            dollar_drawdown = running_max - equity_series
            max_drawdown = float(dollar_drawdown.max())

        total_trades = len(risk_manager.trade_history)
        winning_trades = sum(1 for trade in risk_manager.trade_history if float(trade.get("pnl", 0.0)) > 0)
        total_day_pnls = [float(record["total_day_pnl"]) for record in daily_records]

        return {
            "total_points": int(risk_manager.total_points),
            "total_pnl": float(risk_manager.total_pnl),
            "active_days": int(risk_manager.active_days),
            "max_drawdown": float(max_drawdown),
            "win_rate": float(winning_trades / total_trades) if total_trades else 0.0,
            "avg_daily_pnl": float(np.mean(total_day_pnls)) if total_day_pnls else 0.0,
            "worst_day_pnl": float(min(total_day_pnls)) if total_day_pnls else 0.0,
            "daily_history": daily_records,
        }

    def objective(self, trial: optuna.Trial) -> float:
        params = self._sample_params(trial)
        period_scores: list[float] = []
        penalties = 0.0

        for step_index, resolved_period in enumerate(self.resolved_train_periods):
            result = self.simulate_period(params, *resolved_period)
            period_scores.append(float(result["total_points"]))

            period_start = pd.Timestamp(resolved_period[0])
            period_end = pd.Timestamp(resolved_period[1])
            required_active_days = max(1, int(round(10 * (((period_end - period_start).days + 1) / 30))))

            if float(result["worst_day_pnl"]) < -500:
                penalties -= 2000
            if int(result["active_days"]) < required_active_days:
                penalties -= 1000
            if float(result["max_drawdown"]) > 2000:
                penalties -= 1500

            intermediate_score = float(np.mean(period_scores)) + penalties
            trial.report(intermediate_score, step=step_index)
            if trial.should_prune():
                raise optuna.TrialPruned()

        average_points = float(np.mean(period_scores)) if period_scores else -5000.0
        score = average_points + penalties
        trial.set_user_attr("normalized_params", self._serialize_json(params))
        return score

    def optimize(self, n_trials: int = 500, n_jobs: int = 2) -> dict[str, Any]:
        parallel_jobs = max(1, min(n_jobs, os.cpu_count() or n_jobs))
        startup_trials = min(max(10, n_trials // 20), 25)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=startup_trials,
                n_warmup_steps=1,
                interval_steps=1,
            ),
        )

        study.optimize(
            self.objective,
            n_trials=n_trials,
            n_jobs=parallel_jobs,
            show_progress_bar=parallel_jobs == 1,
        )

        best_params = self._build_parameter_set(study.best_params)
        validation_results = self.simulate_period(best_params, *self.resolved_validation_period)
        self.last_validation_results = validation_results

        logger.info("=== VALIDATION RESULTS ===")
        for key, value in validation_results.items():
            if key != "daily_history":
                logger.info("{}: {}", key, value)

        OPTIMIZED_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        OPTIMIZED_PARAMS_PATH.write_text(
            json.dumps(self._serialize_json(best_params), indent=2),
            encoding="utf-8",
        )

        STUDY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(study, STUDY_OUTPUT_PATH)

        VALIDATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        VALIDATION_RESULTS_PATH.write_text(
            json.dumps(self._serialize_json(validation_results), indent=2),
            encoding="utf-8",
        )

        report = self.generate_report(study)
        REPORT_OUTPUT_PATH.write_text(report, encoding="utf-8")

        return {
            "best_params": best_params,
            "best_train_score": float(study.best_value),
            "validation_results": validation_results,
            "n_trials": n_trials,
        }

    def generate_report(self, study: optuna.Study) -> str:
        best_params = self._build_parameter_set(study.best_params)
        importance = optuna.importance.get_param_importances(study)
        top_trials = sorted((trial for trial in study.trials if trial.value is not None), key=lambda trial: float(trial.value), reverse=True)[:10]

        lines = [
            "Competition Optimization Report",
            "",
            "Best Parameters:",
            json.dumps(self._serialize_json(best_params), indent=2),
            "",
            f"Best Training Score: {study.best_value}",
            f"Resolved Training Periods: {self.resolved_train_periods}",
            f"Resolved Validation Period: {self.resolved_validation_period}",
            "",
            "Top 10 Trials:",
        ]

        for trial in top_trials:
            lines.append(f"Trial {trial.number}: value={trial.value:.2f} params={trial.params}")

        lines.extend([
            "",
            "Parameter Importance:",
        ])
        for name, score in importance.items():
            lines.append(f"{name}: {score:.4f}")

        lines.extend([
            "",
            "Training vs Validation:",
            f"Best Train Score: {study.best_value:.2f}",
            f"Validation Results: {json.dumps(self._serialize_json(self.last_validation_results or {}), indent=2)}",
            "",
            "Deployment Recommendation:",
            "Use optimized_params.json for live trading. Sentiment is backtested with a returns-based proxy, so live FinBERT may justify slightly higher sentiment weight than optimization suggests.",
        ])

        return "\n".join(lines)


def backtest_signals(price_data: pd.DataFrame, signals: pd.Series) -> pd.DataFrame:
    if price_data.empty or signals.empty or "Close" not in price_data.columns:
        return pd.DataFrame(columns=["strategy_returns", "equity_curve"])

    aligned_signals = signals.reindex(price_data.index).fillna(0.0)
    returns = price_data["Close"].pct_change().fillna(0.0)
    strategy_returns = returns * aligned_signals.shift(1).fillna(0.0)
    equity_curve = (1 + strategy_returns).cumprod()
    return pd.DataFrame({"strategy_returns": strategy_returns, "equity_curve": equity_curve})


if __name__ == "__main__":
    historical_data = load_all_historical(HISTORICAL_DATA_DIR)
    backtester = CompetitionBacktester(historical_data, use_fast_vol_proxy=True)
    results = backtester.optimize(n_trials=20, n_jobs=2)

    print("Best params:")
    print(json.dumps(backtester._serialize_json(results["best_params"]), indent=2))
    print("\nValidation results:")
    print(json.dumps(backtester._serialize_json(results["validation_results"]), indent=2))