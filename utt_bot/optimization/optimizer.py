from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

import joblib
from loguru import logger
import numpy as np
import optuna
import pandas as pd
from scipy.stats import percentileofscore
import vectorbt as vbt

from config.settings import (
    ALL_TICKERS,
    COMPETITION_DAYS,
    HISTORICAL_DATA_DIR,
    INITIAL_CAPITAL,
    LIVE_VOL_SIGNAL_MULTIPLIER_EXTREME_FLOOR,
    LIVE_VOL_SIGNAL_MULTIPLIER_HIGH_FLOOR,
    LIVE_VOL_SIGNAL_MULTIPLIER_UNKNOWN_FLOOR,
    MIN_ACTIVE_DAYS,
    PROJECT_ROOT,
    STRATEGY_PROFILES,
    TICKER_MAP,
)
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
DEPLOYMENT_ESTIMATE_PATH = PROJECT_ROOT / "optimization" / "deployment_estimate.json"
OPTIMIZATION_PROGRESS_PATH = PROJECT_ROOT / "optimization" / "optimization_progress.json"
BEST_CHECKPOINT_PARAMS_PATH = PROJECT_ROOT / "optimization" / "best_params_checkpoint.json"

DEPLOYMENT_WINDOW_DAYS = COMPETITION_DAYS
DEPLOYMENT_WINDOW_STEP_DAYS = COMPETITION_DAYS
DEPLOYMENT_OPTIMIZATION_WINDOWS = 5
DEPLOYMENT_HOLDOUT_WINDOWS = 3

# Slippage model: 5 basis points per trade (entry + exit) to penalise
# unrealistic fills in the backtester and reduce overfitting.
SLIPPAGE_PCT = 0.0005


class CompetitionBacktester:
    def __init__(
        self,
        data: dict[str, pd.DataFrame],
        use_fast_vol_proxy: bool = True,
        objective_mode: str = "train_score",
    ) -> None:
        self.data = {ticker: frame.sort_index().copy() for ticker, frame in data.items()}
        self.use_fast_vol_proxy = use_fast_vol_proxy
        self.objective_mode = objective_mode
        self._indicator_builder = TechnicalAnalyzer()
        self.precomputed_indicators: dict[str, pd.DataFrame] = {}
        self.sentiment_proxy: dict[str, pd.Series] = {}
        self.rolling_vol_proxy: dict[str, pd.Series] = {}
        self.last_validation_results: dict[str, Any] | None = None
        self.last_deployment_estimate: dict[str, Any] | None = None

        all_dates: set[pd.Timestamp] = set()
        for ticker, frame in self.data.items():
            indicators = self._indicator_builder.compute_indicators(frame)
            self.precomputed_indicators[ticker] = indicators
            close = indicators["Close"] if "Close" in indicators.columns else frame["Close"]

            # Regime-aware sentiment proxy that captures uncertainty patterns.
            # FinBERT in live trading captures: (1) trend-confirming headlines,
            # (2) fear/greed extremes for contrarian plays, (3) vol-spike
            # opportunities when news creates panic/euphoria.
            returns = frame["Returns"].fillna(0.0)
            momentum_5d = close.pct_change(5).fillna(0.0)
            momentum_1d = close.pct_change(1).fillna(0.0)
            rolling_vol = returns.rolling(window=20).std(ddof=0).fillna(returns.std())

            # Contrarian: extreme 5-day moves generate opposing headlines
            contrarian = -np.tanh(momentum_5d * 15.0) * 0.25
            # Trend: moderate 1-day moves generate confirming headlines
            trend = np.tanh(momentum_1d * 8.0) * 0.55
            # Uncertainty signal: when vol spikes, FinBERT picks up
            # fear/panic headlines → strong directional sentiment.
            # High vol + positive momentum = buying opportunity (fear overdone)
            # High vol + negative momentum = selling pressure (more pain ahead)
            vol_zscore = ((rolling_vol - rolling_vol.rolling(60).mean()) / rolling_vol.rolling(60).std().clip(lower=1e-8)).fillna(0.0)
            uncertainty_signal = np.tanh(momentum_1d * 12.0) * np.clip(vol_zscore * 0.4, -0.5, 0.5)

            sentiment = np.tanh(trend + contrarian + uncertainty_signal * 0.20)
            self.sentiment_proxy[ticker] = pd.Series(sentiment, index=frame.index, dtype=float)
            self.rolling_vol_proxy[ticker] = rolling_vol
            all_dates.update(pd.Timestamp(index_value) for index_value in frame.index)

        self.available_calendar = pd.DatetimeIndex(sorted(all_dates))
        self.resolved_train_periods = [self._resolve_period_window(period, index) for index, period in enumerate(TRAIN_PERIODS)]
        self.resolved_validation_period = self._resolve_period_window(VALIDATION_PERIOD, None, validation=True)
        (
            self.resolved_deploy_optimization_windows,
            self.resolved_deploy_holdout_windows,
        ) = self._build_deployment_windows(
            window_days=DEPLOYMENT_WINDOW_DAYS,
            step_days=DEPLOYMENT_WINDOW_STEP_DAYS,
            optimization_window_count=DEPLOYMENT_OPTIMIZATION_WINDOWS,
            holdout_window_count=DEPLOYMENT_HOLDOUT_WINDOWS,
        )

    def _build_deployment_windows(
        self,
        window_days: int,
        step_days: int,
        optimization_window_count: int,
        holdout_window_count: int,
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        if self.available_calendar.empty:
            return [self.resolved_validation_period], [self.resolved_validation_period]

        total_windows = max(1, optimization_window_count) + max(1, holdout_window_count)
        windows: list[tuple[str, str]] = []
        anchor_end = self.available_calendar[-1]
        attempts = 0
        min_observations = max(20, window_days // 2)

        while len(windows) < total_windows and attempts < total_windows * 8:
            start_candidate = anchor_end - pd.Timedelta(days=max(window_days - 1, 1))
            available = self.available_calendar[
                (self.available_calendar >= start_candidate) & (self.available_calendar <= anchor_end)
            ]
            if len(available) >= min_observations:
                windows.append((str(available[0].date()), str(available[-1].date())))
            anchor_end = anchor_end - pd.Timedelta(days=max(step_days, 1))
            attempts += 1

        windows = list(reversed(windows))
        if len(windows) < 2:
            logger.warning(
                "Insufficient recent windows for deployment scoring. Falling back to validation window {}.",
                self.resolved_validation_period,
            )
            return [self.resolved_validation_period], [self.resolved_validation_period]

        holdout_count = min(max(1, holdout_window_count), max(1, len(windows) - 1))
        optimization_windows = windows[:-holdout_count]
        holdout_windows = windows[-holdout_count:]
        if not optimization_windows:
            optimization_windows = windows[:-1]
            holdout_windows = windows[-1:]

        logger.info(
            "Deployment scoring windows prepared: optimization={} holdout={}",
            optimization_windows,
            holdout_windows,
        )
        return optimization_windows, holdout_windows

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
    def _profile_override(raw_params: dict[str, Any], profile_name: str) -> dict[str, float]:
        base_profile = STRATEGY_PROFILES[profile_name]
        base_threshold = float(base_profile["signal_threshold_buy"])
        base_position_pct = float(base_profile["max_position_pct"])
        threshold_scale = float(raw_params.get(f"{profile_name}_threshold_scale", 1.0))
        size_scale = float(raw_params.get(f"{profile_name}_size_scale", 1.0))
        return {
            "signal_threshold_buy": max(0.05, min(0.60, base_threshold * threshold_scale)),
            "max_position_pct": max(0.02, min(0.35, base_position_pct * size_scale)),
        }

    def _build_profile_overrides(self, raw_params: dict[str, Any]) -> dict[str, dict[str, float]]:
        return {
            profile_name: self._profile_override(raw_params, profile_name)
            for profile_name in STRATEGY_PROFILES
        }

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

    @staticmethod
    def _weighted_mean(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        weights = np.arange(1, len(values) + 1, dtype=float)
        return float(np.average(np.asarray(values, dtype=float), weights=weights))

    def _score_deploy_window(self, result: dict[str, Any]) -> float:
        total_points = float(result["total_points"])
        active_days = float(result["active_days"])
        total_pnl = float(result["total_pnl"])
        max_drawdown = float(result["max_drawdown"])
        worst_day_pnl = float(result["worst_day_pnl"])
        win_rate = float(result["win_rate"])

        score = total_points

        # Active days: hard requirement for competition (need >=10)
        if active_days < MIN_ACTIVE_DAYS:
            score -= (MIN_ACTIVE_DAYS - active_days) * 600.0

        # Catastrophic day penalty: scoring is extremely asymmetric
        # -$500 = -1000 pts, -$1000 = -8310 pts. One bad day destroys days of gains.
        if worst_day_pnl < -300.0:
            score -= (abs(worst_day_pnl) - 300.0) * 2.0
        if worst_day_pnl < -600.0:
            score -= (abs(worst_day_pnl) - 600.0) * 3.0  # extra penalty for extreme days

        # Drawdown penalty
        if max_drawdown > 1500.0:
            score -= (max_drawdown - 1500.0) * 0.8

        # PnL floor
        if total_pnl < -1000.0:
            score -= (abs(total_pnl) - 1000.0) * 0.3

        # Win rate: at least break-even on trade count
        if win_rate < 0.30:
            score -= (0.30 - win_rate) * 400.0

        # Consistency bonus: reward per-day point contribution
        daily_history = result.get("daily_history", [])
        if daily_history:
            day_pnls = [float(d.get("total_day_pnl", 0.0)) for d in daily_history]
            positive_days = sum(1 for p in day_pnls if p > 100)
            score += positive_days * 30.0  # reward days above $100 threshold

        return float(score)

    def _simulate_windows(self, params: dict[str, Any], windows: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
        window_results: list[dict[str, Any]] = []
        for index, (start_date, end_date) in enumerate(windows, start=1):
            result = self.simulate_period(params, start_date, end_date)
            result["window_index"] = index
            result["window_start"] = start_date
            result["window_end"] = end_date
            result["objective_score"] = self._score_deploy_window(result)
            window_results.append(result)
        return window_results

    def _summarize_window_results(self, window_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not window_results:
            return {
                "window_count": 0,
                "mean_points": 0.0,
                "weighted_mean_points": 0.0,
                "median_points": 0.0,
                "p25_points": 0.0,
                "p75_points": 0.0,
                "min_points": 0.0,
                "max_points": 0.0,
                "mean_active_days": 0.0,
                "active_day_target_hit_rate": 0.0,
                "mean_total_pnl": 0.0,
                "mean_max_drawdown": 0.0,
                "mean_worst_day_pnl": 0.0,
                "mean_win_rate": 0.0,
                "mean_objective_score": 0.0,
                "weighted_mean_objective_score": 0.0,
                "objective_score_std": 0.0,
            }

        points = np.asarray([float(result["total_points"]) for result in window_results], dtype=float)
        active_days = np.asarray([float(result["active_days"]) for result in window_results], dtype=float)
        total_pnl = np.asarray([float(result["total_pnl"]) for result in window_results], dtype=float)
        max_drawdown = np.asarray([float(result["max_drawdown"]) for result in window_results], dtype=float)
        worst_day_pnl = np.asarray([float(result["worst_day_pnl"]) for result in window_results], dtype=float)
        win_rate = np.asarray([float(result["win_rate"]) for result in window_results], dtype=float)
        objective_scores = np.asarray([float(result["objective_score"]) for result in window_results], dtype=float)

        return {
            "window_count": len(window_results),
            "mean_points": float(np.mean(points)),
            "weighted_mean_points": self._weighted_mean(points.tolist()),
            "median_points": float(np.median(points)),
            "p25_points": float(np.percentile(points, 25)),
            "p75_points": float(np.percentile(points, 75)),
            "min_points": float(np.min(points)),
            "max_points": float(np.max(points)),
            "mean_active_days": float(np.mean(active_days)),
            "active_day_target_hit_rate": float(np.mean(active_days >= MIN_ACTIVE_DAYS)),
            "mean_total_pnl": float(np.mean(total_pnl)),
            "mean_max_drawdown": float(np.mean(max_drawdown)),
            "mean_worst_day_pnl": float(np.mean(worst_day_pnl)),
            "mean_win_rate": float(np.mean(win_rate)),
            "mean_objective_score": float(np.mean(objective_scores)),
            "weighted_mean_objective_score": self._weighted_mean(objective_scores.tolist()),
            "objective_score_std": float(np.std(objective_scores, ddof=0)),
        }

    def _build_deployment_estimate(self, params: dict[str, Any]) -> dict[str, Any]:
        optimization_results = self._simulate_windows(params, self.resolved_deploy_optimization_windows)
        holdout_results = self._simulate_windows(params, self.resolved_deploy_holdout_windows)

        optimization_summary = self._summarize_window_results(optimization_results)
        holdout_summary = self._summarize_window_results(holdout_results)
        estimate_source = holdout_summary if holdout_results else optimization_summary

        return {
            "objective_mode": self.objective_mode,
            "competition_window_days": DEPLOYMENT_WINDOW_DAYS,
            "optimization_windows": self._serialize_json(optimization_results),
            "holdout_windows": self._serialize_json(holdout_results),
            "optimization_summary": self._serialize_json(optimization_summary),
            "holdout_summary": self._serialize_json(holdout_summary),
            "predicted_deploy_score": {
                "expected_points": int(round(float(estimate_source.get("mean_points", 0.0)))),
                "conservative_points": int(round(float(estimate_source.get("p25_points", 0.0)))),
                "optimistic_points": int(round(float(estimate_source.get("p75_points", 0.0)))),
                "expected_active_days": float(estimate_source.get("mean_active_days", 0.0)),
                "active_day_target_hit_rate": float(estimate_source.get("active_day_target_hit_rate", 0.0)),
                "expected_total_pnl": float(estimate_source.get("mean_total_pnl", 0.0)),
                "expected_max_drawdown": float(estimate_source.get("mean_max_drawdown", 0.0)),
                "sample_count": int(estimate_source.get("window_count", 0)),
            },
            "scoring_assumption": (
                "Uses CompetitionRiskManager.end_of_day(), where total_day_pnl equals realized_pnl plus total outstanding "
                "unrealized PnL from entry, matching the bot's internal live scoring path."
            ),
        }

    def _build_deploy_validation_payload(
        self,
        deployment_estimate: dict[str, Any],
        best_objective_score: float,
    ) -> dict[str, Any]:
        holdout_windows = deployment_estimate.get("holdout_windows", [])
        representative_holdout = dict(holdout_windows[-1]) if isinstance(holdout_windows, list) and holdout_windows else {}
        return {
            "objective_mode": self.objective_mode,
            "best_objective_score": float(best_objective_score),
            "resolved_validation_period": self.resolved_validation_period,
            "resolved_deploy_optimization_windows": list(self.resolved_deploy_optimization_windows),
            "resolved_deploy_holdout_windows": list(self.resolved_deploy_holdout_windows),
            "optimization_summary": deployment_estimate.get("optimization_summary", {}),
            "holdout_summary": deployment_estimate.get("holdout_summary", {}),
            "predicted_deploy_score": deployment_estimate.get("predicted_deploy_score", {}),
            "representative_last_holdout_window": representative_holdout,
            "scoring_assumption": deployment_estimate.get("scoring_assumption", ""),
        }

    def _build_progress_payload(self, study: optuna.Study) -> dict[str, Any]:
        state_counts = {
            "complete": 0,
            "pruned": 0,
            "fail": 0,
            "running": 0,
            "waiting": 0,
        }
        for trial in study.trials:
            state_name = str(trial.state.name).lower()
            state_counts[state_name] = state_counts.get(state_name, 0) + 1

        payload: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "objective_mode": self.objective_mode,
            "resolved_validation_period": self.resolved_validation_period,
            "resolved_deploy_optimization_windows": list(self.resolved_deploy_optimization_windows),
            "resolved_deploy_holdout_windows": list(self.resolved_deploy_holdout_windows),
            "trial_counts": state_counts,
            "completed_trials": state_counts.get("complete", 0),
            "total_trials_seen": len(study.trials),
        }

        try:
            best_trial = study.best_trial
        except ValueError:
            return payload

        payload.update(
            {
                "best_trial_number": int(best_trial.number),
                "best_objective_score": float(study.best_value),
                "best_params": self._serialize_json(self._build_parameter_set(best_trial.params)),
                "best_trial_user_attrs": self._serialize_json(dict(best_trial.user_attrs)),
            }
        )
        return payload

    def _write_intermediate_progress(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        progress_payload = self._build_progress_payload(study)
        OPTIMIZATION_PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
        OPTIMIZATION_PROGRESS_PATH.write_text(
            json.dumps(self._serialize_json(progress_payload), indent=2),
            encoding="utf-8",
        )

        should_dump_study = (trial.number + 1) % 10 == 0
        try:
            best_trial = study.best_trial
        except ValueError:
            best_trial = None

        if best_trial is not None and trial.state == optuna.trial.TrialState.COMPLETE and best_trial.number == trial.number:
            should_dump_study = True
            BEST_CHECKPOINT_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
            BEST_CHECKPOINT_PARAMS_PATH.write_text(
                json.dumps(self._serialize_json(self._build_parameter_set(best_trial.params)), indent=2),
                encoding="utf-8",
            )

        if should_dump_study:
            STUDY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(study, STUDY_OUTPUT_PATH)

    def _build_parameter_set(self, raw_params: dict[str, Any]) -> dict[str, Any]:
        ensemble_weights = self._normalize_weight_group(
            {
                "ta_weight": float(raw_params["ta_weight"]),
                "sentiment_weight": float(raw_params["sentiment_weight"]),
            }
        )
        min_confidence = max(0.05, min(0.25, float(raw_params.get("min_confidence", 0.2))))
        max_correlated_positions = max(2, int(raw_params.get("max_correlated_positions", 2)))

        return {
            "ensemble_config": {
                "ta_weight": ensemble_weights["ta_weight"],
                "sentiment_weight": ensemble_weights["sentiment_weight"],
                "min_confidence": min_confidence,
                "ta_live_multiplier": float(raw_params.get("ta_live_multiplier", 1.0)),
                "sentiment_live_multiplier": float(raw_params.get("sentiment_live_multiplier", 0.6)),
                "vol_regime_multipliers": {
                    "low_vol": float(raw_params["vol_mult_low"]),
                    "normal_vol": float(raw_params["vol_mult_normal"]),
                    "high_vol": max(float(raw_params["vol_mult_high"]), LIVE_VOL_SIGNAL_MULTIPLIER_HIGH_FLOOR),
                    "extreme_vol": max(
                        float(raw_params["vol_mult_extreme"]),
                        LIVE_VOL_SIGNAL_MULTIPLIER_EXTREME_FLOOR,
                    ),
                    "unknown": LIVE_VOL_SIGNAL_MULTIPLIER_UNKNOWN_FLOOR,
                },
                "correlation_damping": True,
                "max_correlated_positions": max_correlated_positions,
                "inactivity_start_hours": float(raw_params.get("inactivity_start_hours", 4.0)),
                "inactivity_reduction_per_hour": float(raw_params.get("inactivity_reduction_per_hour", 0.10)),
                "inactivity_max_reduction": float(raw_params.get("inactivity_max_reduction", 0.40)),
                "profile_overrides": self._build_profile_overrides(raw_params),
            },
            "risk": {
                "daily_stop_loss": float(raw_params["daily_stop_loss"]),
                "daily_take_profit": float(raw_params["daily_take_profit"]),
                "max_position_pct": float(raw_params["max_position_pct"]),
                "max_open_trades": int(raw_params.get("max_open_trades", 5)),
            },
        }

    def _sample_params(self, trial: optuna.Trial) -> dict[str, Any]:
        raw_params = {
            "ta_weight": trial.suggest_float("ta_weight", 0.2, 0.7),
            "sentiment_weight": trial.suggest_float("sentiment_weight", 0.2, 0.7),
            "min_confidence": trial.suggest_float("min_confidence", 0.05, 0.25),
            "ta_live_multiplier": trial.suggest_float("ta_live_multiplier", 0.85, 1.20),
            "sentiment_live_multiplier": trial.suggest_float("sentiment_live_multiplier", 0.65, 1.10),
            "daily_stop_loss": trial.suggest_float("daily_stop_loss", -600, -150),
            "daily_take_profit": trial.suggest_float("daily_take_profit", 300, 1500),
            "max_position_pct": trial.suggest_float("max_position_pct", 0.08, 0.40),
            "max_open_trades": trial.suggest_int("max_open_trades", 5, 15),
            "vol_mult_low": trial.suggest_float("vol_mult_low", 1.0, 1.6),
            "vol_mult_normal": trial.suggest_float("vol_mult_normal", 0.85, 1.30),
            "vol_mult_high": trial.suggest_float("vol_mult_high", LIVE_VOL_SIGNAL_MULTIPLIER_HIGH_FLOOR, 1.1),
            "vol_mult_extreme": trial.suggest_float(
                "vol_mult_extreme",
                LIVE_VOL_SIGNAL_MULTIPLIER_EXTREME_FLOOR,
                0.95,
            ),
            "max_correlated_positions": trial.suggest_int("max_correlated_positions", 2, 6),
            "inactivity_start_hours": trial.suggest_float("inactivity_start_hours", 1.0, 6.0),
            "inactivity_reduction_per_hour": trial.suggest_float("inactivity_reduction_per_hour", 0.05, 0.18),
            "inactivity_max_reduction": trial.suggest_float("inactivity_max_reduction", 0.25, 0.80),
        }

        for profile_name in STRATEGY_PROFILES:
            raw_params[f"{profile_name}_threshold_scale"] = trial.suggest_float(
                f"{profile_name}_threshold_scale",
                0.40,
                1.15,
            )
            raw_params[f"{profile_name}_size_scale"] = trial.suggest_float(
                f"{profile_name}_size_scale",
                0.70,
                3.0,
            )

        return self._build_parameter_set(raw_params)

    def _compute_ta_signals(self, current_date: pd.Timestamp) -> dict[str, float]:
        signals: dict[str, float] = {}
        for ticker in ALL_TICKERS:
            history = self.precomputed_indicators[ticker][self.precomputed_indicators[ticker].index < current_date]
            if len(history) < 2:
                signals[ticker] = 0.0
                continue

            profile_name = str(TICKER_MAP.get(ticker, {}).get("strategy_profile", "broad_market"))
            profile = STRATEGY_PROFILES.get(profile_name, STRATEGY_PROFILES["broad_market"])
            profile_analyzer = TechnicalAnalyzer(
                rsi_oversold=float(profile["rsi_oversold"]),
                rsi_overbought=float(profile["rsi_overbought"]),
                weights=profile["ta_weights"] if isinstance(profile.get("ta_weights"), dict) else None,
            )
            signals[ticker] = float(profile_analyzer.compute_signal(history))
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
        del vol_multipliers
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
            leverage = abs(float(TICKER_MAP.get(ticker, {}).get("leverage", 1.0)))
            if leverage > 1.0:
                max_risk_dollars = max_risk_dollars / leverage

            position_dollars = 0.0 if daily_vol <= 0 else min(max_risk_dollars / daily_vol, capital * max_position_pct)
            forecasts[ticker] = {
                "ticker": ticker,
                "daily_vol": daily_vol,
                "annual_vol": float(daily_vol * np.sqrt(252)),
                "vol_percentile": percentile,
                "regime": regime,
                "position_dollars": float(position_dollars),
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
                    positions_to_close.append((str(position["id"]), float(position["stop_loss_price"]) * (1.0 - SLIPPAGE_PCT), "STOP_LOSS_HIT"))
                elif float(row["High"]) >= float(position["take_profit_price"]):
                    positions_to_close.append((str(position["id"]), float(position["take_profit_price"]) * (1.0 - SLIPPAGE_PCT), "TAKE_PROFIT_HIT"))
            else:
                if float(row["High"]) >= float(position["stop_loss_price"]):
                    positions_to_close.append((str(position["id"]), float(position["stop_loss_price"]) * (1.0 + SLIPPAGE_PCT), "STOP_LOSS_HIT"))
                elif float(row["Low"]) <= float(position["take_profit_price"]):
                    positions_to_close.append((str(position["id"]), float(position["take_profit_price"]) * (1.0 + SLIPPAGE_PCT), "TAKE_PROFIT_HIT"))

        for position_id, exit_price, reason in positions_to_close:
            if any(position["id"] == position_id for position in risk_manager.open_positions):
                risk_manager.close_position(position_id, exit_price, reason)

    def simulate_period(self, params: dict[str, Any], start_date: str, end_date: str) -> dict[str, Any]:
        risk_config = params.get("risk", {})
        risk_manager = CompetitionRiskManager(
            INITIAL_CAPITAL,
            daily_stop_loss=float(risk_config.get("daily_stop_loss", -350)),
            daily_take_profit=float(risk_config.get("daily_take_profit", 350)),
            max_position_pct=float(risk_config.get("max_position_pct", 0.15)),
            max_open_trades=int(risk_config.get("max_open_trades", 5)),
            notifications_enabled=False,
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

            ta_signals = self._compute_ta_signals(current_date)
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
                current_time=current_date.to_pydatetime(),
            )

            existing_tickers = {str(position["ticker"]) for position in risk_manager.open_positions}
            for decision in decisions:
                ticker = decision["ticker"]
                # Platform only supports buy — skip short decisions (inverse ETFs handle bearish exposure)
                if str(decision.get("direction", "long")) != "long":
                    continue
                if ticker in existing_tickers or ticker not in daily_rows:
                    continue
                entry_price = float(daily_rows[ticker]["Open"]) * (1.0 + SLIPPAGE_PCT)
                if entry_price <= 0:
                    continue
                try:
                    position = risk_manager.open_position(
                        ticker,
                        decision["direction"],
                        decision["size_dollars"],
                        entry_price,
                        stop_loss_pct=float(decision["stop_loss_pct"]),
                        take_profit_pct=float(decision["take_profit_pct"]),
                    )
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
                    risk_manager.close_position(exit_decision["position_id"], float(daily_rows[ticker]["Close"]) * (1.0 - SLIPPAGE_PCT), exit_decision["reason"])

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

    def _score_recent_points_objective(self, result: dict[str, Any]) -> float:
        total_points = float(result["total_points"])
        active_days = float(result["active_days"])
        total_pnl = float(result["total_pnl"])
        max_drawdown = float(result["max_drawdown"])
        worst_day_pnl = float(result["worst_day_pnl"])
        win_rate = float(result["win_rate"])

        score = (total_points * 4.0) + (active_days * 40.0) + (total_pnl * 0.10)
        if active_days < 10:
            score -= (10.0 - active_days) * 120.0
        if max_drawdown > 650.0:
            score -= (max_drawdown - 650.0) * 1.5
        if worst_day_pnl < -250.0:
            score -= (abs(worst_day_pnl) - 250.0) * 3.0
        if win_rate < 0.34:
            score -= (0.34 - win_rate) * 600.0
        return float(score)

    def _score_deploy_objective(self, window_scores: Sequence[float], holdout_scores: Sequence[float] | None = None) -> float:
        if not window_scores:
            return -10_000.0

        weighted_mean = self._weighted_mean([float(score) for score in window_scores])
        score_std = float(np.std(np.asarray(window_scores, dtype=float), ddof=0))
        downside = float(np.mean([max(0.0, weighted_mean - float(score)) for score in window_scores]))

        # Mild consistency penalty — we want high scores, not just stable mediocre ones
        base_score = float(weighted_mean - (score_std * 0.12) - (downside * 0.08))

        # Anti-overfitting: penalize train/holdout degradation
        if holdout_scores and len(holdout_scores) > 0:
            holdout_mean = float(np.mean(holdout_scores))
            # If holdout is close to or better than train, no penalty
            # If holdout degrades >30% from train, penalize proportionally
            if weighted_mean > 0 and holdout_mean < weighted_mean * 0.70:
                degradation_ratio = (weighted_mean - holdout_mean) / max(abs(weighted_mean), 1.0)
                base_score -= abs(weighted_mean) * degradation_ratio * 0.25

        return base_score

    def objective(self, trial: optuna.Trial) -> float:
        params = self._sample_params(trial)

        if self.objective_mode == "recent_points":
            result = self.simulate_period(params, *self.resolved_validation_period)
            score = self._score_recent_points_objective(result)
            trial.set_user_attr("recent_validation", self._serialize_json(result))
            trial.report(score, step=0)
            return score

        if self.objective_mode == "deploy_score":
            train_window_results: list[dict[str, Any]] = []
            window_scores: list[float] = []

            for step_index, (start_date, end_date) in enumerate(self.resolved_deploy_optimization_windows):
                result = self.simulate_period(params, start_date, end_date)
                result["window_start"] = start_date
                result["window_end"] = end_date
                result["objective_score"] = self._score_deploy_window(result)
                train_window_results.append(result)
                window_scores.append(float(result["objective_score"]))

                intermediate_score = self._score_deploy_objective(window_scores)
                trial.report(intermediate_score, step=step_index)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Evaluate on holdout windows for anti-overfitting
            holdout_scores: list[float] = []
            for start_date, end_date in self.resolved_deploy_holdout_windows:
                holdout_result = self.simulate_period(params, start_date, end_date)
                holdout_result["objective_score"] = self._score_deploy_window(holdout_result)
                holdout_scores.append(float(holdout_result["objective_score"]))

            score = self._score_deploy_objective(window_scores, holdout_scores=holdout_scores)
            trial.set_user_attr("deploy_train_summary", self._serialize_json(self._summarize_window_results(train_window_results)))
            trial.set_user_attr("holdout_mean", float(np.mean(holdout_scores)) if holdout_scores else 0.0)
            return score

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
        startup_trials = min(max(20, n_trials // 15), 50)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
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
            callbacks=[self._write_intermediate_progress],
            show_progress_bar=parallel_jobs == 1,
        )

        best_params = self._build_parameter_set(study.best_params)
        deployment_estimate: dict[str, Any] | None = None
        if self.objective_mode == "deploy_score":
            deployment_estimate = self._build_deployment_estimate(best_params)
            self.last_deployment_estimate = deployment_estimate
            validation_results = self._build_deploy_validation_payload(
                deployment_estimate,
                best_objective_score=float(study.best_value),
            )
        else:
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

        if deployment_estimate is not None:
            DEPLOYMENT_ESTIMATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            DEPLOYMENT_ESTIMATE_PATH.write_text(
                json.dumps(self._serialize_json(deployment_estimate), indent=2),
                encoding="utf-8",
            )

        report = self.generate_report(study)
        REPORT_OUTPUT_PATH.write_text(report, encoding="utf-8")

        return {
            "best_params": best_params,
            "best_train_score": float(study.best_value),
            "best_objective_score": float(study.best_value),
            "validation_results": validation_results,
            "n_trials": n_trials,
            "objective_mode": self.objective_mode,
            "deployment_estimate": deployment_estimate,
        }

    def generate_report(self, study: optuna.Study) -> str:
        best_params = self._build_parameter_set(study.best_params)
        top_trials = sorted((trial for trial in study.trials if trial.value is not None), key=lambda trial: float(trial.value), reverse=True)[:10]
        importance = optuna.importance.get_param_importances(study) if len(top_trials) >= 2 else {}

        lines = [
            "Competition Optimization Report",
            "",
            f"Objective Mode: {self.objective_mode}",
            "",
            "Best Parameters:",
            json.dumps(self._serialize_json(best_params), indent=2),
            "",
            f"Best Objective Score: {study.best_value}",
            f"Resolved Training Periods: {self.resolved_train_periods}",
            f"Resolved Validation Period: {self.resolved_validation_period}",
        ]

        if self.objective_mode == "deploy_score":
            lines.extend([
                f"Resolved Deployment Optimization Windows: {self.resolved_deploy_optimization_windows}",
                f"Resolved Deployment Holdout Windows: {self.resolved_deploy_holdout_windows}",
            ])

        lines.extend([
            "",
            "Top 10 Trials:",
        ])

        for trial in top_trials:
            lines.append(f"Trial {trial.number}: value={trial.value:.2f} params={trial.params}")

        lines.extend([
            "",
            "Parameter Importance:",
        ])
        if importance:
            for name, score in importance.items():
                lines.append(f"{name}: {score:.4f}")
        else:
            lines.append("Not available")

        if self.objective_mode == "deploy_score":
            lines.extend([
                "",
                "Deploy Objective vs Holdout Estimate:",
                f"Best Objective Score: {study.best_value:.2f}",
                f"Deploy Validation Payload: {json.dumps(self._serialize_json(self.last_validation_results or {}), indent=2)}",
            ])
        else:
            lines.extend([
                "",
                "Training vs Validation:",
                f"Best Train Score: {study.best_value:.2f}",
                f"Validation Results: {json.dumps(self._serialize_json(self.last_validation_results or {}), indent=2)}",
            ])

        if self.last_deployment_estimate is not None:
            lines.extend([
                "",
                "Deployment Score Estimate:",
                json.dumps(self._serialize_json(self.last_deployment_estimate), indent=2),
            ])

        lines.extend([
            "",
            "Deployment Recommendation:",
            "Use optimized_params.json for live trading only after checking the deployment estimate holdout windows. Sentiment is backtested with a returns-based proxy, so live FinBERT can still move real-world outcomes away from the estimate.",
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
    parser = argparse.ArgumentParser(description="Optimize the trading bot over the current ticker universe.")
    parser.add_argument("--n-trials", type=int, default=300, help="Number of Optuna trials to run (default: 300)")
    parser.add_argument("--n-jobs", type=int, default=2, help="Number of parallel Optuna workers (default: 2)")
    parser.add_argument(
        "--objective-mode",
        choices=("train_score", "recent_points", "deploy_score"),
        default="train_score",
        help="Optimization objective. 'recent_points' directly optimizes the latest 3-month backtest, while 'deploy_score' uses recent 30-day walk-forward windows with holdout slices to estimate deployable competition score.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        help="Loguru level to use during optimization runs (default: WARNING).",
    )
    args = parser.parse_args()

    logger.remove()
    if str(args.log_level).upper() != "NONE":
        logger.add(sys.stderr, level=str(args.log_level).upper(), backtrace=False, diagnose=False)

    historical_data = load_all_historical(HISTORICAL_DATA_DIR)
    backtester = CompetitionBacktester(
        historical_data,
        use_fast_vol_proxy=True,
        objective_mode=args.objective_mode,
    )
    results = backtester.optimize(n_trials=max(1, args.n_trials), n_jobs=max(1, args.n_jobs))

    print("Best params:")
    print(json.dumps(backtester._serialize_json(results["best_params"]), indent=2))
    print("\nValidation results:")
    print(json.dumps(backtester._serialize_json(results["validation_results"]), indent=2))