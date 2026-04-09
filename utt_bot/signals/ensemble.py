from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, TypedDict

from loguru import logger
import pandas as pd

from config.settings import (
    ALL_TICKERS,
    COMPETITION_END,
    LIVE_VOL_SIGNAL_MULTIPLIER_EXTREME_FLOOR,
    LIVE_VOL_SIGNAL_MULTIPLIER_HIGH_FLOOR,
    LIVE_VOL_SIGNAL_MULTIPLIER_UNKNOWN_FLOOR,
    PAIR_RELATIONSHIPS,
    SENTIMENT_LIVE_MULTIPLIER,
    STRATEGY_PROFILES,
    TA_LIVE_MULTIPLIER,
    TICKER_MAP,
)


class EnsembleDecision(TypedDict):
    ticker: str
    direction: str
    size_dollars: float
    signal_strength: float
    ta_component: float
    sentiment_component: float
    vol_regime: str
    strategy_profile: str
    max_holding_hours: int
    stop_loss_pct: float
    take_profit_pct: float
    reason: str
    timestamp: datetime


class ExitDecision(TypedDict):
    position_id: str
    ticker: str
    reason: str
    timestamp: datetime


class EntryDiagnostic(TypedDict):
    ticker: str
    strategy_profile: str
    ta_component: float
    sentiment_component: float
    combined_signal: float
    signal_strength: float
    buy_threshold: float
    min_confidence: float
    vol_regime: str
    size_dollars: float
    reason: str


class EnsembleSignalCombiner:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = self._normalize_config(config or {
            "ta_weight": 0.45,
            "sentiment_weight": 0.35,
            "signal_threshold_buy": 0.3,
            "signal_threshold_sell": -0.3,
            "min_confidence": 0.2,
            "vol_regime_multipliers": {
                "low_vol": 1.25,
                "normal_vol": 1.0,
                "high_vol": 0.75,
                "extreme_vol": 0.60,
                "unknown": 0.70,
            },
            "correlation_damping": True,
            "max_correlated_positions": 2,
        })
        self.shorting_allowed = False

    @staticmethod
    def _normalize_config(config: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(config)
        raw_multipliers = normalized.get("vol_regime_multipliers", {})
        multipliers = dict(raw_multipliers) if isinstance(raw_multipliers, dict) else {}
        multipliers.setdefault("low_vol", 1.25)
        multipliers.setdefault("normal_vol", 1.0)
        multipliers["high_vol"] = max(float(multipliers.get("high_vol", 0.5)), LIVE_VOL_SIGNAL_MULTIPLIER_HIGH_FLOOR)
        multipliers["extreme_vol"] = max(
            float(multipliers.get("extreme_vol", 0.15)),
            LIVE_VOL_SIGNAL_MULTIPLIER_EXTREME_FLOOR,
        )
        multipliers["unknown"] = max(
            float(multipliers.get("unknown", 0.0)),
            LIVE_VOL_SIGNAL_MULTIPLIER_UNKNOWN_FLOOR,
        )
        normalized["vol_regime_multipliers"] = multipliers
        normalized["ta_live_multiplier"] = float(normalized.get("ta_live_multiplier", TA_LIVE_MULTIPLIER))
        normalized["sentiment_live_multiplier"] = float(
            normalized.get("sentiment_live_multiplier", SENTIMENT_LIVE_MULTIPLIER)
        )
        normalized["min_confidence"] = max(0.0, min(1.0, float(normalized.get("min_confidence", 0.2))))
        normalized["max_correlated_positions"] = max(1, int(normalized.get("max_correlated_positions", 2)))
        normalized["inactivity_start_hours"] = max(0.0, float(normalized.get("inactivity_start_hours", 4.0)))
        normalized["inactivity_reduction_per_hour"] = max(
            0.0,
            float(normalized.get("inactivity_reduction_per_hour", 0.10)),
        )
        normalized["inactivity_max_reduction"] = min(
            0.8,
            max(0.0, float(normalized.get("inactivity_max_reduction", 0.40))),
        )
        raw_profile_overrides = normalized.get("profile_overrides", {})
        normalized["profile_overrides"] = (
            dict(raw_profile_overrides)
            if isinstance(raw_profile_overrides, dict)
            else {}
        )
        return normalized

    @staticmethod
    def _clamp_signal(value: float) -> float:
        return max(-1.0, min(1.0, value))

    @staticmethod
    def _asset_class(ticker: str) -> str:
        return str(TICKER_MAP.get(ticker, {}).get("asset_class", "unknown"))

    @staticmethod
    def _profile_name(ticker: str) -> str:
        return str(TICKER_MAP.get(ticker, {}).get("strategy_profile", "broad_market"))

    @classmethod
    def _profile_config(cls, ticker: str) -> tuple[str, dict[str, object]]:
        profile_name = cls._profile_name(ticker)
        profile = STRATEGY_PROFILES.get(profile_name, STRATEGY_PROFILES["broad_market"])
        return profile_name, profile

    def _resolved_profile_config(self, ticker: str) -> tuple[str, dict[str, object]]:
        profile_name, base_profile = self._profile_config(ticker)
        profile = dict(base_profile)
        raw_overrides = self.config.get("profile_overrides", {})
        if not isinstance(raw_overrides, dict):
            return profile_name, profile

        profile_override = raw_overrides.get(profile_name, {})
        if not isinstance(profile_override, dict):
            return profile_name, profile

        for key, value in profile_override.items():
            profile[key] = value
        return profile_name, profile

    # ------------------------------------------------------------------
    # Confidence-adaptive exit scaling
    # ------------------------------------------------------------------

    @staticmethod
    def _confidence_scaled_take_profit(signal_strength: float, base_tp: float) -> float:
        """More confident signal → wider take-profit to let winners run.
        Less confident → tighter target for quick, safe profit.

        Scale: 80% of base at minimum confidence, up to 250% at max confidence.
        """
        confidence = min(abs(signal_strength), 1.0)
        scale = 0.8 + 1.7 * confidence
        return float(base_tp * scale)

    @staticmethod
    def _confidence_scaled_stop_loss(signal_strength: float, base_sl: float) -> float:
        """Less confident → tighter stop loss (protect capital faster).
        More confident → allow wider stop (base_sl is a negative value).

        Scale: 60% of base (tighter) at min confidence, 100% at max.
        """
        confidence = min(abs(signal_strength), 1.0)
        scale = 0.6 + 0.4 * confidence
        return float(base_sl * scale)

    @staticmethod
    def _confidence_scaled_holding_hours(signal_strength: float, base_hours: int) -> int:
        """Less confident → shorter holding period for quick exit.
        More confident → hold up to full duration.

        Scale: 30% of base at min confidence, 100% at max. Minimum 2 hours.
        """
        confidence = min(abs(signal_strength), 1.0)
        scale = 0.3 + 0.7 * confidence
        return max(2, int(base_hours * scale))

    def combine_signals(
        self,
        ta_signals: dict[str, float],
        sentiment_signals: dict[str, float],
    ) -> dict[str, float]:
        ta_weight = float(self.config["ta_weight"]) * float(self.config.get("ta_live_multiplier", TA_LIVE_MULTIPLIER))
        sentiment_weight = float(self.config["sentiment_weight"]) * float(
            self.config.get("sentiment_live_multiplier", SENTIMENT_LIVE_MULTIPLIER)
        )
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
            forecast = garch_forecasts.get(ticker, {})
            regime = str(forecast.get("regime", "unknown"))
            base_multiplier = float(multipliers.get(regime, multipliers.get("unknown", 0.70)))

            # Regime-adaptive: when vol is high AND signal is strong, the bot has
            # an edge because it can decode uncertainty. Boost the signal instead
            # of killing it.  Only dampen when signal is weak / unclear.
            signal_confidence = abs(combined_signal)
            if regime in ("extreme_vol", "high_vol") and signal_confidence > 0.15:
                # Strong signal + high vol = opportunity.  Scale the multiplier
                # toward 1.0 proportionally to signal strength.
                opportunity_boost = min(1.0, signal_confidence / 0.4)  # 0→0 at 0.15, 1.0 at 0.4+
                multiplier = base_multiplier + (1.0 - base_multiplier) * opportunity_boost
            else:
                multiplier = base_multiplier

            filtered_signals[ticker] = self._clamp_signal(float(combined_signal) * multiplier)

        return filtered_signals

    def apply_pair_boost(self, signals: dict[str, float], prices: dict[str, float]) -> dict[str, float]:
        """Boost signals when inverse or correlated pairs confirm the direction."""
        del prices
        boosted = dict(signals)

        for ticker, relationships in PAIR_RELATIONSHIPS.items():
            if ticker not in boosted:
                continue

            my_signal = float(boosted[ticker])
            if abs(my_signal) < 0.05:
                continue

            confirmations = 0
            inverses = relationships.get("inverse", [])
            if isinstance(inverses, list):
                for inv_ticker in inverses:
                    if inv_ticker not in boosted:
                        continue
                    inv_signal = float(boosted[inv_ticker])
                    if my_signal > 0 and inv_signal < -0.05:
                        confirmations += 1
                    elif my_signal < 0 and inv_signal > 0.05:
                        confirmations += 1

            correlated = relationships.get("correlated", [])
            if isinstance(correlated, list):
                for corr_ticker in correlated:
                    if corr_ticker not in boosted:
                        continue
                    corr_signal = float(boosted[corr_ticker])
                    if my_signal > 0 and corr_signal > 0.05:
                        confirmations += 1
                    elif my_signal < 0 and corr_signal < -0.05:
                        confirmations += 1

            if confirmations > 0:
                boost = 1.0 + (confirmations * 0.25)
                boosted[ticker] = self._clamp_signal(my_signal * boost)
                if abs(boosted[ticker]) > abs(my_signal) + 0.01:
                    logger.debug(
                        "Pair boost: {} signal {:.3f} -> {:.3f} ({} confirmations)",
                        ticker,
                        my_signal,
                        boosted[ticker],
                        confirmations,
                    )

        return boosted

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

    def _check_leveraged_correlation(self, proposed: str, open_positions: list[dict[str, Any]]) -> bool:
        """Prevent buying both a leveraged ETF and its base (or its inverse).

        Exception: inverse (bear) ETFs are ALLOWED when the base is open because
        they are the only mechanism for bearish exposure on a buy-only platform.
        """
        proposed_base = TICKER_MAP.get(proposed, {}).get("base_ticker")
        proposed_direction = PAIR_RELATIONSHIPS.get(proposed, {}).get("direction")

        for position in open_positions:
            open_ticker = str(position.get("ticker", ""))
            open_base = TICKER_MAP.get(open_ticker, {}).get("base_ticker")
            open_direction = PAIR_RELATIONSHIPS.get(open_ticker, {}).get("direction")

            # Proposed inverse ETF vs its base already open → ALLOW (hedge/short proxy)
            if isinstance(proposed_base, str) and proposed_base == open_ticker and proposed_direction == "bear":
                continue
            # Proposed is the base, open position is an inverse of it → ALLOW
            if isinstance(open_base, str) and open_base == proposed and open_direction == "bear":
                continue

            if isinstance(proposed_base, str) and proposed_base == open_ticker:
                return False
            if isinstance(open_base, str) and open_base == proposed:
                return False
            if isinstance(proposed_base, str) and isinstance(open_base, str) and proposed_base == open_base:
                return False

        return True

    def _generate_decisions_and_diagnostics(
        self,
        ta_signals: dict[str, float],
        sentiment_signals: dict[str, float],
        garch_forecasts: dict[str, dict[str, Any]],
        risk_manager: Any,
        corr_matrix: pd.DataFrame,
        current_time: datetime | None = None,
    ) -> tuple[list[EnsembleDecision], list[EntryDiagnostic]]:
        now = current_time if current_time is not None else datetime.now()
        combined_signals = self.combine_signals(ta_signals, sentiment_signals)
        filtered_signals = self.apply_vol_filter(combined_signals, garch_forecasts)
        competition_end = datetime.fromisoformat(COMPETITION_END)
        if now.tzinfo is not None and competition_end.tzinfo is None:
            competition_end = competition_end.replace(tzinfo=now.tzinfo)
        days_remaining = max(1, (competition_end - now).days)
        active_days = int(getattr(risk_manager, "active_days", 0))
        active_days_needed = max(0, 10 - active_days)
        urgency_multiplier = 1.0
        if active_days_needed > 0:
            urgency_ratio = active_days_needed / max(1, days_remaining)
            if urgency_ratio >= 0.5:
                urgency_multiplier = 1.5
            elif urgency_ratio >= 0.3:
                urgency_multiplier = 1.35
            elif active_days_needed > 0:
                urgency_multiplier = 1.2
            logger.info(
                "URGENCY: Need {} active days in {} remaining days. Ratio: {:.2f}. Multiplier: {:.1f}",
                active_days_needed,
                days_remaining,
                urgency_ratio,
                urgency_multiplier,
            )

        if urgency_multiplier > 1.0:
            filtered_signals = {
                ticker: self._clamp_signal(signal * urgency_multiplier)
                for ticker, signal in filtered_signals.items()
            }

        filtered_signals = self.apply_pair_boost(filtered_signals, {})

        for ticker in list(filtered_signals.keys()):
            relationships = PAIR_RELATIONSHIPS.get(ticker, {})
            base = relationships.get("base")
            if not isinstance(base, str) or base not in filtered_signals:
                continue

            base_signal = float(filtered_signals[base])
            direction = str(relationships.get("direction", "bull"))
            own_signal = float(filtered_signals[ticker])
            if abs(own_signal) < 0.1 and abs(base_signal) > 0.10:
                derived = -base_signal if direction == "bear" else base_signal
                filtered_signals[ticker] = self._clamp_signal(derived * 0.9)
                logger.debug(
                    "Derived {} signal from {}: {:.3f} -> {:.3f}",
                    ticker,
                    base,
                    own_signal,
                    filtered_signals[ticker],
                )

        # Priority tickers get ranked higher: oil-related and commodities are
        # the best opportunities during the oil war.
        _PRIORITY_BOOST: dict[str, float] = {
            "OIL": 0.50, "UCO": 0.45, "SCO": 0.45,
            "GOLD": 0.30, "SILVER": 0.25,
            "TQQQ": 0.15, "SQQQ": 0.15, "UPRO": 0.15, "SPXU": 0.15,
        }

        def _ranking_score(ticker: str) -> float:
            base = abs(filtered_signals.get(ticker, 0.0))
            boost = _PRIORITY_BOOST.get(ticker, 0.0)
            return base + boost

        ranked_tickers = sorted(filtered_signals, key=_ranking_score, reverse=True)

        simulated_open_positions = [dict(position) for position in risk_manager.open_positions]
        decisions: list[EnsembleDecision] = []
        diagnostics: list[EntryDiagnostic] = []
        portfolio_gate_reason: str | None = None
        remaining_budget = float(risk_manager.capital) - float(risk_manager._allocated_capital(risk_manager.open_positions))

        for ticker in ranked_tickers:
            signal_strength = float(filtered_signals[ticker])
            combined_signal = float(combined_signals.get(ticker, 0.0))
            profile_name, profile = self._resolved_profile_config(ticker)
            buy_threshold = float(profile.get("signal_threshold_buy", 0.30))
            vol_regime = str(garch_forecasts.get(ticker, {}).get("regime", "unknown"))
            ta_component = float(ta_signals.get(ticker, 0.0))
            sentiment_component = float(sentiment_signals.get(ticker, 0.0))
            inactivity_start_hours = float(self.config.get("inactivity_start_hours", 4.0))
            inactivity_reduction_per_hour = float(self.config.get("inactivity_reduction_per_hour", 0.10))
            inactivity_max_reduction = float(self.config.get("inactivity_max_reduction", 0.40))

            hours_since_last_trade = float("inf")
            if hasattr(risk_manager, "trade_history") and risk_manager.trade_history:
                last_entry = risk_manager.trade_history[-1].get("entry_time")
                if isinstance(last_entry, datetime):
                    now_naive = now.replace(tzinfo=None) if now.tzinfo else now
                    entry_naive = last_entry.replace(tzinfo=None) if last_entry.tzinfo else last_entry
                    hours_since_last_trade = (now_naive - entry_naive).total_seconds() / 3600
            elif not getattr(risk_manager, "trade_history", None):
                hours_since_last_trade = float("inf")

            if hours_since_last_trade > inactivity_start_hours:
                reduction = min(
                    inactivity_max_reduction,
                    (hours_since_last_trade - inactivity_start_hours) * inactivity_reduction_per_hour,
                )
                original_threshold = buy_threshold
                buy_threshold = buy_threshold * (1.0 - reduction)
                if buy_threshold < original_threshold:
                    logger.info(
                        "Inactivity {:.0f}h -> threshold {:.3f} -> {:.3f}",
                        hours_since_last_trade,
                        original_threshold,
                        buy_threshold,
                    )

            effective_min_confidence = min(float(self.config.get("min_confidence", 0.2)), buy_threshold)
            final_size = 0.0

            if portfolio_gate_reason is None:
                can_trade, reason = risk_manager.can_open_trade()
                if not can_trade:
                    portfolio_gate_reason = f"portfolio_gate:{reason}"
                    logger.info("Decision generation stopped: {}", reason)

            if portfolio_gate_reason is not None:
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": final_size,
                        "reason": portfolio_gate_reason,
                    }
                )
                continue

            if abs(signal_strength) < effective_min_confidence:
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": final_size,
                        "reason": f"below_min_confidence({abs(signal_strength):.3f}<{effective_min_confidence:.3f})",
                    }
                )
                continue

            if signal_strength < buy_threshold and signal_strength > -buy_threshold:
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": final_size,
                        "reason": f"below_buy_threshold({abs(signal_strength):.3f}<{buy_threshold:.3f})",
                    }
                )
                continue

            direction = "long" if signal_strength > 0 else "short"

            if not self._check_leveraged_correlation(ticker, simulated_open_positions):
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": final_size,
                        "reason": "leveraged_correlation_block",
                    }
                )
                continue

            if not self.check_correlation_constraint(ticker, simulated_open_positions, corr_matrix):
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": final_size,
                        "reason": "correlation_block",
                    }
                )
                continue

            if remaining_budget < 10:
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": 0.0,
                        "reason": f"no_budget_remaining(${remaining_budget:.0f})",
                    }
                )
                continue

            garch_size = float(garch_forecasts.get(ticker, {}).get("position_dollars", 0.0))
            max_pct = float(profile.get("max_position_pct", 0.10))
            asset_max = float(risk_manager.capital) * max_pct
            position_size = min(garch_size, asset_max, remaining_budget)
            if position_size <= 0:
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": final_size,
                        "reason": "zero_position_size",
                    }
                )
                continue

            final_size = float(risk_manager.calculate_trade_size(ticker, position_size))
            if final_size <= 0:
                diagnostics.append(
                    {
                        "ticker": ticker,
                        "strategy_profile": profile_name,
                        "ta_component": ta_component,
                        "sentiment_component": sentiment_component,
                        "combined_signal": combined_signal,
                        "signal_strength": signal_strength,
                        "buy_threshold": buy_threshold,
                        "min_confidence": effective_min_confidence,
                        "vol_regime": vol_regime,
                        "size_dollars": final_size,
                        "reason": "risk_trade_size_below_50",
                    }
                )
                continue

            decision: EnsembleDecision = {
                "ticker": ticker,
                "direction": direction,
                "size_dollars": final_size,
                "signal_strength": signal_strength,
                "ta_component": ta_component,
                "sentiment_component": sentiment_component,
                "vol_regime": vol_regime,
                "strategy_profile": profile_name,
                "max_holding_hours": self._confidence_scaled_holding_hours(
                    signal_strength, int(profile.get("max_holding_hours", 24)),
                ),
                "stop_loss_pct": self._confidence_scaled_stop_loss(
                    signal_strength, float(profile.get("stop_loss_pct", -0.03)),
                ),
                "take_profit_pct": self._confidence_scaled_take_profit(
                    signal_strength, float(profile.get("take_profit_pct", 0.05)),
                ),
                "reason": f"{direction.upper()} {ticker}: TA={ta_component:.2f}, Sent={sentiment_component:.2f}, Profile={profile_name}",
                "timestamp": datetime.now(),
            }
            decisions.append(decision)
            diagnostics.append(
                {
                    "ticker": ticker,
                    "strategy_profile": profile_name,
                    "ta_component": ta_component,
                    "sentiment_component": sentiment_component,
                    "combined_signal": combined_signal,
                    "signal_strength": signal_strength,
                    "buy_threshold": buy_threshold,
                    "min_confidence": effective_min_confidence,
                    "vol_regime": vol_regime,
                    "size_dollars": final_size,
                    "reason": "decision_candidate",
                }
            )
            simulated_open_positions.append({"ticker": ticker, "size": final_size, "direction": direction})
            remaining_budget -= final_size
            logger.info("DECISION: {} {} | ${:.0f} | Signal={:.3f} | Profile={} | Budget=${:.0f}", direction, ticker, final_size, signal_strength, profile_name, remaining_budget)

        return decisions, diagnostics

    def generate_decisions_with_diagnostics(
        self,
        ta_signals: dict[str, float],
        sentiment_signals: dict[str, float],
        garch_forecasts: dict[str, dict[str, Any]],
        risk_manager: Any,
        corr_matrix: pd.DataFrame,
        current_time: datetime | None = None,
    ) -> tuple[list[EnsembleDecision], list[EntryDiagnostic]]:
        return self._generate_decisions_and_diagnostics(
            ta_signals=ta_signals,
            sentiment_signals=sentiment_signals,
            garch_forecasts=garch_forecasts,
            risk_manager=risk_manager,
            corr_matrix=corr_matrix,
            current_time=current_time,
        )

    def generate_decisions(
        self,
        ta_signals: dict[str, float],
        sentiment_signals: dict[str, float],
        garch_forecasts: dict[str, dict[str, Any]],
        risk_manager: Any,
        corr_matrix: pd.DataFrame,
        current_time: datetime | None = None,
    ) -> list[EnsembleDecision]:
        decisions, _ = self._generate_decisions_and_diagnostics(
            ta_signals=ta_signals,
            sentiment_signals=sentiment_signals,
            garch_forecasts=garch_forecasts,
            risk_manager=risk_manager,
            corr_matrix=corr_matrix,
            current_time=current_time,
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
            profile_name, profile = self._resolved_profile_config(ticker)
            signal = float(current_signals.get(ticker, 0.0))
            if bool(profile.get("invert_signal", False)):
                signal = -signal
            entry_time = position.get("entry_time")
            if isinstance(entry_time, str):
                try:
                    entry_time = datetime.fromisoformat(entry_time)
                except (ValueError, TypeError):
                    entry_time = None

            # Use confidence-scaled holding hours if entry signal was recorded
            entry_signal = float(position.get("signal_strength", 0.0))
            base_max_hours = float(profile.get("max_holding_hours", 24))
            max_hours = float(self._confidence_scaled_holding_hours(
                entry_signal if entry_signal != 0 else 0.3,
                int(base_max_hours),
            ))

            # Signal reversal exit — exit immediately when signal flips
            if direction == "long" and signal < -0.10:
                exit_decisions.append(
                    {
                        "position_id": str(position.get("id", "")),
                        "ticker": ticker,
                        "reason": f"Signal reversal: {signal:.3f}",
                        "timestamp": now,
                    }
                )
                continue

            if direction == "short" and signal > 0.10:
                exit_decisions.append(
                    {
                        "position_id": str(position.get("id", "")),
                        "ticker": ticker,
                        "reason": f"Signal reversal: {signal:.3f}",
                        "timestamp": now,
                    }
                )
                continue

            if isinstance(entry_time, datetime):
                # Normalize tz: strip tzinfo from both sides to avoid naive vs aware mismatch
                now_naive = now.replace(tzinfo=None) if now.tzinfo else now
                entry_naive = entry_time.replace(tzinfo=None) if entry_time.tzinfo else entry_time
                hours_held = (now_naive - entry_naive).total_seconds() / 3600

                if hours_held > max_hours:
                    exit_decisions.append(
                        {
                            "position_id": str(position.get("id", "")),
                            "ticker": ticker,
                            "reason": f"Time stop: open > {int(max_hours)}h (profile: {profile_name})",
                            "timestamp": now,
                        }
                    )
                    continue

                # Signal weakening exit: if the position has been held for more
                # than 70% of its time window and the confirming signal has dropped
                # to near-zero, exit early to avoid mean-reverting back.
                if hours_held > max_hours * 0.7:
                    threshold = 0.03 if direction == "long" else -0.03
                    if (direction == "long" and signal < threshold) or (
                        direction == "short" and signal > -threshold
                    ):
                        exit_decisions.append(
                            {
                                "position_id": str(position.get("id", "")),
                                "ticker": ticker,
                                "reason": f"Signal weakened after {hours_held:.1f}h: {signal:.3f}",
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
