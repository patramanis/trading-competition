from __future__ import annotations

from datetime import datetime
from typing import Any

from config.settings import COMPETITION_DAYS, MIN_ACTIVE_DAYS


def build_dashboard_markdown(
    status: dict[str, Any],
    risk_manager: Any,
    prices: dict[str, float] | None = None,
    consecutive_errors: int = 0,
    is_paused: bool = False,
    pause_reason: str = "",
    trade_verifications: list[dict[str, Any]] | None = None,
) -> str:
    now = datetime.now()
    price_map = prices or {}
    lines = [
        "# UTT 2026 Bot Dashboard",
        f"**Last updated:** {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Status:** {status.get('overall', 'UNKNOWN')}",
        "",
        "## Competition Progress",
        f"- **Day:** {risk_manager.day_number} / {COMPETITION_DAYS}",
        f"- **Active Days:** {risk_manager.active_days} / {MIN_ACTIVE_DAYS} minimum",
        f"- **Total Points:** {risk_manager.total_points}",
        f"- **Total P&L:** ${risk_manager.total_pnl:.2f}",
        f"- **Current Capital:** ${risk_manager.capital:.2f}",
        f"- **Today's P&L:** ${risk_manager.daily_pnl:.2f}",
        "",
        "## Inventory",
    ]

    inventory = getattr(risk_manager, "share_inventory", {})
    if inventory:
        for ticker, inv in inventory.items():
            avg_entry = float(inv.get("avg_entry", 0.0) or 0.0)
            current_price = float(price_map.get(ticker, avg_entry) or avg_entry)
            shares = int(inv.get("shares", 0) or 0)
            unrealized = shares * (current_price - avg_entry)
            lines.append(
                f"- **{ticker}:** {shares} shares @ ${avg_entry:.2f} avg | "
                f"Current: ${current_price:.2f} | Unrealized: ${unrealized:+.2f}"
            )
    else:
        lines.append("- No holdings")

    checks = status.get("checks", {})
    lines.extend([
        "",
        "## System Health",
        f"- Broker login: {'OK' if checks.get('broker_login') else 'FAIL'}",
        f"- Data feed: {'OK' if checks.get('data_feed') else 'FAIL'}",
        f"- Sentiment model: {'OK' if checks.get('sentiment_model') else 'FAIL'}",
        f"- Consecutive errors: {consecutive_errors}",
        f"- Paused: {is_paused} {'(' + pause_reason + ')' if is_paused else ''}",
    ])

    if status.get("warnings"):
        lines.append("")
        lines.append("## Warnings")
        for warning in status["warnings"]:
            lines.append(f"- {warning}")

    if status.get("errors"):
        lines.append("")
        lines.append("## Errors")
        for error in status["errors"]:
            lines.append(f"- {error}")

    if getattr(risk_manager, "daily_history", None):
        lines.extend(["", "## Daily Results"])
        for day in risk_manager.daily_history[-10:]:
            pnl = float(day.get("total_day_pnl", 0.0) or 0.0)
            points = int(day.get("points", 0) or 0)
            active = "ACTIVE" if day.get("is_active") else "inactive"
            lines.append(
                f"- Day {day.get('day_number', '?')}: P&L ${pnl:+.2f} | Points {points:+d} | {active}"
            )

    lines.extend(["", "## Trade History (last 10)"])
    trade_history = list(getattr(risk_manager, "trade_history", []))
    if trade_history:
        for trade in trade_history[-10:]:
            pnl = float(trade.get("pnl", 0.0) or 0.0)
            lines.append(
                f"- {trade.get('direction', '?')} {trade.get('ticker', '?')} "
                f"${float(trade.get('size', 0.0) or 0.0):.0f} | P&L: ${pnl:+.2f} | {trade.get('reason', '')}"
            )
    else:
        lines.append("- No completed trades")

    if trade_verifications:
        lines.extend(["", "## Trade Verification (last 10)"])
        for item in trade_verifications[-10:]:
            lines.append(
                f"- {item.get('timestamp', '?')} | {item.get('context', 'verification')} | "
                f"success={item.get('success', False)} | mismatches={item.get('mismatch_count', 0)}"
            )

    return "\n".join(lines)