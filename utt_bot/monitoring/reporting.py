from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import COMPETITION_DAYS, MIN_ACTIVE_DAYS, PROJECT_ROOT

SNAPSHOT_FILE = PROJECT_ROOT / "state" / "performance_snapshot.json"
REPORT_FILE = PROJECT_ROOT / "state" / "performance_report.md"


def build_performance_payload(
    risk_manager: Any,
    status: dict[str, Any] | None,
    prices: dict[str, float] | None,
    consecutive_errors: int,
    is_paused: bool,
    pause_reason: str,
    trade_verifications: list[dict[str, Any]],
    error_history: list[dict[str, Any]],
    last_successful_cycle: datetime | None,
    context: str,
) -> dict[str, Any]:
    now = datetime.now()
    price_map = prices or {}
    status_payload = dict(status or {})
    checks = dict(status_payload.get("checks", {}))

    overall_status = status_payload.get("overall")
    if overall_status is None:
        if is_paused:
            overall_status = "PAUSED"
        elif consecutive_errors > 0:
            overall_status = "WARNING"
        else:
            overall_status = "RUNNING"

    inventory_rows: list[dict[str, Any]] = []
    inventory = getattr(risk_manager, "share_inventory", {})
    for ticker, inv in inventory.items():
        avg_entry = float(inv.get("avg_entry", 0.0) or 0.0)
        current_price = float(price_map.get(ticker, avg_entry) or avg_entry)
        shares = int(inv.get("shares", 0) or 0)
        inventory_rows.append({
            "ticker": ticker,
            "shares": shares,
            "avg_entry": avg_entry,
            "current_price": current_price,
            "market_value": round(shares * current_price, 2),
            "unrealized_pnl": round(shares * (current_price - avg_entry), 2),
        })

    recent_trades = [
        {
            "ticker": str(trade.get("ticker", "")),
            "direction": str(trade.get("direction", "")),
            "size": round(float(trade.get("size", 0.0) or 0.0), 2),
            "pnl": round(float(trade.get("pnl", 0.0) or 0.0), 2),
            "reason": str(trade.get("reason", "")),
            "exit_time": str(trade.get("exit_time", "")),
        }
        for trade in list(getattr(risk_manager, "trade_history", []))[-10:]
    ]

    recent_days = [
        {
            "day_number": int(day.get("day_number", 0) or 0),
            "total_day_pnl": round(float(day.get("total_day_pnl", 0.0) or 0.0), 2),
            "points": int(day.get("points", 0) or 0),
            "is_active": bool(day.get("is_active", False)),
        }
        for day in list(getattr(risk_manager, "daily_history", []))[-10:]
    ]

    recent_errors: list[dict[str, Any]] = []
    filtered_errors = [
        item for item in list(error_history or [])
        if str(item.get("component", "")).lower() != "test"
        and str(item.get("type", "")).lower() != "testerror"
    ]
    for item in filtered_errors[-10:]:
        recent_errors.append({
            "timestamp": str(item.get("timestamp", "")),
            "component": str(item.get("component", "")),
            "type": str(item.get("type", "")),
            "details": str(item.get("details", ""))[:200],
        })

    payload: dict[str, Any] = {
        "timestamp": now.isoformat(),
        "context": context,
        "overall_status": overall_status,
        "competition": {
            "day_number": int(getattr(risk_manager, "day_number", 0) or 0),
            "competition_days": COMPETITION_DAYS,
            "active_days": int(getattr(risk_manager, "active_days", 0) or 0),
            "min_active_days": MIN_ACTIVE_DAYS,
            "total_points": int(getattr(risk_manager, "total_points", 0) or 0),
            "days_remaining": max(0, COMPETITION_DAYS - int(getattr(risk_manager, "day_number", 0) or 0)),
            "active_days_remaining": max(0, MIN_ACTIVE_DAYS - int(getattr(risk_manager, "active_days", 0) or 0)),
        },
        "performance": {
            "capital": round(float(getattr(risk_manager, "capital", 0.0) or 0.0), 2),
            "daily_pnl": round(float(getattr(risk_manager, "daily_pnl", 0.0) or 0.0), 2),
            "total_pnl": round(float(getattr(risk_manager, "total_pnl", 0.0) or 0.0), 2),
            "open_positions": len(getattr(risk_manager, "open_positions", [])),
        },
        "operations": {
            "trading_enabled": bool(getattr(risk_manager, "is_trading_enabled", False)),
            "is_paused": is_paused,
            "pause_reason": pause_reason,
            "consecutive_errors": consecutive_errors,
            "last_successful_cycle": last_successful_cycle.isoformat() if isinstance(last_successful_cycle, datetime) else None,
            "broker_login": checks.get("broker_login"),
            "data_feed": checks.get("data_feed"),
            "sentiment_model": checks.get("sentiment_model"),
        },
        "warnings": list(status_payload.get("warnings", [])),
        "errors": list(status_payload.get("errors", [])),
        "inventory": inventory_rows,
        "recent_days": recent_days,
        "recent_trades": recent_trades,
        "recent_trade_verifications": list(trade_verifications or [])[-10:],
        "recent_errors": recent_errors,
    }
    return payload


def build_performance_markdown(payload: dict[str, Any]) -> str:
    competition = payload["competition"]
    performance = payload["performance"]
    operations = payload["operations"]

    lines: list[str] = [
        "# UTT 2026 Live Performance Report",
        f"**Last updated:** {payload['timestamp']}",
        f"**Context:** {payload.get('context', 'snapshot')}",
        f"**Overall status:** {payload.get('overall_status', 'UNKNOWN')}",
        "",
        "## Points And PnL",
        f"- **Total Points:** {competition['total_points']}",
        f"- **Current Capital:** ${performance['capital']:.2f}",
        f"- **Today's P&L:** ${performance['daily_pnl']:+.2f}",
        f"- **Total P&L:** ${performance['total_pnl']:+.2f}",
        f"- **Open Positions:** {performance['open_positions']}",
        "",
        "## Competition Progress",
        f"- **Day:** {competition['day_number']} / {competition['competition_days']}",
        f"- **Active Days:** {competition['active_days']} / {competition['min_active_days']}",
        f"- **Days Remaining:** {competition['days_remaining']}",
        f"- **Active Days Still Needed:** {competition['active_days_remaining']}",
        "",
        "## Operational Status",
        f"- **Trading Enabled:** {operations['trading_enabled']}",
        f"- **Paused:** {operations['is_paused']}" + (f" ({operations['pause_reason']})" if operations['pause_reason'] else ""),
        f"- **Consecutive Errors:** {operations['consecutive_errors']}",
        f"- **Last Successful Cycle:** {operations['last_successful_cycle'] or 'N/A'}",
        f"- **Broker Login Check:** {operations['broker_login']}",
        f"- **Data Feed Check:** {operations['data_feed']}",
        f"- **Sentiment Model Check:** {operations['sentiment_model']}",
        "",
        "## Inventory",
    ]

    if payload.get("inventory"):
        for row in payload["inventory"]:
            lines.append(
                f"- **{row['ticker']}:** {row['shares']} shares | Avg ${row['avg_entry']} | Current ${row['current_price']} | Unrealized ${row['unrealized_pnl']}"
            )
    else:
        lines.append("- No holdings")

    if payload.get("warnings"):
        lines.append("")
        lines.append("## Warnings")
        for item in payload["warnings"]:
            lines.append(f"- {item}")

    if payload.get("errors"):
        lines.append("")
        lines.append("## Errors")
        for item in payload["errors"]:
            lines.append(f"- {item}")

    lines.append("")
    lines.append("## Recent Daily Results")
    if payload.get("recent_days"):
        for day in payload["recent_days"]:
            active_label = "ACTIVE" if day.get("is_active") else "inactive"
            lines.append(
                f"- Day {day['day_number']}: P&L ${day['total_day_pnl']:+.2f} | Points {day['points']:+d} | {active_label}"
            )
    else:
        lines.append("- No completed competition days yet")

    lines.append("")
    lines.append("## Recent Trades")
    if payload.get("recent_trades"):
        for trade in payload["recent_trades"]:
            lines.append(
                f"- **{trade['ticker']}** {trade['direction']} | Size ${trade['size']} | P&L ${trade['pnl']} | {trade['reason']}"
            )
    else:
        lines.append("- No completed trades yet")

    lines.append("")
    lines.append("## Recent Verification Checks")
    if payload.get("recent_trade_verifications"):
        for item in payload["recent_trade_verifications"]:
            lines.append(
                f"- {item.get('timestamp', '?')} {item.get('context', 'verification')} | success={item.get('success', False)} | mismatches={item.get('mismatch_count', 0)}"
            )
    else:
        lines.append("- No verification entries yet")

    lines.append("")
    lines.append("## Recent Errors")
    if payload.get("recent_errors"):
        for item in payload["recent_errors"]:
            lines.append(
                f"- {item.get('timestamp', '?')} | [{item.get('component', '')}] {item.get('type', '')}: {item.get('details', '')}"
            )
    else:
        lines.append("- No recent errors")

    return "\n".join(lines)


def write_performance_reports(payload: dict[str, Any]) -> None:
    SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_FILE.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    REPORT_FILE.write_text(build_performance_markdown(payload), encoding="utf-8")
