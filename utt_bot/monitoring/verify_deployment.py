"""Run this once before deploying the bot live."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import HISTORICAL_DATA_DIR, PROJECT_ROOT as SETTINGS_PROJECT_ROOT, TICKER_MAP
from data.storage import load_all_historical
from execution.playwright_broker import PlaywrightBroker
from risk.garch_model import GARCHRiskModel
from risk.manager import CompetitionRiskManager
from signals.ensemble import EnsembleSignalCombiner
from signals.sentiment import SentimentAnalyzer
from signals.technical import TechnicalAnalyzer


async def verify() -> bool:
    results: dict[str, dict[str, object]] = {}
    all_ok = True

    print("1. Checking historical data...")
    data = load_all_historical(HISTORICAL_DATA_DIR)
    data_ok = all(not frame.empty for frame in data.values()) and len(data) == len(TICKER_MAP)
    results["historical_data"] = {
        "ok": data_ok,
        "tickers": {ticker: int(len(frame)) for ticker, frame in data.items()},
    }
    if not data_ok:
        all_ok = False
    print(f"   {'PASS' if data_ok else 'FAIL'} - {sum(1 for frame in data.values() if not frame.empty)}/{len(TICKER_MAP)} tickers have data")

    print("2. Checking technical analysis...")
    ta = TechnicalAnalyzer()
    spy_data = data.get("SPY")
    if spy_data is not None and not spy_data.empty:
        signal = ta.get_signal("SPY", spy_data)
        signal_value = float(signal["signal"])
        ta_ok = -1.0 <= signal_value <= 1.0
        results["technical_analysis"] = {"ok": ta_ok, "spy_signal": signal_value}
        print(f"   {'PASS' if ta_ok else 'FAIL'} - SPY signal: {signal_value:.3f}")
        if not ta_ok:
            all_ok = False
    else:
        results["technical_analysis"] = {"ok": False, "error": "No SPY data"}
        all_ok = False
        print("   FAIL - no SPY data")

    print("3. Checking sentiment model...")
    try:
        sentiment = SentimentAnalyzer()
        test = sentiment.analyze_headline("Markets rally on positive economic data")
        sent_ok = test is not None and "sentiment" in test and "confidence" in test
        results["sentiment"] = {"ok": sent_ok, "sample": test}
        print(f"   {'PASS' if sent_ok else 'FAIL'}")
        if not sent_ok:
            all_ok = False
    except Exception as exc:
        results["sentiment"] = {"ok": False, "error": str(exc)}
        all_ok = False
        print(f"   FAIL - {exc}")

    print("4. Checking GARCH model...")
    try:
        garch = GARCHRiskModel()
        if spy_data is not None and not spy_data.empty and "Returns" in spy_data.columns:
            garch.fit_garch(spy_data["Returns"], "SPY")
            forecast = garch.forecast_volatility("SPY")
            garch_ok = float(forecast["daily_vol"]) > 0
            results["garch"] = {
                "ok": garch_ok,
                "spy_vol": float(forecast["daily_vol"]),
                "regime": str(forecast["regime"]),
            }
            print(
                f"   {'PASS' if garch_ok else 'FAIL'} - SPY vol: {float(forecast['daily_vol']):.4f}, regime: {forecast['regime']}"
            )
            if not garch_ok:
                all_ok = False
        else:
            results["garch"] = {"ok": False, "error": "SPY returns unavailable"}
            all_ok = False
            print("   FAIL - SPY returns unavailable")
    except Exception as exc:
        results["garch"] = {"ok": False, "error": str(exc)}
        all_ok = False
        print(f"   FAIL - {exc}")

    print("5. Checking risk manager...")
    rm = CompetitionRiskManager()
    pts_200 = rm.calculate_points(200)
    pts_neg500 = rm.calculate_points(-500)
    rm_ok = pts_200 == 500 and pts_neg500 == -1000
    results["risk_manager"] = {"ok": rm_ok, "+200": pts_200, "-500": pts_neg500}
    print(f"   {'PASS' if rm_ok else 'FAIL'} - +$200={pts_200}pts, -$500={pts_neg500}pts")
    if not rm_ok:
        all_ok = False

    print("6. Checking ensemble (no short selling)...")
    ensemble = EnsembleSignalCombiner()
    short_disabled = not getattr(ensemble, "shorting_allowed", True)
    results["ensemble_no_short"] = {"ok": short_disabled}
    print(f"   {'PASS' if short_disabled else 'FAIL'} - shorting_allowed={getattr(ensemble, 'shorting_allowed', 'NOT SET')}")
    if not short_disabled:
        all_ok = False

    print("7. Checking optimized params...")
    params_path = SETTINGS_PROJECT_ROOT / "config" / "optimized_params.json"
    if params_path.exists():
        params = json.loads(params_path.read_text(encoding="utf-8"))
        params_ok = "ta_weights" in params and "ensemble_config" in params and "risk" in params
        results["optimized_params"] = {"ok": params_ok}
        print(f"   {'PASS' if params_ok else 'FAIL'}")
        if not params_ok:
            all_ok = False
    else:
        results["optimized_params"] = {"ok": False, "error": "optimized_params.json not found"}
        all_ok = False
        print("   FAIL - optimized_params.json not found")

    print("8. Checking broker connection...")
    broker = PlaywrightBroker(headless=True)
    try:
        await broker.start()
        logged_in = await broker.check_login()
        results["broker"] = {"ok": logged_in}
        print(f"   {'PASS' if logged_in else 'FAIL'} - logged_in={logged_in}")
        if not logged_in:
            all_ok = False
            print("   -> You need to log in manually first.")
        else:
            price = await broker.get_current_price("SPY")
            price_ok = price is not None and float(price) > 0
            results["price_scraping"] = {"ok": price_ok, "spy_price": price}
            print(f"   Price scraping: {'PASS' if price_ok else 'FAIL'} - SPY=${price}")
            if not price_ok:
                all_ok = False

            position = await broker.get_position_info("SPY")
            pos_ok = "owned_shares" in position
            results["position_scraping"] = {"ok": pos_ok}
            print(f"   Position scraping: {'PASS' if pos_ok else 'FAIL'}")
            if not pos_ok:
                all_ok = False

            portfolio = await broker.get_portfolio_summary()
            port_ok = bool(portfolio.get("success", False))
            results["portfolio_scraping"] = {
                "ok": port_ok,
                "total_value": portfolio.get("total_value"),
            }
            print(f"   Portfolio scraping: {'PASS' if port_ok else 'FAIL'} - Total: ${portfolio.get('total_value')}")
            if not port_ok:
                all_ok = False
    except Exception as exc:
        results["broker"] = {"ok": False, "error": str(exc)}
        all_ok = False
        print(f"   FAIL - {exc}")
    finally:
        await broker.close()

    print("\n" + "=" * 60)
    if all_ok:
        print("ALL CHECKS PASSED - Ready to deploy!")
    else:
        print("SOME CHECKS FAILED - Fix issues before deploying.")
        failed = [name for name, result in results.items() if isinstance(result, dict) and not bool(result.get("ok", True))]
        print(f"Failed: {', '.join(failed)}")
    print("=" * 60)

    state_dir = PROJECT_ROOT / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "deployment_check.json").write_text(
        json.dumps(results, indent=2, default=str),
        encoding="utf-8",
    )
    return all_ok


if __name__ == "__main__":
    ok = asyncio.run(verify())
    sys.exit(0 if ok else 1)