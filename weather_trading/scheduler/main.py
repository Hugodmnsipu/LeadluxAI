"""APScheduler entry point — runs the full trading pipeline every 60 minutes.

Usage:
    python scheduler/main.py

Secrets loaded from .env:
    TELEGRAM_BOT_TOKEN  — optional, Telegram bot token for alerts
    TELEGRAM_CHAT_ID    — optional, Telegram chat/channel ID for alerts
"""

import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
from apscheduler.schedulers.blocking import BlockingScheduler
from dotenv import load_dotenv

# Make the package importable when run as a script from the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

load_dotenv()

from weather_trading.config import (
    BANKROLL_START,
    DAILY_LOSS_LIMIT_FRAC,
    DB_PATH,
    SCHEDULER_INTERVAL_MINUTES,
)
from weather_trading.db import get_connection
from weather_trading.execution.polymarket import log_signal, scan_temperature_markets
from weather_trading.features.pipeline import build_features
from weather_trading.ingestion.fetcher import fetch_all
from weather_trading.models.forecaster import FEATURE_COLS, QuantileForecaster
from weather_trading.trading.edge import compute_edge
from weather_trading.trading.sizer import kelly_size

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("scheduler")

# ── State shared across runs ──────────────────────────────────────────────────
_bankroll = BANKROLL_START
_daily_loss_start = BANKROLL_START   # reset each calendar day
_last_reset_date: str | None = None
_forecaster = QuantileForecaster()


def _send_telegram(text: str) -> None:
    """Send a Telegram message if credentials are configured.

    Silently skips if TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID are unset.
    """
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Telegram send failed: %s", exc)


def _reset_daily_state_if_needed() -> None:
    """Reset daily loss tracker at the start of each UTC calendar day."""
    global _daily_loss_start, _last_reset_date
    today = datetime.now(timezone.utc).date().isoformat()
    if _last_reset_date != today:
        _daily_loss_start = _bankroll
        _last_reset_date = today
        log.info("Daily state reset. Bankroll=%.2f", _bankroll)


def _circuit_breaker_tripped() -> bool:
    """Return True if daily loss exceeds the configured limit."""
    daily_loss = (_daily_loss_start - _bankroll) / max(_daily_loss_start, 1)
    if daily_loss > DAILY_LOSS_LIMIT_FRAC:
        msg = (
            f"⚠️ *Circuit breaker tripped* — daily loss {daily_loss:.1%} "
            f"exceeds {DAILY_LOSS_LIMIT_FRAC:.0%} limit. Skipping trades."
        )
        log.warning(msg)
        _send_telegram(msg)
        return True
    return False


def _extract_threshold_from_question(question: str) -> float | None:
    """Heuristically extract a numeric temperature threshold from a market question.

    Looks for patterns like "> 90", "above 32", "exceed 100", etc.
    Returns None if no threshold can be parsed.
    """
    import re
    patterns = [
        r"(?:above|over|exceed|>|≥|>=)\s*(-?\d+(?:\.\d+)?)",
        r"(-?\d+(?:\.\d+)?)\s*(?:degrees|°|f|c)\b",
        r"(-?\d+(?:\.\d+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def run_pipeline() -> None:
    """Execute one full fetch → feature → signal generation cycle.

    Steps:
    1. Fetch fresh NWP forecasts from Open-Meteo.
    2. Build features from the last two snapshots.
    3. Scan Polymarket for active temperature markets.
    4. For each market × city, predict P(above threshold).
    5. Compute edge and, if tradeable, log a dry-run signal.
    """
    global _bankroll

    _reset_daily_state_if_needed()

    conn = get_connection(DB_PATH)

    # ── 1. Ingest ────────────────────────────────────────────────────────────
    try:
        n_rows = asyncio.run(fetch_all(conn))
        log.info("Ingested %d rows", n_rows)
    except Exception as exc:  # noqa: BLE001
        log.error("Ingestion failed: %s", exc)
        _send_telegram(f"❌ Ingestion error: {exc}")

    # ── 2. Features ──────────────────────────────────────────────────────────
    try:
        features_df = build_features(conn)
        if features_df.empty:
            log.warning("No features available — skipping signal scan")
            return
    except Exception as exc:  # noqa: BLE001
        log.error("Feature pipeline failed: %s", exc)
        _send_telegram(f"❌ Feature error: {exc}")
        return

    # ── 3. Ensure forecaster is trained ─────────────────────────────────────
    if not _forecaster.is_trained:
        try:
            _forecaster.train()
        except Exception as exc:  # noqa: BLE001
            log.error("Forecaster training failed: %s", exc)
            _send_telegram(f"❌ Training error: {exc}")
            return

    # ── 4. Scan markets ──────────────────────────────────────────────────────
    try:
        markets = scan_temperature_markets()
    except Exception as exc:  # noqa: BLE001
        log.error("Market scan failed: %s", exc)
        _send_telegram(f"❌ Market scan error: {exc}")
        markets = []

    if not markets:
        log.info("No temperature markets found — nothing to trade")
        return

    if _circuit_breaker_tripped():
        return

    # ── 5. Generate signals ──────────────────────────────────────────────────
    signals_generated = 0
    for market in markets:
        question = market.get("question", "")
        threshold = _extract_threshold_from_question(question)
        if threshold is None:
            log.debug("Could not parse threshold from: %s", question)
            continue

        # Use the latest feature row per city as a representative snapshot
        for city_name in features_df["city"].unique():
            city_rows = features_df[features_df["city"] == city_name]
            if city_rows.empty:
                continue
            row = city_rows.iloc[-1][FEATURE_COLS].to_dict()

            try:
                p_model = _forecaster.predict_prob_above(row, threshold)
                p_market_raw = market["outcomePrices"]
                p_market = float(p_market_raw[0]) if p_market_raw else 0.5

                edge = compute_edge(p_model, p_market)

                if not edge["is_tradeable"]:
                    log.debug(
                        "No edge | city=%s | q=%s | net_ev=%.4f",
                        city_name, question[:50], edge["net_ev"],
                    )
                    continue

                size = kelly_size(p_model, p_market, _bankroll)
                log_signal(conn, market, city_name, p_model, edge, size)

                alert = (
                    f"📊 *Signal* | {city_name}\n"
                    f"Market: {question[:80]}\n"
                    f"p_model={p_model:.3f} p_market={p_market:.3f} "
                    f"net_ev={edge['net_ev']:.4f} size=${size:.2f}\n"
                    f"_DRY RUN — no real order_"
                )
                _send_telegram(alert)
                signals_generated += 1

            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Signal error city=%s market=%s: %s",
                    city_name, question[:50], exc,
                )
                _send_telegram(f"❌ Signal error ({city_name}): {exc}")

    log.info("Cycle complete — %d signals generated", signals_generated)
    conn.close()


def main() -> None:
    """Start the APScheduler and run the pipeline immediately, then every 60 min."""
    log.info("Weather Trading System starting (DRY RUN mode)")
    log.info("Bankroll: $%.2f | Interval: %d min", BANKROLL_START, SCHEDULER_INTERVAL_MINUTES)

    # Run once immediately so we don't wait a full cycle on startup
    try:
        run_pipeline()
    except Exception as exc:  # noqa: BLE001
        log.error("Initial pipeline run failed: %s", exc)
        _send_telegram(f"❌ Startup error: {exc}")

    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_job(
        run_pipeline,
        trigger="interval",
        minutes=SCHEDULER_INTERVAL_MINUTES,
        id="weather_pipeline",
        max_instances=1,
        coalesce=True,
    )

    log.info("Scheduler started — next run in %d minutes", SCHEDULER_INTERVAL_MINUTES)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped by user")


if __name__ == "__main__":
    main()
