"""Polymarket market scanner and dry-run signal logger.

DRY RUN ONLY — no real orders are placed.
# TODO: PHASE 2 — replace dry-run logging with py-clob-client execution
#   from py_clob_client.client import ClobClient
#   HOST = "https://clob.polymarket.com"
#   CHAIN_ID = 137
#   client = ClobClient(host=HOST, key=os.getenv("PK"), chain_id=CHAIN_ID)
#   client.create_market_order(...)
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone

import requests

from weather_trading.config import GAMMA_API_URL, TEMPERATURE_KEYWORDS

log = logging.getLogger(__name__)

# Loud reminder that this is paper-only
_DRY_RUN_BANNER = "=" * 60 + "\n  DRY RUN — NO REAL ORDERS PLACED\n" + "=" * 60


def scan_temperature_markets() -> list[dict]:
    """Fetch active Polymarket markets and return those related to temperature.

    Queries the Gamma API for active, non-closed markets, then filters
    by presence of temperature-related keywords in the question text.

    Returns:
        List of market dicts with parsed outcomePrices and clobTokenIds.
    """
    params = {"active": "true", "closed": "false", "limit": 100}
    try:
        resp = requests.get(GAMMA_API_URL, params=params, timeout=20)
        resp.raise_for_status()
        markets = resp.json()
    except Exception as exc:  # noqa: BLE001
        log.error("Gamma API fetch failed: %s", exc)
        return []

    temperature_markets = []
    for m in markets:
        question = m.get("question", "").lower()
        if not any(kw in question for kw in TEMPERATURE_KEYWORDS):
            continue

        # Parse JSON-encoded arrays
        try:
            m["outcomePrices"] = json.loads(m.get("outcomePrices") or "[]")
            m["clobTokenIds"] = json.loads(m.get("clobTokenIds") or "[]")
        except (json.JSONDecodeError, TypeError) as exc:
            log.warning("Skipping market %s — parse error: %s", m.get("id"), exc)
            continue

        if not m["outcomePrices"] or not m["clobTokenIds"]:
            continue

        temperature_markets.append(m)

    log.info("Found %d temperature markets on Polymarket", len(temperature_markets))
    return temperature_markets


def log_signal(
    conn: sqlite3.Connection,
    market: dict,
    city: str,
    p_model: float,
    edge: dict,
    size: float,
) -> None:
    """Write a trading signal to the signals table (dry-run, no live order).

    Prints a prominent DRY RUN notice and logs all signal details.

    Args:
        conn:    Active SQLite connection.
        market:  Polymarket market dict (from scan_temperature_markets).
        city:    City name the forecast is for.
        p_model: Model's probability estimate.
        edge:    Edge dict from compute_edge().
        size:    Bet size in USD from kelly_size().
    """
    print(_DRY_RUN_BANNER)

    # Choose YES side (index 0) if p_model > 0.5, else NO (index 1)
    if p_model > 0.5:
        side = "YES"
        token_id = market["clobTokenIds"][0] if market["clobTokenIds"] else "N/A"
        p_market = float(market["outcomePrices"][0]) if market["outcomePrices"] else 0.5
    else:
        side = "NO"
        token_id = market["clobTokenIds"][1] if len(market["clobTokenIds"]) > 1 else "N/A"
        p_market = float(market["outcomePrices"][1]) if len(market["outcomePrices"]) > 1 else 0.5

    ts = datetime.now(timezone.utc).isoformat()

    log.info(
        "SIGNAL | city=%s | q=%s | side=%s | p_model=%.3f | p_market=%.3f "
        "| net_ev=%.4f | size=$%.2f | token=%s",
        city,
        market.get("question", ""),
        side,
        p_model,
        p_market,
        edge["net_ev"],
        size,
        token_id,
    )

    try:
        conn.execute(
            """INSERT INTO signals
               (ts, city, market_question, token_id, side, p_model, p_market, net_ev, size_usd, dry_run)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)""",
            (
                ts,
                city,
                market.get("question", ""),
                token_id,
                side,
                p_model,
                p_market,
                edge["net_ev"],
                size,
            ),
        )
        conn.commit()
        log.debug("Signal persisted to DB")
    except Exception as exc:  # noqa: BLE001
        log.error("Failed to persist signal: %s", exc)

    # TODO: PHASE 2 — submit real order here via py-clob-client
