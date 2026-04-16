"""Async weather data fetcher from Open-Meteo NWP models.

Fetches all cities × models in parallel and stores results in SQLite.
"""

import asyncio
import logging
import sqlite3
from datetime import datetime, timezone

import aiohttp

from weather_trading.config import CITIES, MODELS, OPEN_METEO_URL

log = logging.getLogger(__name__)


async def _fetch_one(
    session: aiohttp.ClientSession,
    city: dict,
    model: str,
    fetched_at: str,
) -> list[dict]:
    """Fetch forecast data for a single city/model combination.

    Returns a list of row dicts ready to INSERT, or [] on any error.
    """
    params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "hourly": "temperature_2m",
        "models": model,
        "forecast_days": 4,
        "timezone": city["timezone"],
    }
    try:
        async with session.get(OPEN_METEO_URL, params=params, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            resp.raise_for_status()
            data = await resp.json()

        times = data["hourly"]["time"]
        temps = data["hourly"]["temperature_2m"]

        # Derive forecast reference time (first time in series) for lead_hours calc
        ref_dt = datetime.fromisoformat(times[0])

        rows = []
        for t_str, temp in zip(times, temps):
            if temp is None:
                continue
            valid_dt = datetime.fromisoformat(t_str)
            lead_hours = int((valid_dt - ref_dt).total_seconds() // 3600)
            rows.append({
                "city": city["name"],
                "model": model,
                "fetched_at": fetched_at,
                "valid_time": valid_dt.isoformat(),
                "lead_hours": lead_hours,
                "temperature_2m": float(temp),
            })
        log.debug("Fetched %d rows for %s/%s", len(rows), city["name"], model)
        return rows

    except Exception as exc:  # noqa: BLE001
        log.error("Fetch error city=%s model=%s: %s", city["name"], model, exc)
        return []


async def fetch_all(conn: sqlite3.Connection) -> int:
    """Fetch all cities × models concurrently and persist to DB.

    Returns total rows inserted.
    """
    fetched_at = datetime.now(timezone.utc).isoformat()

    async with aiohttp.ClientSession() as session:
        tasks = [
            _fetch_one(session, city, model, fetched_at)
            for city in CITIES
            for model in MODELS
        ]
        results = await asyncio.gather(*tasks)

    all_rows = [row for batch in results for row in batch]

    if all_rows:
        conn.executemany(
            """INSERT INTO forecasts (city, model, fetched_at, valid_time, lead_hours, temperature_2m)
               VALUES (:city, :model, :fetched_at, :valid_time, :lead_hours, :temperature_2m)""",
            all_rows,
        )
        conn.commit()

    log.info("Ingested %d forecast rows at %s", len(all_rows), fetched_at)
    return len(all_rows)
