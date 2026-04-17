"""Feature engineering pipeline.

Loads the last two fetch snapshots from DB and computes per-city/valid_time
features without data leakage (fetched_at < valid_time).
"""

import logging
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _encode_lead_bucket(lead_hours: int) -> int:
    """Map lead hours to ordinal bucket (24h=0, 48h=1, 72h+=2)."""
    if lead_hours <= 24:
        return 0
    if lead_hours <= 48:
        return 1
    return 2


def build_features(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return a feature DataFrame from the last two fetch snapshots.

    Enforces no-leakage: only rows where fetched_at < valid_time are used.
    Returns an empty DataFrame if insufficient data is available.
    """
    # Identify the two most recent distinct fetched_at timestamps
    rows = conn.execute(
        "SELECT DISTINCT fetched_at FROM forecasts ORDER BY fetched_at DESC LIMIT 2"
    ).fetchall()

    if not rows:
        log.warning("No forecast data in DB yet")
        return pd.DataFrame()

    snapshots = [r["fetched_at"] for r in rows]
    placeholders = ",".join("?" * len(snapshots))

    df = pd.read_sql_query(
        f"""SELECT city, model, fetched_at, valid_time, lead_hours, temperature_2m
            FROM forecasts
            WHERE fetched_at IN ({placeholders})
              AND fetched_at < valid_time""",
        conn,
        params=snapshots,
    )

    if df.empty:
        log.warning("No non-leaked rows found in last %d snapshots", len(snapshots))
        return pd.DataFrame()

    df["valid_dt"] = pd.to_datetime(df["valid_time"])
    df["fetched_dt"] = pd.to_datetime(df["fetched_at"])

    # Pivot so each model becomes a column
    pivot = df.pivot_table(
        index=["city", "valid_time", "lead_hours", "valid_dt"],
        columns="model",
        values="temperature_2m",
        aggfunc="last",
    ).reset_index()
    pivot.columns.name = None

    model_cols = [c for c in pivot.columns if c in ("gfs", "ecmwf_ifs025", "icon_global", "gem_global")]

    pivot["ensemble_mean"] = pivot[model_cols].mean(axis=1)
    pivot["model_spread"] = pivot[model_cols].max(axis=1) - pivot[model_cols].min(axis=1)

    if "gfs" in pivot.columns and "ecmwf_ifs025" in pivot.columns:
        pivot["gfs_ecmwf_diff"] = pivot["gfs"] - pivot["ecmwf_ifs025"]
    else:
        pivot["gfs_ecmwf_diff"] = np.nan

    # Cyclic time features
    day_of_year = pivot["valid_dt"].dt.day_of_year
    hour = pivot["valid_dt"].dt.hour
    pivot["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365)
    pivot["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365)
    pivot["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    pivot["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    pivot["lead_bucket"] = pivot["lead_hours"].apply(
        lambda h: "24h" if h <= 24 else ("48h" if h <= 48 else "72h")
    )
    pivot["lead_bucket_encoded"] = pivot["lead_hours"].apply(_encode_lead_bucket)

    log.info("Feature pipeline produced %d rows", len(pivot))
    return pivot
