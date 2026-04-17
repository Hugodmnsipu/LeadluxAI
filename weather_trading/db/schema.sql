-- Weather forecast data from NWP models
-- TimescaleDB-ready: add hypertable on valid_time when migrating
CREATE TABLE IF NOT EXISTS forecasts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    city          TEXT    NOT NULL,
    model         TEXT    NOT NULL,
    fetched_at    TEXT    NOT NULL,   -- ISO-8601 UTC
    valid_time    TEXT    NOT NULL,   -- ISO-8601 UTC
    lead_hours    INTEGER NOT NULL,
    temperature_2m REAL   NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_forecasts_city_fetched
    ON forecasts (city, fetched_at);

-- Trading signals (dry-run only until Phase 2)
CREATE TABLE IF NOT EXISTS signals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT    NOT NULL,  -- ISO-8601 UTC when signal was generated
    city            TEXT    NOT NULL,
    market_question TEXT    NOT NULL,
    token_id        TEXT    NOT NULL,
    side            TEXT    NOT NULL,  -- "YES" or "NO"
    p_model         REAL    NOT NULL,
    p_market        REAL    NOT NULL,
    net_ev          REAL    NOT NULL,
    size_usd        REAL    NOT NULL,
    dry_run         INTEGER NOT NULL DEFAULT 1
);
