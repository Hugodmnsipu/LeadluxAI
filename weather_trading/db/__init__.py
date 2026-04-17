"""Database initialisation helpers."""

import sqlite3
import pathlib
import logging

log = logging.getLogger(__name__)

_SCHEMA = pathlib.Path(__file__).with_name("schema.sql").read_text()


def get_connection(db_path: str) -> sqlite3.Connection:
    """Open (or create) the SQLite database and apply the schema."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    conn.commit()
    log.debug("DB ready at %s", db_path)
    return conn
