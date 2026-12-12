"""SQLite storage. Plain portable SQL on purpose: moving to Postgres later means swapping
the connection layer, not rewriting queries. Every user-owned table carries owner_id so a
multi-user product is an additive change rather than a migration of everything."""
import json
import sqlite3
from contextlib import contextmanager

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
  id   TEXT PRIMARY KEY,
  name TEXT NOT NULL
);

-- One row per physical printing of a card, for any game.
-- id is '{game}:{external_id}' so ids never collide across games.
CREATE TABLE IF NOT EXISTS printings (
  id               TEXT PRIMARY KEY,
  game_id          TEXT NOT NULL REFERENCES games(id),
  external_id      TEXT NOT NULL,
  card_key         TEXT,            -- groups printings of the same card (MTG: oracle_id)
  name             TEXT NOT NULL,
  set_code         TEXT,
  set_name         TEXT,
  collector_number TEXT,
  lang             TEXT DEFAULT 'en',
  rarity           TEXT,
  finishes         TEXT NOT NULL,   -- JSON list of finishes this printing exists in
  image_url        TEXT,
  image_path       TEXT,            -- local reference image used for recognition
  prices           TEXT,            -- JSON, source-defined
  data             TEXT             -- JSON, game-specific extras (type line, frame, ...)
);
CREATE INDEX IF NOT EXISTS ix_printings_name ON printings(game_id, name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS ix_printings_set  ON printings(game_id, set_code, collector_number);
CREATE INDEX IF NOT EXISTS ix_printings_key  ON printings(card_key);

-- Every photo a device uploads. status: pending -> committed | rejected.
-- Nothing reaches the collection until the user commits it.
CREATE TABLE IF NOT EXISTS scans (
  id           TEXT PRIMARY KEY,
  owner_id     TEXT NOT NULL DEFAULT 'local',
  device_name  TEXT,
  game_id      TEXT NOT NULL REFERENCES games(id),
  created_at   TEXT NOT NULL DEFAULT (datetime('now')),
  status       TEXT NOT NULL DEFAULT 'pending',
  image_path   TEXT NOT NULL,
  card_path    TEXT,
  detected     INTEGER NOT NULL DEFAULT 0,
  result       TEXT NOT NULL,       -- JSON: candidates, finish guess, confidence
  item_id      INTEGER,
  -- what the user finally confirmed; this is the labeled data that later trains better models
  final_printing_id TEXT,
  final_finish      TEXT
);
CREATE INDEX IF NOT EXISTS ix_scans_status ON scans(owner_id, status, created_at);

-- One row per committed scan: what the app predicted vs what the user confirmed. Confirmed-correct
-- rows matter as much as corrections: they are how the learning step measures how often each
-- check is right. The full check trail and photo live on the scan row (scans.result).
CREATE TABLE IF NOT EXISTS corrections (
  id                    INTEGER PRIMARY KEY AUTOINCREMENT,
  owner_id              TEXT NOT NULL DEFAULT 'local',
  scan_id               TEXT NOT NULL UNIQUE REFERENCES scans(id),
  game_id               TEXT NOT NULL,
  created_at            TEXT NOT NULL DEFAULT (datetime('now')),
  kind                  TEXT NOT NULL,   -- confirmed | wrong_card | wrong_printing | wrong_finish | no_prediction
  card_wrong            INTEGER NOT NULL DEFAULT 0,
  printing_wrong        INTEGER NOT NULL DEFAULT 0,
  finish_wrong          INTEGER NOT NULL DEFAULT 0,
  predicted_printing_id TEXT,
  actual_printing_id    TEXT NOT NULL,
  predicted_finish      TEXT,
  actual_finish         TEXT NOT NULL,
  was_confident         INTEGER NOT NULL DEFAULT 0,
  diagnosis             TEXT,            -- JSON, filled in by the diagnosis step
  status                TEXT NOT NULL DEFAULT 'new'   -- new | diagnosed | learned
);
CREATE INDEX IF NOT EXISTS ix_corrections_kind ON corrections(owner_id, kind, status);

CREATE TABLE IF NOT EXISTS collection_items (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  owner_id    TEXT NOT NULL DEFAULT 'local',
  printing_id TEXT NOT NULL REFERENCES printings(id),
  finish      TEXT NOT NULL DEFAULT 'nonfoil',
  condition   TEXT NOT NULL DEFAULT 'NM',
  language    TEXT NOT NULL DEFAULT 'en',
  qty         INTEGER NOT NULL DEFAULT 1,
  added_at    TEXT NOT NULL DEFAULT (datetime('now')),
  source      TEXT,                 -- device name or 'manual'
  notes       TEXT,
  UNIQUE (owner_id, printing_id, finish, condition, language)
);
"""


def connect() -> sqlite3.Connection:
    config.ensure_dirs()
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with session() as db:
        db.executescript(SCHEMA)


@contextmanager
def session():
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def jloads(s, default=None):
    if s is None or s == "":
        return default
    return json.loads(s)


def printing_row(row: sqlite3.Row) -> dict:
    """DB row -> API dict with JSON columns decoded."""
    d = dict(row)
    d["finishes"] = jloads(d.get("finishes"), [])
    d["prices"] = jloads(d.get("prices"), {})
    d["data"] = jloads(d.get("data"), {})
    if d.get("image_path"):
        d["local_image"] = "/images/" + d["image_path"]
    return d
