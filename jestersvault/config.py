"""Paths and runtime config. ONE working folder holds everything: the project root contains the code
and, in `data/`, every database, image, photo and learned model the program uses. Nothing is stored
elsewhere (the Python environment is `.venv/` in the same folder). Set JESTERSVAULT_DATA only if you
deliberately want the data on another drive. The pre-rename names (CARDVAULT_*, cardvault.db) still work."""
import os
import secrets
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default):
    """JESTERSVAULT_<name>, falling back to the pre-rename CARDVAULT_<name>."""
    return os.environ.get(f"JESTERSVAULT_{name}") or os.environ.get(f"CARDVAULT_{name}") or default


DATA_DIR = Path(_env("DATA", ROOT / "data"))
DB_PATH = DATA_DIR / "jestersvault.db"
LEGACY_DB_PATH = DATA_DIR / "cardvault.db"   # pre-rename name, moved to DB_PATH by migrate_legacy_db()
IMAGES_DIR = DATA_DIR / "images"   # reference card images, one subfolder per game
INDEX_DIR = DATA_DIR / "index"     # recognition indexes, one file per game
SCANS_DIR = DATA_DIR / "scans"     # photos uploaded from devices (also future training data)
TOKEN_PATH = DATA_DIR / "token.txt"
PHOTOS_DIR = DATA_DIR / "test_photos"   # YOUR real labelled photos for scripts/evaluate_real.py (set_number.jpg)
MODELS_DIR = DATA_DIR / "models"        # models/rules the program learns from corrections (versioned, rollbackable)
BACKUPS_DIR = DATA_DIR / "backups"      # zips made by scripts/backup.py

# Dev convenience: requests from the same machine skip the token. Turn this off for any
# deployment that sits behind a reverse proxy (every request would look like loopback).
LOOPBACK_BYPASS = _env("REQUIRE_TOKEN", "0") != "1"


def migrate_legacy_db() -> bool:
    """One-time rename of cardvault.db to jestersvault.db. Never overwrites an existing new database."""
    if DB_PATH.exists() or not LEGACY_DB_PATH.exists():
        return False
    # Fold any write-ahead log into the main file first: renaming the .db alone would lose those rows.
    con = sqlite3.connect(LEGACY_DB_PATH)
    try:
        busy = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    finally:
        con.close()
    wal = LEGACY_DB_PATH.with_name(LEGACY_DB_PATH.name + "-wal")
    if busy or (wal.exists() and wal.stat().st_size):
        raise RuntimeError(f"{LEGACY_DB_PATH} is in use. Close the old server, then start again.")
    LEGACY_DB_PATH.rename(DB_PATH)
    return True


def ensure_dirs() -> None:
    for d in (DATA_DIR, IMAGES_DIR, INDEX_DIR, SCANS_DIR, PHOTOS_DIR, MODELS_DIR, BACKUPS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    migrate_legacy_db()


def get_token() -> str:
    """Pairing token that phones present. Generated once, stored next to the data."""
    ensure_dirs()
    if not TOKEN_PATH.exists():
        TOKEN_PATH.write_text(secrets.token_urlsafe(18))
    return TOKEN_PATH.read_text().strip()
