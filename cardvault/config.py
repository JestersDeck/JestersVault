"""Paths and runtime config. Everything lives under DATA_DIR so a backup is one folder."""
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CARDVAULT_DATA", ROOT / "data"))
DB_PATH = DATA_DIR / "cardvault.db"
IMAGES_DIR = DATA_DIR / "images"   # reference card images, one subfolder per game
INDEX_DIR = DATA_DIR / "index"     # recognition indexes, one file per game
SCANS_DIR = DATA_DIR / "scans"     # photos uploaded from devices (also future training data)
TOKEN_PATH = DATA_DIR / "token.txt"

# Dev convenience: requests from the same machine skip the token. Turn this off for any
# deployment that sits behind a reverse proxy (every request would look like loopback).
LOOPBACK_BYPASS = os.environ.get("CARDVAULT_REQUIRE_TOKEN", "0") != "1"


def ensure_dirs() -> None:
    for d in (DATA_DIR, IMAGES_DIR, INDEX_DIR, SCANS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_token() -> str:
    """Pairing token that phones present. Generated once, stored next to the data."""
    ensure_dirs()
    if not TOKEN_PATH.exists():
        TOKEN_PATH.write_text(secrets.token_urlsafe(18))
    return TOKEN_PATH.read_text().strip()
