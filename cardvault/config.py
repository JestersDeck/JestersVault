"""Paths and runtime config. ONE working folder holds everything: the project root contains the code
and, in `data/`, every database, image, photo and learned model the program uses. Nothing is stored
elsewhere (the Python environment is `.venv/` in the same folder). Set CARDVAULT_DATA only if you
deliberately want the data on another drive."""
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
PHOTOS_DIR = DATA_DIR / "test_photos"   # YOUR real labelled photos for scripts/evaluate_real.py (set_number.jpg)
MODELS_DIR = DATA_DIR / "models"        # models/rules the program learns from corrections (versioned, rollbackable)
BACKUPS_DIR = DATA_DIR / "backups"      # zips made by scripts/backup.py

# Dev convenience: requests from the same machine skip the token. Turn this off for any
# deployment that sits behind a reverse proxy (every request would look like loopback).
LOOPBACK_BYPASS = os.environ.get("CARDVAULT_REQUIRE_TOKEN", "0") != "1"


def ensure_dirs() -> None:
    for d in (DATA_DIR, IMAGES_DIR, INDEX_DIR, SCANS_DIR, PHOTOS_DIR, MODELS_DIR, BACKUPS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_token() -> str:
    """Pairing token that phones present. Generated once, stored next to the data."""
    ensure_dirs()
    if not TOKEN_PATH.exists():
        TOKEN_PATH.write_text(secrets.token_urlsafe(18))
    return TOKEN_PATH.read_text().strip()
