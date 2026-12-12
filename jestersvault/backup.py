"""Back up what cannot be re-created: the database (your collection!), scans, your test photos,
learned models and the pairing token. Card images and the recognition index are NOT included:
they are re-downloaded/rebuilt by the ingest scripts and would make every backup gigabytes."""
import sqlite3
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

from . import config


def make_backup(dest_dir: Path | None = None) -> Path:
    config.ensure_dirs()
    if not config.DB_PATH.exists():
        raise FileNotFoundError(f"No database at {config.DB_PATH} yet; nothing to back up.")
    dest = Path(dest_dir) if dest_dir else config.BACKUPS_DIR
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"jestersvault-{datetime.now():%Y%m%d-%H%M%S}.zip"
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "jestersvault.db"
        src, dst = sqlite3.connect(config.DB_PATH), sqlite3.connect(snap)
        src.backup(dst)               # consistent snapshot even while the server is running
        dst.close(); src.close()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(snap, "jestersvault.db")
            if config.TOKEN_PATH.exists():
                z.write(config.TOKEN_PATH, "token.txt")
            for folder in (config.SCANS_DIR, config.MODELS_DIR, config.PHOTOS_DIR):
                for f in folder.rglob("*"):
                    if f.is_file():
                        z.write(f, f.relative_to(config.DATA_DIR))
    return out
