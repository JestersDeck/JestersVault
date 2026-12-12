#!/usr/bin/env python3
"""Show where everything lives and whether the one-folder layout is intact."""
import os, sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jestersvault import config

def size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0
def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
def count(p: Path) -> int:
    return sum(1 for f in p.rglob("*") if f.is_file()) if p.exists() else 0

config.migrate_legacy_db()
print(f"working folder : {config.ROOT}")
print(f"data folder    : {config.DATA_DIR}")
inside = config.ROOT in config.DATA_DIR.resolve().parents or config.DATA_DIR.resolve() == config.ROOT
print("layout         : " + ("OK, all data is inside the working folder" if inside else
      f"WARNING data is OUTSIDE the working folder (JESTERSVAULT_DATA={os.environ.get('JESTERSVAULT_DATA') or os.environ.get('CARDVAULT_DATA')})"))
venv = config.ROOT / ".venv"
print(f"python env     : {venv if venv.exists() else '(none here; using ' + sys.prefix + ')'}")
print("\n  what                     where                       files      size")
for label, p in (("database", config.DB_PATH), ("reference card images", config.IMAGES_DIR), ("recognition index", config.INDEX_DIR),
                 ("scans (your photos)", config.SCANS_DIR), ("test photos", config.PHOTOS_DIR),
                 ("learned models", config.MODELS_DIR), ("backups", config.BACKUPS_DIR)):
    rel = p.relative_to(config.DATA_DIR.parent) if p.exists() or True else p
    n, sz = (1, p.stat().st_size) if p.is_file() and p.exists() else (count(p), size(p))
    print(f"  {label:24s} {str(rel):27s} {n:7d} {human(sz):>9s}")
if config.DB_PATH.exists():
    c = sqlite3.connect(config.DB_PATH)
    print("\ndatabase contents:")
    for t in ("printings", "collection_items", "scans", "corrections"):
        try: print(f"  {t:18s} {c.execute(f'select count(*) from {t}').fetchone()[0]:>8d} rows")
        except sqlite3.Error: print(f"  {t:18s} (table not created yet)")
last = sorted(config.BACKUPS_DIR.glob("*.zip"))[-1:] if config.BACKUPS_DIR.exists() else []
print("\nlast backup    : " + (last[0].name if last else "none yet. Run: python scripts/backup.py"))
