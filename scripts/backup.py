#!/usr/bin/env python3
"""Back up your collection database, scans, test photos and learned models to data/backups/.

  python scripts/backup.py                  # -> data/backups/cardvault-YYYYMMDD-HHMMSS.zip
  python scripts/backup.py --to D:\\backups  # or copy it to another drive

To restore: close the server, unzip over the data/ folder (cardvault.db, scans/, models/, test_photos/).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardvault.backup import make_backup

ap = argparse.ArgumentParser()
ap.add_argument("--to", type=Path, help="folder to write the backup to (default: data/backups)")
out = make_backup(ap.parse_args().to)
print(f"backup written: {out}  ({out.stat().st_size / 1e6:.1f} MB)")
