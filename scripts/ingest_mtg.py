#!/usr/bin/env python3
"""Load Magic printings + reference images.

  python scripts/ingest_mtg.py --query "set:2xm" --query "set:lea"     # a few sets
  python scripts/ingest_mtg.py --bulk                                   # everything (large)
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jestersvault.ingest import ingest

ap = argparse.ArgumentParser()
ap.add_argument("--query", action="append", default=[], help="Scryfall search; repeatable")
ap.add_argument("--bulk", action="store_true", help="whole catalogue via Scryfall bulk data")
ap.add_argument("--limit", type=int)
ap.add_argument("--no-images", action="store_true")
a = ap.parse_args()
qs = [None] if a.bulk else a.query
if not qs:
    ap.error("give --query or --bulk")
print(f"ingested {ingest('mtg', qs, limit=a.limit, images=not a.no_images)} printings")
