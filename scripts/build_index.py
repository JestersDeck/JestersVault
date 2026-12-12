#!/usr/bin/env python3
"""Build the recognition index from the downloaded reference images."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jestersvault.vision.index import build_index

ap = argparse.ArgumentParser()
ap.add_argument("--game", default="mtg")
build_index(ap.parse_args().game)
