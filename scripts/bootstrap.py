#!/usr/bin/env python3
"""One-command setup on a new machine (Windows, macOS, Linux).

  python scripts/bootstrap.py                     # install + ingest Magic printings since 2015 + build index
  python scripts/bootstrap.py --since 2019-01-01  # smaller/faster
  python scripts/bootstrap.py --quick             # two small sets only, to see it work in a few minutes
  python scripts/bootstrap.py --skip-ingest       # just install (e.g. if data/ was copied over)

Needs Python 3.11+ and internet. Everything is installed into ./.venv; nothing system-wide is touched.
Re-running is safe: finished downloads are skipped.
"""
import argparse, os, subprocess, sys, venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--since", default="2015-01-01", help="ingest Magic printings released on/after this date")
ap.add_argument("--quick", action="store_true", help="only two small sets (fast smoke test)")
ap.add_argument("--skip-ingest", action="store_true")
a = ap.parse_args()

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (you have {sys.version.split()[0]}). Install a newer Python and re-run.")

vdir = ROOT / ".venv"
py = vdir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if not py.exists():
    print("== creating virtual environment (.venv)")
    venv.create(vdir, with_pip=True)


def run(*cmd):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


print("== installing dependencies")
run(py, "-m", "pip", "install", "--quiet", "--upgrade", "pip")
run(py, "-m", "pip", "install", "--quiet", "-e", ".[dev]")

if not a.skip_ingest:
    queries = ["set:m21", "set:2xm"] if a.quick else [f"game:paper date>={a.since}"]
    print(f"== ingesting Magic card data and reference images: {queries}")
    print("   (the full 2015+ range is ~70k printings, ~7 GB, roughly 20-30 minutes; safe to re-run if interrupted)")
    args = [py, "scripts/ingest_mtg.py"]
    for q in queries:
        args += ["--query", q]
    run(*args)
    print("== building the recognition index")
    run(py, "scripts/build_index.py")

print("== running the tests")
run(py, "-m", "pytest", "-q", "-p", "no:warnings")

activate = r".venv\Scripts\python" if os.name == "nt" else ".venv/bin/python"
print(f"""
Done. Start it with:

    {activate} -m jestersvault.server

then open http://localhost:8000 on this computer. It also prints a phone link (same Wi-Fi) and a QR code
appears on the app's "Pair phone" tab.
""")
