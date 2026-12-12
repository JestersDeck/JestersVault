"""python -m jestersvault.server  -> starts the API + UI and prints the phone pairing link."""
import argparse

import uvicorn

from .. import config
from .app import lan_ip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 lets your phone reach it on the LAN")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"\n  Data folder: {config.DATA_DIR}")
    print(f"  Desktop:  http://localhost:{a.port}")
    print(f"  Phone:    http://{lan_ip()}:{a.port}/?token={config.get_token()}   (or scan the QR on the Pair tab)\n")
    uvicorn.run("jestersvault.server.app:app", host=a.host, port=a.port, log_level="warning")


main()
