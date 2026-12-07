"""Entrypoint launcher for the BTC & XAUUSD Market Intelligence Dashboard."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port_raw = os.getenv("PORT", "8000")
    try:
        port = int(port_raw)
    except ValueError:
        port = 8000

    url = f"http://{host}:{port}"
    print("=" * 64)
    print("  BTC & XAUUSD Market Intelligence Dashboard")
    print("=" * 64)
    print(f"  Dashboard URL : {url}")
    print(f"  API Docs      : {url}/docs")
    print(f"  Health Check  : {url}/api/health")
    print("=" * 64)

    uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
