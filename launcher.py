import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn
import app


def resource_path(relative: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / relative


def pick_port(preferred: int = 8000) -> int:
    for p in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return preferred


def wait_and_open(url: str, timeout_seconds: int = 60):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1):
                webbrowser.open(url)
                return
        except Exception:
            time.sleep(0.3)
    webbrowser.open(url)


if __name__ == "__main__":
    os.chdir(resource_path("."))
    port = pick_port(8000)
    url = f"http://127.0.0.1:{port}"
    print(f"\n  Subtitle Studio v{app.APP_VERSION}")
    print(f"  Opening {url} ...")
    print("  Keep this window open while using the app.\n")
    threading.Thread(target=wait_and_open, args=(url,), daemon=True).start()
    uvicorn.run(app.app, host="127.0.0.1", port=port, log_level="info")
