"""Launch THICKET Lab:  python run.py  [--port 8000] [--host 127.0.0.1]"""
import argparse
import os
import sys
import webbrowser
import threading

import uvicorn

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="THICKET Lab server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    url = f"http://{a.host}:{a.port}"
    print(f"\n  THICKET Lab  ->  {url}\n")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("backend.main:app", host=a.host, port=a.port, log_level="info")
