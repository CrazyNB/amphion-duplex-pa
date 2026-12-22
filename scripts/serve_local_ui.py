#!/usr/bin/env python3
"""Lightweight local web server for the PA-9B v4.2 Glass-Box Test Console (http://127.0.0.1:8787).

Serves `web/index.html` and injects the active A100 backend URL via `/local_config.json`
so the browser page auto-connects immediately with zero manual copy-paste!

Usage:
    python3 scripts/serve_local_ui.py --backend https://xxxx.trycloudflare.com --port 8787
"""
from __future__ import annotations

import argparse
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve PA-9B v4.2 Local Glass-Box Web Console.")
    ap.add_argument("--backend", default="", help="A100 backend base URL (e.g. https://xxxx.trycloudflare.com)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()

    backend_url = args.backend.rstrip("/")

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(WEB_DIR), **kw)

        def do_GET(self):
            if self.path.split("?")[0] == "/local_config.json":
                payload = json.dumps({"backend_url": backend_url}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            super().do_GET()

        def log_message(self, fmt, *a):
            pass  # keep terminal clean

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[UI] PA-9B v4.2 Glass-Box Console serving at http://{args.host}:{args.port}/", flush=True)
    if backend_url:
        print(f"[UI] Default A100 Backend: {backend_url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
