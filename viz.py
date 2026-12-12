"""Visualisation server / snapshot generator for viz.html.

Serve (only viz.html and viz_state.json are exposed):

    python viz.py [--port 8765] [--open]

Generate viz_state.json from a saved raw arena dump (no server needed):

    python viz.py --snapshot arena_dump_live.json

Live mode: start the bot with ``--viz`` and this page refreshes every 2 s.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy
from datsescape_bot.viz_state import build_viz_state, write_viz_state

ROOT = Path(__file__).resolve().parent
STATE_NAME = "viz_state.json"


def make_snapshot(arena_path: str) -> Path:
    raw = json.loads(Path(arena_path).read_text(encoding="utf-8"))
    arena = Arena.parse(raw)
    strategy = Strategy()
    payload, _actions = strategy.plan_turn(arena)
    out = ROOT / STATE_NAME
    state = build_viz_state(arena, strategy.memory, payload)
    write_viz_state(str(out), state)
    return out


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the console readable
        pass

    def _send_file(self, path: Path, content_type: str) -> None:
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        route = self.path.split("?", 1)[0]
        if route in ("/", "/viz.html"):
            self._send_file(ROOT / "viz.html", "text/html; charset=utf-8")
        elif route == "/viz_state.json":
            self._send_file(ROOT / STATE_NAME, "application/json")
        else:
            self.send_error(404)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DatsEscape visualiser")
    parser.add_argument("--snapshot", default=None,
                        help="arena JSON dump to render into viz_state.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true",
                        help="open the page in the default browser")
    parser.add_argument("--no-serve", action="store_true",
                        help="with --snapshot: only write viz_state.json, do not serve")
    args = parser.parse_args(argv)

    if args.snapshot:
        out = make_snapshot(args.snapshot)
        print(f"snapshot written: {out}")
        if args.no_serve:
            return 0

    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    url = f"http://{args.host}:{args.port}/viz.html"
    print(f"visualiser: {url}  (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
