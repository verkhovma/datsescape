"""Visualisation server / snapshot generator for viz.html.

Serve the dashboard and local snapshots:

    python viz.py [--port 8765] [--open]

Generate viz_state.json from a saved raw arena dump (no server needed):

    python viz.py --snapshot arena_dump_live.json

Live mode: start the bot with ``--viz``. The page checks for new frames every second.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import webbrowser
import sqlite3
from collections import Counter
from contextlib import closing
from urllib.parse import urlsplit, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy
from datsescape_bot.viz_state import HISTORY, build_viz_state, write_viz_state

ROOT = Path(__file__).resolve().parent
STATE_NAME = "viz_state.json"


def report(path: Path, round_id: str | None = None, start: int = 0) -> dict:
    """Summarise observed results, never count carried loot as banked points."""
    counts, statuses = Counter(), Counter()
    closest, peak, lost, max_ms = None, 0, 0, 0
    first = last = None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if round_id is None:
            round_id, = db.execute("SELECT round FROM frames ORDER BY captured DESC LIMIT 1").fetchone()
        for turn, data in db.execute(
                "SELECT turn, data FROM frames WHERE round=? AND turn>=? ORDER BY turn",
                (round_id, start)):
            s = json.loads(gzip.decompress(data))
            statuses[s.get("status", "unknown")] += 1
            if first is None:
                first = turn
            if last == turn - 1:
                for move in s.get("moves", []):
                    counts[move.get("reason") or "ok"] += 1
                    if move.get("alive") is False and move.get("reason") != "recalled":
                        lost += 1
            last = turn
            max_ms = max(max_ms, s.get("plan_ms") or 0)
            peak = max(peak, sum(m["coins"] for m in s["mice"]))
            if s.get("size") and s["mice"]:
                center = [v // 2 for v in s["size"]]
                nearest = min(math.dist(m["pos"], center) for m in s["mice"])
                if closest is None or nearest < closest:
                    closest = nearest
    return {"round": round_id, "first": first, "last": last, "frames": statuses.total(),
            "commands": statuses, "results": counts, "lost": lost, "peak_carried": peak,
            "wall_percent": round(100*counts["wall"]/counts.total(), 1) if counts else None,
            "nearest_center": round(closest, 1) if closest is not None else None,
            "max_plan_ms": max_ms}


def make_snapshot(arena_path: str) -> Path:
    raw = json.loads(Path(arena_path).read_text(encoding="utf-8"))
    arena = Arena.parse(raw)
    strategy = Strategy()
    payload, _actions = strategy.plan_turn(arena)
    out = ROOT / STATE_NAME
    state = build_viz_state(arena, strategy.memory, payload)
    write_viz_state(str(out), state, record=True)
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
        self._body(body, content_type)

    def _body(self, body: bytes, content_type="application/json", compressed=False):
        self.send_response(200)
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _history(self, route):
        args = parse_qs(urlsplit(self.path).query)
        try:
            uri = (ROOT / HISTORY).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
                if route == "/history":
                    rows = db.execute("SELECT round, turn, captured FROM frames ORDER BY captured")
                    rounds = {}
                    for ident, turn, captured in rows:
                        rounds.setdefault(ident, []).append(turn)
                    self._body(json.dumps(list(rounds.items())).encode())
                    return
                row = db.execute("SELECT data FROM frames WHERE round=? AND turn=?",
                                 (args["round"][0], int(args["turn"][0]))).fetchone()
                if row:
                    self._body(row[0], compressed=True)
                    return
        except (sqlite3.Error, ValueError, OverflowError, KeyError):
            if route == "/history":
                self._body(b"[]")
                return
        self.send_error(404)

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        route = self.path.split("?", 1)[0]
        if route in ("/", "/viz.html"):
            self._send_file(ROOT / "viz.html", "text/html; charset=utf-8")
        elif route in ("/viz.js", "/viz.css"):
            mime = "text/javascript" if route.endswith(".js") else "text/css"
            self._send_file(ROOT / route[1:], mime + "; charset=utf-8")
        elif route in ("/history", "/frame"):
            self._history(route)
        elif route == "/viz_state.json":
            self._send_file(ROOT / STATE_NAME, "application/json")
        else:
            self.send_error(404)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DatsEscape visualiser")
    parser.add_argument("--report", action="store_true", help="print local replay statistics and exit")
    parser.add_argument("--round", help="round id for --report (default: latest)")
    parser.add_argument("--from-turn", type=int, default=0, help="first frame for --report")
    parser.add_argument("--snapshot", default=None,
                        help="arena JSON dump to render into viz_state.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true",
                        help="open the page in the default browser")
    parser.add_argument("--no-serve", action="store_true",
                        help="with --snapshot: only write viz_state.json, do not serve")
    args = parser.parse_args(argv)
    if args.report:
        if not (ROOT / HISTORY).is_file():
            parser.error("No recorded frames. Run the bot with --viz first.")
        print(json.dumps(report(ROOT / HISTORY, args.round, args.from_turn), indent=2))
        return 0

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
