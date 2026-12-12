"""Measure movement cycles in recorded --viz frames. Read-only, offline.

Per mouse id, over consecutive turns:
- bounce2: pos[t] == pos[t-2] != pos[t-1] (A-B-A ping-pong)
- cycle_p: last p positions equal the previous p (period-p loop, p=2..6)
- revisit6: pos[t] re-enters a cell seen within the last 6 turns (not the
  cell it just came from)
- stall: same position >=3 turns while the recorded action tried to move
- dash_cd_loop: a dash, then within 6 turns another dash by the same mouse
  with a repeated position pattern in between (skirmish orbit on cooldown)
"""
import argparse
import gzip
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from datsescape_bot.viz_state import HISTORY


def load_frames(round_id):
    path = Path(__file__).resolve().with_name(HISTORY)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if round_id is None:
            round_id = db.execute(
                "SELECT round FROM frames ORDER BY captured DESC LIMIT 1").fetchone()[0]
        rows = db.execute("SELECT data FROM frames WHERE round=? ORDER BY turn",
                          (round_id,)).fetchall()
    return round_id, [json.loads(gzip.decompress(b)) for b, in rows]


def analyze(frames):
    stats = Counter()
    kinds = Counter()
    seq = defaultdict(list)          # mouse id -> [(turn, pos, dash_cd)]
    dash_turns = defaultdict(list)   # mouse id -> [turn]
    stall_run = defaultdict(int)
    for frame in frames:
        mice = {m["id"]: m for m in frame["mice"]}
        idx = {m["id"]: i for i, m in enumerate(frame["mice"])}
        moved = set()
        for a in frame.get("actions") or []:
            kinds[a.get("kind")] += 1
            mid = frame["mice"][a["mouse_index"]]["id"] if 0 <= a.get("mouse_index", -1) < len(frame["mice"]) else None
            if mid is None:
                continue
            if a.get("kind") == "dash":
                dash_turns[mid].append(frame["turn_no"])
            if a.get("path"):
                moved.add(mid)
        for mid, m in mice.items():
            pos = tuple(m["pos"])
            hist = seq[mid]
            if hist and frame["turn_no"] == hist[-1][0] + 1:
                prev = [p for _, p, _ in hist]
                if len(prev) >= 2 and pos == prev[-2] and pos != prev[-1]:
                    stats["bounce2"] += 1
                for p in range(2, 7):
                    if len(prev) >= 2 * p and prev[-p:] == prev[-2 * p:-p] and len(set(prev[-p:])) > 1:
                        stats[f"cycle{p}"] += 1
                        break
                if pos in prev[-6:-1]:
                    stats["revisit6"] += 1
                if pos == prev[-1]:
                    stall_run[mid] += 1
                    if stall_run[mid] >= 2 and mid in moved:
                        stats["stall_move_attempts"] += 1
                else:
                    stall_run[mid] = 0
            else:
                stall_run[mid] = 0
                hist.clear()
            stats["mouse_turns"] += 1
            hist.append((frame["turn_no"], pos, m.get("dash_cooldown", 0)))
    for mid, turns in dash_turns.items():
        hist = {t: p for t, p, _ in seq[mid]}
        ordered = sorted(hist)
        for a, b in zip(turns, turns[1:]):
            if 0 < b - a <= 6:
                stats["dash_repeat_le6"] += 1
                window = [hist[t] for t in ordered if a - 1 <= t <= b and t in hist]
                if len(window) >= 4 and len(set(window)) <= 3:
                    stats["dash_orbit_small_area"] += 1
    stats["action_kinds"] = kinds
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", help="round id (latest by default)")
    args = parser.parse_args()
    round_id, frames = load_frames(args.round)
    stats = analyze(frames)
    kinds = stats.pop("action_kinds")
    mt = stats.get("mouse_turns", 1)
    print(f"round {round_id}: {len(frames)} frames")
    for key in sorted(stats):
        print(f"  {key}: {stats[key]} ({100.0 * stats[key] / mt:.1f}% of mouse-turns)"
              if key != "mouse_turns" else f"  mouse_turns: {stats[key]}")
    print("  action kinds:", dict(kinds))


if __name__ == "__main__":
    main()
