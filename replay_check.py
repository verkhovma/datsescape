"""Offline one-step comparisons on local --viz recordings. No network access."""
import argparse
import gzip
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from datsescape_bot.state import Arena
from datsescape_bot.courier import Courier
from datsescape_bot.strategy import Strategy
from datsescape_bot.viz_state import HISTORY


def reconstruct(s):
    mice = s["mice"]
    data = dict(roundId=s["round_id"], turnNo=s["turn_no"], size=s.get("size"),
                cells=s["visible_cells"], walls=s["visible_walls"], moves=s["moves"],
                evacuationCells=s.get("exits", []), exit=s["center"]["hint"], mice=mice,
                enemy=[dict(e, id=f"enemy-{i}", seenBy=[mice[j]["id"] for j in e["seen_by_own"]])
                       for i, e in enumerate(s["enemies"])],
                traps=[dict(position=b["pos"], facing=b["direction"]) for b in s["balls"]])
    for r in s["resources"]:
        if r["last_seen_turn"] != s["turn_no"]:
            continue
        kind = {"bag": "bags", "belt": "belts", "armor": "armors", "cap": "caps"}.get(r["kind"], r["kind"])
        entry = r["pos"] + [r["amount"]] if kind in ("coins", "cheese") else r["pos"]
        data.setdefault(kind, []).append(entry)
    return Arena.parse(data)


def paths(mice, actions):
    return {mice[a["mouse_index"]]["id"]: [tuple(p) for p in a["path"]]
            for a in actions if "path" in a and 0 <= a["mouse_index"] < len(mice)}


def compare(frames, *, hunt=False, farm=False, courier=False):
    strategy = Courier() if courier else Strategy(hunt=hunt, farm=farm)
    stats = Counter()
    recorded, planned = {}, {}
    walked = set()
    positions = {}
    previous = None
    inward = 0
    repeated = []
    for frame in frames:
        arena = reconstruct(frame)
        if previous == arena.turn_no - 1:
            for result in arena.moves:
                mid = result.get("mouseId")
                cells = recorded.get(mid, [])[:result.get("steps", 0)]
                if result.get("reason") == "trap" and result.get("alive") is False:
                    stats["fatal_traps"] += 1
                    if tuple(result["position"]) in planned.get(mid, []):
                        repeated.append(previous)
                if result.get("reason") in ("trap", "teleport"):
                    cells = cells[:-1]
                walked.update(cells)
        else:
            recorded = {}
            positions = {}
        previous = arena.turn_no
        for m in arena.mice:
            positions.setdefault(m.id, []).append(m.position)
        # Learn only the recorded actions, never the hypothetical commands.
        strategy.memory.last_paths = recorded
        _, actions = strategy.plan_turn(arena, turns_left=frame.get("turns_left"))
        recorded = paths(frame["mice"], frame["actions"]) if frame.get("status") == "accepted" else {}
        planned = {}
        stats["frames"] += 1
        stats["solo_frames"] += int(len(arena.mice) == 1)
        stats["enemy_frames"] += int(bool(arena.enemies))
        stats["recorded_dashes"] += sum(a["kind"] == "dash" for a in frame["actions"])
        stats["planned_dashes"] += sum("target" in a for a in actions.values())
        for m in arena.mice:
            act = actions.get(m.id, {})
            route = [tuple(p) for p in act.get("path", [])]
            if "target" in act:
                route = route[:-1]
            planned[m.id] = route
            if not route:
                continue
            stats["steps"] += len(route)
            if arena.size:
                center = tuple(v//2 for v in arena.size)
                inward += math.dist(m.position, center) - math.dist(route[-1], center)
            if m.hp <= 50 and "cap" not in m.equipment:
                stats["wounded_steps"] += len(route)
                stats["wounded_unwalked"] += sum(p not in walked for p in route)
            trail = positions.get(m.id, [])
            if len(trail) >= 2:
                if route[0] == trail[-2]:
                    stats["planned_reversals"] += 1
                if route[-1] == trail[-2] and route[-1] != trail[-1]:
                    stats["planned_bounce"] += 1
                recent = set(trail[-7:-1])
                stats["planned_recent_steps"] += sum(p in recent for p in route)
    return dict(stats, repeated_fatal_cells_on_turns=repeated, planned_inward_gain=round(inward, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", help="Round id (latest by default)")
    parser.add_argument("--strategy", choices=("courier", "balanced", "hunt", "farm"), default="courier")
    args = parser.parse_args()
    path = Path(__file__).resolve().with_name(HISTORY)
    if not path.exists():
        parser.error("Record a game with --viz first")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        latest = db.execute("SELECT round FROM frames ORDER BY captured DESC LIMIT 1").fetchone()
        if not latest:
            parser.error("No recorded frames")
        rows = db.execute("SELECT data FROM frames WHERE round=? ORDER BY turn",
                          (args.round or latest[0],))
        frames = (json.loads(gzip.decompress(blob)) for blob, in rows)
        print(json.dumps(compare(frames, courier=args.strategy == "courier", hunt=args.strategy == "hunt",
                                  farm=args.strategy == "farm"), indent=2))


if __name__ == "__main__":
    main()
