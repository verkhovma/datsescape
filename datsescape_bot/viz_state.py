"""Build a JSON snapshot of everything the visualiser needs to draw.

The snapshot is deliberately plain JSON (lists of [x, y] cells) so the
static page in ``viz.html`` can render it without any framework.  It is
written atomically by the runner every N turns when ``--viz`` is passed.
"""

from __future__ import annotations

import json
import os
import gzip
import sqlite3
import time
from pathlib import Path

from .memory import MapMemory, TrapInfo
from .state import Arena

HISTORY = "viz_history.sqlite"


def restore_map(path: str, arena: Arena) -> MapMemory | None:
    """Resume static geometry only. Never replay old actions or transient loot."""
    file = Path(path)
    if not file.is_file() or not arena.round_id:
        return None
    data = json.loads(file.read_bytes())
    if (data.get("round_id") != arena.round_id or data.get("turn_no", 0) >= arena.turn_no
            or tuple(data.get("size") or ()) != (arena.size or ())):
        return None
    memory = MapMemory()
    memory.reset(arena.round_id)
    memory.size = arena.size
    for key in ("walls", "passable", "spawn_cells", "ball_cells", "exits", "walked", "suspect"):
        getattr(memory, key).update(tuple(p) for p in data.get(key, []))
    memory._grow_bounds(list(memory.passable | memory.walls))
    for trap in data.get("traps", []):
        memory.traps[tuple(trap["pos"])] = TrapInfo(trap["kind"], trap["reactivate_turn"])
    return memory


def _cells(cells) -> list[list[int]]:
    return [[int(x), int(y)] for x, y in cells]


def build_viz_state(arena: Arena, memory: MapMemory, payload: dict) -> dict:
    mouse_index = {m.id: i for i, m in enumerate(arena.mice)}
    enemy_index = {e.id: i for i, e in enumerate(arena.enemies)}

    actions = []
    for entry in payload.get("mice", []) if isinstance(payload, dict) else []:
        if not isinstance(entry, dict):
            continue
        mid = entry.get("id")
        converted: dict = {
            "mouse_index": mouse_index.get(mid, -1),
            "kind": "wait",
        }
        if "path" in entry:
            converted["kind"] = "dash" if "target" in entry else "move"
            converted["path"] = [[int(x), int(y)] for x, y in entry["path"]]
        if "target" in entry:
            converted["target_index"] = enemy_index.get(entry["target"], -1)
            converted["boost"] = bool(entry.get("boost"))
        if "heal" in entry:
            converted["kind"] = "heal"
            converted["heal"] = int(entry["heal"])
        if "facing" in entry:
            converted["kind"] = "turn"
            converted["facing"] = entry["facing"]
        if entry.get("recall"):
            converted["kind"] = "recall"
        actions.append(converted)

    return {
        "captured": time.time(),
        "round_id": arena.round_id,
        "turn_no": arena.turn_no,
        "next_turn_in": arena.next_turn_in,
        "score": arena.score,
        "bounds": list(memory._bounds) if memory._bounds else None,
        "size": list(memory.size) if memory.size else None,
        "exits": _cells(sorted(memory.exits)),
        "danger": _cells(memory.danger_cells_next_turn()),
        "ball_speed": memory.ball_speed,
        "walked": _cells(memory.walked),
        "suspect": _cells(memory.suspect),
        "predicted_balls": _cells(b.position for b in memory.predicted_balls),
        "recall": bool(payload.get("recall")),
        "moves": [{key: mv[key] for key in ("mouseId", "reason", "action", "steps",
                                            "requested", "alive", "position") if key in mv}
                  for mv in arena.moves],
        "center": {
            "estimate": list(memory.center_estimate) if memory.center_estimate else None,
            "hint": list(memory.center_hint) if memory.center_hint else None,
            "circle_center": (list(memory.circle_center)
                              if memory.circle_center else None),
            "circle_radius": memory.circle_radius,
            "circle_coverage": memory.circle_coverage,
            "circle_rms": memory.circle_rms,
        },
        "walls": _cells(memory.walls),
        "passable": _cells(memory.passable),
        "visible_cells": _cells(arena.cells),
        "visible_walls": _cells(arena.walls),
        "spawn_cells": _cells(memory.spawn_cells),
        "ball_cells": _cells(memory.ball_cells),
        "resources": [
            {"pos": [int(p[0]), int(p[1])], "kind": info.kind,
             "amount": info.amount, "last_seen_turn": info.last_seen_turn}
            for p, info in sorted(memory.resources.items())
        ],
        "traps": [
            {"pos": [int(p[0]), int(p[1])], "kind": info.kind,
             "reactivate_turn": info.reactivate_turn,
             "active_now": memory.trap_is_active(p, arena.turn_no)}
            for p, info in sorted(memory.traps.items())
        ],
        "balls": [
            {"pos": list(b.position),
             "direction": list(b.direction) if b.direction else None,
             "history": _cells(b.history)}
            for b in memory.balls
        ],
        "mice": [
            {"id": m.id, "in_spawn": m.id in memory.in_spawn,
             "pos": list(m.position), "facing": list(m.facing),
             "hp": m.hp, "max_hp": m.max_hp, "speed": m.speed,
             "coins": m.coins, "cheese": m.cheese,
             "equipment": sorted(m.equipment),
             "dash_cooldown": m.dash_cooldown,
             "immunity_turns": m.immunity_turns}
            for m in arena.mice
        ],
        "enemies": [
            {"pos": list(e.position), "facing": list(e.facing),
             "hp": e.hp, "max_hp": e.max_hp, "speed": e.speed,
             "coins": e.coins, "cheese": e.cheese,
             "equipment": sorted(e.equipment),
             "seen_by_own": [mouse_index[s] for s in e.seen_by if s in mouse_index],
             "walked": _cells(e.walked),
             "dash_cooldown": e.dash_cooldown,
             "immunity_turns": e.immunity_turns}
            for e in arena.enemies
        ],
        "actions": actions,
    }


def write_viz_state(path: str, state: dict, *, record: bool = False) -> None:
    data = json.dumps(state, separators=(",", ":")).encode()
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    if record:
        blob = gzip.compress(data, compresslevel=1)
        db = sqlite3.connect(Path(path).with_name(HISTORY), timeout=0.25)
        try:
            # The dashboard or a longer report may still be reading old frames.
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS frames (
                    round TEXT, turn INTEGER, captured REAL, data BLOB,
                    PRIMARY KEY (round, turn))""")
                db.execute("CREATE INDEX IF NOT EXISTS timeline ON frames(captured, round, turn)")
                db.execute("INSERT OR REPLACE INTO frames VALUES (?, ?, ?, ?)",
                           (state["round_id"], state["turn_no"], state["captured"], blob))
        finally:
            db.close()
