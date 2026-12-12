import collections
import gzip
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from datsescape_bot.viz_state import HISTORY

path = Path(__file__).resolve().with_name(HISTORY)
with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
    rows = db.execute(
        "SELECT data FROM frames WHERE round=? ORDER BY turn",
        ("18554-06f96a",)).fetchall()
frames = [json.loads(gzip.decompress(b)) for b, in rows]
print("frame keys:", sorted(frames[0].keys()))
reasons = collections.Counter()
deaths = []
for f in frames:
    for mv in f.get("moves") or []:
        reasons[mv.get("reason")] += 1
        if mv.get("alive") is False or mv.get("reason") in ("trap", "dead"):
            deaths.append((f["turn_no"], mv))
print("move reasons:", dict(reasons))
print(f"death events: {len(deaths)}")
for turn, mv in deaths:
    if 485 <= turn <= 530 and mv.get("alive") is False:
        print("WIPE", turn, mv.get("mouseId"), mv.get("reason"), mv.get("position"),
              "steps=", mv.get("steps"), "/", mv.get("requested"))
for turn, mv in deaths[-3:]:
    print(turn, mv.get("mouseId"), mv.get("reason"), mv.get("position"),
          "alive=", mv.get("alive"), "steps=", mv.get("steps"), "/", mv.get("requested"))
print("\nlethal trap classification (cell known in PREVIOUS frame?):")
prev_by_turn = {}
for i, f in enumerate(frames):
    if i == 0:
        continue
    prev = frames[i - 1]
    known = {tuple(t["pos"]): t for t in prev.get("traps") or []}
    turn = f["turn_no"]
    for mv in f.get("moves") or []:
        if mv.get("reason") != "trap" or mv.get("alive") is not False:
            continue
        pos = tuple(mv.get("position") or ())
        info = known.get(pos)
        hp_before = None
        for mfile in prev.get("mice") or []:
            if mfile.get("id") == mv.get("mouseId"):
                hp_before = mfile.get("hp")
        if info is None:
            cls = "UNKNOWN first touch"
        elif info.get("active_now"):
            cls = "known ACTIVE (crossed anyway?)"
        else:
            cls = f"known inactive, reactivates turn {info.get('reactivate_turn')} (death turn {turn - 1})"
        print(f"  turn {turn - 1}: mouse {str(mv.get('mouseId'))[:8]} hp_before={hp_before} pos={pos} -> {cls} steps={mv.get('steps')}/{mv.get('requested')}")

trap_events = []
for f in frames:
    for key in ("trap_events", "trapEvents"):
        for ev in f.get(key) or []:
            trap_events.append((f["turn_no"], ev))
print("trap events:", len(trap_events))
for t, ev in trap_events[-6:]:
    print(t, ev)
