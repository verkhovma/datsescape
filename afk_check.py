import gzip
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from datsescape_bot.viz_state import HISTORY

path = Path(__file__).resolve().with_name(HISTORY)
with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
    round_id = db.execute(
        "SELECT round FROM frames ORDER BY captured DESC LIMIT 1").fetchone()[0]
    rows = db.execute("SELECT data FROM frames WHERE round=? ORDER BY turn",
                      (round_id,)).fetchall()
frames = [json.loads(gzip.decompress(b)) for b, in rows]
print(f"round {round_id}: {len(frames)} frames, last turn {frames[-1]['turn_no']}")

# position streak per mouse id over the final frames
streak = {}
idle_ids = []
last = frames[-1]
prev_positions = {}
for f in reversed(frames):
    for m in f["mice"]:
        streak[m["id"]] = streak.get(m["id"], 0) + 1 if prev_positions.get(m["id"]) == m["pos"] else 0
        prev_positions[m["id"]] = m["pos"]
    if any(streak.get(m["id"], 0) >= 8 for m in f["mice"]):
        pass

enemies = [tuple(e["pos"]) for e in last.get("enemies") or []]
print(f"\nlast frame turn {last['turn_no']}, status={last.get('status')}, "
      f"turns_left={last.get('turns_left')}, enemies visible: {len(enemies)}")
for i, m in enumerate(last["mice"]):
    pos = tuple(m["pos"])
    nearest = min((abs(pos[0] - e[0]) + abs(pos[1] - e[1]) for e in enemies), default=None)
    acts = [a for a in last.get("actions") or []
            if 0 <= a.get("mouse_index", -1) < len(last["mice"])
            and last["mice"][a["mouse_index"]]["id"] == m["id"]]
    print(f"mouse[{i}] id={m['id'][:8]} pos={m['pos']} hp={m['hp']} coins={m['coins']} "
          f"cheese={m['cheese']} equip={m['equipment']} dash_cd={m['dash_cooldown']} "
          f"immune={m['immunity_turns']} in_spawn={m.get('in_spawn')} "
          f"streak_same_pos={streak.get(m['id'], 0)} nearest_enemy={nearest} "
          f"last_actions={[(a.get('kind'), len(a.get('path') or [])) for a in acts]}")

print("\nlast 6 frame statuses:", [(f["turn_no"], f.get("status")) for f in frames[-6:]])

print("\ntrajectories over last 15 frames (pos, coins, hp):")
history = defaultdict(list)
for f in frames[-15:]:
    for m in f["mice"]:
        history[m["id"]].append((tuple(m["pos"]), m["coins"], m["hp"]))
for mid, seq in history.items():
    same = sum(1 for a, b in zip(seq, seq[1:]) if a[0] == b[0])
    print(f"  {mid[:8]} still={same}/{len(seq) - 1} last={seq[-1]}")
    print("    ", " -> ".join(str(s[0]) for s in seq[-8:]))
