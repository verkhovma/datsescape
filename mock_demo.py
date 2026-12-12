"""Offline demo: run the strategy against a tiny simulated server.

No token and no network needed:

    python mock_demo.py

It simulates movement/economy rules from the documentation on an open map:
the mouse collects coins, fills up, returns to the centre and evacuates.
"""

from __future__ import annotations

from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy

START = (2, 5)
CENTER = (28, 5)
VEC_TO_NAME = {(1, 0): "right", (-1, 0): "left",
               (0, 1): "down", (0, -1): "up"}


def main() -> None:
    strat = Strategy()
    pos, facing = START, "right"
    hp, carried, cheese = 100, 0, 0
    score = 0
    coins = {(6, 5): 3, (11, 5): 2, (16, 5): 2}
    cheese_cells = {(4, 10): 1}
    cells = [[x, y] for x in range(31) for y in range(31)]

    for turn in range(1, 16):
        data = {
            "roundId": "mock-round",
            "turnNo": turn,
            "nextTurnIn": 1.5,
            "exit": list(CENTER),
            "cells": cells,
            "walls": [],
            "coins": [[x, y, amt] for (x, y), amt in coins.items()],
            "cheese": [[x, y, amt] for (x, y), amt in cheese_cells.items()],
            "mice": [{
                "id": "m1", "position": list(pos), "facing": facing, "hp": hp,
                "pocket": {"coins": carried, "cheese": cheese},
                "equipment": {},
            }],
            "enemy": [],
        }
        payload, _ = strat.plan_turn(Arena.parse(data))
        act = payload["mice"][0] if payload["mice"] else {}
        print(f"turn {turn:2d} pos={pos} facing={facing:5s} coins={carried} "
              f"-> action={act}")

        if "path" in act:
            path = [tuple(c) for c in act["path"]]
            prev = path[-2] if len(path) > 1 else pos
            facing = VEC_TO_NAME[(path[-1][0] - prev[0], path[-1][1] - prev[1])]
            pos = path[-1]
            if pos in coins and carried < 5:
                take = min(coins[pos], 5 - carried)
                carried += take
                coins[pos] -= take
                if coins[pos] <= 0:
                    del coins[pos]
            if pos in cheese_cells and cheese < 2:
                cheese += cheese_cells.pop(pos)
            if pos == CENTER:
                gained = 1 + carried * 15
                score += gained
                print(f"         evacuated! +{gained} points, total score={score}")
                carried = 0
                pos, facing = START, "up"  # fresh campaign
        elif act.get("heal"):
            cheese -= act["heal"]
            hp = min(100, hp + 50 * act["heal"])
        elif act.get("facing"):
            facing = act["facing"]

        if score > 0 and turn > 8:
            break
    print(f"final score in mock demo: {score}")


if __name__ == "__main__":
    main()
