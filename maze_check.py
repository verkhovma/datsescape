"""Closed-loop offline benchmark. Only the simulated server sees the maze."""
import argparse
import random

from datsescape_bot.courier import Courier
from datsescape_bot.planner import DIRS, distance, validate_path
from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy


def maze(seed, size):
    rng = random.Random(seed)
    stack = [(1, 1)]
    floor = set(stack)
    while stack:
        x, y = stack[-1]
        options = [(x+2*dx, y+2*dy) for dx, dy in DIRS
                   if 0 < x+2*dx < size-1 and 0 < y+2*dy < size-1
                   and (x+2*dx, y+2*dy) not in floor]
        if not options:
            stack.pop()
            continue
        q = rng.choice(options)
        floor.update([q, ((x+q[0])//2, (y+q[1])//2)])
        stack.append(q)
    return floor


def play(bot, seed, size=31, limit=150):
    floor = maze(seed, size)
    pos = (1, 1)
    center = (size//2, size//2)
    coins = set(random.Random(seed).sample(sorted(floor - {pos, center}), 12))
    carried = 0
    moves = []
    for turn in range(1, limit+1):
        visible = {(pos[0]+x, pos[1]+y) for x in range(-3, 4)
                   for y in range(-3, 4) if abs(x)+abs(y) <= 3}
        arena = Arena.parse(dict(
            roundId=str(seed), turnNo=turn, size=[size, size], moves=moves,
            cells=list(visible & floor), walls=list(visible - floor),
            coins=[[x, y, 1] for x, y in sorted(visible & coins)],
            mice=[dict(id="m", position=pos, coins=carried, speed=5)]))
        _, acts = bot.plan_turn(arena, turns_left=limit-turn+1)
        path = list(map(tuple, acts.get("m", {}).get("path", [])))
        assert validate_path(pos, path, 5)
        move = dict(mouseId="m", steps=0, alive=True)
        for p in path:
            if p not in floor:
                move["reason"] = "wall"
                break
            pos = p
            move["steps"] += 1
        moves = [move]
        if pos in coins and carried < 5:
            coins.remove(pos)
            carried += 1
        if pos == center:
            return turn, carried
    return None, 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--strategy", choices=("balanced", "courier"), default="courier")
    args = parser.parse_args()
    bot = Courier if args.strategy == "courier" else Strategy
    results = [play(bot(), seed) for seed in range(args.runs)]
    print(args.strategy, "runs", len(results), "exits", sum(t is not None for t, _ in results),
          "loaded", sum(c > 0 for _, c in results), "coins", sum(c for _, c in results))
