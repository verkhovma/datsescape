import unittest

from datsescape_bot.planner import Planner
from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy


def view(turn=1, mice=None, enemies=(), **fields):
    if mice is None:
        mice = [dict(id="a", position=[411, 19], facing="right", hp=100)]
    return Arena.parse(dict(roundId="r", turnNo=turn, size=[823, 823], mice=mice,
                            enemy=list(enemies), cells=[[x, 19] for x in range(390, 431)],
                            **fields))


class AntiLoopTests(unittest.TestCase):
    def test_track_progress_cycle_escape_and_bad_goal(self):
        s = Strategy()
        trail = [[411, 19], [412, 19], [411, 19], [412, 19]]
        for i, pos in enumerate(trail, start=1):
            arena = view(turn=i, mice=[dict(id="a", position=pos, facing="right", hp=100)])
            s.plan_turn(arena)
        self.assertGreaterEqual(s._escape_until.get("a", 0), 12)
        self.assertEqual(s._bad_goals.get("a"), ((412, 19), 44))

    def test_advance_avoids_recent_corridor(self):
        def build(trail, escaping):
            s = Strategy()
            s.memory.passable = {(x, 19) for x in range(408, 417)}
            m = view(mice=[dict(id="a", position=[412, 19])]).mice[0]
            if trail:
                s._recent["a"] = trail
            if escaping:
                s._escape_until["a"] = 99
            return s, m

        s, m = build([(415, 19), (414, 19), (413, 19), (412, 19)], True)
        prefix = s._advance(m, Planner(s.memory), (430, 19), 10, set(), [])
        self.assertLessEqual(prefix[0][0], 412)  # not east into the recent corridor

        s, m = build([], False)
        prefix = s._advance(m, Planner(s.memory), (430, 19), 10, set(), [])
        self.assertGreater(prefix[0][0], 412)  # no history: straight east

    def test_explore_blacklists_expired_target(self):
        s = Strategy()
        arena = view(turn=20)
        s._explore_targets["a"] = ((450, 19), 8)
        s._explore(arena.mice[0], arena, Planner(s.memory), set())
        self.assertEqual(s._bad_goals["a"][0], (450, 19))

        # A fresh goal landing on an active bad goal is shifted aside.
        s2 = Strategy()
        arena2 = view(turn=20)
        s2._bad_goals["a"] = ((429, 19), 999)
        s2._explore(arena2.mice[0], arena2, Planner(s2.memory), set())
        self.assertNotEqual(s2._explore_targets["a"][0], (429, 19))

    def test_visit_heat_breaks_multi_branch_dead_end_globally(self):
        # Simulate a carrier in a T-pocket with two dead-end branches and one
        # real corridor east to (430, 19): even without knowing the dead ends
        # initially, global visit heat guarantees it never loops and reaches goal.
        for farm in (False, True):
            with self.subTest(farm=farm):
                s = Strategy(farm=farm)
                passable = (
                    {(411, y) for y in range(12, 27)}
                    | {(x, 19) for x in range(411, 431)}
                )
                walls = (
                    {(410, y) for y in range(11, 28)}
                    | {(412, y) for y in range(11, 28) if y != 19}
                    | {(411, 11), (411, 27)}
                    | {(x, 18) for x in range(412, 432)}
                    | {(x, 20) for x in range(412, 432)}
                    | {(431, 19)}
                )
                pos = (411, 19)
                facing = "up"
                v2n = {(1, 0): "right", (-1, 0): "left", (0, 1): "down", (0, -1): "up"}
                for turn in range(1, 35):
                    vis_cells = [list(c) for c in passable if abs(c[0] - pos[0]) + abs(c[1] - pos[1]) <= 6]
                    vis_walls = [list(w) for w in walls if abs(w[0] - pos[0]) + abs(w[1] - pos[1]) <= 6]
                    a = Arena.parse(dict(
                        roundId="r", turnNo=turn, size=[823, 823],
                        exit=[430, 19],
                        cells=vis_cells, walls=vis_walls,
                        mice=[dict(id="a", position=list(pos), facing=facing,
                                   hp=50, pocket={"coins": 5})],
                    ))
                    _, acts = s.plan_turn(a)
                    act = acts.get("a", {})
                    if act.get("path"):
                        path = [tuple(p) for p in act["path"]]
                        prev = path[-2] if len(path) > 1 else pos
                        facing = v2n[(path[-1][0] - prev[0], path[-1][1] - prev[1])]
                        pos = path[-1]
                    if pos == (430, 19):
                        break
                self.assertEqual(pos, (430, 19))
