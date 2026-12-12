import unittest

from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy
from datsescape_bot.planner import Planner, validate_path


def view(turn=1, mice=None, enemies=(), **fields):
    if mice is None:
        mice = [dict(id="a", position=[411, 19], facing="right", hp=100)]
    return Arena.parse(dict(roundId="r", turnNo=turn, size=[823, 823], mice=mice,
                            enemy=list(enemies), cells=[[x, 19] for x in range(390, 431)],
                            **fields))


def foe(**fields):
    return dict(dict(id="e", position=[415, 19], facing="right", hp=100,
                     seenBy=["a"]), **fields)


class HuntTests(unittest.TestCase):
    def test_cap_protects_only_the_leading_mouse(self):
        squad = [dict(id="scout", position=[410, 19], equipment=["cap"], hp=70),
                 dict(id="follower", position=[411, 19], hp=100)]
        a = view(mice=squad, walls=[[x,y] for x in range(390,431) for y in (18,20)])
        s = Strategy(hunt=True)
        s.memory.reset(a.round_id)
        s.memory.ball_cells.add((413, 19))
        actions = s.plan_turn(a)[1]
        self.assertIn([413, 19], actions["scout"]["path"])
        self.assertNotIn([413, 19], actions["follower"]["path"])

    def test_turn_590_split_rolling_ball_crossing(self):
        s = Strategy(hunt=True)
        s.memory.passable = {(x, y) for x in range(301, 308) for y in (771, 772)}
        m = view(mice=[dict(id="a", position=[306, 771])]).mice[0]
        path = [(x, 771) for x in range(305, 300, -1)]
        used = {(304, 771)}
        alt = s._split_crossing(m, path, Planner(s.memory), 590, set(), used)
        self.assertTrue(validate_path(m.position, alt, m.speed))
        self.assertIn((304, 772), alt)
        self.assertNotIn((304, 771), alt)
        used.add((304, 772))
        self.assertEqual(s._split_crossing(m, path, Planner(s.memory), 590, set(), used),
                         [(305, 771)])

    def test_patrol_backtracks_out_of_side_room(self):
        # The only exit is behind us, beyond one turn of movement.
        cells = [[x, 25] for x in range(400, 414)]
        walls = [[x, y] for x in range(400, 414) for y in (24, 26)] + [[414, 25]]
        arena = view(mice=[dict(id="a", position=[411, 25])], walls=walls)
        arena.cells = list(map(tuple, cells))
        self.assertEqual(Strategy(hunt=True).plan_turn(arena)[1]["a"]["path"][-1], [406, 25])

    def test_healthy_target_only_engaged_in_hunt(self):
        arena = view(enemies=[foe()])
        self.assertNotIn("target", Strategy().plan_turn(arena)[1]["a"])
        act = Strategy(hunt=True).plan_turn(arena)[1]["a"]
        self.assertEqual(act["target"], "e")
        self.assertEqual(act["path"][-2:], [[414, 19], [415, 19]])

    def test_dash_restrictions(self):
        for enemy in (foe(immunityTurns=8), foe(seenBy=[])):
            act = Strategy(hunt=True).plan_turn(view(enemies=[enemy]))[1]["a"]
            self.assertNotIn("target", act)
        for status in (dict(dashCooldown=1), dict(immunityTurns=7)):
            arena = view(mice=[dict(id="a", position=[411, 19], facing="right", **status)],
                         enemies=[foe()])
            self.assertNotIn("target", Strategy(hunt=True).plan_turn(arena)[1]["a"])

    def test_finish_before_chipping_and_no_duplicate_staging(self):
        squad = [dict(id="a", position=[411, 19], facing="right", hp=90),
                 dict(id="b", position=[412, 19], facing="right"),
                 dict(id="c", position=[415, 21], facing="up")]
        arena = view(mice=squad, enemies=[foe(hp=80, seenBy=["a","b","c"]),
                                         foe(id="other", position=[418, 19])])
        actions = Strategy(hunt=True).plan_turn(arena)[1]
        self.assertEqual(sum(a.get("target") == "e" for a in actions.values()), 2)
        staging = [tuple(a["path"][-2]) for a in actions.values() if a.get("target")]
        self.assertEqual(len(staging), len(set(staging)))

    def test_patrol_clockwise_at_top_and_heal(self):
        arena = view()
        act = Strategy(hunt=True).plan_turn(arena)[1]["a"]
        self.assertEqual(act["path"][-1], [416, 19])
        self.assertTrue(validate_path((411, 19), act["path"], 5))
        arena.mice[0].hp = 30
        arena.mice[0].cheese = 1
        self.assertEqual(Strategy(hunt=True).plan_turn(arena)[1]["a"]["heal"], 1)

    def test_recall_only_after_quiet_turns_and_far_from_exit(self):
        s = Strategy(hunt=True)
        for t in [1, 1, 2, 3, 4, 5]:
            self.assertFalse(s.plan_turn(view(t))[0].get("recall"))
        self.assertTrue(s.plan_turn(view(6))[0]["recall"])
        self.assertFalse(s.plan_turn(view(7), turns_left=10)[0].get("recall"))
        close = view(8, mice=[dict(id="a", position=[409, 411], coins=4)],
                     evacuationCells=[[411, 411]])
        self.assertEqual(s.plan_turn(close)[1]["a"]["path"][-1], [411, 411])
