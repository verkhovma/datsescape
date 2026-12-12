import unittest

from datsescape_bot.memory import MapMemory
from datsescape_bot.planner import Planner, validate_path
from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy
from datsescape_bot.viz_state import build_viz_state
from replay_check import compare


def mouse(mid="m", pos=(5, 5), hp=100, coins=0, cheese=0, **extra):
    return dict(id=mid, position=pos, facing="right", hp=hp,
                pocket=dict(coins=coins, cheese=cheese), **extra)


def arena(*mice, turn=12, **fields):
    return Arena.parse(dict(roundId="test", turnNo=turn, mice=list(mice), **fields))


class SurvivalTests(unittest.TestCase):
    def test_corridor_does_not_reverse_at_each_end_of_walked_segment(self):
        # Both unexplored ends are attractive. Previously the cautious mouse
        # would only walk over the same safe five cells in both directions.
        mem = MapMemory()
        mem.passable = {(x, 30) for x in range(12, 34)}
        mem.walls = {(x, y) for x in range(12, 34) for y in (29, 31)}
        mem.walked = {(x, 30) for x in range(20, 26)}
        for start in [(20, 30), (25, 30)]:
            strategy = Strategy(mem)
            pos = start
            for turn in (1, 2):
                m = arena(mouse(pos=pos, coins=2)).mice[0]
                planner = Planner(mem)
                planner.cautious_starts.add(pos)
                path = strategy._advance(m, planner, (22, 1), turn, set(), [])
                self.assertTrue(validate_path(pos, path, m.speed))
                pos = path[-1]
            self.assertNotIn(pos, mem.walked)

    def test_frontier_abandoned_if_blocked(self):
        mem = MapMemory()
        mem.passable = {(x, 30) for x in range(12, 34)}
        mem.walls = {(x, y) for x in range(12, 34) for y in (29, 31)}
        strategy = Strategy(mem)
        m = arena(mouse(pos=(20, 30))).mice[0]
        path = strategy._advance(m, Planner(mem), (80, 30), 1, set(), [])
        self.assertEqual(path[-1], (25, 30))
        mem.walls.add((26, 30))
        m = arena(mouse(pos=path[-1])).mice[0]
        path = strategy._advance(m, Planner(mem), (80, 30), 2, set(), [])
        self.assertEqual(path[-1], (20, 30))

    def test_bag_leftovers_are_skipped_only_by_mouse_that_visited(self):
        strategy = Strategy()
        strategy.plan_turn(arena(mouse(pos=(6, 5)), bags=[[6, 5]]))
        a = arena(mouse(pos=(5, 5)), mouse("other", (8, 5)), turn=13, bags=[[6, 5]])
        strategy.plan_turn(a)
        def loot(m):
            return strategy._best_loot(m, Planner(strategy.memory), None, 13,
                                       set(), set(), 500, {})
        self.assertIsNone(loot(a.mice[0]))
        self.assertEqual(loot(a.mice[1])[0], (6, 5))

    def test_cycles_require_consecutive_observations_and_expire(self):
        for sequence in [[1, 2]*2, [1, 2, 3]*2, [1, 2, 3, 4]*2]:
            strategy = Strategy()
            for t, x in enumerate(sequence, 1):
                strategy.plan_turn(arena(mouse(pos=(x, 5)), turn=t))
            self.assertIn("m", strategy._escape_until)
            for t in range(len(sequence)+1, len(sequence)+10):
                strategy.plan_turn(arena(mouse(pos=(10, 5)), turn=t))
            self.assertFalse(strategy._escape_until)
            strategy.plan_turn(arena(mouse(), turn=t+2))
            self.assertEqual(strategy._recent["m"], [(5, 5)])

    def test_immunity_is_observed_not_assumed(self):
        for count, turns in [(5, 5), (7, 8)]:
            with self.subTest(count=count):
                squad = [mouse(str(i), (10, 20+i), immunityTurns=turns) for i in range(count)]
                enemy = dict(id="other", position=[12, 20], hp=10, facing="right",
                             seenBy=["0"], coins=4)
                strategy = Strategy()
                a = arena(*squad, size=[823, 823], enemy=[enemy])
                payload, acts = strategy.plan_turn(a)
                self.assertEqual(len(acts), count)
                self.assertFalse(any("target" in act for act in acts.values()))
                self.assertFalse(strategy.memory.in_spawn)
                self.assertEqual(build_viz_state(a, strategy.memory, payload)["mice"][0]["immunity_turns"], turns)
                squad[0]["immunityTurns"] = 0
                _, acts = strategy.plan_turn(arena(*squad, turn=13, size=[823, 823], enemy=[enemy]))
                self.assertEqual(acts["0"]["target"], "other")

    def test_seven_can_leave_one_spawn_room(self):
        squad = [mouse(str(i), (5+i%3, 5+i//3)) for i in range(7)]
        room = [[x, y] for x in range(5, 8) for y in range(5, 8)]
        walls = [[x, y] for x in range(4, 9) for y in range(4, 9)
                 if [x, y] not in room and [x, y] != [6, 8]]
        corridor = [[6, y] for y in range(8, 45)]
        a = arena(*squad, size=[823, 823], cells=room+corridor, walls=walls)
        strategy = Strategy()
        _, actions = strategy.plan_turn(a)
        ends = set()
        for m in a.mice:
            path = [tuple(p) for p in actions.get(m.id, {}).get("path", [])]
            self.assertTrue(validate_path(m.position, path, m.speed))
            if path:
                self.assertNotIn(path[-1], ends)
                ends.add(path[-1])
        self.assertGreaterEqual(sum(y >= 8 for x, y in ends), 3)

    def test_traversal_requires_executed_steps(self):
        mem = MapMemory()
        mem.update(arena(mouse(), cells=[[6, 5], [7, 5], [8, 5]]))
        self.assertFalse(mem.walked)
        mem.last_paths = {"m": [(6, 5), (7, 5), (8, 5)]}
        mem.update(arena(turn=13, moves=[dict(mouseId="m", steps=2, reason="trap", alive=False)]))
        self.assertEqual(mem.walked, {(6, 5)})
        self.assertIn((7, 5), mem.suspect)
        # Lethal trap also learns its timing, not only the suspect mark.
        self.assertEqual(mem.traps[(7, 5)].reactivate_turn, 18)
        mem.update(Arena.parse({"roundId": "next"}))
        self.assertFalse(mem.walked or mem.suspect)

    def test_gap_never_confirms_old_path(self):
        mem = MapMemory()
        mem.update(arena(mouse()))
        mem.last_paths = {"m": [(6, 5)]}
        mem.update(arena(mouse(), turn=15, moves=[dict(mouseId="m", steps=1)]))
        self.assertFalse(mem.walked)

    def test_cautious_mouse_uses_walked_detour(self):
        mem = MapMemory()
        mem.walked = {(x, 4) for x in range(5, 10)} | {(9, 5)}
        mem.passable = mem.walked | {(x, 5) for x in range(5, 10)}
        planner = Planner(mem)
        planner.cautious_starts.add((5, 5))
        self.assertTrue(set(planner.find_path((5, 5), (9, 5), 10).cells) <= mem.walked)

    def test_scout_goes_first_only_when_able_to_reach_the_route(self):
        a = arena(mouse("cargo", hp=50, coins=5), mouse("scout", (6, 6)), exit=[50, 5],
                  cells=[[x, 5] for x in range(5, 51)])
        strat = Strategy()
        _, acts = strat.plan_turn(a)
        self.assertNotIn("cargo", acts)
        self.assertIn([6, 5], acts["scout"]["path"])
        self.assertFalse(strat.memory.walked)
        a.turn_no += 1
        _, acts = strat.plan_turn(a)
        self.assertIn("cargo", acts)  # no indefinite wait after a failed scouting step

    def test_visible_cheese_supersedes_detour_for_equipment(self):
        a = arena(mouse(hp=50, coins=5), cheese=[[5, 7]], boots=[[5, 6]], exit=[50, 5])
        self.assertEqual(Strategy().plan_turn(a)[1]["m"]["path"][-1], [5, 7])
        self.assertEqual(Strategy().plan_turn(a, turns_left=3)[1]["m"]["path"][-1], [10, 5])

    def test_full_carrier_heals_before_optional_dash(self):
        a = arena(mouse(hp=50, coins=5, cheese=1), exit=[50, 5])
        self.assertEqual(Strategy().plan_turn(a)[1]["m"]["heal"], 1)

    def test_ball_lost_then_seen_empty_or_expired(self):
        for visible in (True, False):
            mem = MapMemory()
            mem.update(arena(cells=[[x, 5] for x in range(40)],
                             traps=[dict(position=[5, 5], facing="right")]))
            mem.update(arena(turn=13))
            self.assertIn((17, 5), mem.danger_cells_next_turn())
            self.assertFalse(mem.balls)
            mem.update(arena(turn=14, cells=[[17, 5]] if visible else []))
            self.assertEqual(bool(mem.predicted_balls), not visible)
            mem.update(arena(turn=15))
            mem.update(arena(turn=16))
            self.assertFalse(mem.predicted_balls)

    def test_turn_418_no_reentry_into_ball_lane(self):
        a = arena(mouse(pos=(427, 24), hp=50, coins=1),
                  traps=[dict(position=[427, 26], facing="up")])
        strat = Strategy()
        strat.memory.update(a)
        path = [(428, 24), (428, 25), (428, 26), (428, 27), (427, 27)]
        safe = strat._avoid_ball(a.mice[0], path, Planner(strat.memory), 12, set())
        self.assertEqual(safe, path[:-1])

    def test_replay_scores_recorded_path_not_future_plan(self):
        strategy = Strategy()
        a = arena(mouse(), exit=[50, 5], coins=[[7, 5]])
        payload, _ = strategy.plan_turn(a)
        before = build_viz_state(a, strategy.memory, payload)
        before["status"] = "accepted"
        b = arena(turn=13, moves=[dict(mouseId="m", steps=1, reason="trap",
                                        alive=False, position=[6, 5])])
        payload, _ = strategy.plan_turn(b)
        after = build_viz_state(b, strategy.memory, payload)
        result = compare([before, after])
        self.assertEqual(result["repeated_fatal_cells_on_turns"], [12])
        self.assertEqual(result["fatal_traps"], 1)

