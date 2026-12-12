import math
import unittest
from unittest.mock import patch

from datsescape_bot.memory import MapMemory, TrapInfo
from datsescape_bot.planner import Planner, distance, validate_path
from datsescape_bot.runner import RoundTimer, Runner
from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy


def snapshot(loads, *, center=(420, 420), turn=123, coins=(), round_id="bench"):
    return Arena.parse({
        "roundId": round_id, "turnNo": turn, "nextTurnIn": 1.5,
        "exit": center, "coins": list(coins),
        "cells": [[x, y] for x in range(95, 152) for y in range(94, 126)],
        "mice": [{"id": str(i), "position": [100 + i * 5, 100],
                  "pocket": {"coins": load}} for i, load in enumerate(loads)],
    })


class RouteTests(unittest.TestCase):
    def test_long_diagonal_with_limited_expansions(self):
        # Tie breaking must not flood the rectangle between the endpoints.
        path = Planner(MapMemory()).find_path((100, 100), (420, 420), 123,
                                              max_expansions=800)
        self.assertEqual(path.steps, 640)
        self.assertTrue(validate_path((100, 100), path.cells, 640))

    def test_trap_is_unsafe_even_as_goal(self):
        memory = MapMemory()
        memory.traps[(1, 0)] = TrapInfo("hatch", reactivate_turn=16)
        planner = Planner(memory)
        self.assertIsNotNone(planner.find_path((0, 0), (1, 0), 14))
        for turn in (15, 16):
            self.assertIsNone(planner.find_path((0, 0), (1, 0), turn))

    def test_ten_carriers_make_progress(self):
        a = snapshot([5] * 10)
        _, actions = Strategy().plan_turn(a)
        ends = set()
        for m in a.mice:
            path = [tuple(c) for c in actions[m.id]["path"]]
            self.assertTrue(validate_path(m.position, path, m.speed))
            self.assertEqual(distance(path[-1], a.center_hint),
                             distance(m.position, a.center_hint) - m.speed)
            ends.add(path[-1])
        self.assertEqual(len(ends), 10)

    def test_ten_collectors_choose_different_coins(self):
        # Every mouse has at least one coin in this turn's five-step range.
        coins = [(100 + 2 * i, 104, 1) for i in range(24)]
        a = snapshot([0] * 10, coins=coins)
        _, actions = Strategy().plan_turn(a)
        ends = {tuple(act["path"][-1]) for act in actions.values()}
        self.assertEqual(len(ends), 10)
        self.assertTrue(ends <= {pos for pos, _ in a.coins})

    def test_exhausted_budget_still_moves_toward_exit(self):
        a = snapshot([5])
        a.next_turn_in = 0.05
        _, actions = Strategy().plan_turn(a)
        path = actions["0"]["path"]
        self.assertEqual(len(path), 1)
        self.assertLess(distance(path[-1], a.center_hint), 640)

    def test_failed_centre_probe_not_repeated(self):
        strat = Strategy()
        a = snapshot([5], center=None)
        a.walls = [(round(102 + 100 * math.cos(t)), round(100 + 100 * math.sin(t)))
                   for t in (math.radians(i) for i in range(360))]
        _, actions = strat.plan_turn(a)
        first = tuple(actions["0"]["path"][-1])
        self.assertEqual(first, (102, 100))
        a.turn_no += 1
        a.mice[0].position = first
        _, actions = strat.plan_turn(a)
        self.assertEqual(distance(actions["0"]["path"][-1], first), 1)
        a.round_id = "new"
        a.mice[0].position = (100, 100)
        self.assertEqual(strat.plan_turn(a)[1]["0"]["path"][-1], list(first))

    def test_small_spawn_view_is_not_the_exit(self):
        memory = MapMemory()
        a = snapshot([5], center=None)
        memory.update(a)
        self.assertIsNone(memory.resolve_center_goal())
        a.cells.extend([(0, 0), (400, 400)])
        memory.update(a)
        self.assertEqual(memory.resolve_center_goal(), (200, 200))


class DeliveryTests(unittest.TestCase):
    def test_long_return_before_fixed_cutoff(self):
        a = snapshot([1], turn=770, coins=[(99, 100, 4)])
        _, actions = Strategy().plan_turn(a)
        self.assertEqual(distance(actions["0"]["path"][-1], a.center_hint), 635)

    def test_weak_carrier_not_recalled_or_diverted_for_dash(self):
        a = snapshot([1], center=(103, 100))
        a.mice[0].hp = 30
        a.enemies = Arena.parse({"enemy": [
            {"id": "e", "position": [100, 99], "hp": 10, "seenBy": ["0"]},
        ]}).enemies
        _, actions = Strategy().plan_turn(a, turns_left=1)
        self.assertEqual(actions["0"]["path"][-1], [103, 100])

    def test_pickup_and_delivery_require_separate_ticks(self):
        a = snapshot([0], center=(104, 100), coins=[(102, 100, 3)])
        a.items["belt"] = [(101, 100)]
        for left, end in ((2, [102, 100]), (1, [104, 100])):
            _, actions = Strategy().plan_turn(a, turns_left=left)
            self.assertEqual(actions["0"]["path"][-1], end)

    def test_richest_gets_exit_first(self):
        a = snapshot([1, 5], center=(101, 100))
        _, actions = Strategy().plan_turn(a, turns_left=2)
        self.assertEqual(actions["1"]["path"][-1], [101, 100])
        self.assertNotIn("0", actions)  # wait next to the exit


SCHEDULE = {
    "now": "2026-12-11T12:39:51Z",
    "rounds": [{"status": "finished", "endAt": "2026-12-11T12:30:00Z"},
               {"status": "active", "endAt": "2026-12-11T12:40:00Z"}],
}


class TimerTests(unittest.TestCase):
    def test_uses_server_clock_then_measures_period(self):
        timer = RoundTimer()
        timer.sync(SCHEDULE, 100.0)
        a = snapshot([1])
        self.assertEqual(timer.turns_left(a, 100.0), 6)
        a.turn_no += 3
        # Three two-second turns passed, with the next tick at t=107.5.
        self.assertEqual(timer.turns_left(a, 106.0), 2)
        a.turn_no += 1
        self.assertEqual(timer.turns_left(a, 108.0), 1)

    def test_missing_schedule_falls_back(self):
        timer = RoundTimer()
        timer.sync({"now": "unknown"}, 10)
        self.assertIsNone(timer.turns_left(snapshot([1]), 10))

    @patch("datsescape_bot.runner.time.sleep")
    def test_runner_uses_schedule_only_for_its_round(self, _sleep):
        from unittest.mock import Mock

        client = Mock()
        client.get_rounds.side_effect = [SCHEDULE, {}]
        client.get_arena.side_effect = [
            snapshot([1], center=(104, 100), coins=[(99, 100, 4)], round_id=r)
            for r in ("one", "two")
        ]
        Runner(client, Strategy(), max_turns=2).run()
        ends = [call.args[0]["mice"][0]["path"][-1]
                for call in client.post_move.call_args_list]
        self.assertEqual(ends, [[104, 100], [99, 100]])
        self.assertEqual(client.get_rounds.call_count, 2)
