import unittest

from datsescape_bot.memory import MapMemory, TrapInfo
from datsescape_bot.planner import Planner
from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy


def map_arena(*positions, turn=22, **data):
    return Arena.parse({
        "roundId": "r1", "turnNo": turn, "size": [823, 823],
        "mice": [{"id": str(i), "position": pos, "pocket": {"coins": 5}}
                 for i, pos in enumerate(positions)],
        **data,
    })


def view(turn=1, mice=None, **fields):
    if mice is None:
        mice = [dict(id="a", position=[411, 19], facing="right", hp=100)]
    return Arena.parse(dict(roundId="r", turnNo=turn, size=[823, 823], mice=mice,
                            cells=[[x, 19] for x in range(390, 431)], **fields))


class TrapTests(unittest.TestCase):
    def test_lethal_trap_learns_timing(self):
        mem = MapMemory()
        mem.update(map_arena((10, 10)))
        mem.last_paths = {"0": [(11, 10), (12, 10), (13, 10)]}
        mem.update(map_arena((12, 10), turn=23, moves=[
            {"mouseId": "0", "steps": 2, "reason": "trap",
             "alive": False, "position": [12, 10]}]))
        self.assertIn((12, 10), mem.traps)
        self.assertEqual(mem.traps[(12, 10)].reactivate_turn, 28)
        self.assertIn((12, 10), mem.suspect)

    def test_reactivation_penalty_grows_as_deadline_near(self):
        mem = MapMemory()
        mem.turn_no = 100
        mem.passable = {(5, 5), (6, 5)}
        mem.traps = {(5, 5): TrapInfo("hatch", 102, 90),
                     (6, 5): TrapInfo("hatch", 110, 90)}
        planner = Planner(mem)
        self.assertGreater(planner._step_cost((5, 5), 1, False),
                           planner._step_cost((6, 5), 1, False))

    def test_trap_hit_mouse_stays_on_tested_cells(self):
        arena = view(mice=[dict(id="a", position=[411, 19], facing="right", hp=40)])
        s = Strategy()
        s.memory.update(arena)
        s._trap_hit_until["a"] = 99
        planner = Planner(s.memory)
        self.assertIsNone(s._frontier_explore(arena.mice[0], arena, planner,
                                              (1, 0), (430, 19), set()))
        self.assertIsNone(s._advance(arena.mice[0], planner, (430, 19), 10, set(), []))

    def test_no_wait_on_trap_reactivating_next_turn(self):
        def run(with_trap):
            s = Strategy()
            s.plan_turn(view(turn=1, coins=[[411, 19, 1]]))
            s.memory.spawn_origin = None
            s.memory.in_spawn.discard("a")
            if with_trap:
                s.memory.traps[(411, 19)] = TrapInfo("hatch", 3, -2)
            return s.plan_turn(view(turn=2, coins=[[411, 19, 1]]))[1]

        self.assertNotIn("a", run(False))  # waits to pick up the coin
        self.assertTrue(run(True)["a"].get("path"))  # leaves the trap cell

    def test_no_heal_on_soon_reactivating_trap(self):
        def wounded(strategy, turn):
            arena = view(turn=turn, mice=[dict(id="a", position=[411, 19],
                                               facing="right", hp=40)])
            arena.mice[0].cheese = 1
            return strategy.plan_turn(arena)[1]

        control = Strategy()
        wounded(control, 1)
        self.assertEqual(wounded(control, 2)["a"]["heal"], 1)

        s = Strategy()
        wounded(s, 1)
        s.memory.traps[(411, 19)] = TrapInfo("hatch", 4, -2)
        self.assertNotIn("heal", wounded(s, 2).get("a", {}))
