import unittest

from datsescape_bot.courier import Courier
from datsescape_bot.memory import TrapInfo
from datsescape_bot.state import Arena
from maze_check import play


def corridor(turn=1, coins=1, **extra):
    return Arena.parse(dict(
        roundId="test", turnNo=turn, exit=[9, 1], size=[11, 3],
        cells=[[x, 1] for x in range(1, 10)],
        walls=[[x, y] for x in range(11) for y in (0, 2)] + [[0, 1], [10, 1]],
        mice=[dict(id="m", position=[1, 1], coins=coins)], **extra))


class CourierTests(unittest.TestCase):
    def test_pickup_requires_stop_even_on_known_exit_route(self):
        arena = corridor()
        arena.coins = [((3, 1), 1)]
        self.assertEqual(Courier().plan_turn(arena)[1]["m"]["path"][-1], [3, 1])
        self.assertEqual(Courier().plan_turn(arena, turns_left=2)[1]["m"]["path"][-1], [6, 1])

    def test_trap_blocks_even_when_exit_is_beyond_it(self):
        bot = Courier()
        bot.memory.reset("test")
        bot.memory.traps[(3, 1)] = TrapInfo("hatch", 2)
        self.assertNotIn("m", bot.plan_turn(corridor())[1])

    def test_wait_for_ball_then_cross(self):
        bot = Courier()
        arena = corridor(traps=[dict(position=[3, 1], facing="right")])
        path = bot.plan_turn(arena)[1].get("m", {}).get("path", [])
        self.assertTrue(all(x < 3 for x, y in path))
        self.assertEqual(bot.plan_turn(corridor(turn=2))[1]["m"]["path"][-1], [6, 1])

    def test_only_one_unseen_step(self):
        arena = corridor()
        arena.cells = [(1, 1), (2, 1)]
        self.assertEqual(Courier().plan_turn(arena)[1]["m"]["path"], [[2, 1], [3, 1]])

    def test_scout_goes_first_and_result_is_remembered(self):
        arena = corridor()
        arena.mice += Arena.parse(dict(mice=[dict(id="s", position=[2, 1])])).mice
        bot = Courier()
        acts = bot.plan_turn(arena)[1]
        self.assertIn("s", acts)
        self.assertEqual(acts["m"]["path"], [[2, 1]])
        self.assertEqual(bot.memory.last_paths["s"], list(map(tuple, acts["s"]["path"])))

    def test_delivery_in_partial_maze(self):
        for seed in range(5):
            turn, coins = play(Courier(), seed)
            self.assertIsNotNone(turn)
            self.assertGreater(coins, 0)

    def test_wounded_mouse_runs_full_visible_corridor(self):
        arena = corridor()
        arena.mice[0].hp = 25
        arena.mice[0].speed = 8
        arena.center_hint = (100, 1)
        arena.size = (110, 3)
        arena.walls.remove((10, 1))
        self.assertEqual(len(Courier().plan_turn(arena)[1]["m"]["path"]), 8)

    def test_no_shared_first_crossing(self):
        arena = corridor(coins=0)
        arena.mice[0].hp = 50
        arena.mice += Arena.parse(dict(mice=[dict(id=str(x), position=[x, 1], hp=25)
                                             for x in (2, 3, 4)])).mice
        acts = Courier().plan_turn(arena)[1]
        self.assertEqual(sum([5, 1] in act["path"] for act in acts.values()), 1)

    @staticmethod
    def surrounded(turn=1):
        return Arena.parse(dict(
            roundId="fight", turnNo=turn, size=[30, 30],
            cells=[[x, y] for x in range(6, 15) for y in range(6, 15)],
            mice=[dict(id="a", position=[9, 10], facing="right", hp=90),
                  dict(id="b", position=[10, 9], facing="down"),
                  dict(id="c", position=[10, 11], facing="up")],
            enemy=[dict(id="foe", position=[10, 10], facing="right",
                        hp=100, seenBy=["a", "b", "c"])]))

    def test_three_joint_dashes(self):
        bot = Courier()
        acts = bot.plan_turn(self.surrounded())[1]
        self.assertEqual([a.get("target") for a in acts.values()], ["foe"] * 3)
        self.assertTrue(all(not path for path in bot.memory.last_paths.values()))

    def test_no_attack_on_immune_enemy(self):
        arena = self.surrounded()
        arena.enemies[0].immunity_turns = 3
        self.assertFalse(any("target" in a for a in Courier().plan_turn(arena)[1].values()))

    def test_prepare_joint_hit(self):
        arena = self.surrounded()
        for m in arena.mice:
            m.facing = (1, 0)
        bot = Courier()
        acts = bot.plan_turn(arena)[1]
        self.assertEqual(acts["b"]["facing"], "down")
        self.assertEqual(acts["c"]["facing"], "up")
        self.assertEqual(sum("target" in a for a in bot.plan_turn(self.surrounded(2))[1].values()), 3)

    def test_refill_with_one_cheese_and_coins(self):
        arena = Arena.parse(dict(
            roundId="cheese", turnNo=363, size=[823, 823],
            cells=[[x, y] for x in range(142, 146) for y in range(501, 504)],
            cheese=[[142, 503, 1]], mice=[dict(id="m", position=[144, 501],
                hp=75, speed=10, coins=2, cheese=1)]))
        bot = Courier()
        self.assertEqual(bot.plan_turn(arena)[1]["m"]["path"][-1], [142, 503])
        arena.turn_no += 1
        arena.mice[0].position = (142, 503)
        arena.mice[0].cheese = 2
        arena.cheese = []
        self.assertEqual(bot.plan_turn(arena)[1]["m"]["heal"], 1)

    def test_cheese_on_route_and_capacity(self):
        for carried, end in [(0, 3), (1, 3), (2, 6)]:
            arena = corridor(cheese=[[3, 1, 1]])
            arena.mice[0].cheese = carried
            self.assertEqual(Courier().plan_turn(arena)[1]["m"]["path"][-1], [end, 1])

    def test_cheese_does_not_cost_delivery(self):
        arena = corridor(cheese=[[3, 1, 1]])
        arena.mice[0].hp = 75
        arena.mice[0].cheese = 1
        self.assertEqual(Courier().plan_turn(arena, turns_left=2)[1]["m"]["path"][-1], [6, 1])

    def test_loaded_mouse_stops_on_hidden_bag(self):
        a = corridor(coins=2, bags=[dict(position=[3, 1], coins=0, cheese=0)])
        self.assertEqual(Courier().plan_turn(a)[1]["m"]["path"], [[2, 1], [3, 1]])
        self.assertEqual(Courier().plan_turn(a, turns_left=2)[1]["m"]["path"][-1], [6, 1])

    def test_short_bag_detour_unless_trapped(self):
        a = corridor(coins=2, bags=[[2, 2]])
        a.walls.remove((2, 2))
        a.cells.append((2, 2))
        self.assertEqual(Courier().plan_turn(a)[1]["m"]["path"][-1], [2, 2])
        bot = Courier()
        bot.memory.reset("test")
        bot.memory.traps[(2, 2)] = TrapInfo("hatch", 1)
        self.assertEqual(bot.plan_turn(a)[1]["m"]["path"][-1], [6, 1])

    def test_loaded_mouse_delivers_instead_of_opening_bag_near_exit(self):
        a = corridor(coins=2, bags=[[3, 1]])
        a.center_hint = (5, 1)
        self.assertEqual(Courier().plan_turn(a)[1]["m"]["path"][-1], [5, 1])

    def test_wounded_mice_bypass_bags_even_on_delivery_route(self):
        for hp in (25, 50, 75, 76, 100):
            with self.subTest(hp=hp):
                a = corridor(coins=2, bags=[[3, 1]])
                a.mice[0].hp = hp
                for x in (2, 3, 4):
                    a.walls.remove((x, 2))
                    a.cells.append((x, 2))
                path = Courier().plan_turn(a)[1]["m"]["path"]
                if hp <= 75:
                    self.assertNotIn([3, 1], path)
                    self.assertIn([3, 2], path)
                else:
                    self.assertEqual(path[-1], [3, 1])

    def test_heal_before_crossing_bag_bottleneck(self):
        a = corridor(bags=[[3, 1]])
        a.mice[0].hp = 75
        a.mice[0].cheese = 1
        self.assertEqual(Courier().plan_turn(a)[1]["m"]["heal"], 1)

    def test_can_leave_bag_cell(self):
        a = corridor(bags=[[1, 1]])
        a.mice[0].hp = 50
        self.assertEqual(Courier().plan_turn(a)[1]["m"]["path"][-1], [6, 1])
