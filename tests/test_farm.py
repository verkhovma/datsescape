import unittest

from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy


def view(turn=1, mice=None, enemies=(), **fields):
    if mice is None:
        mice = [dict(id="a", position=[411, 19], facing="right", hp=100)]
    return Arena.parse(dict(roundId="r", turnNo=turn, size=[823, 823], mice=mice,
                            enemy=list(enemies), cells=[[x, 19] for x in range(390, 431)],
                            **fields))


def foe(**fields):
    return dict(dict(id="e", position=[415, 19], facing="right", hp=100,
                     seenBy=["a"]), **fields)


class FarmTests(unittest.TestCase):
    def test_healthy_empty_enemy_not_dashed(self):
        arena = view(enemies=[foe()])
        self.assertNotIn("target", Strategy(farm=True).plan_turn(arena)[1]["a"])

    def test_side_hit_on_poor_hurt_target(self):
        # 30 damage from the side, enemy carries 2 coins at 50 HP:
        # balanced refuses (coins < 3), farm takes the setup hit.
        arena = view(enemies=[foe(coins=2, hp=50, facing="up")])
        self.assertNotIn("target", Strategy().plan_turn(arena)[1]["a"])
        self.assertEqual(Strategy(farm=True).plan_turn(arena)[1]["a"]["target"], "e")

    def test_spawn_immunity_spent_only_when_it_pays(self):
        mice = [dict(id="a", position=[411, 19], facing="right", hp=100,
                     immunityTurns=1)]
        poor = view(mice=mice, enemies=[foe()])
        self.assertNotIn("target", Strategy(farm=True).plan_turn(poor)[1]["a"])
        rich = view(mice=mice, enemies=[foe(coins=4, hp=60)])
        self.assertEqual(Strategy(farm=True).plan_turn(rich)[1]["a"]["target"], "e")
        # Balanced never spends spawn immunity at all.
        self.assertNotIn("target", Strategy().plan_turn(rich)[1]["a"])

    def test_lethal_trade_refused_when_counter_kills(self):
        # 20 HP attacker trades simultaneously with a 20 HP enemy:
        # balanced takes the 1-point kill, farm refuses while the bag is poor.
        # (A healthy second mouse keeps the squad out of the recall branch.)
        mice = [dict(id="a", position=[411, 19], facing="right", hp=20),
                dict(id="b", position=[430, 19], hp=100)]
        arena = view(mice=mice, enemies=[foe(hp=20, facing="left")])
        self.assertEqual(Strategy().plan_turn(arena)[1]["a"]["target"], "e")
        self.assertNotIn("target", Strategy(farm=True).plan_turn(arena)[1].get("a", {}))

    def test_carrier_turns_to_face_back_threat(self):
        mice = [dict(id="a", position=[411, 19], facing="right", hp=100, coins=3)]
        arena = view(mice=mice, enemies=[foe(position=[407, 19], seenBy=[])])
        self.assertEqual(Strategy(farm=True).plan_turn(arena)[1]["a"]["facing"], "left")
        self.assertNotIn("facing", Strategy().plan_turn(arena)[1]["a"])

    def test_intercept_moves_toward_laden_prey_out_of_dash_range(self):
        # Enemy 10 cells west with 4 coins: too far to dash (staging 9 > 8),
        # close enough to position behind it within two turns.
        arena = view(enemies=[foe(position=[401, 19], facing="left", coins=4)])
        act = Strategy(farm=True).plan_turn(arena)[1]["a"]
        self.assertNotIn("target", act)
        self.assertLess(act["path"][-1][0], 411)  # steps west, toward the prey

    def test_carrier_does_not_freeze_in_farm_mode(self):
        s = Strategy(farm=True)
        for turn in range(1, 5):
            squad = [dict(id="a", position=[411, 19 + (turn - 1) * 5], facing="down",
                          hp=100, pocket={"coins": 2}),
                     dict(id="b", position=[430, 19], facing="right", hp=100)]
            act = s.plan_turn(view(turn=turn, mice=squad))[1].get("a", {})
            self.assertTrue(act.get("path"), f"carrier froze on turn {turn}")

    def test_20_hp_without_armor_flees_instead_of_standing_to_turn(self):
        squad = [dict(id="a", position=[411, 19], facing="up", hp=20),
                 dict(id="b", position=[430, 19], facing="right", hp=100)]
        enemy = foe(position=[411, 24], facing="up")
        act = Strategy(farm=True).plan_turn(view(mice=squad, enemies=[enemy]))[1].get("a", {})
        self.assertNotIn("facing", act)
        self.assertTrue(act.get("path"))

    def test_vanguard_scout_moves_before_fragile_carrier(self):
        # Two mice side by side above a single southward 1-wide corridor toward
        # center (411, 411): the healthy scout moves first and leads down the lane.
        squad = [dict(id="carrier", position=[410, 19], facing="down", hp=50,
                      pocket={"coins": 1}),
                 dict(id="scout", position=[412, 19], facing="down", hp=100)]
        cells = [[410, 19], [411, 19], [412, 19]] + [[411, y] for y in range(20, 30)]
        walls = ([[x, 18] for x in range(409, 414)]
                 + [[409, 19], [413, 19]]
                 + [[410, y] for y in range(20, 30)]
                 + [[412, y] for y in range(20, 30)])
        arena = Arena.parse(dict(roundId="r", turnNo=1, size=[823, 823], mice=squad,
                                 cells=cells, walls=walls))
        _, acts = Strategy(farm=True).plan_turn(arena)
        scout_end = acts["scout"]["path"][-1]
        carrier_end = acts["carrier"]["path"][-1]
        self.assertGreater(scout_end[1], carrier_end[1])

    def test_fragile_mouse_prefers_long_walked_detour(self):
        from datsescape_bot.memory import MapMemory
        from datsescape_bot.planner import Planner

        mem = MapMemory()
        mem.walked = {(10, 9), (11, 9), (12, 9), (13, 9), (14, 9), (14, 10)}
        mem.passable = mem.walked | {(x, 10) for x in range(10, 15)}
        planner = Planner(mem)
        planner.fragile_starts.add((10, 10))
        path = planner.find_path((10, 10), (14, 10), 10)
        self.assertIsNotNone(path)
        self.assertTrue(set(path.cells) <= mem.walked)

    def test_fragile_carrier_does_not_ping_pong_along_walked_bridge(self):
        from datsescape_bot.memory import MapMemory
        from datsescape_bot.planner import Planner

        mem = MapMemory()
        mem.size = (823, 823)
        # Walked bridge (634, 386..391) with passable unwalked corridors at both ends
        mem.walked = {(634, y) for y in range(385, 392)} | {(635, 385), (635, 391)}
        mem.passable = mem.walked | {(635, 384), (635, 383), (636, 391), (636, 392)}
        planner = Planner(mem, first_turn_steps=7)
        planner.cautious_starts = {(634, 386), (634, 391)}
        planner.fragile_starts = {(634, 386), (634, 391)}
        from_top = planner.find_path((634, 386), (411, 411), 280)
        from_bot = planner.find_path((634, 391), (411, 411), 280)
        self.assertIsNotNone(from_top)
        self.assertIsNotNone(from_bot)
        # Endpoints of the walked bridge must never route back into each other.
        self.assertFalse(from_top.cells[0] == (634, 387) and from_bot.cells[0] == (634, 390))

        # Same check for a non-fragile cautious carrier (hp > 50, coins > 0).
        planner.fragile_starts.clear()
        c_top = planner.find_path((634, 386), (411, 411), 280)
        c_bot = planner.find_path((634, 391), (411, 411), 280)
        self.assertIsNotNone(c_top)
        self.assertIsNotNone(c_bot)
        self.assertFalse(c_top.cells[0] == (634, 387) and c_bot.cells[0] == (634, 390))

    def test_deep_scout_not_recalled_in_farm(self):
        # A surviving 50 HP scout partway into the maze (dist < 300) or late
        # in the round must push inward rather than wasting turns on recall.
        arena = view(turn=820, mice=[dict(id="a", position=[265, 219], facing="right", hp=50)])
        payload, _ = Strategy(farm=True).plan_turn(arena, turns_left=80)
        self.assertNotIn("recall", payload)

    def test_returning_carrier_grabs_nearby_cap_in_farm(self):
        arena = view(mice=[dict(id="a", position=[411, 19], facing="right", hp=100,
                                pocket={"coins": 5})],
                     caps=[[413, 19]])
        act = Strategy(farm=True).plan_turn(arena, turns_left=400)[1]["a"]
        self.assertEqual(act["path"][-1], [413, 19])

    def test_farm_wounded_stays_on_walked_while_healthy_scout_exists(self):
        s = Strategy(farm=True)
        walked = {(411, y) for y in range(18, 25)}
        cells = [[411, y] for y in range(18, 34)]
        walls = ([[410, y] for y in range(17, 35)]
                 + [[412, y] for y in range(17, 35)]
                 + [[411, 17]])
        a1 = Arena.parse(dict(
            roundId="r", turnNo=10, size=[823, 823],
            cells=cells, walls=walls,
            mice=[dict(id="wounded", position=[411, 23], facing="down", hp=50),
                  dict(id="scout", position=[411, 24], facing="down", hp=100)],
        ))
        s.memory.round_id = "r"
        s.memory.turn_no = 19
        s.memory.size = (823, 823)
        s.memory.walked = set(walked)
        s.memory.passable = {tuple(c) for c in cells}
        s.memory.walls = {tuple(w) for w in walls}
        _, acts = s.plan_turn(a1, turns_left=500)
        self.assertIn("scout", acts)
        self.assertGreater(acts["scout"]["path"][-1][1], 24)
        if "wounded" in acts and acts["wounded"].get("path"):
            for step in acts["wounded"]["path"]:
                self.assertIn(tuple(step), s.memory.walked)

    def test_farm_caps_blind_unknown_steps_to_one(self):
        s = Strategy(farm=True)
        cells = [[411, y] for y in range(19, 23)]
        walls = [[410, y] for y in range(18, 28)] + [[412, y] for y in range(18, 28)] + [[411, 18]]
        a = Arena.parse(dict(
            roundId="r", turnNo=5, size=[823, 823],
            cells=cells, walls=walls,
            mice=[dict(id="scout", position=[411, 19], facing="down", hp=100)],
        ))
        _, acts = s.plan_turn(a, turns_left=500)
        path = acts["scout"]["path"]
        self.assertEqual(path, [[411, 20], [411, 21], [411, 22], [411, 23]])

    def test_farm_breaks_ball_jail_and_recalls_stuck_remnant(self):
        s = Strategy(farm=True)
        walls = [[46, 329], [47, 328], [47, 330], [48, 328], [48, 330]]
        cells = [[47, 329], [48, 329]]
        for t in range(1, 9):
            a = Arena.parse(dict(
                roundId="r", turnNo=t, size=[823, 823],
                cells=cells, walls=walls,
                balls=[{"position": [49, 329]}],
                mice=[dict(id="a", position=[47, 329], facing="right", hp=100)],
            ))
            s.memory.round_id = "r"
            s.memory.size = (823, 823)
            s.memory.ball_cells.add((48, 329))
            payload, acts = s.plan_turn(a, turns_left=500)
            if t >= 7 and acts.get("a", {}).get("path"):
                self.assertEqual(acts["a"]["path"][0], [48, 329])
                break
        else:
            self.fail("Expected trapped 100 HP mouse to break out past ball lane")

        # When exit is occupied by live ball so mouse stays still >= 14 turns, recall.
        s2 = Strategy(farm=True)
        for t in range(1, 20):
            a = Arena.parse(dict(
                roundId="r2", turnNo=t, size=[823, 823],
                cells=cells, walls=walls,
                balls=[{"position": [48, 329]}],
                mice=[dict(id="a", position=[47, 329], facing="right", hp=100)],
            ))
            payload, _ = s2.plan_turn(a, turns_left=500)
            if payload.get("recall"):
                break
        else:
            self.fail("Expected permanently stalled remnant to recall")

    def test_farm_uses_active_teleport_to_bypass_walled_pocket(self):
        from datsescape_bot.memory import TrapInfo

        s = Strategy(farm=True)
        cells = [[x, 30] for x in range(410, 415)]
        walls = [[x, 29] for x in range(409, 416)] + [[x, 31] for x in range(409, 416)] + [[409, 30], [415, 30]]
        a = Arena.parse(dict(
            roundId="r", turnNo=20, size=[823, 823],
            cells=cells, walls=walls,
            mice=[dict(id="a", position=[411, 30], facing="right", hp=100)],
        ))
        s.memory.round_id = "r"
        s.memory.turn_no = 19
        s.memory.size = (823, 823)
        s.memory.passable = {tuple(c) for c in cells}
        s.memory.walls = {tuple(w) for w in walls}
        s.memory.traps[(413, 30)] = TrapInfo("teleport", 15, 10)
        s._escape_until["a"] = 25
        _, acts = s.plan_turn(a, turns_left=500)
        self.assertEqual(acts["a"]["path"], [[412, 30], [413, 30]])
