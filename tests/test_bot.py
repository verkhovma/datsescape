import unittest

from datsescape_bot.memory import MapMemory
from datsescape_bot.planner import Planner, validate_path
from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy


def open_cells(size=31):
    return [[x, y] for x in range(size) for y in range(size)]


def mouse(mid="m1", pos=(5, 5), facing="right", hp=100, coins=0, cheese=0,
          equipment=None, speed=None, dash_cooldown=0, immunity_turns=0):
    d = {
        "id": mid,
        "position": list(pos),
        "facing": facing,
        "hp": hp,
        "pocket": {"coins": coins, "cheese": cheese},
        "equipment": equipment or {},
        # Field names exactly as the live server sends them:
        "dashCooldown": dash_cooldown,
        "immunityTurns": immunity_turns,
    }
    if speed is not None:
        d["speed"] = speed
    return d


def enemy(eid="e1", pos=(15, 5), facing="right", hp=100, coins=0, cheese=0,
          seen_by=(), equipment=None):
    return {
        "id": eid,
        "position": list(pos),
        "facing": facing,
        "hp": hp,
        "pocket": {"coins": coins, "cheese": cheese},
        "equipment": equipment or {},
        "seenBy": list(seen_by),
    }


def arena(mice, enemies=(), coins=(), cheese=(), bags=(), walls=(),
          turn=10, center=None, trap_events=(), items=None, moves=()):
    data = {
        "roundId": "round-1",
        "turnNo": turn,
        "nextTurnIn": 1.2,
        "mice": mice,
        "enemy": list(enemies),
        "cells": open_cells(),
        "walls": list(walls),
        "coins": list(coins),
        "cheese": list(cheese),
        "bags": list(bags),
        "trapEvents": list(trap_events),
        "moves": list(moves),
    }
    if center is not None:
        data["exit"] = list(center)
    if items:
        data.update(items)
    return Arena.parse(data)


def action_for(payload, mid):
    for entry in payload["mice"]:
        if entry["id"] == mid:
            return entry
    return None


class ParsingTests(unittest.TestCase):
    def test_missing_lists_become_empty(self):
        a = Arena.parse({"roundId": "r", "turnNo": 3,
                         "mice": [mouse()]})
        self.assertEqual(a.enemies, [])
        self.assertEqual(a.moves, [])
        self.assertEqual(a.trap_events, [])
        self.assertEqual(a.turn_no, 3)

    def test_pocket_equipment_and_speed_from_boots(self):
        a = arena([mouse(coins=3, cheese=2, equipment={"boots": True})])
        m = a.mice[0]
        self.assertEqual((m.coins, m.cheese), (3, 2))
        self.assertIn("boots", m.equipment)
        self.assertEqual(m.speed, 7)
        self.assertEqual(m.dash_range, 10)

    def test_live_server_cooldown_and_immunity_fields(self):
        # Verified against a real arena dump from games-test.datsteam.dev.
        a = arena([mouse(dash_cooldown=2, immunity_turns=3,
                         equipment={"boots": 1, "belt": 0, "armor": 0, "cap": 0})])
        m = a.mice[0]
        self.assertEqual(m.dash_cooldown, 2)
        self.assertEqual(m.immunity_turns, 3)
        self.assertIn("boots", m.equipment)
        self.assertNotIn("belt", m.equipment)


class PlannerTests(unittest.TestCase):
    def test_validate_path_rejects_diagonal_and_overlong(self):
        self.assertFalse(validate_path((0, 0), [(1, 1)], 5))
        self.assertFalse(validate_path((0, 0), [(1, 0), (2, 0)], 1))
        self.assertTrue(validate_path((0, 0), [(1, 0), (1, 1)], 5))

    def test_path_detours_around_wall(self):
        mem = MapMemory()
        mem.passable = {(x, y) for x in range(7) for y in range(7)}
        mem.walls = {(3, y) for y in range(5)}
        p = Planner(mem).find_path((0, 2), (6, 2), turn=10)
        self.assertIsNotNone(p)
        self.assertTrue(validate_path((0, 2), p.cells, 100))
        self.assertNotIn((3, 2), p.cells)

    def test_spawn_cells_are_blocked_for_outsiders(self):
        mem = MapMemory()
        mem.passable = {(x, y) for x in range(6) for y in range(6)}
        mem.spawn_cells = {(2, 2)}
        p = Planner(mem).find_path((0, 2), (4, 2), turn=10)
        self.assertIsNotNone(p)
        self.assertNotIn((2, 2), p.cells)


class StrategyTests(unittest.TestCase):
    def test_loot_within_speed_ends_on_coin_cell(self):
        payload, _ = Strategy().plan_turn(
            arena([mouse()], coins=[(8, 5, 2)], center=(20, 20)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertEqual(act["path"][-1], [8, 5])

    def test_full_mouse_returns_to_centre(self):
        payload, _ = Strategy().plan_turn(
            arena([mouse(coins=5)], coins=[(2, 5, 3)], center=(8, 5)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertEqual(act["path"][-1], [8, 5])

    def test_backstab_dash_lethal_without_boost(self):
        # Attacker faces right, enemy ahead also faces right: 50 damage back hit.
        payload, _ = Strategy().plan_turn(
            arena([mouse(pos=(10, 10))],
                  enemies=[enemy(pos=(15, 10), hp=50, coins=3, seen_by=["m1"])],
                  center=(25, 25)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertEqual(act.get("target"), "e1")
        self.assertEqual(act["path"][-1], [15, 10])
        self.assertNotIn("boost", act)

    def test_boosted_dash_when_target_just_out_of_base_range(self):
        # Staging cell is 9 steps away: base dash is 8, boosted is 11.
        payload, _ = Strategy().plan_turn(
            arena([mouse(pos=(10, 10), cheese=1)],
                  enemies=[enemy(pos=(20, 10), hp=50, coins=4, seen_by=["m1"])],
                  center=(28, 28)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertTrue(act.get("boost"))
        self.assertEqual(act["path"][-1], [20, 10])

    def test_no_dash_while_on_cooldown(self):
        # Same lethal backstab setup, but dashCooldown > 0 forbids the dash.
        payload, _ = Strategy().plan_turn(
            arena([mouse(pos=(10, 10), dash_cooldown=2)],
                  enemies=[enemy(pos=(15, 10), hp=50, coins=3, seen_by=["m1"])],
                  center=(25, 25)))
        act = action_for(payload, "m1")
        self.assertTrue(act is None or act.get("target") != "e1")

    def test_turn_to_face_attacker_when_hp_low(self):
        # We face up with an enemy below facing up:
        # it would hit us from behind for 50; turning to face it caps it at 20.
        squad = [mouse(pos=(10, 10), facing="up", hp=40),
                 mouse("m2", (20, 20)), mouse("m3", (21, 20)),
                 mouse("m4", (22, 20))]
        payload, _ = Strategy().plan_turn(
            arena(squad,
                  enemies=[enemy(pos=(10, 15), facing="up")],
                  center=(25, 25)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertEqual(act.get("facing"), "down")

    def test_heal_when_hurt_and_cheese_available(self):
        payload, _ = Strategy().plan_turn(
            arena([mouse(hp=40, cheese=2)], center=(25, 25)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertEqual(act.get("heal"), 1)

    def test_endpoints_are_unique_with_two_mice_one_coin(self):
        payload, _ = Strategy().plan_turn(
            arena([mouse("m1", (5, 5)), mouse("m2", (5, 7), facing="up")],
                  coins=[(5, 6, 5)], center=(20, 20)))
        endpoints = [tuple(a["path"][-1]) for a in payload["mice"] if "path" in a]
        self.assertEqual(len(endpoints), len(set(endpoints)))
        self.assertIn((5, 6), endpoints)

    def test_frontier_explore_leaves_spawn_pocket_south(self):
        # Live spawn geometry: 3x3 passable pocket, walls N/E/W, exit south
        # into cells the bot has not seen yet (mice face north, up=(0,-1)).
        data = {
            "roundId": "r", "turnNo": 5, "nextTurnIn": 1.0,
            "mice": [mouse(pos=(409, 14), facing="up")],
            "cells": [[x, y] for x in (408, 409, 410) for y in (13, 14, 15)],
            "walls": ([[407, y] for y in (12, 13, 14, 15)]
                      + [[x, 12] for x in (407, 408, 409, 410, 411)]
                      + [[411, y] for y in (12, 13, 14, 15)]),
        }
        payload, _ = Strategy().plan_turn(Arena.parse(data))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertIn("path", act)
        self.assertEqual(act["path"][-1][1], 16)  # stepped out of the pocket

    def test_radial_explore_goals_spread_inward(self):
        strat = Strategy()
        strat.memory.circle_center = (409.0, 420.0)
        strat.memory.circle_radius = 410.0
        a = arena([mouse("m1", (409, 14)), mouse("m2", (409, 14)),
                   mouse("m3", (409, 14))])
        g1 = strat._explore_goal(a.mice[0], a)
        g2 = strat._explore_goal(a.mice[1], a)
        g3 = strat._explore_goal(a.mice[2], a)
        # First mouse: straight inward (south), at 45% of the radius.
        self.assertEqual(g1[0], 409)
        self.assertGreater(g1[1], 200)
        # Slots spread the fan on both sides of m1 (signs are arbitrary).
        self.assertLess(min(g2[0], g3[0]), g1[0])
        self.assertGreater(max(g2[0], g3[0]), g1[0])

    def test_loot_not_drowned_by_far_centre(self):
        # A coin 3 steps away must be taken even if the (estimated) centre
        # is far away; the old home-distance penalty rejected such pickups.
        payload, _ = Strategy().plan_turn(
            arena([mouse()], coins=[(8, 5, 1)], center=(29, 29)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertEqual(act["path"][-1], [8, 5])

    def test_hurt_mouse_flees_from_attacker(self):
        squad = [mouse(pos=(10, 10), facing="right", hp=40),
                 mouse("m2", (20, 25))]
        payload, _ = Strategy().plan_turn(
            arena(squad, enemies=[enemy(pos=(15, 10), facing="left")],
                  center=(28, 28)))
        act = action_for(payload, "m1")
        self.assertIsNotNone(act)
        self.assertIn("path", act)
        self.assertLess(act["path"][-1][0], 10)  # moved away from the enemy

    def test_all_move_paths_are_legal(self):
        payload, _ = Strategy().plan_turn(
            arena([mouse("m1", (5, 5), coins=2),
                   mouse("m2", (6, 5), coins=1, cheese=1)],
                  coins=[(9, 5, 4)], cheese=[(5, 9, 1)],
                  center=(20, 20)))
        starts = {"m1": (5, 5), "m2": (6, 5)}
        for entry in payload["mice"]:
            if "path" in entry and "target" not in entry:
                path = [tuple(c) for c in entry["path"]]
                self.assertTrue(
                    validate_path(starts[entry["id"]], path, 5),
                    f"illegal path for {entry['id']}: {path}")


class MemoryTests(unittest.TestCase):
    def test_trap_reactivates_at_n_plus_6(self):
        # Trigger at turn 10 arrives in arena at turn 11; active again at 16.
        mem = MapMemory()
        a = arena([mouse()], turn=11,
                  trap_events=[{"position": [5, 5], "type": "hatch"}])
        mem.update(a)
        info = mem.traps[(5, 5)]
        self.assertEqual(info.last_trigger_turn, 10)
        self.assertEqual(info.reactivate_turn, 16)
        self.assertFalse(mem.trap_is_active((5, 5), 15))
        self.assertTrue(mem.trap_is_active((5, 5), 16))

    def test_respawn_entrance_learned_from_moves(self):
        # Live failure: a mouse tried to enter another team's respawn room
        # for ~20 turns straight because moves[] results were ignored.
        mem = MapMemory()
        mem.round_id = "round-1"  # as after the previous turn of this round
        mem.last_paths = {"m1": [(402, 18), (401, 18)]}
        a = arena([mouse(pos=(403, 18))], turn=12, moves=[
            {"mouseId": "m1", "steps": 0, "requested": 5, "completed": False,
             "reason": "cannot enter respawn room 367 from the maze",
             "position": [403, 18]}])
        mem.update(a)
        self.assertIn((402, 18), mem.spawn_cells)
        self.assertNotIn((402, 18), mem.passable)

    def test_circle_fit_recovers_centre_from_partial_arc(self):
        import math

        mem = MapMemory()
        cx, cy, radius = 409, 420, 410
        walls = set()
        for deg in range(-140, -39):  # 100-degree arc on the north side
            a = math.radians(deg)
            walls.add((round(cx + radius * math.cos(a)),
                       round(cy + radius * math.sin(a))))
        walls.update({(409, 100), (500, 80), (300, 120)})  # interior noise
        mem.walls = walls
        mem.passable = {(409, 14)}
        est = mem.update_center_estimate()
        self.assertIsNotNone(est)
        self.assertLessEqual(abs(est[0] - cx), 8)
        self.assertLessEqual(abs(est[1] - cy), 8)
        self.assertLessEqual(abs(mem.circle_radius - radius), 8)
        self.assertGreaterEqual(mem.circle_coverage, 0.25)

    def test_ball_corridor_remembered_between_sightings(self):
        mem = MapMemory()
        mem.update(arena([mouse()], turn=10, items={"traps": [[10, 10]]}))
        mem.update(arena([mouse()], turn=11, items={"traps": [[14, 10]]}))
        self.assertTrue({(11, 10), (12, 10), (13, 10)} <= mem.ball_cells)


class MultiTurnSimulationTests(unittest.TestCase):
    def test_farm_return_evacuate_cycle(self):
        # Simulate the server applying our paths turn by turn on an open map:
        # collect coins at (8,5) and (12,5), then evacuate at centre (20,5).
        strat = Strategy()
        pos, facing = (5, 5), "right"
        carried = 0
        score = 0
        coins = {(8, 5): 3, (12, 5): 2}
        vec_to_name = {(1, 0): "right", (-1, 0): "left",
                       (0, 1): "down", (0, -1): "up"}
        for _turn in range(15):
            payload, _ = strat.plan_turn(arena(
                [mouse(pos=pos, facing=facing, coins=carried)],
                coins=[(x, y, amt) for (x, y), amt in coins.items()],
                center=(20, 5)))
            act = action_for(payload, "m1")
            self.assertIsNotNone(act, "mouse must act every simulated turn")
            if "path" in act:
                path = [tuple(c) for c in act["path"]]
                facing = vec_to_name[(path[-1][0] - path[-2][0] if len(path) > 1 else path[-1][0] - pos[0],
                                      path[-1][1] - path[-2][1] if len(path) > 1 else path[-1][1] - pos[1])]
                pos = path[-1]
                if pos in coins:
                    take = min(coins[pos], 5 - carried)
                    carried += take
                    coins[pos] -= take
                    if coins[pos] <= 0:
                        del coins[pos]
                if pos == (20, 5):
                    score += 1 + carried * 15
                    carried = 0
                    pos = (5, 5)  # fresh campaign respawn
                    facing = "up"
            if score > 0:
                break
        self.assertEqual(score, 76)  # 1 mouse + 5 coins * 15


class VizStateTests(unittest.TestCase):
    def test_builder_contains_layers_and_actions(self):
        from datsescape_bot.viz_state import build_viz_state

        strat = Strategy()
        a = arena([mouse()], coins=[(8, 5, 1)], center=(20, 20))
        payload, _ = strat.plan_turn(a)
        state = build_viz_state(a, strat.memory, payload)
        self.assertEqual(state["turn_no"], 10)
        self.assertEqual(state["center"]["estimate"], [20, 20])
        self.assertEqual(len(state["mice"]), 1)
        self.assertTrue(any(r["kind"] == "coins" for r in state["resources"]))
        self.assertEqual(len(state["actions"]), 1)
        self.assertEqual(state["actions"][0]["kind"], "move")
        self.assertEqual(state["actions"][0]["path"][-1], [8, 5])
        self.assertTrue(state["passable"])  # remembered map is included


class RunnerSmokeTests(unittest.TestCase):
    def test_runner_dry_run_one_turn(self):
        from datsescape_bot.runner import Runner

        class FakeClient:
            def __init__(self):
                self.posted = []
                self._arena = arena([mouse()], center=(20, 20))

            def get_arena(self):
                return self._arena

            def get_rounds(self):
                return {}

            def post_move(self, payload):
                self.posted.append(payload)

            def close(self):
                pass

        client = FakeClient()
        runner = Runner(client, Strategy(), dry_run=True, max_turns=1)
        done = runner.run()
        self.assertEqual(done, 1)
        self.assertEqual(client.posted, [])  # dry-run never posts

    def test_runner_waits_through_no_active_game(self):
        # Before a round starts the server answers errCode 23; the runner
        # must consult the schedule and keep going instead of dying/spamming.
        from datetime import datetime, timedelta, timezone

        from datsescape_bot.client import ApiError
        from datsescape_bot.runner import Runner

        class FakeClient:
            def __init__(self):
                self.calls = 0
                self._arena = arena([mouse()], center=(20, 20))
                self._arena.next_turn_in = 0.01

            def get_arena(self):
                self.calls += 1
                if self.calls == 1:
                    raise ApiError(400, {"error": "there is no active game",
                                         "errCode": 23})
                return self._arena

            def get_rounds(self):
                start = datetime.now(timezone.utc) - timedelta(seconds=1)
                return {"rounds": [{"name": "soon",
                                     "startAt": start.strftime("%Y-%m-%dT%H:%M:%SZ")}]}

            def post_move(self, payload):  # dry-run: must not be called
                raise AssertionError("post_move called in dry-run")

            def close(self):
                pass

        client = FakeClient()
        runner = Runner(client, Strategy(), dry_run=True, max_turns=1)
        self.assertEqual(runner.run(), 1)
        self.assertEqual(client.calls, 2)


if __name__ == "__main__":
    unittest.main()
