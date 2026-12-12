import gzip
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from datsescape_bot.memory import MapMemory
from datsescape_bot.planner import Planner, validate_path
from datsescape_bot.runner import Runner
from datsescape_bot.state import Arena
from datsescape_bot.strategy import Strategy
from datsescape_bot.viz_state import HISTORY, build_viz_state, restore_map, write_viz_state


def arena(*positions, turn=22, **data):
    return Arena.parse({
        "roundId": "r1", "turnNo": turn, "size": [823, 823],
        "mice": [{"id": str(i), "position": pos, "pocket": {"coins": 5}}
                 for i, pos in enumerate(positions)],
        **data,
    })


class MapTests(unittest.TestCase):
    def test_geometry_before_visibility_and_after_round_change(self):
        memory = MapMemory()
        memory.update(arena((755, 210)))
        self.assertEqual(memory.resolve_center_goal(), (411, 411))
        self.assertFalse(memory.in_bounds((823, 411)))
        self.assertFalse(memory.in_bounds((-1, 10)))
        self.assertIsNone(Planner(memory).find_path((0, 0), (0, 823), 22))
        memory.update(arena((415, 409), turn=23, evacuationCells=[[413, 409]]))
        memory.update(arena((418, 409), turn=24))
        self.assertEqual(memory.resolve_center_goal(), (413, 409))
        memory.update(arena((3, 4), turn=0, roundId="r2", size=[100, 60]))
        self.assertFalse(memory.exits)
        self.assertEqual(memory.resolve_center_goal(), (50, 30))

    def test_parallel_evacuations(self):
        a = arena((408, 411), (408, 412), evacuationCells=[[411, 411], [411, 412]])
        _, acts = Strategy().plan_turn(a)
        self.assertEqual({tuple(a["path"][-1]) for a in acts.values()}, set(a.evacuation_cells))

    def test_avoid_blocked_nearest_exit(self):
        a = arena((408, 411), evacuationCells=[[410, 411], [408, 414]], walls=[[409, 411]])
        _, acts = Strategy().plan_turn(a)
        self.assertEqual(acts["0"]["path"][-1], [408, 414])

    def test_can_cross_other_mice_to_leave_spawn(self):
        cells = [[x, 4] for x in range(2, 11)]
        walls = [[x, y] for x in range(2, 11) for y in (3, 5)] + [[1, 4]]
        a = arena((2, 4), (3, 4), (4, 4), cells=cells, walls=walls)
        for m in a.mice:
            m.coins = 0
        _, acts = Strategy().plan_turn(a)
        self.assertEqual(acts["0"]["path"][0], [3, 4])
        self.assertTrue(all(act["path"][-1][0] > 4 for act in acts.values()))

    def test_closed_bag_zero_counts_still_worth_visiting(self):
        bag = dict(position=[11, 10], coins=0, cheese=0, belt=0)
        mem = MapMemory()
        mem.update(arena((10, 10), bags=[bag]))
        self.assertIn((11, 10), mem.resources)
        mem.update(arena((11, 10), turn=23, cells=[[11, 10]], bags=[bag]))
        self.assertNotIn((11, 10), mem.resources)

    def test_teleport_entrance_from_executed_path(self):
        mem = MapMemory()
        mem.update(arena((10, 10)))
        mem.last_paths = {"0": [(11, 10), (12, 10), (13, 10)]}
        mem.update(arena((8, 7), turn=23, moves=[
            {"mouseId": "0", "steps": 2, "reason": "teleport", "position": [8, 7]}]))
        self.assertEqual(mem.traps[(12, 10)].reactivate_turn, 28)
        self.assertNotIn((8, 7), mem.traps)

    def test_ball_calibrates_on_straight_sightings_and_bounces(self):
        mem = MapMemory()
        for t, y in enumerate([181, 187, 193], 346):
            mem.update(arena(turn=t, traps=[{"position": [700, y], "facing": "down"}]))
        self.assertIn((700, 199), mem.danger_cells_next_turn())
        mem.walls.add((700, 195))
        self.assertIn((700, 189), mem.danger_cells_next_turn())
        self.assertNotIn((700, 195), mem.danger_cells_next_turn())
        mem.update(arena(turn=349, traps=[{"position": [700, 197], "facing": "down"}]))
        self.assertEqual(mem.ball_speed, 4)

    def test_turn_467_no_crossing_predicted_ball_even_in_one_way_corridor(self):
        a = arena((232, 725), (232, 726), turn=467, evacuationCells=[[232, 730]],
                  traps=[{"type": "ball", "position": [228, 727], "facing": "right"}],
                  walls=[[x, y] for x in (231, 233) for y in range(720, 727)] + [[232, 720]])
        strat = Strategy()
        _, acts = strat.plan_turn(a)
        danger = strat.memory.danger_cells_next_turn()
        self.assertIn((232, 727), danger)
        for mouse in a.mice:
            path = [tuple(p) for p in acts.get(mouse.id, {}).get("path", [])]
            self.assertTrue(validate_path(mouse.position, path, mouse.speed))
            self.assertTrue(danger.isdisjoint(path))

    def test_top_level_recall_and_no_empty_posts(self):
        client = Mock()
        client.post_move.return_value = {"errors": []}
        strategy = Strategy()
        runner = Runner(client, strategy)
        a = arena((10, 10))
        a.mice[0].coins = 0
        a.mice[0].hp = 20
        payload, _ = strategy.plan_turn(a)
        self.assertTrue(payload["recall"])
        runner._post(a, payload)
        runner._post(arena(), {"mice": []})
        client.post_move.assert_called_once_with(payload)

    def test_live_threshold_rejects_recall_at_three(self):
        a = arena((10, 10), (12, 10), (14, 10))
        for mouse in a.mice:
            mouse.hp, mouse.coins = 20, 0
        payload, _ = Strategy().plan_turn(a)
        self.assertNotIn("recall", payload)

    def test_200_with_errors_not_accepted(self):
        client = Mock()
        client.post_move.return_value = {"code": 0, "errors": ["command already submitted this turn"]}
        status = Runner(client, Strategy())._post(arena((10, 10)), {"mice": [{"id": "0"}]})
        self.assertEqual(status, "rejected")

    def test_compressed_history_and_same_round_restore(self):
        strat = Strategy()
        a = arena((407, 411), evacuationCells=[[410, 411]], walls=[[410, 412]])
        payload, _ = strat.plan_turn(a)
        data = build_viz_state(a, strat.memory, payload)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "viz_state.json")
            write_viz_state(path, data, record=True)
            db = sqlite3.connect(Path(directory) / HISTORY)
            try:
                db.execute("BEGIN")
                blob, = db.execute("SELECT data FROM frames WHERE round='r1' AND turn=22").fetchone()
                self.assertEqual(json.loads(gzip.decompress(blob)), data)
                # Hold a read transaction open during the next write.
                write_viz_state(path, dict(data, turn_no=23), record=True)
                db.commit()
                self.assertEqual(db.execute("SELECT count(*) FROM frames").fetchone()[0], 2)
            finally:
                db.close()
            self.assertIsNone(restore_map(path, arena(turn=24, roundId="other")))
            restored = restore_map(path, arena(turn=24))
            self.assertIn((410, 411), restored.exits)
            self.assertIn((410, 412), restored.walls)
            self.assertFalse(restored.last_paths)
