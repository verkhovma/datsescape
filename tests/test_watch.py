import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from datsescape_bot.runner import watch_round
from datsescape_bot.state import Arena


class WatchTests(unittest.TestCase):
    @patch("datsescape_bot.runner.Strategy.plan_turn")
    @patch("datsescape_bot.runner.time.sleep")
    def test_observer_does_not_plan_post_or_cross_rounds(self, sleep, plan):
        client = Mock()
        client.get_rounds.return_value = {
            "now": "2026-12-12T07:00:00Z",
            "rounds": [{"status": "active", "endAt": "2026-12-12T07:22:30Z"}],
        }
        first = Arena.parse({"turnNo": 100, "roundId": "r", "nextTurnIn": 0.8,
                             "mice": [{"id": "m", "position": [3, 5]}],
                             "moves": [{"mouseId": "m", "action": "move", "steps": 3}]})
        client.get_arena.side_effect = [first, first, Arena.parse({"roundId": "other"})]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "viz_state.json"
            self.assertEqual(watch_round(client, str(path)), 1)
            frame = json.loads(path.read_bytes())
            self.assertEqual(frame["status"], "watch")
            self.assertEqual(frame["moves"][0]["steps"], 3)
            self.assertEqual(frame["actions"], [])
        client.post_move.assert_not_called()
        client.close.assert_called_once()
        plan.assert_not_called()

    def test_no_round_no_arena(self):
        client = Mock()
        client.get_rounds.return_value = {"rounds": []}
        self.assertEqual(watch_round(client, "unused"), 0)
        client.get_arena.assert_not_called()
        client.post_move.assert_not_called()
