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


def carrier(coins):
    return [dict(id="a", position=[411, 19], facing="right", hp=100,
                 pocket={"coins": coins})]


class CarrierDisciplineTests(unittest.TestCase):
    def test_loaded_mouse_does_not_start_chip_dash(self):
        arena = view(mice=carrier(2), enemies=[foe(coins=4, hp=60)])
        self.assertNotIn("target", Strategy().plan_turn(arena)[1]["a"])
        # Same setup with empty pockets: the dash is on.
        arena = view(mice=carrier(0), enemies=[foe(coins=4, hp=60)])
        self.assertEqual(Strategy().plan_turn(arena)[1]["a"]["target"], "e")

    def test_loaded_mouse_refuses_lethal_into_crowd(self):
        target = foe(coins=3, hp=50)
        crowd = foe(id="e2", position=[420, 19], coins=0, seenBy=[])
        single = view(mice=carrier(3), enemies=[target])
        self.assertEqual(Strategy(farm=True).plan_turn(single)[1]["a"]["target"], "e")
        for strategy in (Strategy(), Strategy(farm=True)):
            arena = view(mice=carrier(3), enemies=[target, crowd])
            self.assertNotIn("target", strategy.plan_turn(arena)[1].get("a", {}))

    def test_quiet_carrier_waits_when_unthreatened(self):
        squad = carrier(1) + [dict(id="b", position=[430, 19], facing="right", hp=100)]
        self.assertFalse(Strategy().plan_turn(view(mice=squad))[1].get("a", {}).get("path"))
        empty = view(mice=carrier(0))
        self.assertTrue(Strategy().plan_turn(empty)[1]["a"].get("path"))
        # A lone carrier never ducks: solo it keeps working.
        solo = view(mice=carrier(1))
        self.assertTrue(Strategy().plan_turn(solo)[1]["a"].get("path"))

    def test_quiet_carrier_resumes_after_eight_waits(self):
        s = Strategy()
        act = {}
        for turn in range(1, 11):
            squad = carrier(1) + [dict(id="b", position=[430, 19], facing="right", hp=100)]
            act = s.plan_turn(view(turn=turn, mice=squad))[1].get("a", {})
            if turn < 9:
                self.assertFalse(act.get("path"), f"turn {turn}")
            elif turn == 9:
                self.assertTrue(act.get("path"))  # streak cap: moves again
