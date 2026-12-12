"""Parsing of the DatsEscape arena JSON into convenient typed-ish objects.

The documentation gives only fragments of the arena/move schemas, and the
full Swagger needs a team token.  The parsers below are therefore deliberately
defensive:

* missing lists (``enemy``/``moves``/``trapEvents`` ...) become empty lists,
  exactly as the rules document says may happen;
* positions may be ``[x, y]``, ``[x, y, amount]`` or objects with
  ``position``/``pos``/``x``+``y`` keys;
* facing may be a string enum (``"up"`` ...), a vector list or an object;
* pocket/equipment formats are guessed from several plausible shapes and
  must be verified against a live ``GET /api/arena`` dump (see README).

Direction convention (VERIFY on the test server): ``up`` is ``(0, -1)``,
``down`` is ``(0, 1)`` -- the usual screen/grid convention.  If the live
server uses the mathematical convention, flip ``DIRECTION_VECTORS`` values
for up/down in this one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

Vec = tuple[int, int]

DIRECTION_VECTORS: dict[str, Vec] = {
    "up": (0, -1),
    "north": (0, -1),
    "n": (0, -1),
    "down": (0, 1),
    "south": (0, 1),
    "s": (0, 1),
    "left": (-1, 0),
    "west": (-1, 0),
    "w": (-1, 0),
    "right": (1, 0),
    "east": (1, 0),
    "e": (1, 0),
}
VECTOR_TO_NAME: dict[Vec, str] = {
    (0, -1): "up",
    (0, 1): "down",
    (-1, 0): "left",
    (1, 0): "right",
}


def vec_name(v: Vec) -> str:
    return VECTOR_TO_NAME.get(v, "up")


def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1])


def neg(a: Vec) -> Vec:
    return (-a[0], -a[1])


def opposite_name(v: Vec) -> str:
    return vec_name(neg(v))


def direction_toward(delta: Vec) -> Vec:
    """Dominant cardinal direction for a delta (for turning toward a threat)."""
    dx, dy = delta
    if abs(dx) >= abs(dy):
        return (1, 0) if dx > 0 else (-1, 0)
    return (0, 1) if dy > 0 else (0, -1)


# --------------------------------------------------------------------------
# Generic defensive extraction helpers
# --------------------------------------------------------------------------

def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse_position(obj: Any) -> Optional[Vec]:
    """Extract an ``(x, y)`` cell from many plausible JSON shapes."""
    if obj is None:
        return None
    if isinstance(obj, (list, tuple)):
        if len(obj) >= 2 and _is_number(obj[0]) and _is_number(obj[1]):
            return (int(obj[0]), int(obj[1]))
        return None
    if isinstance(obj, dict):
        for key in ("position", "pos", "coordinate", "coordinates", "cell",
                    "location", "coords", "xy"):
            if key in obj:
                got = parse_position(obj[key])
                if got is not None:
                    return got
        if _is_number(obj.get("x")) and _is_number(obj.get("y")):
            return (int(obj["x"]), int(obj["y"]))
    return None


def parse_amount_entry(obj: Any) -> Optional[tuple[Vec, int]]:
    """Parse ``[x, y, amount]`` / ``{position, amount}`` resource entries."""
    pos = parse_position(obj)
    if pos is None:
        return None
    amount = 1
    if isinstance(obj, (list, tuple)) and len(obj) >= 3 and _is_number(obj[2]):
        amount = int(obj[2])
    elif isinstance(obj, dict):
        for key in ("amount", "count", "value", "n", "quantity"):
            if _is_number(obj.get(key)):
                amount = int(obj[key])  # type: ignore[arg-type]
                break
    return pos, amount


def parse_facing(obj: Any) -> Vec:
    if isinstance(obj, str):
        return DIRECTION_VECTORS.get(obj.strip().lower(), (0, -1))
    if isinstance(obj, (list, tuple)) and len(obj) >= 2 and _is_number(obj[0]) and _is_number(obj[1]):
        v = (int(obj[0]), int(obj[1]))
        if v[0] != 0 and v[1] == 0:
            return (1 if v[0] > 0 else -1, 0)
        if v[1] != 0 and v[0] == 0:
            return (0, 1 if v[1] > 0 else -1)
        if v != (0, 0):
            return direction_toward(v)
        return (0, -1)
    if isinstance(obj, dict):
        if _is_number(obj.get("x")) and _is_number(obj.get("y")):
            return parse_facing([obj["x"], obj["y"]])
        for key in ("facing", "direction", "dir", "name"):
            if key in obj:
                return parse_facing(obj[key])
    return (0, -1)


def _first(d: dict, keys: Iterable[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _parse_count(value: Any) -> int:
    if _is_number(value):
        return int(value)
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, dict):
        # e.g. {"coins": [...]} handled by caller; here count values
        return int(value.get("amount", value.get("count", 0)) or 0)
    return 0


_EQUIPMENT_ALIASES = {
    "boot": "boots", "boots": "boots", "сапоги": "boots", "сапог": "boots",
    "belt": "belt", "belts": "belt", "пояс": "belt",
    "armor": "armor", "armour": "armor", "armors": "armor", "броня": "armor",
    "cap": "cap", "caps": "cap", "кепка": "cap", "hat": "cap",
}


def parse_equipment(obj: Any) -> set[str]:
    """Return a subset of {"boots", "belt", "armor", "cap"}."""
    found: set[str] = set()
    if obj is None:
        return found
    if isinstance(obj, dict):
        for key, value in obj.items():
            canon = _EQUIPMENT_ALIASES.get(str(key).strip().lower())
            if canon and value:
                found.add(canon)
            # nested shapes like {"boots": {"equipped": true}}
            if isinstance(value, (dict, list)) and canon:
                found.add(canon)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, str):
                canon = _EQUIPMENT_ALIASES.get(item.strip().lower())
                if canon:
                    found.add(canon)
            elif isinstance(item, dict):
                t = _first(item, ("type", "kind", "name", "item", "id"), "")
                canon = _EQUIPMENT_ALIASES.get(str(t).strip().lower())
                if canon:
                    found.add(canon)
    elif isinstance(obj, str):
        canon = _EQUIPMENT_ALIASES.get(obj.strip().lower())
        if canon:
            found.add(canon)
    return found


def parse_pocket(obj: Any) -> tuple[int, int]:
    """Return ``(coins, cheese)`` from many plausible pocket shapes."""
    coins = 0
    cheese = 0
    if isinstance(obj, dict):
        coins = _parse_count(_first(obj, ("coins", "coin", "money", "gold", "монеты"), 0))
        cheese = _parse_count(_first(obj, ("cheese", "сыр", "cheeses"), 0))
    elif isinstance(obj, (list, tuple)):
        # Unknown positional shape: only trust it if dict-like pairs appear.
        for item in obj:
            if isinstance(item, dict):
                c, ch = parse_pocket(item)
                coins += c
                cheese += ch
    return max(0, coins), max(0, cheese)


# --------------------------------------------------------------------------
# Domain objects
# --------------------------------------------------------------------------

@dataclass
class Mouse:
    id: str
    position: Vec
    facing: Vec = (0, -1)
    hp: int = 100
    max_hp: int = 100
    speed: int = 5
    coins: int = 0
    cheese: int = 0
    equipment: set[str] = field(default_factory=set)
    dash_cooldown: int = 0      # live server field: dashCooldown
    immunity_turns: int = 0     # live server field: immunityTurns
    raw: dict = field(default_factory=dict)

    @property
    def has_boots(self) -> bool:
        return "boots" in self.equipment

    @property
    def has_belt(self) -> bool:
        return "belt" in self.equipment

    @property
    def coin_capacity(self) -> int:
        return 7 if self.has_belt else 5

    @property
    def cheese_capacity(self) -> int:
        return 4 if self.has_belt else 2

    @property
    def dash_range(self) -> int:
        # Rules: base dash 8 with speed 5; boots add +2 to move and dash.
        return self.speed + 3

    @property
    def boosted_dash_range(self) -> int:
        return self.speed + 6


@dataclass
class Enemy:
    id: str
    position: Vec
    facing: Vec = (0, -1)
    hp: int = 100
    max_hp: int = 100
    speed: int = 5
    coins: int = 0
    cheese: int = 0
    equipment: set[str] = field(default_factory=set)
    seen_by: list[str] = field(default_factory=list)
    effects: list = field(default_factory=list)
    dash_cooldown: int = 0
    immunity_turns: int = 0
    walked: list[Vec] = field(default_factory=list)  # live field: last path cells
    team_id: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def has_boots(self) -> bool:
        return "boots" in self.equipment

    @property
    def has_belt(self) -> bool:
        return "belt" in self.equipment

    @property
    def coin_capacity(self) -> int:
        return 7 if self.has_belt else 5

    @property
    def dash_range(self) -> int:
        return self.speed + 3

    @property
    def boosted_dash_range(self) -> int:
        return self.speed + 6

    @property
    def is_immune(self) -> bool:
        """Spawn-exit attack immunity (live field immunityTurns, else effects)."""
        if self.immunity_turns > 0:
            return True
        hay = str(self.effects).lower()
        raw_hay = str(self.raw).lower()
        keys = ("immun", "invulner", "spawn_protection", "protection")
        return any(k in hay for k in keys) or (
            "immun" in raw_hay and '"immun": true' in raw_hay.replace(" ", "")
        )


def _parse_mouse_like(obj: Any, *, enemy: bool) -> Optional[Any]:
    if not isinstance(obj, dict):
        return None
    mid = _first(obj, ("id", "mouseId", "mouse_id", "name"), None)
    pos = parse_position(_first(obj, ("position", "pos", "cell", "location"), obj))
    if mid is None or pos is None:
        return None
    facing = parse_facing(_first(obj, ("facing", "direction", "dir", "head"), None))
    hp_raw = _first(obj, ("hp", "health", "здоровье"), 100)
    hp = int(hp_raw) if _is_number(hp_raw) else 100
    max_raw = _first(obj, ("maxHp", "max_hp", "maxHealth", "max_health"), 100)
    max_hp = int(max_raw) if _is_number(max_raw) else 100
    equipment = parse_equipment(_first(obj, ("equipment", "equip", "items", "gear"), None))
    # Some schemas nest equipment fields at top level (boots: true, ...).
    equipment |= parse_equipment({k: obj[k] for k in obj if str(k).lower() in _EQUIPMENT_ALIASES})
    speed_raw = _first(obj, ("speed", "moveSpeed", "movement"), None)
    if _is_number(speed_raw):
        speed = int(speed_raw)
    else:
        speed = 7 if "boots" in equipment else 5

    dash_raw = _first(obj, ("dashCooldown", "dash_cooldown", "dashCd"), 0)
    immunity_raw = _first(obj, ("immunityTurns", "immunity_turns", "immunity"), 0)
    dash_cooldown = int(dash_raw) if _is_number(dash_raw) else 0
    immunity_turns = int(immunity_raw) if _is_number(immunity_raw) else 0

    pocket = _first(obj, ("pocket", "cargo", "inventory", "loot", "bag"), None)
    coins, cheese = parse_pocket(pocket)
    # Flat fallbacks: {"coins": 3, "cheese": 1} at mouse level.
    if pocket is None:
        coins = _parse_count(_first(obj, ("coins", "coin", "money"), 0))
        cheese = _parse_count(_first(obj, ("cheese",), 0))

    if enemy:
        seen_by_raw = _first(obj, ("seenBy", "seen_by", "visibleBy", "visible_by"), [])
        seen_by = [str(x) for x in _as_list(seen_by_raw) if isinstance(x, (str, int))]
        return Enemy(
            id=str(mid), position=pos, facing=facing, hp=hp, max_hp=max_hp,
            speed=speed, coins=coins, cheese=cheese, equipment=equipment,
            seen_by=seen_by,
            effects=_as_list(_first(obj, ("effects", "effect", "buffs"), [])),
            dash_cooldown=dash_cooldown, immunity_turns=immunity_turns,
            walked=[p for p in (parse_position(x) for x in
                                _as_list(_first(obj, ("walked", "lastPath", "path", "route"), []))) if p],
            team_id=str(_first(obj, ("teamId", "team_id"), "") or ""),
            raw=obj,
        )
    return Mouse(
        id=str(mid), position=pos, facing=facing, hp=hp, max_hp=max_hp,
        speed=speed, coins=coins, cheese=cheese, equipment=equipment,
        dash_cooldown=dash_cooldown, immunity_turns=immunity_turns, raw=obj,
    )


@dataclass
class Arena:
    round_id: str
    turn_no: int
    next_turn_in: Optional[float]
    mice: list[Mouse]
    enemies: list[Enemy]
    cells: list[Vec]                # currently visible passable cells
    walls: list[Vec]                # currently visible walls
    coins: list[tuple[Vec, int]]    # (cell, amount)
    cheese: list[tuple[Vec, int]]
    bags: list[Vec]
    items: dict[str, list[Vec]]     # "boots"/"belt"/"armor"/"cap" -> cells
    balls: list[dict]               # raw trap entries that look like balls + parsed pos
    trap_events: list[dict]         # raw
    moves: list[dict]               # previous-turn results (raw)
    score: Optional[int]
    center_hint: Optional[Vec]
    raw: dict
    bag_contents: dict[Vec, dict[str, int]] = field(default_factory=dict)
    size: Optional[Vec] = None
    evacuation_cells: list[Vec] = field(default_factory=list)

    @classmethod
    def parse(cls, data: dict) -> "Arena":
        if not isinstance(data, dict):
            raise ValueError("arena payload is not a JSON object")

        mice_raw = _as_list(_first(data, ("mice", "rats", "squad", "teamMice"), []))
        enemies_raw = _as_list(_first(data, ("enemy", "enemies", "opponents", "foes"), []))
        mice = [m for m in (_parse_mouse_like(x, enemy=False) for x in mice_raw) if m is not None]
        enemies = [e for e in (_parse_mouse_like(x, enemy=True) for x in enemies_raw) if e is not None]

        cells = [p for p in (parse_position(x) for x in _as_list(_first(data, ("cells", "passable", "visibleCells", "floor"), []))) if p]
        walls = [p for p in (parse_position(x) for x in _as_list(_first(data, ("walls", "wallCells", "visibleWalls"), []))) if p]

        coins = [r for r in (parse_amount_entry(x) for x in _as_list(_first(data, ("coins", "coin", "монеты"), []))) if r]
        cheese = [r for r in (parse_amount_entry(x) for x in _as_list(_first(data, ("cheese", "сыр"), []))) if r]

        bags: list[Vec] = []
        bag_contents: dict[Vec, dict[str, int]] = {}
        for x in _as_list(_first(data, ("bags", "bag", "мешки"), [])):
            p = parse_position(x)
            if p:
                bags.append(p)
                if isinstance(x, dict):
                    # Live format: {position, cheese, coins, boots, belt, armor, cap}
                    contents = {k: int(x[k]) for k in ("coins", "cheese", "boots",
                                                       "belt", "armor", "cap")
                                if _is_number(x.get(k))}
                    if contents:
                        bag_contents[p] = contents

        items: dict[str, list[Vec]] = {"boots": [], "belt": [], "armor": [], "cap": []}
        item_keys = {
            "boots": ("boots", "boot", "сапоги"),
            "belt": ("belts", "belt", "пояса", "пояс"),
            "armor": ("armors", "armour", "armor", "броня"),
            "cap": ("caps", "cap", "кепки", "кепка"),
        }
        for canon, keys in item_keys.items():
            for x in _as_list(_first(data, keys, [])):
                p = parse_position(x)
                if p:
                    items[canon].append(p)
        # Generic "items"/"loot"/"groundItems" lists with a type field.
        for x in _as_list(_first(data, ("items", "loot", "groundItems", "drops"), [])):
            p = parse_position(x)
            if not p or not isinstance(x, dict):
                continue
            t = str(_first(x, ("type", "kind", "name", "item"), "")).lower()
            canon = _EQUIPMENT_ALIASES.get(t)
            if canon and p not in items[canon]:
                items[canon].append(p)

        balls: list[dict] = []
        for x in _as_list(_first(data, ("traps", "balls", "rollingBalls", "шары"), [])):
            p = parse_position(x)
            if p:
                balls.append({"position": p, "raw": x})

        trap_events = [x for x in _as_list(_first(data, ("trapEvents", "trap_events", "triggeredTraps"), [])) if isinstance(x, dict)]

        moves = [x for x in _as_list(_first(data, ("moves", "moveResults", "results"), [])) if isinstance(x, dict)]

        score_raw = _first(data, ("score", "points", "teamScore"), None)
        score = int(score_raw) if _is_number(score_raw) else None

        center_hint = None
        for key in ("exit", "center", "centre", "goal", "evacuation", "evacCell", "centerCell"):
            if key in data:
                center_hint = parse_position(data[key])
                if center_hint:
                    break

        turn_raw = _first(data, ("turnNo", "turn", "turnNumber"), 0)
        next_raw = _first(data, ("nextTurnIn", "next_turn_in", "secondsToNextTurn"), None)

        size = parse_position(data.get("size"))
        if size and min(size) <= 0:
            size = None
        exits = [p for x in _as_list(data.get("evacuationCells"))
                 if (p := parse_position(x)) is not None]
        return cls(
            size=size, evacuation_cells=exits,
            round_id=str(_first(data, ("roundId", "round_id", "round"), "")),
            turn_no=int(turn_raw) if _is_number(turn_raw) else 0,
            next_turn_in=float(next_raw) if _is_number(next_raw) else None,
            mice=mice, enemies=enemies, cells=cells, walls=walls,
            coins=coins, cheese=cheese, bags=bags, bag_contents=bag_contents,
            items=items,
            balls=balls, trap_events=trap_events, moves=moves,
            score=score, center_hint=center_hint, raw=data,
        )
