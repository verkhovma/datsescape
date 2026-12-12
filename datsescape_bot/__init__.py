"""DatsEscape contest bot (MVP).

Modules:
* ``state``    -- defensive parsing of arena JSON into objects;
* ``memory``   -- per-round remembered map (walls, loot, traps, balls);
* ``planner``  -- A* routes with trap/ball penalties and cell reservation;
* ``strategy`` -- per-turn decisions (dash / heal / turn / move / recall);
* ``client``   -- stdlib HTTP client with a 3 req/s token bucket;
* ``runner``   -- the fetch -> plan -> post turn loop.
"""

from .client import ApiError, GameClient
from .memory import MapMemory
from .planner import Planner, validate_path
from .runner import Runner
from .state import Arena, Enemy, Mouse
from .strategy import Strategy

__all__ = [
    "ApiError", "GameClient", "MapMemory", "Planner", "validate_path",
    "Runner", "Arena", "Enemy", "Mouse", "Strategy",
]
