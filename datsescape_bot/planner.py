"""Grid pathfinding over the remembered map.

Design choices driven by the rules:

* Only *known* walls block the planner.  Unknown cells are assumed passable
  (the server truncates a route before a real wall, and trying the route is
  how the bot learns).  Unknown cells carry a small cost penalty so known
  corridors are preferred when both work.
* Spawn cells of the start zones cannot be entered from outside, so they are
  blocked for everyone except a mouse that starts the turn inside one.
* Known active stationary traps are blocked; inactive ones are expensive
  and must not be the final cell on the turn before reactivation.
* Rolling-ball danger cells are expensive on the first turn segment only;
  later turns are replanned with fresh ball positions anyway.
* A* with a hard expansion budget keeps one turn's planning inside the
  1.5 s server tick.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Optional

from .memory import MapMemory
from .state import Vec

DIRS: tuple[Vec, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def distance(a: Vec, b: Vec) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class PathResult:
    cells: list[Vec]          # excluding start, including goal
    steps: int

    @property
    def endpoint(self) -> Optional[Vec]:
        return self.cells[-1] if self.cells else None


class Planner:
    UNKNOWN_PENALTY = 0.25
    INACTIVE_TRAP_PENALTY = 3.0
    # Any crossing of the mouse's path and a rolling ball's path this turn
    # is a 75-damage hit. Price it so A* always detours when an alternative
    # exists, regardless of how short the detour is.
    BALL_DANGER_PENALTY = 250.0
    BALL_CORRIDOR_PENALTY = 6.0

    def __init__(self, memory: MapMemory, first_turn_steps: int = 5, *,
                 deadline: Optional[float] = None) -> None:
        self.mem = memory
        self.inside = {memory.last_positions[mid] for mid in memory.in_spawn
                       if mid in memory.last_positions}
        self.deadline = deadline
        self.first_turn_steps = first_turn_steps
        # ``_danger`` is the union of every cell a ball can occupy or sweep
        # *this* turn: current cell, predicted next cell, and the whole
        # corridor the ball traverses at ``ball_speed``. The rules count
        # any crossing in the same turn as a hit, so the swept corridor is
        # the correct danger set, not just the endpoint.
        swept: set[Vec] = set(memory.danger_cells_next_turn())
        for ball in list(memory.balls) + list(memory.predicted_balls):
            swept.add(ball.position)
            if ball.direction:
                path, _ = memory._roll(ball, memory.ball_speed)
                swept.update(path)
        self._danger: set[Vec] = swept
        self.escape_lanes: dict[Vec, Vec] = {}
        for ball in memory.balls + memory.predicted_balls:
            if ball.direction:
                path, _ = memory._roll(ball, memory.ball_speed)
                for pos in path:
                    self.escape_lanes[pos] = ball.direction
        self.cautious_starts: set[Vec] = set()
        # Fragile mice (hp <= 50 without cap): one hatch kills, so avoid
        # unwalked shortcuts much harder than healthy carriers do.
        self.fragile_starts: set[Vec] = set()
        # Per-mouse recent visit heat set by Strategy before planning a mouse.
        self.active_heat: dict[Vec, float] = {}

    def out_of_time(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    # -- cell classification ---------------------------------------------------

    def is_blocked(self, cell: Vec, *, start: Vec, goal: Vec, turn: int,
                   avoid_traps: bool = True) -> bool:
        if not self.mem.in_bounds(cell) or cell in self.mem.walls:
            return True
        if cell != start and cell in self.mem.spawn_cells and start not in self.inside:
            return True
        if avoid_traps and cell != start:
            if self.mem.trap_is_active(cell, turn):
                return True
            if self.mem.trap_reactivates_next_turn(cell, turn):
                return True
        return False

    def is_dead_end_unknown(self, cell: Vec) -> bool:
        if cell in self.mem.passable or cell in self.mem.walls:
            return False
        open_dirs = 0
        known_passable = 0
        unknown_neighbours = 0
        for dx, dy in DIRS:
            nb = (cell[0] + dx, cell[1] + dy)
            if not self.mem.in_bounds(nb) or nb in self.mem.walls:
                continue
            open_dirs += 1
            if nb in self.mem.passable:
                known_passable += 1
            elif nb not in self.mem.spawn_cells:
                unknown_neighbours += 1
        if open_dirs <= 1:
            return True
        # Two open sides but neither is known passable and both are unknown:
        # a blind pocket -- skip it. Only allow if one side is known passable
        # (a real corridor mouth) or the cell touches a walked cell.
        if known_passable == 0 and unknown_neighbours >= 2:
            return True
        # Two open sides, neither known passable, but only one unknown
        # neighbour means the other side is a spawn cell or out of bounds:
        # still a dead end.
        if known_passable == 0 and unknown_neighbours <= 1:
            return True
        return False

    def dash_path_safe(self, cells: list[Vec]) -> bool:
        """A dash may only travel over ground the squad has actually seen."""
        return all(c in self.mem.passable for c in cells)

    def risk_cost(self, cell: Vec, cautious: bool, fragile: bool = False) -> float:
        cost = 0.0
        if cell in self.mem.suspect:
            cost += 9.0
        if cell in self.mem.ball_cells:
            cost += self.BALL_CORRIDOR_PENALTY * (2.0 if (cautious or fragile) else 1.0)
        if fragile and cell not in self.mem.walked:
            cost += 4.5
        elif cautious and cell not in self.mem.walked:
            cost += 2.5
        return cost

    def _step_cost(self, cell: Vec, depth: int, cautious: bool, fragile: bool = False,
                   penalized: Optional[set[Vec]] = None,
                   danger_horizon: Optional[int] = None) -> float:
        cost = 1.0
        if cell not in self.mem.passable:
            cost += self.UNKNOWN_PENALTY
            # Dead-end unknowns cost almost as much as a wall: A* should
            # prefer a longer known corridor over poking a pocket.
            if self.is_dead_end_unknown(cell):
                cost += 2.5
        if cell in self.mem.traps:
            cost += self.INACTIVE_TRAP_PENALTY
            info = self.mem.traps[cell]
            if info.reactivate_turn is not None:
                turns_left = info.reactivate_turn - self.mem.turn_no
                if 0 < turns_left <= 4:
                    cost += (5 - turns_left) * 4.0
        if depth <= self.first_turn_steps and cell in self._danger:
            cost += self.BALL_DANGER_PENALTY
        if penalized and cell in penalized:
            cost += 12.0
        if self.active_heat:
            cost += self.active_heat.get(cell, 0.0)
        cost += self.risk_cost(cell, cautious, fragile)
        horizon = self.first_turn_steps if danger_horizon is None else danger_horizon
        if depth <= horizon and cell in self._danger:
            cost += self.BALL_DANGER_PENALTY
        return cost

    # -- A* --------------------------------------------------------------------

    def find_path(self, start: Vec, goal: Vec, turn: int, *,
                  max_expansions: int = 20000,
                  avoid_endpoints: Optional[set[Vec]] = None,
                  penalized_cells: Optional[set[Vec]] = None,
                  avoid_traps: bool = True,
                  step_limit: Optional[int] = None) -> Optional[PathResult]:
        horizon = step_limit if step_limit is not None else self.first_turn_steps
        if start == goal:
            return PathResult([], 0)
        if self.is_blocked(goal, start=start, goal=goal, turn=turn, avoid_traps=avoid_traps):
            return None
        avoid_endpoints = avoid_endpoints or set()
        cautious = start in self.cautious_starts
        fragile = start in self.fragile_starts

        # Long routes cross hundreds of unseen cells. Price the heuristic
        # like an unseen step there (including cautious/fragile penalty), and
        # break ties towards the goal so A* does not flood a huge rectangle.
        extra = 4.5 if fragile else (2.5 if cautious else 0.0)
        weight = (1.0 + min(2.0, self.UNKNOWN_PENALTY + extra)
                  if distance(start, goal) > 40 else 1.0)

        # Bound the search so an unreachable goal cannot burn the whole
        # turn budget wandering an effectively infinite unknown plane.
        # MapMemory maintains overall bounds incrementally; fall back to a
        # local box around start/goal when nothing has been seen yet.
        b = self.mem._bounds  # minx, miny, maxx, maxy of everything seen
        if b is not None:
            minx = min(b[0], start[0], goal[0]) - 40
            maxx = max(b[2], start[0], goal[0]) + 40
            miny = min(b[1], start[1], goal[1]) - 40
            maxy = max(b[3], start[1], goal[1]) + 40
        else:
            minx, maxx = min(start[0], goal[0]) - 60, max(start[0], goal[0]) + 60
            miny, maxy = min(start[1], goal[1]) - 60, max(start[1], goal[1]) + 60

        open_heap: list[tuple[float, float, Vec]] = []
        heapq.heappush(open_heap, (weight * distance(start, goal), 0.0, start))
        came_from: dict[Vec, Optional[Vec]] = {start: None}
        g_score: dict[Vec, float] = {start: 0.0}
        depth_of: dict[Vec, int] = {start: 0}
        expansions = 0

        while open_heap:
            if expansions % 128 == 0 and self.out_of_time():
                return None
            _, negative_g, cur = heapq.heappop(open_heap)
            g = -negative_g
            if g > g_score.get(cur, float("inf")) + 1e-9:
                continue
            if cur == goal:
                path: list[Vec] = []
                node: Optional[Vec] = cur
                while node is not None and node != start:
                    path.append(node)
                    node = came_from.get(node)
                path.reverse()
                return PathResult(path, len(path))
            expansions += 1
            if expansions > max_expansions:
                return None
            for dx, dy in DIRS:
                nb = (cur[0] + dx, cur[1] + dy)
                if nb in self.mem.spawn_cells and cur not in self.mem.spawn_cells and cur not in self.inside:
                    continue
                if not (minx <= nb[0] <= maxx and miny <= nb[1] <= maxy):
                    continue
                if nb in avoid_endpoints and nb != goal:
                    continue
                if self.is_blocked(nb, start=start, goal=goal, turn=turn,
                                   avoid_traps=avoid_traps):
                    continue
                ng = g + self._step_cost(nb, depth_of[cur] + 1, cautious, fragile,
                                         penalized_cells, danger_horizon=horizon)
                if ng < g_score.get(nb, float("inf")) - 1e-9:
                    g_score[nb] = ng
                    depth_of[nb] = depth_of[cur] + 1
                    came_from[nb] = cur
                    heapq.heappush(open_heap, (ng + weight * distance(nb, goal), -ng, nb))
        return None

    def route_steps(self, start: Vec, goal: Vec, turn: int) -> Optional[int]:
        p = self.find_path(start, goal, turn)
        return p.steps if p else None

    # -- one-turn movement -------------------------------------------------------

    def plan_move(self, start: Vec, goal: Vec, turn: int, *, step_limit: int,
                  reserved_endpoints: set[Vec],
                  avoid_traps: bool = True) -> Optional[list[Vec]]:
        """Full route to ``goal``, truncated to this turn's step limit.

        The returned prefix is what will actually be sent as ``path``.  If
        the natural endpoint is reserved by a higher-priority mouse, the
        prefix is shortened (the server would shorten a conflicting route
        anyway, but doing it ourselves keeps behaviour predictable).
        """
        full = self.find_path(start, goal, turn, step_limit=step_limit,
                              avoid_traps=avoid_traps)
        if full is None:
            return None
        if full.steps == 0:
            return []
        take = min(step_limit, full.steps)
        # Prefer the longest prefix whose endpoint is free.
        for n in range(take, 0, -1):
            endpoint = full.cells[n - 1]
            if endpoint not in reserved_endpoints:
                return full.cells[:n]
        return None


def validate_path(start: Vec, path: list[Vec], step_limit: int) -> bool:
    """Local legality check mirroring the server's whole-command rejection.

    Adjacent orthogonal steps only, no jumps, length within the limit.
    (Walls/traps are handled by the server truncating the route; diagonal or
    over-long paths would invalidate this mouse's whole command.)
    """
    if len(path) > step_limit:
        return False
    prev = start
    for cell in path:
        if abs(cell[0] - prev[0]) + abs(cell[1] - prev[1]) != 1:
            return False
        prev = cell
    return True
