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
        self.blocked_by_start: dict[Vec, set[Vec]] = {}
        self.cautious_starts: set[Vec] = set()
        # Fragile mice (hp <= 50 without cap): one hatch kills, so avoid
        # unwalked shortcuts much harder than healthy carriers do.
        self.fragile_starts: set[Vec] = set()
        # Per-mouse recent visit heat set by Strategy before planning a mouse.
        self.active_heat: dict[Vec, float] = {}
        # Кэш проверки тупиков и заблокированных территорий на текущий тик
        self._dead_end_cache: dict[Vec, bool] = {}

    def out_of_time(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    # -- cell classification ---------------------------------------------------

    def is_blocked(self, cell: Vec, *, start: Vec, goal: Vec, turn: int,
                   avoid_traps: bool = True) -> bool:
        if not self.mem.in_bounds(cell) or cell in self.mem.walls:
            return True
        if cell != start and cell in self.blocked_by_start.get(start, ()):
            return True
        if cell != start and cell in self.mem.spawn_cells and start not in self.inside:
            return True
        if avoid_traps and cell != start:
            if self.mem.trap_is_active(cell, turn):
                return True
            if self.mem.trap_reactivates_next_turn(cell, turn):
                return True
        return False

    def _is_traversable_unknown_or_wall(self, cell: Vec) -> bool:
        """True, если клетка не является известной проходимой зоной
        (стена, граница, спавн или неизвестная клетка).
        """
        return cell not in self.mem.passable

    def is_wall_hugging_stub(self, cell: Vec) -> bool:
        """True, если неизвестная клетка — это 1-клеточный выступ/продолжение вдоль
        уже известной стены, не открывающий новый коридор (с одной стороны стена/спавн,
        а с противоположной или с двух сторон — уже известная проходимая зона passable).
        Именно такие клетки вызывают серии 'move truncated at ...: wall (2/3 steps)'.
        """
        if cell in self.mem.passable or cell in self.mem.walls:
            return False
        x, y = cell
        n_cell = (x, y - 1)
        s_cell = (x, y + 1)
        w_cell = (x - 1, y)
        e_cell = (x + 1, y)

        def _is_solid(c: Vec) -> bool:
            return (not self.mem.in_bounds(c)
                    or c in self.mem.walls
                    or c in self.mem.spawn_cells)

        # Если с одной стороны глухая стена, а с противоположной уже открытый проход,
        # и по бокам нет широкого неизвестного пространства — это облизывание стены.
        for wall_side, opp_side, side_a, side_b in (
            (n_cell, s_cell, w_cell, e_cell),
            (s_cell, n_cell, w_cell, e_cell),
            (w_cell, e_cell, n_cell, s_cell),
            (e_cell, w_cell, n_cell, s_cell),
        ):
            if _is_solid(wall_side) and opp_side in self.mem.passable:
                if _is_solid(side_a) or _is_solid(side_b):
                    return True
                if side_a in self.mem.passable and side_b in self.mem.passable:
                    return True
        return False

    def is_dead_end_unknown(self, cell: Vec, max_cluster: int = 42) -> bool:
        """Возвращает True, если неизвестная клетка принадлежит очевидно
        заблокированной территории, замкнутому карману, пристенному тупику
        или слепому коридору (размером <= max_cluster), имеющему не более
        одного выхода в известную проходимую зону.
        """
        if cell in self.mem.passable or cell in self.mem.walls:
            return False
        cached = self._dead_end_cache.get(cell)
        if cached is not None:
            return cached

        if self.is_wall_hugging_stub(cell):
            self._dead_end_cache[cell] = True
            return True

        # 1. Быстрая проверка: 0 или 1 неподтвержденно непроходимый сосед
        open_nbs: list[Vec] = []
        for dx, dy in DIRS:
            nb = (cell[0] + dx, cell[1] + dy)
            if (self.mem.in_bounds(nb)
                    and nb not in self.mem.walls
                    and nb not in self.mem.spawn_cells):
                open_nbs.append(nb)
        if len(open_nbs) <= 1:
            self._dead_end_cache[cell] = True
            return True

        # 2. Проверка узкого тупикового аппендикса шириной в 1 клетку (глубиной до 6 клеток)
        if len(open_nbs) == 2:
            for start_unk in open_nbs:
                if start_unk in self.mem.passable:
                    continue
                prev = cell
                cur = start_unk
                corridor_cells = [cell, start_unk]
                for _ in range(6):
                    next_nbs = [
                        (cur[0] + dx, cur[1] + dy) for dx, dy in DIRS
                        if (cur[0] + dx, cur[1] + dy) != prev
                        and self.mem.in_bounds((cur[0] + dx, cur[1] + dy))
                        and (cur[0] + dx, cur[1] + dy) not in self.mem.walls
                        and (cur[0] + dx, cur[1] + dy) not in self.mem.spawn_cells
                    ]
                    if len(next_nbs) == 0:
                        for c in corridor_cells:
                            self._dead_end_cache[c] = True
                        return True
                    if len(next_nbs) >= 2 or next_nbs[0] in self.mem.passable:
                        break
                    prev, cur = cur, next_nbs[0]
                    corridor_cells.append(cur)

        # 3. Flood-fill (BFS) по связной компоненте неизвестных клеток
        visited_unk: set[Vec] = {cell}
        exits_to_known: set[Vec] = set()
        queue = [cell]
        idx = 0

        while idx < len(queue):
            cur = queue[idx]
            idx += 1
            for dx, dy in DIRS:
                nb = (cur[0] + dx, cur[1] + dy)
                if (not self.mem.in_bounds(nb)
                        or nb in self.mem.walls
                        or nb in self.mem.spawn_cells):
                    continue
                if nb in self.mem.passable:
                    exits_to_known.add(nb)
                    if len(exits_to_known) >= 2:
                        exits_list = list(exits_to_known)
                        if len(exits_list) > 2 or distance(exits_list[0], exits_list[1]) > 1:
                            for v in visited_unk:
                                self._dead_end_cache[v] = False
                            return False
                elif nb not in visited_unk:
                    visited_unk.add(nb)
                    if len(visited_unk) > max_cluster:
                        for v in visited_unk:
                            self._dead_end_cache[v] = False
                        return False
                    queue.append(nb)

        for v in visited_unk:
            self._dead_end_cache[v] = True
        return True

    def dash_path_safe(self, cells: list[Vec]) -> bool:
        """A dash may only travel over ground the squad has actually seen."""
        return all(c in self.mem.passable for c in cells)

    def risk_cost(self, cell: Vec, cautious: bool, fragile: bool = False) -> float:
        cost = 0.0
        if cell in self.mem.suspect:
            cost += 14.0
        if cell in self.mem.ball_cells:
            cost += self.BALL_CORRIDOR_PENALTY * (2.0 if (cautious or fragile) else 1.0)
        if fragile and cell not in self.mem.walked:
            cost += 1.5
        elif cautious and cell not in self.mem.walked:
            cost += 1.0
        return cost

    def _step_cost(self, cell: Vec, depth: int, cautious: bool, fragile: bool = False,
                   penalized: Optional[set[Vec]] = None,
                   danger_horizon: Optional[int] = None) -> float:
        cost = 1.0
        if cell not in self.mem.passable:
            cost += self.UNKNOWN_PENALTY
            if self.is_dead_end_unknown(cell):
                cost += 24.0
        if cell in self.mem.traps:
            cost += self.INACTIVE_TRAP_PENALTY
            info = self.mem.traps[cell]
            if info.reactivate_turn is not None:
                turns_left = info.reactivate_turn - self.mem.turn_no
                if 0 < turns_left <= 4:
                    cost += (5 - turns_left) * 4.0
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
        weight = (1.0 + self.UNKNOWN_PENALTY + extra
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
