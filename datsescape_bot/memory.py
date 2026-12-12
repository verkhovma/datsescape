"""Persistent per-round map memory.

The server only sends the currently visible slice of the map.  A competitive
bot must remember, for the whole round:

* walls and passable cells it has ever seen;
* coin / cheese / item / bag positions and when they were last seen;
* stationary trap cells with their reactivation turn;
* rolling-ball positions (to infer velocity);
* spawn cells and the best known estimate of the centre/exit cell.

When ``roundId`` changes the map is regenerated, so all of it is dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .state import Arena, Vec, parse_facing, parse_position


@dataclass
class TrapInfo:
    kind: str = "unknown"          # "hatch" | "teleport" | "unknown"
    reactivate_turn: Optional[int] = None  # turn at whose start it is active again
    last_trigger_turn: Optional[int] = None


@dataclass
class ResourceInfo:
    kind: str                      # "coins" | "cheese" | "boots" | ... | "bag"
    amount: int = 1
    last_seen_turn: int = 0


@dataclass
class BallInfo:
    position: Vec
    history: list[Vec] = field(default_factory=list)  # recent start-of-turn positions
    last_turn: int = 0
    facing: Optional[Vec] = None

    @property
    def direction(self) -> Optional[Vec]:
        if self.facing is not None:
            return self.facing
        if len(self.history) < 1:
            return None
        prev = self.history[-1]
        dx = self.position[0] - prev[0]
        dy = self.position[1] - prev[1]
        if dx == 0 and dy == 0:
            return None
        if abs(dx) >= abs(dy):
            return (1 if dx > 0 else -1, 0)
        return (0, 1 if dy > 0 else -1)


class MapMemory:
    def __init__(self) -> None:
        self.reset("")

    def reset(self, round_id: str) -> None:
        self.round_id = round_id
        self.walls: set[Vec] = set()
        self.passable: set[Vec] = set()
        self.walked: set[Vec] = set()  # entered by our squad, not merely visible
        self.suspect: set[Vec] = set()  # fatal trap with no observed ball
        self.spawn_cells: set[Vec] = set()
        self.spawn_origin: Optional[Vec] = None
        self.in_spawn: set[str] = set()
        self.size: Optional[Vec] = None
        self.exits: set[Vec] = set()
        self.resources: dict[Vec, ResourceInfo] = {}
        self.traps: dict[Vec, TrapInfo] = {}
        self.balls: list[BallInfo] = []
        self.predicted_balls: list[BallInfo] = []
        self.center_hint: Optional[Vec] = None
        self.center_estimate: Optional[Vec] = None
        self._ruled_out_exits: set[Vec] = set()
        self._prev_own_count = 0
        self._bounds: Optional[tuple[int, int, int, int]] = None  # minx,miny,maxx,maxy
        self.turn_no = 0
        self.last_paths: dict[str, list[Vec]] = {}
        self.last_positions: dict[str, Vec] = {}
        self.ball_cells: set[Vec] = set()
        self.ball_speed = 6  # observed on test, calibrated on straight runs
        # Circle-fit centre estimate (None until enough boundary is seen).
        self.circle_center: Optional[tuple[float, float]] = None
        self.circle_radius: Optional[float] = None
        self.circle_coverage: float = 0.0
        self.circle_rms: Optional[float] = None
        self._circle_wall_count: int = -1
        self._circle_turn: int = -100

    # -- bounds / centre ----------------------------------------------------

    def _grow_bounds(self, cells: list[Vec]) -> None:
        if not cells:
            return
        xs = [c[0] for c in cells]
        ys = [c[1] for c in cells]
        cur = (min(xs), min(ys), max(xs), max(ys))
        if self._bounds is None:
            self._bounds = cur
        else:
            b = self._bounds
            self._bounds = (min(b[0], cur[0]), min(b[1], cur[1]),
                            max(b[2], cur[2]), max(b[3], cur[3]))

    @staticmethod
    def _solve_3x3(a: list[list[float]], b: list[float]) -> Optional[list[float]]:
        m = [row[:] + [b[i]] for i, row in enumerate(a)]
        for col in range(3):
            pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
            if abs(m[pivot][col]) < 1e-9:
                return None
            m[col], m[pivot] = m[pivot], m[col]
            inv = m[col][col]
            for r in range(3):
                if r == col:
                    continue
                factor = m[r][col] / inv
                if factor:
                    for c in range(col, 4):
                        m[r][c] -= factor * m[col][c]
        return [m[i][3] / m[i][i] for i in range(3)]

    @classmethod
    def _kasa_fit(cls, points: list[tuple[float, float]]
                  ) -> Optional[tuple[tuple[float, float], float, float]]:
        """Algebraic circle fit. Returns (center, radius, rms) or None."""
        n = float(len(points))
        if n < 8:
            return None
        sx = sy = sxx = sxy = syy = sz = sxz = syz = 0.0
        for x, y in points:
            z = x * x + y * y
            sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y
            sz += z; sxz += x * z; syz += y * z
        sol = cls._solve_3x3(
            [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]],
            [-sxz, -syz, -sz])
        if sol is None:
            return None
        d, e, f = sol
        cx, cy = -d / 2.0, -e / 2.0
        r2 = (d * d + e * e) / 4.0 - f
        if r2 <= 0:
            return None
        radius = math.sqrt(r2)
        rms = math.sqrt(sum((math.hypot(x - cx, y - cy) - radius) ** 2
                            for x, y in points) / n)
        return (cx, cy), radius, rms

    def _boundary_points(self, approx: tuple[float, float]) -> list[tuple[float, float]]:
        """Farthest known wall per angular bin around the approximate centre.

        On a circular map the outermost wall in any direction lies on (or
        just outside) the boundary circle, so these points fit the circle
        even from a partial arc.  Directions whose boundary has not been
        seen yet contribute outliers that the iterative fit rejects.
        """
        bins: dict[int, tuple[float, Vec]] = {}
        ax, ay = approx
        for cell in self.walls:
            dx, dy = cell[0] - ax, cell[1] - ay
            d2 = dx * dx + dy * dy
            idx = int((math.atan2(dy, dx) + math.pi) / (2.0 * math.pi) * 72) % 72
            if idx not in bins or d2 > bins[idx][0]:
                bins[idx] = (d2, cell)
        return [(float(c[0]), float(c[1])) for _d, c in bins.values()]

    def _estimate_circle(self, approx: tuple[float, float]
                         ) -> Optional[tuple[tuple[float, float], float]]:
        """Cached circle fit; returns (center, radius) only if trustworthy."""
        count = len(self.walls)
        fresh = (self._circle_wall_count >= 0
                 and abs(count - self._circle_wall_count)
                 < max(40, 0.08 * self._circle_wall_count)
                 and self.turn_no - self._circle_turn < 60)
        if fresh:
            if self.circle_center is not None and self.circle_radius is not None:
                return self.circle_center, self.circle_radius
            return None
        self._circle_wall_count = count
        self._circle_turn = self.turn_no
        self.circle_center = None
        self.circle_radius = None
        self.circle_coverage = 0.0
        self.circle_rms = None

        points = self._boundary_points(approx)
        if len(points) < 20:
            return None
        fit = None
        current = points
        # Trimmed refit: repeatedly keep the 70% smallest residuals.  The
        # farthest-per-bin selection contains outliers (unseen-boundary
        # directions, interior walls); a hard threshold on the first,
        # skewed fit discards too many good points to recover.
        for _ in range(6):
            fit = self._kasa_fit(current)
            if fit is None:
                return None
            (cx, cy), radius, rms_now = fit
            if rms_now <= 3.0:
                break
            pairs = sorted(
                (abs(math.hypot(x - cx, y - cy) - radius), (x, y))
                for x, y in current)
            keep_n = max(20, int(len(current) * 0.7))
            if keep_n >= len(current):
                break
            current = [p for _r, p in pairs[:keep_n]]
        else:
            fit = self._kasa_fit(current)
            if fit is None:
                return None
        if fit is None:
            return None
        # Re-select inliers from ALL boundary points under the converged
        # fit: the trimmed subset may span only a narrow sub-arc, which
        # would understate coverage and bias the acceptance test.
        for _ in range(2):
            (cx, cy), radius, rms = fit
            threshold = max(3.0, 3.0 * rms)
            inliers = [p for p in points
                       if abs(math.hypot(p[0] - cx, p[1] - cy) - radius) <= threshold]
            if len(inliers) < 20 or len(inliers) == len(current):
                break
            new_fit = self._kasa_fit(inliers)
            if new_fit is None:
                break
            fit = new_fit
            current = inliers
        (cx, cy), radius, rms = fit
        if radius < 50.0 or rms > 3.0:
            return None
        occupied = {int((math.atan2(y - cy, x - cx) + math.pi)
                        / (2.0 * math.pi) * 72) % 72 for x, y in current}
        coverage = len(occupied) / 72.0
        if len(current) < 20 or coverage < 0.25:
            return None
        if math.hypot(cx - approx[0], cy - approx[1]) > 2.0 * radius:
            return None
        self.circle_center = (cx, cy)
        self.circle_radius = radius
        self.circle_coverage = coverage
        self.circle_rms = rms
        return self.circle_center, radius

    def update_center_estimate(self) -> Optional[Vec]:
        if self.center_hint is not None:
            self.center_estimate = self.center_hint
            return self.center_estimate
        if self.size:
            self.center_estimate = (self.size[0] // 2, self.size[1] // 2)
            return self.center_estimate
        if self._bounds is None:
            pts = self.walls | self.passable
            if not pts:
                return None
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            self._bounds = (min(xs), min(ys), max(xs), max(ys))
        minx, miny, maxx, maxy = self._bounds
        bbox_est = ((minx + maxx) / 2.0, (miny + maxy) / 2.0)
        fit = self._estimate_circle(bbox_est)
        if fit is not None:
            (cx, cy), _radius = fit
            self.center_estimate = (round(cx), round(cy))
            return self.center_estimate
        self.center_estimate = (round(bbox_est[0]), round(bbox_est[1]))
        return self.center_estimate

    def resolve_center_goal(self) -> Optional[Vec]:
        """Probe cells near the fitted centre until the exit is found."""
        est = self.update_center_estimate()
        if self.exits:
            return min(self.exits, key=lambda p: (abs(p[0]-est[0]) + abs(p[1]-est[1]), p)
                       if est else p)
        if self.center_hint is not None:
            return self.center_hint
        if est is None:
            return None
        # The initial bounding box is usually centred on spawn. Use it as
        # a fallback only once both spans reach the minimum fitted diameter.
        if not self.size and self.circle_center is None and self._bounds is not None:
            x0, y0, x1, y1 = self._bounds
            if min(x1 - x0, y1 - y0) < 100:
                return None
        for radius in range(21):
            for dx in range(-radius, radius + 1):
                dy = radius - abs(dx)
                for y in (est[1] - dy, est[1] + dy):
                    cell = (est[0] + dx, y)
                    if (self.in_bounds(cell) and cell not in self.walls and cell not in self.spawn_cells
                            and cell not in self._ruled_out_exits and cell not in self.traps):
                        return cell
        return None

    def in_bounds(self, cell: Vec) -> bool:
        return not self.size or (0 <= cell[0] < self.size[0] and 0 <= cell[1] < self.size[1])

    # -- traps ---------------------------------------------------------------

    def trap_is_active(self, cell: Vec, turn: int) -> bool:
        info = self.traps.get(cell)
        if info is None:
            return False
        if info.reactivate_turn is None:
            return True  # known trap, timing unknown: treat as dangerous
        return turn >= info.reactivate_turn

    def trap_reactivates_next_turn(self, cell: Vec, turn: int) -> bool:
        info = self.traps.get(cell)
        return bool(info and info.reactivate_turn is not None
                    and info.reactivate_turn == turn + 1)

    # -- balls ---------------------------------------------------------------

    def _roll(self, ball: BallInfo, steps: int) -> tuple[list[Vec], Optional[Vec]]:
        path = [ball.position]
        d = ball.direction
        if d is None:
            return path, None
        for _ in range(steps):
            x, y = path[-1]
            pos = (x + d[0], y + d[1])
            if pos in self.walls or not self.in_bounds(pos):
                d = (-d[0], -d[1])
                pos = (x + d[0], y + d[1])
                if pos in self.walls or not self.in_bounds(pos):
                    break
            path.append(pos)
        return path, d

    def danger_cells_next_turn(self, steps: Optional[int] = None) -> set[Vec]:
        """Include short-lived estimates after a ball leaves vision."""
        speed = self.ball_speed if steps is None else steps
        return {p for b in self.balls + self.predicted_balls for p in self._roll(b, speed)[0]}

    def _advance_unseen(self, turn: int, visible: set[Vec], used: set[int],
                        observed: list[BallInfo]) -> None:
        missing = [b for i, b in enumerate(self.balls) if i not in used]
        estimates = []
        for b in missing + self.predicted_balls:
            if not 1 <= turn - b.last_turn <= 3 or b.direction is None:
                continue
            path, facing = self._roll(b, self.ball_speed)
            pos = path[-1]
            if pos in visible or any(p not in self.passable for p in path[1:]):
                continue
            # A returning sighting replaces the estimate on its patrol line.
            if any(other.position == pos or (
                    other.direction and facing and abs(other.direction[0]) == abs(facing[0])
                    and (pos[1] == other.position[1] if facing[0] else pos[0] == other.position[0])
                    and math.dist(pos, other.position) <= self.ball_speed) for other in observed):
                continue
            estimates.append(BallInfo(pos, last_turn=b.last_turn, facing=facing))
        self.predicted_balls = estimates

    # -- main update -----------------------------------------------------------

    def update(self, arena: Arena) -> None:
        if arena.round_id != self.round_id:
            self.reset(arena.round_id)
        previous_turn = self.turn_no
        consecutive = arena.turn_no == previous_turn + 1
        if not consecutive and previous_turn != arena.turn_no:
            self.balls.clear()
            self.predicted_balls.clear()
        last_danger = self.danger_cells_next_turn() if consecutive else set()
        self.turn_no = arena.turn_no
        if arena.size:
            self.size = arena.size
        self.exits.update(p for p in arena.evacuation_cells if self.in_bounds(p))

        visible = set(arena.cells) | set(arena.walls)
        self.passable |= set(arena.cells)
        self.passable.update(self.exits)
        self.walls |= set(arena.walls)
        self.passable -= self.walls
        self._grow_bounds(list(arena.cells) + list(arena.walls))

        if arena.center_hint is not None:
            self.center_hint = arena.center_hint

        # Spawn detection: a fresh squad appears together.
        own_positions = [m.position for m in arena.mice]
        # A mouse still on the map at the next tick did not evacuate here.
        self._ruled_out_exits.update(own_positions)
        if self._prev_own_count == 0 and len(own_positions) >= 2 and all(
                max(axis) - min(axis) <= 5 for axis in zip(*own_positions)
        ) and not any(m.immunity_turns or m.coins or m.cheese or m.equipment
                      or m.hp < m.max_hp for m in arena.mice):
            self.spawn_cells.update(own_positions)
            self.spawn_origin = tuple(round(sum(axis) / len(axis)) for axis in zip(*own_positions))
            self.in_spawn = {m.id for m in arena.mice}
        if self.spawn_origin:
            x, y = self.spawn_origin
            self.in_spawn.intersection_update(
                m.id for m in arena.mice if not m.immunity_turns
                and max(abs(m.position[0]-x), abs(m.position[1]-y)) <= 5)
        self._prev_own_count = len(arena.mice)
        for p in own_positions:
            self.passable.add(p)
            self.walls.discard(p)

        # Learn from last-turn move results: a truncated route tells us the
        # first unexecuted cell is a wall or a respawn-room entrance that
        # cannot be entered from the maze.  Without this the planner keeps
        # trying the same doorway every turn (seen live on the test server).
        for mv in arena.moves:
            mid = str(mv.get("mouseId") or mv.get("id") or "")
            reason = str(mv.get("reason", "")).lower()
            if not mid:
                continue
            path = self.last_paths.get(mid) or []
            steps = mv.get("steps")
            if previous_turn and previous_turn != arena.turn_no - 1:
                continue
            if consecutive and isinstance(steps, int) and 0 < steps <= len(path):
                count = steps - 1 if reason in ("trap", "teleport") else steps
                self.walked.update(path[:count])
                self.passable.update(path[:count])
                self.suspect.difference_update(path[:count])
            if not reason:
                continue
            if reason in ("teleport", "trap") and isinstance(steps, int):
                # A teleport's position is its landing cell, not its entrance.
                entrance = (path[steps - 1] if 0 < steps <= len(path) else
                            self.last_positions.get(mid) if steps == 0 else None)
                if entrance:
                    self.walked.discard(entrance)
                    if reason == "teleport" or mv.get("alive") is True:
                        kind = "teleport" if reason == "teleport" else "hatch"
                        self.traps[entrance] = TrapInfo(kind, arena.turn_no + 5, arena.turn_no - 1)
                    elif entrance not in last_danger and entrance not in self.ball_cells:
                        self.suspect.add(entrance)
                        # Lethal stationary trap: learn its timing too, so
                        # the planner blocks the cell while active instead
                        # of only charging a soft suspect penalty that a
                        # one-wide corridor happily overrides.
                        self.traps[entrance] = TrapInfo("hatch", arena.turn_no + 5,
                                                        arena.turn_no - 1)
                continue
            blocked: Optional[Vec] = None
            if isinstance(steps, int) and 0 <= steps < len(path):
                blocked = path[steps]
            if blocked is None:
                continue
            if reason == "spawn" or "respawn" in reason or "cannot enter" in reason:
                self.spawn_cells.add(blocked)
                self.in_spawn.discard(mid)
                self.passable.discard(blocked)
            elif "wall" in reason or reason == "border":
                self.walls.add(blocked)
                self.passable.discard(blocked)
        self.last_positions = {m.id: m.position for m in arena.mice}

        # Resources: add current, drop remembered ones now seen to be gone.
        current: dict[Vec, ResourceInfo] = {}
        for pos, amount in arena.coins:
            current[pos] = ResourceInfo("coins", amount, arena.turn_no)
        for pos, amount in arena.cheese:
            current[pos] = ResourceInfo("cheese", amount, arena.turn_no)
        for pos in arena.bags:
            contents = arena.bag_contents.get(pos) if arena.bag_contents else None
            if contents is not None:
                total = sum(contents.values())
                if total <= 0:
                    # Closed bags hide every count until a mouse stands there.
                    if pos not in own_positions:
                        current[pos] = ResourceInfo("bag", 1, arena.turn_no)
                    continue
                # amount encodes estimated point value for a known bag
                value = (contents.get("coins", 0) * 15
                         + contents.get("cheese", 0) * 20
                         + contents.get("boots", 0) * 50
                         + contents.get("belt", 0) * 50
                         + contents.get("armor", 0) * 30
                         + contents.get("cap", 0) * 20)
                current[pos] = ResourceInfo("bag", max(2, value), arena.turn_no)
            else:
                current[pos] = ResourceInfo("bag", 1, arena.turn_no)
        for kind, cells in arena.items.items():
            for pos in cells:
                current[pos] = ResourceInfo(kind, 1, arena.turn_no)

        for pos in list(self.resources):
            if pos in visible and pos not in current:
                del self.resources[pos]
        self.resources.update(current)

        # Stationary traps from trap events of the previous turn.
        # Event arrives in arena at turn T for a trigger at T-1; the trap is
        # inactive for the rest of T-1 plus T..T+4 and active again at T+5.
        for ev in arena.trap_events:
            pos = parse_position(ev)
            if pos is None:
                # Try common nested keys.
                for key in ("position", "cell", "at", "coords"):
                    pos = parse_position(ev.get(key))
                    if pos:
                        break
            if pos is None:
                continue
            kind_raw = str(ev.get("type", ev.get("kind", ev.get("trap", "")))).lower()
            kind = "hatch" if "hatch" in kind_raw or "люк" in kind_raw else (
                "teleport" if "teleport" in kind_raw or "телепорт" in kind_raw else "unknown")
            self.traps[pos] = TrapInfo(kind=kind,
                                       reactivate_turn=arena.turn_no + 5,
                                       last_trigger_turn=arena.turn_no - 1)
            self.passable.add(pos)

        # Rolling balls: match to previous balls by proximity.
        used: set[int] = set()
        new_balls: list[BallInfo] = []
        for entry in arena.balls:
            pos = entry["position"]
            raw = entry.get("raw")
            facing = parse_facing(raw["facing"]) if isinstance(raw, dict) and raw.get("facing") else None
            best_i, best_d = None, None
            for i, old in enumerate(self.balls):
                if i in used:
                    continue
                if facing and ((facing[0] and old.position[1] != pos[1]) or
                               (facing[1] and old.position[0] != pos[0])):
                    continue
                d = abs(old.position[0] - pos[0]) + abs(old.position[1] - pos[1])
                if best_d is None or d < best_d:
                    best_i, best_d = i, d
            if best_i is not None and best_d is not None and best_d <= 12:
                used.add(best_i)
                old = self.balls[best_i]
                # Remember the whole patrol segment between sightings: ball
                # corridors stay dangerous even on turns when no ball is
                # currently visible (live deaths showed re-entry into a
                # just-used corridor after healing).
                ox, oy = old.position
                if (facing and old.facing == facing and old.last_turn + 1 == arena.turn_no
                        and 3 <= best_d <= 10 and
                        (pos[0] - ox, pos[1] - oy) == (best_d*facing[0], best_d*facing[1])):
                    self.ball_speed = best_d
                if ox == pos[0] and oy != pos[1]:
                    step_y = 1 if pos[1] > oy else -1
                    for y in range(oy, pos[1] + step_y, step_y):
                        self.ball_cells.add((ox, y))
                elif oy == pos[1] and ox != pos[0]:
                    step_x = 1 if pos[0] > ox else -1
                    for x in range(ox, pos[0] + step_x, step_x):
                        self.ball_cells.add((x, oy))
                self.ball_cells.add(pos)
                old.history.append(old.position)
                old.history = old.history[-3:]
                old.position = pos
                old.facing = facing
                old.last_turn = arena.turn_no
                new_balls.append(old)
            else:
                self.ball_cells.add(pos)
                new_balls.append(BallInfo(position=pos, facing=facing, last_turn=arena.turn_no))
        if consecutive:
            self._advance_unseen(arena.turn_no, visible, used, new_balls)
        self.balls = new_balls

        self.update_center_estimate()
