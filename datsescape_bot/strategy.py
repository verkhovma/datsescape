"""One-turn decision making.

Priority inside a turn (mirrors the server's processing order, which is why
defence must be decided before movement):

1. recall a crippled remnant (the test server requires fewer than 3 mice);
2. coordinated dash attacks -- they resolve before normal movement, so a
   normal move can never dodge them;
3. turning to face a likely attacker (front hit 20 instead of back hit 50)
   and healing (both resolve before strikes);
4. movement: loaded mice evacuate to the centre, others are assigned to
   loot by expected value, the rest explore in spread-out sectors.

Everything the server might reject is validated locally before sending:
orthogonal adjacent steps only, never over the step limit, dash target only
when ``seenBy`` contains the attacker, and the dash path ends with the
target cell approached along the attacker's current facing.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Optional

from .memory import MapMemory
from .planner import DIRS, Planner, distance, validate_path
from .state import Arena, Enemy, Mouse, Vec, direction_toward, neg, sub, vec_name

SECTORS: tuple[Vec, ...] = (
    (1, 0), (1, 1), (0, 1), (-1, 1),
    (-1, 0), (-1, -1), (0, -1), (1, -1),
)

EQUIPMENT_VALUE = {"boots": 78, "belt": 88, "armor": 42, "cap": 36}
BAG_VALUE = 34


def damage_for(attacker_facing: Vec, target_facing: Vec) -> int:
    """Damage of a hit travelling along ``attacker_facing`` into the target."""
    if target_facing == neg(attacker_facing):
        return 20   # attacker is in front of the target
    if target_facing == attacker_facing:
        return 50   # attacker is behind the target
    return 30       # side


class Strategy:
    def __init__(self, memory: Optional[MapMemory] = None, *,
                 round_turn_limit: int = 900,
                 home_deadline_turn: Optional[int] = None) -> None:
        self.memory = memory or MapMemory()
        self.round_turn_limit = round_turn_limit
        self.home_deadline_turn = (round_turn_limit - 32 if home_deadline_turn is None
                                   else home_deadline_turn)
        self._explore_targets: dict[str, tuple[Vec, int]] = {}

    # -- helpers ---------------------------------------------------------------

    @staticmethod
    def _prefix(cells: list[Vec], limit: int, reserved: set[Vec]) -> Optional[list[Vec]]:
        for n in range(min(limit, len(cells)), 0, -1):
            if cells[n - 1] not in reserved:
                return cells[:n]
        return None

    def _wants_return(self, mouse: Mouse, steps: int, turns_left: int) -> bool:
        travel = math.ceil(steps / max(1, mouse.speed))
        # Leave room for unseen detours and a queue at the single exit.
        reserve = max(4, math.ceil(travel * 0.25))
        return mouse.coins > 0 and (
            mouse.coins >= mouse.coin_capacity
            or turns_left <= self.round_turn_limit - self.home_deadline_turn + 1
            or turns_left <= travel + reserve
            or (mouse.coins >= 3 and mouse.hp <= 40)
            or (mouse.coins >= 2 and mouse.hp <= 30 and mouse.cheese == 0)
        )

    @staticmethod
    def _best_threat(mouse: Mouse, enemies: list[Enemy]) -> Optional[tuple[int, Vec, Enemy]]:
        """Strongest plausible incoming dash: (damage, incoming_dir, enemy)."""
        if mouse.immunity_turns > 0:
            return None  # spawn-exit immunity: enemy attacks cannot hurt us
        best: Optional[tuple[int, Vec, Enemy]] = None
        best_score = -1e9
        for e in enemies:
            if e.dash_cooldown > 0:
                continue  # this enemy cannot dash this turn (live field)
            delta = sub(mouse.position, e.position)
            if delta == (0, 0):
                continue
            reach = e.boosted_dash_range if e.cheese else e.dash_range
            if distance(e.position, sub(mouse.position, e.facing)) > reach:
                continue
            # The enemy must be able to see us: we are in its front hemisphere.
            if e.facing[0] * delta[0] + e.facing[1] * delta[1] < 0:
                continue
            incoming = e.facing
            dmg = damage_for(incoming, mouse.facing)
            score = dmg * 10 - (abs(delta[0]) + abs(delta[1]))
            if score > best_score:
                best_score = score
                best = (dmg, incoming, e)
        return best

    # -- combat ------------------------------------------------------------------

    def _plan_dashes(self, arena: Arena, planner: Planner,
                     returning: set[str]) -> tuple[dict[str, dict], set[Vec]]:
        turn = arena.turn_no
        plans: list[tuple[float, Enemy, list[dict]]] = []

        for enemy in arena.enemies:
            if enemy.is_immune:
                continue
            candidates: list[dict] = []
            for mouse in arena.mice:
                if mouse.id not in enemy.seen_by:
                    continue
                if mouse.dash_cooldown > 0:
                    continue  # live server field dashCooldown forbids the dash
                if mouse.id in returning or mouse.id in self.memory.in_spawn:
                    continue
                staging = sub(enemy.position, mouse.facing)
                reach = mouse.boosted_dash_range if mouse.cheese else mouse.dash_range
                if distance(mouse.position, staging) > reach or staging in self.memory.walls:
                    continue
                result = planner.find_path(mouse.position, staging, turn, max_expansions=450)
                if result is None:
                    continue
                if any(c in planner._danger for c in result.cells):
                    continue
                boost = False
                if result.steps > mouse.dash_range:
                    if mouse.cheese <= 0 or result.steps > mouse.boosted_dash_range:
                        continue
                    boost = True
                # Never boost across a known trap cell: the cheese is lost
                # even if the trap interrupts the dash on the first step.
                trap_cells = [c for c in result.cells if c in self.memory.traps]
                if boost and trap_cells:
                    continue
                if any(self.memory.trap_is_active(c, turn) for c in trap_cells):
                    continue
                dmg = damage_for(mouse.facing, enemy.facing)
                candidates.append({
                    "mouse": mouse, "path": result.cells, "steps": result.steps,
                    "boost": boost, "damage": dmg, "staging": staging,
                })
            if not candidates:
                continue
            candidates.sort(key=lambda c: (-c["damage"], c["boost"], c["steps"]))
            # Two attackers sharing one staging cell shorten each other on
            # the server ("cell is taken by another mouse") and the second
            # dash misses entirely -- live logs showed this twice.  Keep
            # only the best candidate per staging cell.
            seen_staging: set[Vec] = set()
            unique_candidates: list[dict] = []
            for c in candidates:
                if c["staging"] not in seen_staging:
                    seen_staging.add(c["staging"])
                    unique_candidates.append(c)
            candidates = unique_candidates

            equip_bonus = sum(EQUIPMENT_VALUE.get(k, 0) for k in enemy.equipment)
            loot_value = 1 + enemy.coins * 15 + equip_bonus

            # Effective damage after armour absorbs the single hardest hit
            # in our sorted order (armour eats exactly one strike).
            effective: list[int] = []
            for i, c in enumerate(candidates):
                if i == 0 and "armor" in enemy.equipment:
                    effective.append(0)
                else:
                    effective.append(c["damage"])

            chosen: Optional[list[dict]] = None
            total = 0
            for i, eff in enumerate(effective):
                total += eff
                if total >= enemy.hp:
                    chosen = candidates[: i + 1]
                    break
            if chosen is not None:
                score = loot_value + total - sum(8 for c in chosen if c["boost"])
                plans.append((score, enemy, chosen))
                continue

            # Non-lethal dash: only worthwhile against a laden, already hurt
            # target (setup for a later kill / bag theft).
            best = candidates[0]
            if best["damage"] < 30:
                continue
            if enemy.coins < 3 and not (best["damage"] == 50 and enemy.hp <= 60):
                continue
            if enemy.hp > 70 and enemy.coins < 4:
                continue
            if best["boost"] and enemy.coins < 4:
                continue
            plans.append((enemy.coins * 15 + best["damage"] * 0.5, enemy, [best]))

        plans.sort(key=lambda p: -p[0])
        actions: dict[str, dict] = {}
        reserved: set[Vec] = set()
        used_staging: set[Vec] = set()
        for _score, enemy, chosen in plans:
            used = [c for c in chosen if c["mouse"].id not in actions]
            if len(used) < len(chosen) and chosen:
                # A needed attacker was taken by a better target; re-check
                # lethality is complex -- simply skip this plan.
                continue
            if any(c["staging"] in used_staging for c in used):
                continue  # staging cell already promised to another dasher
            for c in used:
                mouse: Mouse = c["mouse"]
                full_path = list(c["path"]) + [enemy.position]
                limit = (mouse.boosted_dash_range if c["boost"] else mouse.dash_range) + 1
                if not validate_path(mouse.position, full_path, limit):
                    continue
                entry: dict = {"id": mouse.id, "path": [[x, y] for x, y in full_path],
                               "target": enemy.id}
                if c["boost"]:
                    entry["boost"] = True
                actions[mouse.id] = entry
                used_staging.add(c["staging"])
                reserved.add(c["staging"] if c["path"] else mouse.position)
        return actions, reserved

    # -- loot ---------------------------------------------------------------------

    def _loot_value(self, mouse: Mouse, kind: str, amount: int) -> Optional[int]:
        if kind == "coins":
            remaining = mouse.coin_capacity - mouse.coins
            if remaining <= 0:
                return None
            return min(amount, remaining) * 15
        if kind == "cheese":
            if mouse.cheese >= mouse.cheese_capacity and mouse.hp > 50:
                return None
            return 38 if mouse.hp <= 50 else 24
        if kind in EQUIPMENT_VALUE:
            if kind in mouse.equipment:
                return None
            return EQUIPMENT_VALUE[kind]
        if kind == "bag":
            if mouse.coins >= mouse.coin_capacity and EQUIPMENT_VALUE.keys() <= mouse.equipment:
                return None
            # amount == 1 means "contents unknown"; >1 encodes known value
            return amount if amount > 1 else BAG_VALUE
        return None

    def _best_loot(self, mouse: Mouse, planner: Planner, center: Optional[Vec],
                   turn: int, reserved_endpoints: set[Vec],
                   reserved_targets: set[Vec], turns_left: int,
                   home_distances: dict[Vec, Optional[int]]) -> Optional[tuple[Vec, list[Vec]]]:
        rough: list[tuple[float, Vec, int]] = []
        for pos, info in self.memory.resources.items():
            if pos in self.memory.walls or pos in reserved_targets:
                continue
            if turns_left <= 4 and center is not None and info.kind not in ("coins", "bag"):
                continue  # equipment and cheese disappear on evacuation
            if pos == mouse.position and info.kind == "bag":
                continue  # leftovers do not fit the current inventory
            if info.kind == "bag" and turn - info.last_seen_turn > 15:
                continue
            value = self._loot_value(mouse, info.kind, info.amount)
            if value is None:
                continue
            # Upper bound on the final score, even with a perfect route.
            d = distance(pos, mouse.position)
            if info.kind == "bag" and info.amount == 1 and d > 12:
                continue
            home = distance(pos, center) if center is not None else 0
            upper = value - d - min(home, 80) * 0.08 + (5 if d == 0 else 0)
            if upper > 0:
                rough.append((upper, pos, value))
        rough.sort(reverse=True)

        best: Optional[tuple[float, Vec, list[Vec]]] = None
        for upper, pos, value in rough[:18]:
            if planner.out_of_time() or (best is not None and upper <= best[0]):
                break
            result = planner.find_path(mouse.position, pos, turn, max_expansions=1800)
            if result is None:
                continue
            if result.steps <= mouse.speed and pos in reserved_endpoints:
                continue
            home_steps = 0
            if center is not None and pos != center:
                # Pickup consumes the end of a turn. Unused movement cannot
                # be spent walking home until the following tick.
                speed = max(1, mouse.speed)
                remaining = turns_left - max(1, math.ceil(result.steps / speed))
                home_steps = distance(pos, center)
                if home_steps > remaining * speed:
                    continue
                # With ample time the lower bound is enough for scoring.
                # Only spend a second search on a tight delivery window.
                if remaining * speed <= home_steps * 2 + 40:
                    if pos not in home_distances:
                        home_distances[pos] = planner.route_steps(pos, center, turn)
                    exact = home_distances[pos]
                    if exact is None or exact > remaining * speed:
                        continue
                    home_steps = exact
            trap_hits = sum(1 for c in result.cells if c in self.memory.traps)
            # Home distance must not drown out nearby loot: early in a round
            # the centre estimate is little better than a guess, and live
            # mice walked past cheese/coins along a corridor because the
            # 0.35/home-step penalty made every pickup look worthless.
            score = value - result.steps * 1.0 - min(home_steps, 80) * 0.08 - trap_hits * 12
            if result.steps == 0:
                score += 5
            if best is None or score > best[0]:
                best = (score, pos, result.cells)
        if best is None or best[0] <= 0:
            return None
        return best[1], best[2]

    # -- exploration ----------------------------------------------------------------

    def _advance(self, mouse: Mouse, planner: Planner, goal: Vec, turn: int,
                 reserved: set[Vec], assignments: list[Vec]) -> Optional[list[Vec]]:
        """Choose a reachable frontier, walking through observed corridors.

        A long direct A* through fog often aims straight through a maze wall.
        Search known corridors first and probe only the final unknown cell.
        """
        start = mouse.position
        previous: dict[Vec, Vec] = {}
        queue = deque([(start, 0)])
        visited = {start}
        best = None
        initial = math.dist(start, goal)
        while queue and len(visited) < 3500:
            cur, depth = queue.popleft()
            if planner.out_of_time():
                break
            if depth >= 50:
                continue
            for dx, dy in DIRS:
                p = (cur[0]+dx, cur[1]+dy)
                if p in visited or planner.is_blocked(p, start=start, goal=goal, turn=turn):
                    continue
                if p in planner._danger and "cap" not in mouse.equipment:
                    continue
                visited.add(p)
                previous[p] = cur
                if p in self.memory.passable and p != goal:
                    queue.append((p, depth+1))
                    continue
                if p in reserved:
                    continue
                gain = initial - math.dist(p, goal)
                overlap = sum(max(0, 12-distance(p, other)) for other in assignments)
                score = 2.4*gain - .46*(depth+1) - 1.5*overlap
                if p == goal:
                    score += 100
                if p in self.memory.ball_cells:
                    score -= 15
                if best is None or score > best[0]:
                    best = score, p
        if best is None:
            return None
        target = best[1]
        path = []
        cell = target
        while cell != start:
            path.append(cell)
            cell = previous[cell]
        path.reverse()
        prefix = self._prefix(path, mouse.speed, reserved)
        if prefix:
            assignments.append(target)
        return prefix

    def _leave_spawn(self, mouse: Mouse, planner: Planner, turn: int,
                     reserved: set[Vec]) -> Optional[list[Vec]]:
        """Prefer a known corridor out of the crowded room over blind moves."""
        origin = self.memory.spawn_origin
        if not origin or mouse.id not in self.memory.in_spawn or not self.memory.size:
            return None
        start = mouse.position
        paths = {start: []}
        queue = deque([start])
        best = None
        while queue:
            cur = queue.popleft()
            if len(paths[cur]) >= mouse.speed:
                continue
            for dx, dy in DIRS:
                p = (cur[0] + dx, cur[1] + dy)
                if p in paths or p in planner._danger or planner.is_blocked(
                        p, start=start, goal=p, turn=turn):
                    continue
                paths[p] = paths[cur] + [p]
                if p in self.memory.passable:
                    queue.append(p)
                if p in reserved or p in self.memory.spawn_cells:
                    continue
                score = distance(p, origin) + (2 if p in self.memory.passable else 0)
                if self.memory.center_estimate:
                    score -= 0.35 * distance(p, self.memory.center_estimate)
                if best is None or score > best[0]:
                    best = (score, paths[p])
        return best[1] if best else None

    def _explore_goal(self, mouse: Mouse, arena: Arena) -> Vec:
        """Where this mouse should be heading, in world coordinates.

        With a fitted map circle: a point at 45% of the radius from the
        centre, on a bearing rotated away from the mouse's own bearing by
        a per-mouse slot offset -- so the squad spreads over a fan of
        radial routes inward instead of everyone following the outer ring.
        Without a fit yet: the old blind sector point.
        """
        ids = sorted(m.id for m in arena.mice)
        idx = ids.index(mouse.id) if mouse.id in ids else 0
        sector = SECTORS[idx % len(SECTORS)]
        center = self.memory.circle_center
        radius = self.memory.circle_radius
        if self.memory.size:
            center = self.memory.center_estimate
            radius = min(self.memory.size) / 2
        if center is not None and radius:
            cx, cy = center
            theta0 = math.atan2(mouse.position[1] - cy, mouse.position[0] - cx)
            if idx == 0:
                offset = 0.0
            else:
                k = (idx + 1) // 2
                sign = 1.0 if idx % 2 == 1 else -1.0
                offset = sign * min(1.2, 0.18 + 0.22 * k)
            theta = theta0 + offset
            dist = min(0.45 * radius, 0.55 * math.dist(mouse.position, center))
            return (round(cx + math.cos(theta) * dist),
                    round(cy + math.sin(theta) * dist))
        return (mouse.position[0] + sector[0] * 18,
                mouse.position[1] + sector[1] * 18)

    def _frontier_explore(self, mouse: Mouse, arena: Arena, planner: Planner,
                          sector: Vec, goal: Vec,
                          reserved_endpoints: set[Vec]) -> Optional[list[Vec]]:
        """Step into an unknown cell adjacent to known passable territory.

        BFS stays inside known passable cells (bounded), then scores the
        unknown neighbours of visited cells by sector alignment and
        distance.  This is how a mouse finds the one real exit out of a
        spawn pocket instead of repeatedly trying blind sector targets
        through walls the planner merely assumes are passable.
        """
        start = mouse.position
        if start not in self.memory.passable or planner.out_of_time():
            return None
        turn = arena.turn_no
        visited: set[Vec] = {start}
        queue: deque[tuple[Vec, int]] = deque([(start, 0)])
        candidates: dict[Vec, float] = {}
        expansions = 0
        while queue and expansions < 4000:
            if expansions % 128 == 0 and planner.out_of_time():
                return None
            cell, dist = queue.popleft()
            expansions += 1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cell[0] + dx, cell[1] + dy)
                if nb in self.memory.walls or not self.memory.in_bounds(nb):
                    continue
                if nb in self.memory.passable:
                    if dist < 40 and nb not in visited:
                        visited.add(nb)
                        queue.append((nb, dist + 1))
                elif nb not in self.memory.spawn_cells and nb not in reserved_endpoints:
                    delta = sub(nb, mouse.position)
                    align = sector[0] * delta[0] + sector[1] * delta[1]
                    unknown_n = sum(
                        1 for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if (nb[0] + ddx, nb[1] + ddy) not in self.memory.passable
                        and (nb[0] + ddx, nb[1] + ddy) not in self.memory.walls)
                    goal_dist = abs(nb[0] - goal[0]) + abs(nb[1] - goal[1])
                    score = (-goal_dist * 0.55 + align * 0.25
                             - (dist + 1) * 0.35 + unknown_n * 0.8)
                    if score > candidates.get(nb, -1e18):
                        candidates[nb] = score
        for _score, target in sorted(((s, c) for c, s in candidates.items()),
                                     reverse=True)[:4]:
            result = planner.find_path(mouse.position, target, turn)
            if result is not None and result.steps > 0:
                prefix = self._prefix(result.cells, mouse.speed, reserved_endpoints)
                if prefix:
                    self._explore_targets[mouse.id] = (target, turn)
                    return prefix
        return None

    def _explore(self, mouse: Mouse, arena: Arena, planner: Planner,
                 reserved_endpoints: set[Vec]) -> Optional[list[Vec]]:
        turn = arena.turn_no
        ids = sorted(m.id for m in arena.mice)
        sector = SECTORS[ids.index(mouse.id) % len(SECTORS)] if mouse.id in ids else (0, -1)

        goal = self._explore_goal(mouse, arena)
        if self.memory.size:
            sector = direction_toward(sub(goal, mouse.position))
        frontier = self._frontier_explore(mouse, arena, planner, sector, goal,
                                          reserved_endpoints)
        if frontier:
            return frontier

        target: Optional[Vec] = None
        stored = self._explore_targets.get(mouse.id)
        if stored and turn - stored[1] < 12 and stored[0] != mouse.position \
                and stored[0] not in self.memory.walls:
            target = stored[0]
        if target is None:
            target = goal
            self._explore_targets[mouse.id] = (target, turn)

        result = planner.find_path(mouse.position, target, turn)
        if result is not None and result.steps > 0:
            prefix = self._prefix(result.cells, mouse.speed, reserved_endpoints)
            if prefix:
                return prefix

        if planner.out_of_time():
            return None
        # Frontier fallback: known passable cell with unknown neighbours,
        # roughly in this mouse's sector.
        candidates: list[tuple[float, Vec]] = []
        for cell in self.memory.passable:
            d = abs(cell[0] - mouse.position[0]) + abs(cell[1] - mouse.position[1])
            if d == 0 or d > 30:
                continue
            unknown = sum(1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                          if (cell[0] + dx, cell[1] + dy) not in self.memory.passable
                          and (cell[0] + dx, cell[1] + dy) not in self.memory.walls)
            if unknown == 0:
                continue
            align = sector[0] * (cell[0] - mouse.position[0]) + sector[1] * (cell[1] - mouse.position[1])
            candidates.append((unknown * 4 + align - d * 0.5, cell))
        candidates.sort(reverse=True)
        for _score, cell in candidates[:4]:
            result = planner.find_path(mouse.position, cell, turn)
            if result is not None and result.steps > 0:
                prefix = self._prefix(result.cells, mouse.speed, reserved_endpoints)
                if prefix:
                    self._explore_targets[mouse.id] = (cell, turn)
                    return prefix
        return None

    def _safe_step(self, mouse: Mouse, planner: Planner, center: Optional[Vec],
                   turn: int, reserved_endpoints: set[Vec]) -> Optional[list[Vec]]:
        order = [mouse.facing, (mouse.facing[1], -mouse.facing[0]),
                 (-mouse.facing[1], mouse.facing[0]), neg(mouse.facing)]
        if center is not None:
            order.sort(key=lambda d: distance((mouse.position[0] + d[0],
                                               mouse.position[1] + d[1]), center))
        for d in order:
            cell = (mouse.position[0] + d[0], mouse.position[1] + d[1])
            if planner.is_blocked(cell, start=mouse.position, goal=cell, turn=turn):
                continue
            if cell in reserved_endpoints:
                continue
            if cell in planner._danger:
                continue
            return [cell]
        return None

    # -- main entry -------------------------------------------------------------------

    def plan_turn(self, arena: Arena, *, turns_left: Optional[int] = None
                  ) -> tuple[dict, dict[str, dict]]:
        # Shared search budget across the squad. Leave time for the POST.
        budget = 1.0 if arena.next_turn_in is None else min(1.0, max(0, arena.next_turn_in - 0.2))
        deadline = time.monotonic() + budget
        if arena.round_id != self.memory.round_id:
            self._explore_targets.clear()
        self.memory.update(arena)
        turn = arena.turn_no
        if turns_left is None:
            turns_left = max(1, self.round_turn_limit - turn + 1)
        planner = Planner(self.memory, first_turn_steps=7, deadline=deadline)
        center = self.memory.resolve_center_goal()

        actions: dict[str, dict] = {}
        reserved_endpoints: set[Vec] = {e.position for e in arena.enemies}
        reserved_targets: set[Vec] = set()

        if not arena.mice:
            return {"roundId": arena.round_id, "turnNo": turn, "mice": []}, actions

        # 1) Recall a crippled remnant instead of losing the rest for nothing.
        if turns_left > 33 and len(arena.mice) < 3 \
                and all(m.hp <= 60 for m in arena.mice) \
                and not any(m.cheese > 0 and m.hp <= 50 for m in arena.mice) \
                and not any(m.coins for m in arena.mice):
            self.memory.last_paths.clear()
            return {"roundId": arena.round_id, "turnNo": turn, "recall": True, "mice": []}, actions

        # Plan the richest carriers first. Reuse the actual path for movement.
        home_paths: dict[str, list[Vec]] = {}
        returning: set[str] = set()
        claimed_exits: set[Vec] = set()
        if center is not None:
            for m in sorted(arena.mice, key=lambda m: (-m.coins, m.id)):
                if not m.coins and turns_left > 4:
                    continue
                choices = sorted(self.memory.exits or {center}, key=lambda p: (
                    p in claimed_exits, distance(m.position, p), p))
                route = None
                for p in choices:
                    if route and (p in claimed_exits or distance(m.position, p) >= route.steps):
                        break
                    attempt = planner.find_path(m.position, p, turn)
                    if attempt and (not route or attempt.steps < route.steps):
                        route = attempt
                    if planner.out_of_time():
                        break
                if route is not None:
                    home_paths[m.id] = route.cells
                    if route.steps <= m.speed and route.endpoint:
                        claimed_exits.add(route.endpoint)
                steps = route.steps if route else distance(m.position, center)
                if self._wants_return(m, steps, turns_left):
                    returning.add(m.id)

        # 2) Dash attacks.
        dash_actions, dash_reserved = self._plan_dashes(arena, planner, returning)
        actions.update(dash_actions)
        reserved_endpoints |= dash_reserved

        # 3) Turn-to-face defence and healing for the rest (weakest first).
        for mouse in sorted((m for m in arena.mice if m.id not in actions),
                            key=lambda m: (m.hp, m.id)):
            if mouse.id in self.memory.in_spawn or (
                    mouse.id in home_paths and len(home_paths[mouse.id]) <= mouse.speed):
                continue
            threat = self._best_threat(mouse, arena.enemies)
            if threat is not None and mouse.hp <= 70:
                dmg, incoming, _enemy = threat
                if dmg >= 30 and mouse.facing != neg(incoming) \
                        and (mouse.hp <= 50 or mouse.hp <= dmg + 25):
                    actions[mouse.id] = {"id": mouse.id, "facing": vec_name(neg(incoming))}
                    reserved_endpoints.add(mouse.position)
                    continue
            if mouse.cheese > 0 and mouse.hp <= 50:
                if mouse.hp <= 35 or threat is not None \
                        or mouse.coins < mouse.coin_capacity:
                    actions[mouse.id] = {"id": mouse.id, "heal": 1}
                    reserved_endpoints.add(mouse.position)
                    continue

        # 4) Movement: returners first, then the richest, then the weakest.
        movers = [m for m in arena.mice if m.id not in actions]
        movers.sort(key=lambda m: (0 if m.id in returning else 1,
                                   -m.coins, m.hp, m.id))
        home_distances: dict[Vec, Optional[int]] = {}
        assignments: list[Vec] = []
        for mouse in movers:
            prefix: Optional[list[Vec]] = None
            goal_used: Optional[Vec] = None

            going_home = mouse.id in returning
            home = home_paths.get(mouse.id)
            if not going_home:
                prefix = self._leave_spawn(mouse, planner, turn, reserved_endpoints)
            if prefix is None and mouse.hp <= 50 and not going_home and not planner.out_of_time():
                # Hurt and threatened: break away instead of exploring past
                # the attacker (live mouse was farmed to death in a corridor
                # by repeated dashes while it kept scouting east).
                threat = self._best_threat(mouse, arena.enemies)
                if threat is not None:
                    _dmg, _incoming, foe = threat
                    away = direction_toward(sub(mouse.position, foe.position))
                    flee_goal = (mouse.position[0] + away[0] * 12,
                                 mouse.position[1] + away[1] * 12)
                    result = planner.find_path(mouse.position, flee_goal, turn)
                    if result is not None and result.steps > 0:
                        prefix = self._prefix(result.cells, mouse.speed,
                                              reserved_endpoints)
                        goal_used = flee_goal

            if prefix is None and not going_home and not planner.out_of_time():
                loot = self._best_loot(mouse, planner, center, turn,
                                       reserved_endpoints, reserved_targets,
                                       turns_left, home_distances)
                if loot is not None:
                    goal_used, cells = loot
                    prefix = [] if not cells else self._prefix(
                        cells, mouse.speed, reserved_endpoints)

            if (prefix is None and center and self.memory.size and
                    distance(mouse.position, center) > 24 and not planner.out_of_time()
                    and (not home or any(c not in self.memory.passable for c in home[:15]))):
                prefix = self._advance(mouse, planner, center, turn, reserved_endpoints, assignments)

            # With nothing worth collecting, cash in nearby partial loads.
            # An empty mouse also scores one point on the last few turns.
            if prefix is None and home is not None and (
                    going_home or len(home) <= mouse.speed or turns_left <= 4
                    or (mouse.coins and self.memory.size)):
                prefix = self._prefix(home, mouse.speed, reserved_endpoints) or []
                goal_used = home[-1] if home else center

            if prefix is None and not planner.out_of_time():
                prefix = self._explore(mouse, arena, planner, reserved_endpoints)
            if prefix is None:
                prefix = self._safe_step(mouse, planner, center if going_home else None,
                                         turn, reserved_endpoints)

            if prefix and "cap" not in mouse.equipment:
                # A ball hits any intersecting step. The least-cost route may
                # still cross a lethal corridor when it is the only route.
                blocked = next((i for i, cell in enumerate(prefix)
                                if cell in planner._danger), None)
                if blocked is not None:
                    prefix = self._prefix(prefix[:blocked], blocked, reserved_endpoints) or []
            if prefix:
                if not validate_path(mouse.position, prefix, mouse.speed):
                    continue
                actions[mouse.id] = {"id": mouse.id,
                                     "path": [[x, y] for x, y in prefix]}
                reserved_endpoints.add(prefix[-1])
                if goal_used is not None:
                    reserved_targets.add(goal_used)
            elif prefix == []:
                # Wait for pickup or for the exit to clear.
                reserved_endpoints.add(mouse.position)
                if goal_used is not None:
                    reserved_targets.add(goal_used)

        # Remember what we sent, so next turn's moves[] can teach us which
        # cells are walls / respawn entrances (see MapMemory.update).
        for m in arena.mice:
            act = actions.get(m.id)
            if act and "path" in act:
                self.memory.last_paths[m.id] = [tuple(c) for c in act["path"]]
            else:
                self.memory.last_paths[m.id] = []

        return self._payload(arena, actions), actions

    @staticmethod
    def _payload(arena: Arena, actions: dict[str, dict]) -> dict:
        return {
            "roundId": arena.round_id,
            "turnNo": arena.turn_no,
            "mice": [actions[m.id] for m in arena.mice if m.id in actions],
        }
