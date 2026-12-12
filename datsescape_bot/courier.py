"""Delivery-first exploration of a partially observed maze."""
import heapq
import math
import time

from .planner import DIRS, Planner, distance
from .state import Arena, Mouse, Vec, neg, sub, vec_name
from .strategy import Strategy


class Courier(Strategy):
    BAG_RISK_HP = 75

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_setup: dict[str, int] = {}
        self.targets: dict[str, Vec] = {}
        self.failed: dict[Vec, int] = {}

    def _route(self, m: Mouse, planner: Planner, center, reserved, claimed,
               probes, crossings, traffic, left: int, deadline: float):
        """Dijkstra over known floor. Unknown neighbours are terminal probes."""
        mem, start = self.memory, m.position
        turn = mem.turn_no
        protected = "cap" in m.equipment
        cautious = not protected and (m.hp <= 75 or m.coins)
        old = self.targets.get(m.id)
        recent = set(self._recent.get(m.id, [])[-7:-1])
        heat = self._heat_for(m.id)
        def can_take_bag(p, item):
            # A bag left after pickup may contain only unusable equipment.
            return (p not in unsafe and p not in recent and p not in self.failed
                    and turn - item.last_seen_turn <= 10
                    and (m.coins < m.coin_capacity or room_for_cheese
                         or not {"boots", "belt", "cap", "armor"} <= m.equipment))

        stalled = self._still_turns(m.id) >= 2
        origin_dist = math.dist(start, center) if center else 0
        queue = [(0, 0, start)]
        cost = {start: 0}
        parent = {}
        unsafe = set()
        room_for_cheese = m.cheese < m.cheese_capacity
        frontier = loot = exit_route = None
        expanded = 0
        while queue:
            price, steps, p = heapq.heappop(queue)
            if price != cost[p]:
                continue
            expanded += 1
            if expanded % 32 == 0 and time.monotonic() >= deadline:
                break
            if p in mem.exits or (center and p == center):
                exit_route = (price, steps, p)
                if m.coins or left <= 1:
                    break
            item = mem.resources.get(p)
            if (item and p not in claimed and p not in reserved and steps > 0
                    and steps <= m.speed * 3 and left > 1
                    and turn - item.last_seen_turn <= 15):
                gain = origin_dist - math.dist(p, center) if center else 0
                value = 0
                if item.kind == "coins" and m.coins < m.coin_capacity:
                    value = 24 + 3 * min(item.amount, m.coin_capacity - m.coins)
                elif (item.kind == "cheese" and room_for_cheese and p not in unsafe
                      and turn - item.last_seen_turn <= 6):
                    # Pick up a reserve even with one piece already carried.
                    # Limit extra travel for healthy mice and partial refills.
                    reach = 2 * m.speed if m.hp <= 50 and not m.cheese else m.speed
                    if steps <= reach and (m.hp <= 75 or steps <= 3):
                        value = 55 if m.hp <= 50 and not m.cheese else (29 if m.hp <= 75 else 14)
                elif item.kind == "cap" and not protected:
                    value = 19
                elif item.kind == "bag" and can_take_bag(p, item):
                    # Loaded mice may make a short detour, never a long hunt.
                    if steps <= (m.speed if m.coins else 2 * m.speed):
                        value = 26 + min(12, item.amount // 5)
                elif item.kind == "boots" and "boots" not in m.equipment:
                    value = 14
                detour = steps - gain
                if value and (not m.coins or detour <= 3 or item.kind == "cheese"
                              or (item.kind == "bag" and detour <= 6)):
                    # A recently traversed corridor is fine for a refill.
                    expense = steps if item.kind in ("cheese", "bag") else price
                    score = value - expense + 0.55 * gain
                    if score > 0 and (loot is None or score > loot[0]):
                        loot = (score, p)
            if p not in mem.passable and p != start:
                if p not in reserved and p not in self.failed:
                    gain = origin_dist - math.dist(p, center) if center else 0
                    # Prefer real progress, but keep side branches eligible
                    # when the way inward is a dead end.
                    score = 4.5 * gain - price + (7 if p == old else 0)
                    if any(distance(p, q) <= 5 for q in probes):
                        score -= 18 if not m.coins else 6
                    if frontier is None or score > frontier[0]:
                        frontier = (score, p)
                continue
            if frontier and price > 180 and center not in mem.passable and not mem.exits:
                break
            for dx, dy in DIRS:
                q = p[0] + dx, p[1] + dy
                if q in cost or q in mem.suspect or planner.is_blocked(
                        q, start=start, goal=q, turn=turn):
                    continue
                # A rolling ball is temporary. Plan through the lane and
                # stop at its edge this tick instead of abandoning a corridor.
                risk = min(3, heat.get(q, 0))
                if q in crossings:
                    risk += 12
                elif steps < m.speed and q in traffic:
                    risk += 2
                if q in planner._danger:
                    if stalled and steps < m.speed:
                        continue
                    risk += 16
                if steps == 0 and q in self.failed:
                    risk += 30
                if q in recent:
                    risk += 4
                if q in mem.ball_cells:
                    risk += 1.5 if cautious else 1
                if q in mem.traps:
                    risk += 4
                if cautious and q not in mem.walked and q not in mem.spawn_cells:
                    risk += 0.65 if m.hp > 75 else 1.25
                # Costs depend only on the destination, so the first
                # popped predecessor gives its least expensive approach.
                cost[q] = price + 1 + risk
                parent[q] = p
                if p in unsafe or q in planner._danger or q in crossings or q in mem.traps:
                    unsafe.add(q)
                heapq.heappush(queue, (cost[q], steps + 1, q))

        goal = None
        allow_detour = (exit_route and loot and exit_route[1] > m.speed
                        and left > math.ceil(exit_route[1] / m.speed) + 2
                        and (mem.resources[loot[1]].kind == "bag" or
                             (mem.resources[loot[1]].kind == "cheese" and m.hp <= 75)))
        if exit_route and not allow_detour and (m.coins or left <= 1 or not loot):
            goal = exit_route[2]
        elif loot:
            goal = loot[1]
        elif frontier:
            goal = frontier[1]
            probes.append(goal)
            self.targets[m.id] = goal
        if goal is None:
            return []
        destination = goal
        path = []
        while goal != start:
            path.append(goal)
            goal = parent[goal]
        path.reverse()
        # Passing through loot does not collect it. Preserve the delivery
        # deadline and prefer coins unless we urgently need a first heal.
        if left > math.ceil(len(path) / m.speed) and not (exit_route and len(path) <= m.speed and m.coins):
            pickups = []
            for j, p in enumerate(path[:m.speed]):
                item = mem.resources.get(p)
                if not item or p in reserved or p in claimed:
                    continue
                if item.kind == "coins" and m.coins < m.coin_capacity:
                    pickups.append((1, j))
                elif (item.kind == "cheese" and room_for_cheese and p not in unsafe
                      and turn - item.last_seen_turn <= 6):
                    pickups.append((0 if m.hp <= 50 and not m.cheese else 3, j))
                elif item.kind == "bag" and can_take_bag(p, item):
                    pickups.append((2, j))
            if pickups:
                _, j = min(pickups)
                claimed.add(path[j])
                return path[:j + 1]
        if destination in mem.resources:
            claimed.add(destination)
        return self._prefix(path, m.speed, reserved) or []

    def _prepare_group(self, arena, planner, actions, reserved):
        """Adjacent mice can face an isolated foe for a joint hit next tick."""
        for enemy in arena.enemies:
            if (enemy.is_immune or any(a.get("target") == enemy.id for a in actions.values())
                    or any(e is not enemy and distance(e.position, enemy.position) <= 10
                           for e in arena.enemies)):
                continue
            group = [m for m in arena.mice if m.id in enemy.seen_by
                     and m.id not in actions and not m.coins and m.hp > 50
                     and m.dash_cooldown <= 1 and m.position not in planner._danger
                     and m.position not in self.memory.traps and m.position not in reserved
                     and distance(m.position, enemy.position) == 1
                     and arena.turn_no - self.last_setup.get(m.id, -10) >= 4]
            if len(group) < 2:
                continue
            for m in group:
                facing = sub(enemy.position, m.position)
                if facing != m.facing:
                    actions[m.id] = {"id": m.id, "facing": vec_name(facing)}
                else:
                    # Already aligned. Reserve the position for this tick.
                    self.memory.last_paths[m.id] = []
                reserved.add(m.position)
                self.last_setup[m.id] = arena.turn_no

    def plan_turn(self, arena: Arena, *, turns_left=None):
        budget = 1 if arena.next_turn_in is None else min(1, max(0, arena.next_turn_in - 0.2))
        deadline = time.monotonic() + budget
        mem = self.memory
        if arena.round_id != mem.round_id or arena.turn_no != mem.turn_no + 1:
            self.targets.clear()
            self.last_setup.clear()
            self.failed.clear()
            self._last_yield.clear()
        else:
            # A rejected probe without a wall report must not pin a mouse.
            for m in arena.mice:
                path = mem.last_paths.get(m.id)
                if path and m.position == mem.last_positions.get(m.id):
                    self.failed[path[0]] = arena.turn_no + 5
        self.failed = {p: t for p, t in self.failed.items() if t > arena.turn_no}
        self._update_visits(arena, arena.turn_no == mem.turn_no + 1)
        self._track_progress(arena)
        mem.update(arena)
        # A living teammate already standing on a square also confirms
        # passage, even on the first observation after a restart.
        mem.walked.update(m.position for m in arena.mice if m.position not in mem.traps)
        center = mem.resolve_center_goal()
        planner = Planner(mem, deadline=deadline)
        # A bag marks a death site. Apply the same rule to transit, pickups,
        # dashes and evasive moves, but let a mouse leave its current square.
        bags = set(arena.bags) | {p for p, item in mem.resources.items() if item.kind == "bag"}
        if bags:
            planner.blocked_by_start = {m.position: bags for m in arena.mice
                                        if m.hp <= self.BAG_RISK_HP}
        left = turns_left if turns_left is not None else self.round_turn_limit - arena.turn_no + 1
        # Protect valuable loads and immediate deliveries. Other mice can
        # combine dashes, including when no individual can finish the foe.
        protected = {m.id for m in arena.mice if m.coins and (
            m.coins >= 3 or left <= 4 or (center and distance(m.position, center) <= m.speed))}
        actions, reserved = self._plan_dashes(
            arena, planner, protected, hunting=True, coordinated=True)
        reserved.update(e.position for e in arena.enemies)
        traffic = set()
        crossings = set()

        def record(mid, path):
            mem.last_paths[mid] = path
            traffic.update(path)
            crossings.update(p for p in path if p in mem.ball_cells or
                             (p not in mem.walked and not self._in_safe_spawn(p)))

        mem.last_paths.clear()
        for mid, act in actions.items():
            # The final dash coordinate is the enemy, never traversed.
            record(mid, list(map(tuple, act["path"][:-1])))
        if left > 2:
            self._prepare_group(arena, planner, actions, reserved)
        claimed, probes = set(), []
        mice = sorted(arena.mice, key=lambda m: (-m.coins, -m.hp, m.id))
        scouts = [m for m in mice if self.last_setup.get(m.id) != arena.turn_no and not m.coins and (m.hp > 75 or "cap" in m.equipment)]
        for i, m in enumerate(mice):
            if m.id in actions or self.last_setup.get(m.id) == arena.turn_no:
                continue
            now = time.monotonic()
            limit = now + (deadline - now) / (len(mice) - i)
            path = self._route(m, planner, center, reserved, claimed, probes, crossings, traffic, left, limit)
            # Only a shared untested crossing needs spacing. Low HP alone
            # must never reduce movement on a visible corridor.
            path = self._split_crossing(m, path, planner, arena.turn_no, reserved, crossings)
            delivering = path and (path[-1] in mem.exits or path[-1] == center)
            refill = (path and path[-1] in mem.resources
                      and mem.resources[path[-1]].kind in ("cheese", "bag"))
            if (path and not delivering and not refill and left > 3 and "cap" not in m.equipment
                    and m.position not in planner._danger and m.position not in mem.traps
                    and m.coins and m.id not in mem.in_spawn and not self._in_safe_spawn(m.position)):
                path = self._send_scout(m, path, scouts, planner, arena.turn_no, reserved,
                                        actions, crossings)
                for scout in scouts:
                    if scout.id in actions and scout.id not in mem.last_paths:
                        record(scout.id, list(map(tuple, actions[scout.id]["path"])))
            path = self._avoid_ball(m, path, planner, arena.turn_no, reserved)
            if not path and mem.trap_reactivates_next_turn(m.position, arena.turn_no):
                path = self._safe_step(m, planner, center, arena.turn_no, reserved) or []
            # If a bag blocks the only corridor, heal before trying again.
            blocked = not path and m.position in planner.blocked_by_start
            needs_heal = m.hp <= 50 or (m.hp <= 75 and (m.cheese >= 2 or blocked))
            if (needs_heal and m.cheese and m.position not in planner._danger
                    and m.position not in mem.traps and left > 1
                    and not (path and (path[-1] == center or path[-1] in mem.exits))):
                actions[m.id] = {"id": m.id, "heal": 1}
                path = []
            elif (m.hp <= 50 and not delivering and m.position not in planner._danger
                  and m.position not in mem.traps and 20 < m.hp and left > 1
                  and (threat := self._best_threat(m, arena.enemies))
                  and threat[2].dash_cooldown == 0 and threat[0] >= m.hp
                  and "armor" not in m.equipment):
                actions[m.id] = {"id": m.id, "facing": vec_name(neg(threat[1]))}
                path = []
            elif path:
                actions[m.id] = {"id": m.id, "path": [list(p) for p in path]}
            reserved.add(path[-1] if path else m.position)
            record(m.id, path)
        return self._payload(arena, actions), actions
