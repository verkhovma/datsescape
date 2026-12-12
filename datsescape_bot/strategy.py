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
from .state import Arena, Enemy, Mouse, Vec, direction_toward, neg, parse_position, sub, vec_name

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
                 hunt: bool = False,
                 farm: bool = False,
                 round_turn_limit: int = 900,
                 home_deadline_turn: Optional[int] = None) -> None:
        self.memory = memory or MapMemory()
        self.hunt = hunt
        # Farm mode: balanced economy/movement plus EV-gated dashes,
        # limited interception of laden prey, carrier facing defence and
        # shared ball-crossing splits. Mutually exclusive with hunt in
        # practice (hunt patrol/recall paths key off ``self.hunt`` only).
        self.farm = farm
        self._quiet_turns = 0
        self.round_turn_limit = round_turn_limit
        self.home_deadline_turn = (round_turn_limit - 32 if home_deadline_turn is None
                                   else home_deadline_turn)
        self._explore_targets: dict[str, tuple[Vec, int]] = {}
        # Mouse -> (unseen destination, route length, turn chosen).
        self._frontiers: dict[str, tuple[Vec, int, int]] = {}
        self._recent: dict[str, list[Vec]] = {}
        self._escape_until: dict[str, int] = {}
        self._last_yield: dict[str, int] = {}
        # Mouse -> (cell, expiry turn): explore goals that expired without
        # being reached, or anchors of a detected position cycle. While a
        # bad goal is active it must not be re-picked as an explore target.
        self._bad_goals: dict[str, tuple[Vec, int]] = {}
        # Mouse -> expiry turn: mice that triggered a trap in moves[].
        # While the window is active and HP is low they must not probe
        # unknown cells (every lethal trap death in the recordings was a
        # first touch by an already wounded mouse). Time-expiring and
        # soft (known routes still work), so no avoidance loop forms.
        self._trap_hit_until: dict[str, int] = {}
        # Mouse -> consecutive quiet-carrier waits (see quiet_carrier):
        # capped, so a loaded mouse ducks briefly, never forever.
        self._carrier_waits: dict[str, int] = {}
        # Mouse -> sliding window of recently traversed cells (global anti-loop).
        self._visit_history: dict[str, deque[Vec]] = {}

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
            or (self.farm and mouse.coins >= 2 and mouse.hp <= 50
                and "cap" not in mouse.equipment and mouse.cheese == 0)
        )

    @staticmethod
    def _best_threat(mouse: Mouse, enemies: list[Enemy]) -> Optional[tuple[int, Vec, Enemy]]:
        if mouse.immunity_turns > 0:
            return None
        best: Optional[tuple[int, Vec, Enemy]] = None
        best_score = -1e9
        for e in enemies:
            # Cooldown 0 = can dash this turn; cooldown 1 = can dash next
            # turn. Both are threats worth facing; higher cooldowns are not.
            if e.dash_cooldown > 1:
                continue
            delta = sub(mouse.position, e.position)
            if delta == (0, 0):
                continue
            reach = e.boosted_dash_range if e.cheese else e.dash_range
            if distance(e.position, sub(mouse.position, e.facing)) > reach:
                continue
            if e.facing[0] * delta[0] + e.facing[1] * delta[1] < 0:
                continue
            incoming = e.facing
            dmg = damage_for(incoming, mouse.facing)
            # A cooldown-1 enemy cannot hit *this* turn, so its damage is 0
            # for the "will we be hit" purpose. But facing it now is free
            # and saves 30 damage next turn.
            score = dmg * 10 - (abs(delta[0]) + abs(delta[1]))
            if e.dash_cooldown == 1:
                score -= 50  # still a threat, but this turn's damage is 0
            if score > best_score:
                best_score = score
                best = (dmg, incoming, e)
        return best

    # -- combat ------------------------------------------------------------------

    def _plan_dashes(self, arena: Arena, planner: Planner,
                     returning: set[str], *, hunting: bool = False,
                     farming: bool = False, coordinated: bool = False
                     ) -> tuple[dict[str, dict], set[Vec]]:
        turn = arena.turn_no
        plans: list[tuple[float, Enemy, list[dict]]] = []
        occupied = {m.position for m in arena.mice} | {e.position for e in arena.enemies}

        for enemy in arena.enemies:
            if enemy.is_immune:
                continue
            candidates: list[dict] = []
            for mouse in arena.mice:
                if mouse.id not in enemy.seen_by:
                    continue
                if (mouse.immunity_turns > 0 and not hunting and not farming) \
                        or (mouse.hp <= 50 and mouse.cheese):
                    continue  # keep spawn protection and healing supplies;
                    # farm may still spend immunity, but only on a lethal
                    # plan or a laden target (see plan gates below)
                if (farming or mouse.coins) and self._is_fragile_guard(mouse, arena) and mouse.dash_cooldown == 0:
                    # A fragile mouse may still dash if the target cannot
                    # counter-kill it (e.g. enemy cooldown > 0 and we have
                    # immunity). Otherwise keep it out of the front line.
                    counter_kills = (
                        enemy.dash_cooldown == 0
                        and mouse.immunity_turns == 0
                        and "armor" not in mouse.equipment
                        and damage_for(enemy.facing, mouse.facing) >= mouse.hp
                    )
                    if counter_kills:
                        continue
                if mouse.dash_cooldown > 0:
                    continue  # live server field dashCooldown forbids the dash
                if mouse.id in returning or mouse.id in self.memory.in_spawn:
                    continue
                staging = sub(enemy.position, mouse.facing)
                if hunting and staging != mouse.position and staging in occupied:
                    continue  # ordinary moves happen after dashes
                reach = mouse.boosted_dash_range if mouse.cheese else mouse.dash_range
                if distance(mouse.position, staging) > reach or staging in self.memory.walls:
                    continue
                result = planner.find_path(mouse.position, staging, turn, max_expansions=450)
                if result is None:
                    continue
                if any(c in planner._danger for c in result.cells):
                    continue
                # Dash over unknown cells gets truncated by the server and
                # then the target is no longer in front of the head: the
                # dash misses, cheese is lost, cooldown starts. Only fire
                # over ground we have walked or seen.
                # A visible enemy exactly two squares straight ahead also
                # confirms the intervening square on sparse snapshots.
                straight = (result.steps == 1 and sub(staging, mouse.position) == mouse.facing)
                if not straight and not planner.dash_path_safe(result.cells):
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
                if coordinated and (any(p in self.memory.suspect for p in result.cells)
                                    or staging in planner._danger):
                    continue
                if hunting and not coordinated and mouse.immunity_turns > 1 and dmg < enemy.hp:
                    continue  # only break fresh protection for a finishing blow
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
                if farming:
                    # Strikes are simultaneous, so a frontal attacker can be
                    # killed by the target's own dash this same turn. Trading
                    # a (future earning) mouse for the 1-point kill is only
                    # worth a rich bag; our armour or spawn immunity absorbs
                    # the reply for free.
                    def _counter_kills(c: dict) -> bool:
                        atk = c["mouse"]
                        if atk.immunity_turns > 0 or "armor" in atk.equipment:
                            return False
                        if enemy.dash_cooldown > 0 or atk.id not in enemy.seen_by:
                            return False
                        return damage_for(enemy.facing, atk.facing) >= atk.hp

                    if enemy.coins < 4 and any(_counter_kills(c) for c in chosen):
                        continue
                    # Boost burns a cheese (a future 50 HP heal). Only spend
                    # it when the bag/equipment can repay it; otherwise walk
                    # into range and dash unboosted next turn.
                    if any(c["boost"] for c in chosen) and loot_value < 45:
                        continue
                if not hunting and any(c["mouse"].coins > 0 for c in chosen):
                    # A loaded mouse must not trade its cargo for a kill,
                    # and never into a crowd: the second enemy punishes the
                    # 4-turn dash cooldown with a free counter-dash.
                    def _carrier_counter_kills(c: dict) -> bool:
                        atk = c["mouse"]
                        return (atk.coins > 0 and atk.immunity_turns == 0
                                and "armor" not in atk.equipment
                                and enemy.dash_cooldown == 0
                                and atk.id in enemy.seen_by
                                and damage_for(enemy.facing, atk.facing) >= atk.hp)

                    crowded = any(
                        e is not enemy and distance(c["mouse"].position, e.position) <= 16
                        for c in chosen if c["mouse"].coins > 0
                        for e in arena.enemies)
                    if loot_value < 30 or crowded \
                            or any(_carrier_counter_kills(c) for c in chosen):
                        continue
                score = (1000 - 100 * len(chosen) - sum(c["steps"] for c in chosen)
                         if hunting else loot_value + total - sum(8 for c in chosen if c["boost"]))
                plans.append((score, enemy, chosen))
                continue

            if coordinated:
                # No solo chip attacks. A pair can pressure an isolated foe
                # when the combined hit takes at least half its remaining HP.
                group = [c for c in candidates if not c["mouse"].coins and not c["boost"]]
                damage = sum(c["damage"] for c in group)
                if group and "armor" in enemy.equipment:
                    damage -= group[0]["damage"]
                if (len(group) >= 2 and damage * 2 >= enemy.hp
                        and not any(e is not enemy and distance(e.position, enemy.position) <= 10
                                    for e in arena.enemies)):
                    plans.append((damage, enemy, group))
                continue

            if hunting:
                # Use different approach cells for simultaneous hits. Also
                # retain single-hit alternatives if another group gets priority.
                group = [c for c in candidates if not c["boost"] or c["damage"] >= 30]
                if len(group) > 1:
                    plans.append((300 + sum(c["damage"] for c in group) - enemy.hp, enemy, group))
                for c in group:
                    score = (2*c["damage"] + 100 - enemy.hp - c["steps"]
                             - 12*c["boost"] - 30*("armor" in enemy.equipment))
                    plans.append((score, enemy, [c]))
                continue

            # Non-lethal dash: only worthwhile against a laden, already hurt
            # target (setup for a later kill / bag theft).
            best = candidates[0]
            if not hunting and best["mouse"].coins > 0:
                continue  # loaded mice do not start fights for chip damage
            if best["damage"] < 30:
                continue
            if enemy.coins < 3 and not (best["damage"] == 50 and enemy.hp <= 60) \
                    and not (farming and enemy.coins >= 2 and enemy.hp <= 50):
                continue
            if enemy.hp > 70 and enemy.coins < 4:
                continue
            if best["boost"] and enemy.coins < 4 \
                    and not (farming and enemy.coins >= 3):
                continue
            if farming:
                atk = best["mouse"]
                # Do not spend spawn immunity on a chip hit against a poor
                # target: immunity is a free attack window only when the
                # bag (or the kill, handled above) pays for it.
                if atk.immunity_turns > 0 and enemy.coins < 3:
                    continue
                # Same simultaneous-trade check as for lethal plans.
                if enemy.coins < 4 and atk.immunity_turns == 0 \
                        and "armor" not in atk.equipment \
                        and enemy.dash_cooldown == 0 and atk.id in enemy.seen_by \
                        and damage_for(enemy.facing, atk.facing) >= atk.hp:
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
            return 110 if mouse.hp <= 50 and not mouse.cheese else 24
        if kind in EQUIPMENT_VALUE:
            if kind in mouse.equipment:
                return None
            if kind == "cap" and (mouse.hp <= 75 or mouse.coins):
                return 95
            if kind == "boots" and self.farm:
                return 95
            return EQUIPMENT_VALUE[kind]
        if kind == "bag":
            if mouse.coins >= mouse.coin_capacity and EQUIPMENT_VALUE.keys() <= mouse.equipment:
                return None
            # amount == 1 means "contents unknown"; >1 encodes known value
            return amount if amount > 1 else BAG_VALUE
        return None

    def _in_safe_spawn(self, cell: Vec) -> bool:
        origin = self.memory.spawn_origin
        return origin is not None and distance(cell, origin) <= 14

    def _still_turns(self, mouse_id: str) -> int:
        trail = self._recent.get(mouse_id, [])
        if len(trail) < 2:
            return 0
        cur = trail[-1]
        count = 0
        for p in reversed(trail[:-1]):
            if p == cur:
                count += 1
            else:
                break
        return count

    def _has_available_heal(self, mouse: Mouse) -> bool:
        if mouse.cheese > 0:
            return True
        for pos, info in self.memory.resources.items():
            if info.kind == "cheese" and distance(pos, mouse.position) <= 16:
                return True
        return False

    def _is_fragile_guard(self, mouse: Mouse, arena: Arena,
                          lead_id: Optional[str] = None) -> bool:
        """True only when a wounded mouse actually has something to preserve
        (coins or nearby cheese to heal with). Otherwise it must keep exploring.
        """
        if mouse.hp > 50 or "cap" in mouse.equipment:
            return False
        if mouse.coins > 0:
            return True
        if self._has_available_heal(mouse):
            return True
        return False

    def _select_vanguards(self, arena: Arena, center: Optional[Vec]) -> tuple[Optional[Mouse], set[str]]:
        """Pick 1-2 point scouts in farm mode so the squad shares one walked trail."""
        if not arena.mice:
            return None, set()
        healthy_empty = [
            m for m in arena.mice
            if not m.coins and (m.hp > 50 or "cap" in m.equipment)
            and m.id not in self._trap_hit_until
        ]
        pool = healthy_empty or [
            m for m in arena.mice if (m.hp > 50 or "cap" in m.equipment)
            and m.id not in self._trap_hit_until
        ] or [m for m in arena.mice if m.id not in self._trap_hit_until] or list(arena.mice)
        pool.sort(key=lambda m: (
            "cap" not in m.equipment,
            m.coins > 0,
            -m.hp,
            math.dist(m.position, center) if center is not None else 0.0,
            m.id,
        ))
        lead = pool[0]
        vanguards = {lead.id}
        if len(healthy_empty) >= 3 and len(pool) >= 2:
            vanguards.add(pool[1].id)
        return lead, vanguards

    def _follow_walked(self, mouse: Mouse, target: Vec, planner: Planner,
                       turn: int, reserved: set[Vec]) -> Optional[list[Vec]]:
        """Move strictly along proven walked (or spawn-safe) cells toward target."""
        start = mouse.position
        queue = deque([start])
        previous: dict[Vec, Vec] = {}
        best: Optional[tuple[float, Vec]] = None
        exp = 0
        while queue and exp < 2500 and not planner.out_of_time():
            cur = queue.popleft()
            exp += 1
            for dx, dy in DIRS:
                p = (cur[0] + dx, cur[1] + dy)
                if p in previous or p == start:
                    continue
                if p not in self.memory.walked and not self._in_safe_spawn(p):
                    continue
                if planner.is_blocked(p, start=start, goal=target, turn=turn):
                    continue
                if p in planner._danger and "cap" not in mouse.equipment:
                    continue
                previous[p] = cur
                queue.append(p)
                if p in reserved:
                    continue
                d_goal = distance(p, target) + planner.active_heat.get(p, 0.0)
                if best is None or d_goal < best[0]:
                    best = (d_goal, p)
                    if p == target:
                        queue.clear()
                        break
        if best is None:
            return None
        path: list[Vec] = []
        cell = best[1]
        while cell != start:
            path.append(cell)
            cell = previous[cell]
        path.reverse()
        return self._prefix(path, mouse.speed, reserved)

    def _best_loot(self, mouse: Mouse, planner: Planner, center: Optional[Vec],
                   turn: int, reserved_endpoints: set[Vec],
                   reserved_targets: set[Vec], turns_left: int,
                   home_distances: dict[Vec, Optional[int]], *,
                   supplies_only: bool = False,
                   squad_size: int = 1,
                   fragile_guard: bool = False,
                   reserve_only: bool = False) -> Optional[tuple[Vec, list[Vec]]]:
        fragile_no_cap = fragile_guard or (
            self.farm and squad_size >= 2 and mouse.hp <= 50
            and "cap" not in mouse.equipment
        )
        rough: list[tuple[float, Vec, int]] = []
        for pos, info in self.memory.resources.items():
            if supplies_only and info.kind not in ("cheese", "cap"):
                continue
            if fragile_no_cap and info.kind not in ("cheese", "cap") \
                    and pos not in self.memory.walked:
                continue
            if fragile_guard and pos not in self.memory.walked and not self._in_safe_spawn(pos):
                continue
            if reserve_only and pos not in self.memory.walked \
                    and info.kind not in ("cheese", "cap", "boots", "belt") \
                    and distance(pos, mouse.position) > 4:
                continue
            if pos in self.memory.walls or pos in reserved_targets:
                continue
            if pos not in self.memory.passable and planner.is_dead_end_unknown(pos):
                continue
            if mouse.coins >= 4 and info.kind in ("coins", "bag") and distance(pos, mouse.position) > 3:
                continue
            if turns_left <= 4 and center is not None and info.kind not in ("coins", "bag"):
                continue  # equipment and cheese disappear on evacuation
            if info.kind == "bag" and (pos == mouse.position or pos in self._recent.get(mouse.id, ())):
                continue  # this mouse already picked up what it could carry
            if info.kind == "bag" and turn - info.last_seen_turn > 15:
                continue
            value = self._loot_value(mouse, info.kind, info.amount)
            if value is None:
                continue
            # Upper bound on the final score, even with a perfect route.
            d = distance(pos, mouse.position)
            if info.kind in ("cheese", "cap") and (d > 15 or turn - info.last_seen_turn > 6):
                continue
            if info.kind == "bag" and info.amount == 1 and d > 12:
                continue
            if self.farm and center is not None and info.kind not in ("cheese", "cap", "boots"):
                if mouse.coins >= 2 and distance(pos, center) > distance(mouse.position, center) + mouse.speed:
                    continue  # carriers push inward; do not backtrack for far loot
                if not self.memory.exits and distance(mouse.position, center) > 250 \
                        and distance(pos, center) > distance(mouse.position, center) + mouse.speed:
                    continue  # do not lure fresh squads outward toward the spawn ring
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
            if fragile_guard and any(
                    c not in self.memory.walked and not self._in_safe_spawn(c)
                    for c in result.cells):
                continue
            if supplies_only and result.steps > mouse.speed * 2:
                continue
            if mouse.coins > 0 and self.memory.resources[pos].kind in ("coins", "bag") \
                    and result.steps > mouse.speed * 2:
                continue  # loaded mouse: nearby top-ups only, no far trips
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
                if supplies_only and remaining * speed < home_steps + 2 * speed:
                    continue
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

    def _send_scout(self, carrier: Mouse, route: list[Vec], scouts: list[Mouse],
                    planner: Planner, turn: int, reserved: set[Vec],
                    actions: dict[str, dict], crossings: Optional[set[Vec]] = None) -> list[Vec]:
        """Let a nearby empty scout traverse an untested stretch one tick ahead."""
        first = next((i for i, p in enumerate(route) if p not in self.memory.walked), None)
        if first is None or turn - self._last_yield.get(carrier.id, -10) < 2:
            return route
        # Never count a promised move as evidence of safe passage. Next tick's
        # moves[] tells us how much the scout actually traversed.
        for scout in sorted(scouts, key=lambda s: ("cap" not in s.equipment,
                                                    distance(s.position, route[first]))):
            if (scout.id in actions or scout.id in self.memory.in_spawn
                    or distance(scout.position, route[first]) >= scout.speed
                    or planner.out_of_time()):
                continue
            approach = planner.find_path(scout.position, route[first], turn, max_expansions=80)
            if approach is None or any(c not in self.memory.passable for c in approach.cells[:-1]):
                continue
            path = (approach.cells + route[first+1:])[:scout.speed]
            # The suffix was planned for the carrier, not the scout.
            if any(c in planner.blocked_by_start.get(scout.position, ()) for c in path):
                continue
            if (not path or len(set(path)) != len(path) or scout.position in path
                    or any(c in planner._danger or c in self.memory.suspect for c in path)):
                continue
            path = self._prefix(path, scout.speed, reserved | {carrier.position})
            if not path or route[first] not in path or (crossings and crossings.intersection(path)):
                continue
            actions[scout.id] = {"id": scout.id, "path": [list(c) for c in path]}
            reserved.add(path[-1])
            self._last_yield[carrier.id] = turn
            return self._prefix(route, first, reserved) or []
        return route

    def _advance(self, mouse: Mouse, planner: Planner, goal: Vec, turn: int,
                 reserved: set[Vec], assignments: list[Vec], *,
                 fragile_guard: bool = False,
                 require_gain: bool = False) -> Optional[list[Vec]]:
        """Choose a reachable frontier, walking through observed corridors.

        A long direct A* through fog often aims straight through a maze wall.
        Search known corridors first and probe only the final unknown cell.
        """
        start = mouse.position
        if fragile_guard:
            return self._follow_walked(mouse, goal, planner, turn, reserved)
        pending = self._frontiers.pop(mouse.id, None)
        previous: dict[Vec, Vec] = {}
        risk = {start: 0.0}
        hazardous: set[Vec] = set()
        # Prefer a different first move after a cycle, but allow backtracking
        # through a dead end if that is the only way out. Recent cells are
        # penalised on every advance (harder while escaping a detected
        # cycle), so corridors the mouse just walked stop winning ties.
        trail = self._recent.get(mouse.id, [])
        escaping = mouse.id in self._escape_until
        recent = set(trail[:-1]) if len(trail) > 1 else set()
        retracing: set[Vec] = set()
        cautious = start in planner.cautious_starts
        fragile = start in planner.fragile_starts
        depth_limit = 95 if self.farm else 50
        visited_limit = 7500 if self.farm else 3500
        queue = deque([(start, 0)])
        visited = {start}
        best = None
        initial = math.dist(start, goal)
        while queue and len(visited) < visited_limit:
            cur, depth = queue.popleft()
            if planner.out_of_time():
                break
            if depth >= depth_limit:
                continue
            for dx, dy in DIRS:
                p = (cur[0]+dx, cur[1]+dy)
                if p in visited or planner.is_blocked(p, start=start, goal=goal, turn=turn):
                    continue
                if p in planner._danger and "cap" not in mouse.equipment:
                    continue
                visited.add(p)
                previous[p] = cur
                # Count hazards even just beyond this turn's movement range.
                # Keep transit heat small inside 1-wide corridors so repeated
                # traffic through a bottleneck never walls off fresh inward frontiers.
                risk[p] = (risk[cur] + planner.risk_cost(p, cautious, fragile)
                           + 0.15 * planner.active_heat.get(p, 0.0))
                if cur in hazardous or p in self.memory.suspect or p in self.memory.ball_cells:
                    hazardous.add(p)
                if cur in retracing or p in recent:
                    retracing.add(p)
                if p in self.memory.passable and p != goal:
                    queue.append((p, depth+1))
                    continue
                if p in reserved:
                    continue
                if p != goal and planner.is_dead_end_unknown(p):
                    continue  # пропускаем тупики и заблокированные области
                bad = self._bad_goals.get(mouse.id)
                if bad and turn < bad[1] and distance(p, bad[0]) <= 3 and p != goal:
                    continue           
                # Re-scoring only the next few steps favours the safe corridor
                # behind us at BOTH ends. Keep making measurable progress toward
                # the same frontier, still checking obstacles and danger each tick.
                if (pending and p == pending[0] and turn == pending[2] + 1
                        and depth + 1 < pending[1] and p not in hazardous and p != goal):
                    if not (require_gain and math.dist(p, goal) >= initial):
                        best = math.inf, p
                        queue.clear()
                        break
                gain = initial - math.dist(p, goal)
                if require_gain and gain <= 0 and p != goal:
                    continue
                overlap = sum(max(0, 12-distance(p, other)) for other in assignments)
                decay = 0.20 if self.farm else 0.42
                centre_bonus = 0.0
                c = self.memory.resolve_center_goal()
                if c is not None:
                    cur_c_dist = math.dist(start, c)
                    nb_c_dist = math.dist(p, c)
                    center_progress = cur_c_dist - nb_c_dist
                    # Сильный приоритет клеткам ближе к центру арены
                    centre_bonus = center_progress * 2.2 - nb_c_dist * 0.08
                    if nb_c_dist < 45:
                        centre_bonus += (45.0 - nb_c_dist) * 0.75
                commit_bonus = 0.0
                if pending and turn - pending[2] <= 3:
                    prev_target = pending[0]
                    if p == prev_target:
                        commit_bonus = 10.0
                    elif distance(p, prev_target) <= 4:
                        commit_bonus = 5.0
                score = (2.2*gain - decay*(depth+1) - 1.5*overlap
                         - risk[p] - 0.85 * planner.active_heat.get(p, 0.0)
                         + centre_bonus + commit_bonus)
                if self.farm and gain <= 0:
                    score -= 18.0
                if p == goal:
                    score += 100
                if p in self.memory.ball_cells:
                    score -= 15
                if p in retracing:
                    score -= 40 if escaping else 25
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
            if len(prefix) < len(path):
                self._frontiers[mouse.id] = target, len(path), turn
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

    def _patrol(self, mouse: Mouse, arena: Arena, planner: Planner, center: Vec,
                reserved: set[Vec]) -> Optional[list[Vec]]:
        """Move the squad clockwise together. Look ahead around corridor bends."""
        start = mouse.position
        radius = 0.20 * (min(arena.size) / 2)
        r = max(1.0, math.dist(start, center))
        tangent = (-(start[1]-center[1])/r, (start[0]-center[0])/r)
        nearby = [e for e in arena.enemies if e.immunity_turns <= 1
                  and distance(start, e.position) <= 16]
        focus = min(nearby, key=lambda e: (e.hp + 4*distance(start, e.position)
                    + 40*("armor" in e.equipment), e.position), default=None)
        # The most important property of the last step is where it points
        # our next dash. Do not chase through walls or end on an ally.
        occupied = reserved | {m.position for m in arena.mice}
        trail = self._recent.get(mouse.id, [])
        pending = self._frontiers.pop(mouse.id, None)
        queue = deque([(start, [], 0.0)])
        seen = {start}
        best = None
        while queue and len(seen) < 2400 and not planner.out_of_time():
            cur, path, risk = queue.popleft()
            for dx, dy in DIRS:
                p = cur[0]+dx, cur[1]+dy
                if p in seen or planner.is_blocked(p, start=start, goal=p, turn=arena.turn_no):
                    continue
                seen.add(p)
                if p in planner._danger or p in self.memory.suspect:
                    continue
                cells = path + [p]
                penalty = (risk + planner.risk_cost(p, False)
                           + planner.active_heat.get(p, 0.0))
                known = p in self.memory.passable
                along = (p[0]-start[0])*tangent[0] + (p[1]-start[1])*tangent[1]
                radial = abs(math.dist(p, center) - radius)
                # A local maximum in a cul-de-sac is not a destination. Search
                # past bends until the outer corridor or the edge of vision.
                gate = radial <= 3 and (along >= 16 or r < radius-12)
                continuing = (pending and p == pending[0] and len(cells) < pending[1]
                              and pending[2] + 1 == arena.turn_no)
                if known and len(cells) < (mouse.speed if focus else 56) and not gate:
                    queue.append((p, cells, penalty))
                item = self.memory.resources.get(p)
                if not focus and known and not gate and not continuing and not (
                        len(cells) <= mouse.speed and item and item.last_seen_turn == arena.turn_no
                        and p not in trail and item.kind in ("boots", "armor", "cap", "cheese")):
                    continue
                prefix = self._prefix(cells, mouse.speed, occupied)
                if not prefix:
                    continue
                end = prefix[-1]
                to_centre = math.dist(start, center) - math.dist(end, center)
                score = (1.5*min(along, 18) - 1.9*radial - .48*len(cells)
                         - penalty + 0.8*to_centre)
                if not focus:
                    if continuing and not penalty:
                        score += 60
                    if gate and known:
                        score += 25
                if end in trail[-8:]:
                    score -= 20
                if not known:
                    score -= 2
                if focus:
                    dist = distance(end, focus.position)
                    score += 2.4 * (distance(start, focus.position) - dist)
                    facing = sub(end, prefix[-2] if len(prefix) > 1 else start)
                    delta = sub(focus.position, end)
                    if facing[0]*delta[0] + facing[1]*delta[1] > 0 and dist <= mouse.dash_range:
                        score += 5 + damage_for(facing, focus.facing)/8
                item = self.memory.resources.get(end)
                if item and item.last_seen_turn == arena.turn_no and end not in trail:
                    if item.kind == "cheese" and mouse.cheese < mouse.cheese_capacity:
                        score += 18 if mouse.hp <= 50 else 7
                    if item.kind in ("boots", "armor", "cap") and item.kind not in mouse.equipment:
                        score += 12
                    if item.kind == "bag":
                        score += 5
                if best is None or score > best[0]:
                    best = score, prefix, p, len(cells)
        if best is None:
            return None
        _, prefix, destination, length = best
        if not focus and length > len(prefix):
            self._frontiers[mouse.id] = destination, length, arena.turn_no
        return prefix

    def _intercept(self, mouse: Mouse, arena: Arena, planner: Planner,
                   reserved: set[Vec]) -> Optional[list[Vec]]:
        """Farm mode: move to a back/side staging cell of a laden or hurt
        enemy that is reachable within two turns.

        This is deliberately not hunt's outer-ring patrol and not a chase:
        a healthy empty enemy is ignored (a kill is 1 point, a delivered
        coin is 15), carriers never intercept, and a mouse whose dash is
        still cooling down does not spend two turns positioning for a
        strike it cannot make.  Arriving along the approach direction
        leaves the mouse facing the enemy, so next turn's dash lands from
        behind/side (50/30) instead of into its face (20).
        """
        if mouse.coins or mouse.dash_cooldown > 1 or mouse.immunity_turns > 0:
            return None
        if mouse.hp <= 60 and "cap" not in mouse.equipment \
                and "armor" not in mouse.equipment:
            return None
        center = self.memory.center_estimate
        far_outward = (center is not None and not self.memory.exits
                       and distance(mouse.position, center) > 250)
        occupied = reserved | {m.position for m in arena.mice}
        prey: list[Enemy] = []
        for e in arena.enemies:
            if e.is_immune:
                continue
            if distance(mouse.position, e.position) > 32:
                continue
            if far_outward and distance(e.position, center) > distance(mouse.position, center) + 12:
                continue
            rich = e.coins >= 4 or (e.coins == 3 and e.hp <= 80) \
                or (e.coins == 2 and e.hp <= 70) or e.hp <= 40
            if rich:
                prey.append(e)
        prey.sort(key=lambda e: distance(mouse.position, e.position))
        best: Optional[tuple[float, list[Vec]]] = None
        for enemy in prey[:2]:
            prey_value = enemy.coins * 15 - enemy.hp * 0.3
            for direction in DIRS:
                dmg = damage_for(direction, enemy.facing)
                if dmg < 30 and not (dmg == 20 and enemy.hp <= 20):
                    continue
                for k in range(1, mouse.dash_range + 1):
                    staging = (enemy.position[0] - direction[0] * k,
                               enemy.position[1] - direction[1] * k)
                    if staging == mouse.position or staging in occupied \
                            or staging in self.memory.walls:
                        continue
                    if staging in planner._danger and "cap" not in mouse.equipment:
                        continue
                    result = planner.find_path(mouse.position, staging,
                                               arena.turn_no, max_expansions=450)
                    if result is None or result.steps == 0 \
                            or result.steps > mouse.speed * 2:
                        continue
                    prefix = self._prefix(result.cells, mouse.speed, reserved)
                    if not prefix:
                        continue
                    score = prey_value + dmg * 2 - result.steps * 2.5
                    if len(prefix) == len(result.cells):
                        end_facing = sub(prefix[-1],
                                         prefix[-2] if len(prefix) > 1 else mouse.position)
                        score += 25 if end_facing == direction else -10
                    if best is None or score > best[0]:
                        best = score, prefix
                    break  # nearest reachable staging along this direction
            if planner.out_of_time():
                break
        return best[1] if best else None

    def _split_crossing(self, mouse: Mouse, path: list[Vec], planner: Planner, turn: int,
                        reserved: set[Vec], crossings: set[Vec]) -> list[Vec]:
        """Avoid sending a second mouse through the same risky cell this tick."""
        conflict = next((i for i, p in enumerate(path) if p in crossings), None)
        if conflict is None:
            return path
        # Look for a parallel lane, allowing a small detour. Otherwise stop
        # before the crossing and use next turn's fresh ball observations.
        start = mouse.position
        queue = deque([(start, [])])
        seen = {start}
        while queue and not planner.out_of_time():
            cur, cells = queue.popleft()
            for dx, dy in DIRS:
                p = cur[0]+dx, cur[1]+dy
                if (p in seen or p in crossings or p in planner._danger
                        or p in self.memory.suspect or p not in self.memory.passable
                        or planner.is_blocked(p, start=start, goal=p, turn=turn)):
                    continue
                seen.add(p)
                alternate = cells + [p]
                if p == path[-1]:
                    return self._prefix(alternate, mouse.speed, reserved) or []
                if len(alternate) < len(path) + 2:
                    queue.append((p, alternate))
        return self._prefix(path[:conflict], conflict, reserved) or []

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
                if self.farm:
                    offset = sign * min(0.08, 0.04 * k)
                else:
                    offset = sign * min(1.2, 0.18 + 0.22 * k)
            cur_dist = math.dist(mouse.position, center)
            if self.farm and mouse.id in self._escape_until and cur_dist > 35:
                # Sweep tangentially along a blocking ring wall instead of ramming it.
                sweep_sign = 1.0 if idx % 2 == 0 else -1.0
                theta = theta0 + sweep_sign * 0.45
                dist = max(0.0, cur_dist - 8)
                return (round(cx + math.cos(theta) * dist),
                        round(cy + math.sin(theta) * dist))
            theta = theta0 + offset
            if self.farm:
                # Pull strongly toward the middle: every recorded ball death
                # was on the outer band, and the exit is central.
                dist = 0.0 if cur_dist <= 30 else min(0.10 * radius, 0.35 * cur_dist)
            else:
                dist = 0.0 if cur_dist <= 25 else min(0.12 * radius, 0.55 * cur_dist)
            return (round(cx + math.cos(theta) * dist),
                    round(cy + math.sin(theta) * dist))
        return (mouse.position[0] + sector[0] * 18,
                mouse.position[1] + sector[1] * 18)

    def _frontier_explore(self, mouse: Mouse, arena: Arena, planner: Planner,
                          sector: Vec, goal: Vec,
                          reserved_endpoints: set[Vec], *,
                          fragile_guard: bool = False) -> Optional[list[Vec]]:
        """Step into an unknown cell adjacent to known passable territory,
        strongly prioritizing progress toward the arena center and skipping
        wall-surrounded dead-end pockets.
        """
        start = mouse.position
        if start not in self.memory.passable or planner.out_of_time():
            return None
        if fragile_guard:
            return None
        turn = arena.turn_no
        centre = self.memory.resolve_center_goal()
        cur_center_dist = distance(start, centre) if centre is not None else 0
        pending = self._frontiers.get(mouse.id)
        visited: set[Vec] = {start}
        queue: deque[tuple[Vec, int]] = deque([(start, 0)])
        candidates: dict[Vec, float] = {}
        expansions = 0
        bad = self._bad_goals.get(mouse.id)
        while queue and expansions < 4500:
            if expansions % 128 == 0 and planner.out_of_time():
                return None
            cell, dist = queue.popleft()
            expansions += 1
            for dx, dy in DIRS:
                nb = (cell[0] + dx, cell[1] + dy)
                if nb in self.memory.walls or not self.memory.in_bounds(nb):
                    continue
                if nb in self.memory.passable:
                    if dist < 45 and nb not in visited:
                        visited.add(nb)
                        queue.append((nb, dist + 1))
                elif nb not in self.memory.spawn_cells and nb not in reserved_endpoints:
                    if bad and turn < bad[1] and distance(nb, bad[0]) <= 3:
                        continue
                    if planner.is_dead_end_unknown(nb):
                        continue  # пропускаем одиночные, групповые тупики и замурованные области

                    delta = sub(nb, start)
                    align = sector[0] * delta[0] + sector[1] * delta[1]

                    open_n = 0
                    known_n = 0
                    unknown_open_n = 0
                    wall_n = 0
                    for ddx, ddy in DIRS:
                        q = (nb[0] + ddx, nb[1] + ddy)
                        if q in self.memory.walls or q in self.memory.spawn_cells or not self.memory.in_bounds(q):
                            wall_n += 1
                            continue
                        open_n += 1
                        if q in self.memory.passable:
                            known_n += 1
                        elif not planner.is_dead_end_unknown(q):
                            unknown_open_n += 1

                    # Если нет перспективного продолжения в открытую неизвестную зону,
                    # или клетка прижата к стене и имеет всего 1 выход в туман — пропускаем.
                    if unknown_open_n == 0 or (wall_n >= 1 and unknown_open_n <= 1 and known_n >= 1):
                        continue

                    pocket_pen = 0.0
                    if known_n == 0:
                        pocket_pen += 6.0
                    elif open_n <= 2 and known_n == 1:
                        pocket_pen += 7.0
                    elif open_n - known_n >= 3 and known_n <= 1:
                        pocket_pen += 3.5

                    goal_dist = abs(nb[0] - goal[0]) + abs(nb[1] - goal[1])

                    # Глобальный прогресс к центру арены + абсолютная близость к центру
                    centre_bonus = 0.0
                    if centre is not None:
                        nb_center_dist = distance(nb, centre)
                        center_progress = cur_center_dist - nb_center_dist
                        centre_bonus = center_progress * 2.4 - nb_center_dist * 0.12
                        if nb_center_dist < 45:
                            centre_bonus += (45.0 - nb_center_dist) * 0.85

                    commit_bonus = 0.0
                    if pending is not None:
                        prev_target, _prev_len, prev_turn = pending
                        if turn - prev_turn <= 3:
                            if distance(nb, prev_target) <= 4:
                                commit_bonus = 8.0
                            elif ((nb[0] - start[0]) * (prev_target[0] - start[0])
                                  + (nb[1] - start[1]) * (prev_target[1] - start[1]) > 0):
                                commit_bonus = 3.5

                    score = (-goal_dist * 0.35 + align * 0.15
                             - (dist + 1) * 0.30
                             + min(known_n, 3) * 1.1 - pocket_pen
                             + centre_bonus + commit_bonus
                             - planner.active_heat.get(nb, 0.0))
                    if score > candidates.get(nb, -1e18):
                        candidates[nb] = score

        bad = self._bad_goals.get(mouse.id)
        trail = self._recent.get(mouse.id, [])
        fallback: Optional[tuple[Vec, list[Vec]]] = None
        for _score, target in sorted(((s, c) for c, s in candidates.items()),
                                     reverse=True)[:8]:
            if bad and turn < bad[1] and distance(target, bad[0]) <= 3:
                continue
            if planner.is_dead_end_unknown(target):
                continue
            if target in reserved_endpoints:
                continue
            result = planner.find_path(mouse.position, target, turn)
            if result is not None and result.steps > 0:
                prefix = self._prefix(result.cells, mouse.speed, reserved_endpoints)
                if prefix:
                    if len(trail) >= 2 and prefix[0] == trail[-2] and fallback is None:
                        fallback = (target, prefix)
                        continue
                    self._explore_targets[mouse.id] = (target, turn)
                    self._frontiers[mouse.id] = (target, result.steps, turn)
                    return prefix
        if fallback is not None:
            self._explore_targets[mouse.id] = (fallback[0], turn)
            self._frontiers[mouse.id] = (fallback[0], len(fallback[1]), turn)
            return fallback[1]
        return None

    def _explore(self, mouse: Mouse, arena: Arena, planner: Planner,
                 reserved_endpoints: set[Vec], *,
                 fragile_guard: bool = False,
                 fallback_target: Optional[Vec] = None) -> Optional[list[Vec]]:
        turn = arena.turn_no
        ids = sorted(m.id for m in arena.mice)
        sector = SECTORS[ids.index(mouse.id) % len(SECTORS)] if mouse.id in ids else (0, -1)

        goal = fallback_target or self._explore_goal(mouse, arena)
        if self.memory.size:
            sector = direction_toward(sub(goal, mouse.position))
        if fragile_guard:
            if mouse.hp <= 50 and mouse.cheese == 0:
                cheese_positions = [
                    pos for pos, info in self.memory.resources.items()
                    if info.kind == "cheese" and pos in self.memory.walked
                ]
                if cheese_positions:
                    cheese_positions.sort(key=lambda p: distance(p, mouse.position))
                    for pos in cheese_positions[:2]:
                        route = self._follow_walked(mouse, pos, planner, turn,
                                                    reserved_endpoints)
                        if route:
                            return route
            walk_route = self._follow_walked(mouse, goal, planner, turn, reserved_endpoints)
            if walk_route:
                return walk_route
        frontier = self._frontier_explore(mouse, arena, planner, sector, goal,
                                          reserved_endpoints,
                                          fragile_guard=fragile_guard)
        if frontier:
            return frontier

        target: Optional[Vec] = None
        stored = self._explore_targets.get(mouse.id)
        if stored and turn - stored[1] >= 12 \
                and distance(mouse.position, stored[0]) > 3:
            # The persistent target expired unreached: it is probably
            # behind a wall the planner assumes passable. Blacklist it so
            # the recomputed goal does not pull the mouse straight back.
            self._bad_goals[mouse.id] = (stored[0], turn + 40)
            stored = None
        if stored and turn - stored[1] < 12 and stored[0] != mouse.position \
                and stored[0] not in self.memory.walls:
            bad = self._bad_goals.get(mouse.id)
            if not (bad and turn < bad[1] and distance(stored[0], bad[0]) <= 3):
                target = stored[0]
        if target is None:
            target = goal
            bad = self._bad_goals.get(mouse.id)
            if bad and turn < bad[1] and distance(target, bad[0]) <= 3:
                target = (mouse.position[0] - sector[1] * 18,
                          mouse.position[1] + sector[0] * 18)
            self._explore_targets[mouse.id] = (target, turn)

        result = planner.find_path(mouse.position, target, turn)
        if result is not None and result.steps > 0:
            prefix = self._prefix(result.cells, mouse.speed, reserved_endpoints)
            if prefix:
                if fragile_guard:
                    # Keep contiguous walked (or safe-spawn) prefix only.
                    trimmed: list[Vec] = []
                    for c in prefix:
                        if c not in self.memory.walked and not self._in_safe_spawn(c):
                            break
                        trimmed.append(c)
                    if trimmed:
                        return trimmed
                else:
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
            candidates.append((unknown * 4 + align - d * 0.5
                               - planner.active_heat.get(cell, 0.0), cell))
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
                   turn: int, reserved_endpoints: set[Vec], *,
                   fragile_guard: bool = False) -> Optional[list[Vec]]:
        order = [mouse.facing, (mouse.facing[1], -mouse.facing[0]),
                 (-mouse.facing[1], mouse.facing[0]), neg(mouse.facing)]
        order.sort(key=lambda d: (
            0 if ((mouse.position[0] + d[0], mouse.position[1] + d[1]) in self.memory.walked
                  or self._in_safe_spawn((mouse.position[0] + d[0], mouse.position[1] + d[1])))
            else 1,
            planner.active_heat.get((mouse.position[0] + d[0], mouse.position[1] + d[1]), 0.0),
            distance((mouse.position[0] + d[0], mouse.position[1] + d[1]), center)
            if center is not None else 0,
        ))
        for d in order:
            cell = (mouse.position[0] + d[0], mouse.position[1] + d[1])
            if fragile_guard and cell not in self.memory.walked and not self._in_safe_spawn(cell):
                continue
            if planner.is_blocked(cell, start=mouse.position, goal=cell, turn=turn):
                continue
            if cell in reserved_endpoints:
                continue
            if cell in planner._danger:
                continue
            return [cell]
        return None

    def _avoid_ball(self, mouse: Mouse, prefix: list[Vec], planner: Planner,
                    turn: int, reserved: set[Vec]) -> list[Vec]:
        """Stop before a crossing, or sidestep when already under threat."""
        start = mouse.position
        lane = planner.escape_lanes.get(start)
        left_lane = False
        for i, cell in enumerate(prefix):
            on_lane = lane and (cell[0] - start[0])*lane[1] == (cell[1] - start[1])*lane[0]
            if cell in planner._danger or (left_lane and on_lane):
                prefix = self._prefix(prefix[:i], i, reserved) or []
                break
            if lane and not on_lane:
                left_lane = True
        if not prefix and (lane or start in planner._danger):
            candidates: list[tuple[tuple[int, int], Vec]] = []
            for dx, dy in ((lane[1], -lane[0]), (-lane[1], lane[0])) if lane else DIRS:
                p = (start[0]+dx, start[1]+dy)
                if (p in self.memory.passable and p not in reserved and p not in planner._danger
                        and (p in self.memory.walked or p not in self.memory.suspect)
                        and not planner.is_blocked(p, start=start, goal=p, turn=turn)):
                    candidates.append(((0 if p in self.memory.walked else 1,
                                        0 if lane else 1), p))
            if candidates:
                candidates.sort()
                return [candidates[0][1]]
        return prefix

    # -- main entry -------------------------------------------------------------------

    def _track_progress(self, arena: Arena) -> None:
        """Detect short cycles and repeated wall bumps from observed positions."""
        turn = arena.turn_no
        if arena.round_id != self.memory.round_id or turn != self.memory.turn_no + 1:
            if arena.round_id == self.memory.round_id and turn == self.memory.turn_no:
                return
            self._recent.clear()
            self._escape_until.clear()
        self._recent = {m.id: self._recent.get(m.id, [])[-19:] + [m.position]
                        for m in arena.mice}
        self._escape_until = {mid: end for mid, end in self._escape_until.items()
                              if mid in self._recent and end >= turn}

        # Реакция на удар в стену: сбрасываем текущую цель и запрещаем
        # соседние с местом удара клетки на 18 ходов, чтобы избежать "облизывания" стены.
        for mv in arena.moves:
            reason = str(mv.get("reason", "")).lower()
            if "wall" in reason:
                mid = str(mv.get("mouseId") or mv.get("id") or "")
                if mid in self._recent:
                    pos = self._recent[mid][-1]
                    self._explore_targets.pop(mid, None)
                    self._frontiers.pop(mid, None)
                    self._bad_goals[mid] = (pos, turn + 18)

        for mid, trail in self._recent.items():
            if len(trail) < 4 or trail[-1] == trail[-2]:
                continue  # healing, waiting for an exit, etc.
            if any(trail[-n:] == trail[-2*n:-n] for n in range(2, len(trail)//2 + 1)):
                # Detected cycle: escape longer, drop the persistent
                # explore target/frontier that keeps pulling the mouse
                # back, and blacklist the anchor cell as a future goal.
                self._escape_until[mid] = turn + 10
                self._explore_targets.pop(mid, None)
                self._frontiers.pop(mid, None)
                self._bad_goals[mid] = (trail[-1], turn + 45)

    def _update_visits(self, arena: Arena, consecutive: bool) -> None:
        """Maintain per-mouse sliding visit history of traversed cells."""
        if arena.round_id != self.memory.round_id or arena.turn_no > self.memory.turn_no + 1:
            self._visit_history.clear()
            return
        if arena.turn_no == self.memory.turn_no:
            return
        alive_ids = {m.id for m in arena.mice}
        self._visit_history = {mid: hist for mid, hist in self._visit_history.items()
                               if mid in alive_ids}
        extended: set[str] = set()
        for m in arena.mice:
            hist = self._visit_history.setdefault(m.id, deque(maxlen=140))
            prev = self.memory.last_positions.get(m.id)
            if prev is not None and distance(prev, m.position) > max(15, m.speed * 3):
                hist.clear()
        if consecutive:
            for mv in arena.moves:
                mid = str(mv.get("mouseId") or mv.get("id") or "")
                if mid not in alive_ids:
                    continue
                steps = mv.get("steps")
                path = self.memory.last_paths.get(mid) or []
                if isinstance(steps, int) and steps > 0:
                    self._visit_history[mid].extend(path[:steps])
                    extended.add(mid)
        for m in arena.mice:
            if m.id in extended:
                continue
            prev = self.memory.last_positions.get(m.id)
            if prev is not None and m.position != prev and distance(prev, m.position) <= max(15, m.speed * 3):
                self._visit_history[m.id].append(m.position)

    def _heat_for(self, mouse_id: str) -> dict[Vec, float]:
        """Convert recent visits into monotonically increasing soft penalties."""
        hist = self._visit_history.get(mouse_id)
        if not hist:
            return {}
        counts: dict[Vec, int] = {}
        for cell in hist:
            counts[cell] = counts.get(cell, 0) + 1
        return {
            cell: 0.5 if n == 1 else min(25.0, 5.0 * (n - 1) + 0.5)
            for cell, n in counts.items()
        }

    def plan_turn(self, arena: Arena, *, turns_left: Optional[int] = None
                  ) -> tuple[dict, dict[str, dict]]:
        # Shared search budget across the squad. Leave time for the POST.
        budget = 1.0 if arena.next_turn_in is None else min(1.0, max(0, arena.next_turn_in - 0.2))
        deadline = time.monotonic() + budget
        new_observation = (arena.round_id, arena.turn_no) != (self.memory.round_id, self.memory.turn_no)
        consecutive = (arena.round_id == self.memory.round_id and arena.turn_no == self.memory.turn_no + 1)
        if arena.round_id != self.memory.round_id or arena.turn_no > self.memory.turn_no + 1:
            self._explore_targets.clear()
            self._frontiers.clear()
            self._last_yield.clear()
            self._bad_goals.clear()
            self._trap_hit_until.clear()
            self._carrier_waits.clear()
            self._quiet_turns = 0
        self._frontiers = {mid: route for mid, route in self._frontiers.items()
                           if route[2] == arena.turn_no - 1}
        self._update_visits(arena, consecutive)
        self._track_progress(arena)
        self.memory.update(arena)
        turn = arena.turn_no
        for mv in arena.moves:
            if str(mv.get("reason", "")).lower() == "trap":
                mid = str(mv.get("mouseId") or mv.get("id") or "")
                if mid:
                    self._trap_hit_until[mid] = turn + 4
        self._trap_hit_until = {mid: end for mid, end in self._trap_hit_until.items()
                                if end >= turn}
        alive_ids = {m.id for m in arena.mice}
        self._carrier_waits = {mid: n for mid, n in self._carrier_waits.items()
                               if mid in alive_ids}
        if turns_left is None:
            turns_left = max(1, self.round_turn_limit - turn + 1)
        planner = Planner(self.memory, first_turn_steps=7, deadline=deadline)
        has_heal_or_cargo = {
            m.id for m in arena.mice
            if m.coins > 0 or self._has_available_heal(m)
        }
        planner.cautious_starts = {
            m.position for m in arena.mice
            if "cap" not in m.equipment and (
                m.coins > 0
                or (m.hp <= 50 and m.id in has_heal_or_cargo)
                or (m.id in self._trap_hit_until and m.id in has_heal_or_cargo)
            )
        }
        if self.farm:
            planner.fragile_starts = {
                m.position for m in arena.mice
                if m.hp <= 50 and "cap" not in m.equipment
                and (m.coins > 0 or self._has_available_heal(m))
            }
        center = self.memory.resolve_center_goal()
        hunting = bool(self.hunt and arena.size and center and min(arena.size) > 100
                       and not any(distance(m.position, center) <= 35 for m in arena.mice))

        actions: dict[str, dict] = {}
        reserved_endpoints: set[Vec] = {e.position for e in arena.enemies}
        reserved_targets: set[Vec] = set()

        if not hunting or not arena.mice:
            self._quiet_turns = 0
        if not arena.mice:
            return {"roundId": arena.round_id, "turnNo": turn, "mice": []}, actions

        if hunting:
            contact = any(distance(m.position, e.position) <= 17
                          for m in arena.mice for e in arena.enemies)
            self._quiet_turns = (self._quiet_turns + int(new_observation)
                                 if not contact and len(arena.mice) < 3 else 0)
            # Recall has a score penalty and five idle ticks. Give a small
            # detachment time to find opponents before requesting a new squad.
            if turns_left > 22 and self._quiet_turns >= 6 * len(arena.mice):
                self.memory.last_paths.clear()
                return {"roundId": arena.round_id, "turnNo": turn, "recall": True, "mice": []}, actions

        # 1) Recall a crippled or permanently jammed remnant instead of wasting the round.
        deep_scout = self.farm and center is not None and any(
            distance(m.position, center) < 300 for m in arena.mice)
        stuck_remnant = (
            self.farm and turns_left >= 150 and len(arena.mice) <= 3
            and (center is None or not any(distance(m.position, center) < 200 for m in arena.mice))
            and sum(m.coins for m in arena.mice) <= 2
            and all(self._still_turns(m.id) >= 14 for m in arena.mice)
        )
        farm_recall_ok = (not self.farm or (
            turns_left >= 180 and not deep_scout
            and all(m.hp <= 45 for m in arena.mice)
            and not any("cap" in m.equipment for m in arena.mice)
        ))
        if not hunting and turns_left > 33 and (stuck_remnant or (
                farm_recall_ok and len(arena.mice) < 3
                and all(m.hp <= 60 for m in arena.mice)
                and not any(m.cheese > 0 and m.hp <= 50 for m in arena.mice)
                and not any(m.coins for m in arena.mice))):
            self.memory.last_paths.clear()
            return {"roundId": arena.round_id, "turnNo": turn, "recall": True, "mice": []}, actions

        # Plan the richest carriers first. Reuse the actual path for movement.
        home_paths: dict[str, list[Vec]] = {}
        returning: set[str] = set()
        claimed_exits: set[Vec] = set()
        if center is not None and not hunting:
            for m in sorted(arena.mice, key=lambda m: (-m.coins, m.id)):
                if not m.coins and turns_left > 4:
                    continue
                planner.active_heat = self._heat_for(m.id)
                # Claimed exits are still valid targets: the server resolves
                # endpoint contention by shortening the loser by one step,
                # which costs less than routing everyone to a worse exit.
                # Prefer unclaimed exits only as a tie-breaker.
                choices = sorted(self.memory.exits or {center}, key=lambda p: (
                    0 if p not in claimed_exits else 1,
                    distance(m.position, p), p))
                route = None
                for p in choices:
                    if route and (distance(m.position, p) >= route.steps + 2):
                        break
                    recent_pen = (set(self._recent.get(m.id, [])[:-1])
                                  if m.id in self._escape_until else None)
                    attempt = planner.find_path(m.position, p, turn,
                                                penalized_cells=recent_pen)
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
        dash_actions, dash_reserved = self._plan_dashes(
            arena, planner, returning, hunting=hunting, farming=self.farm)
        actions.update(dash_actions)
        reserved_endpoints |= dash_reserved

        # 3) Turn-to-face defence and healing for the rest (weakest first).
        for mouse in sorted((m for m in arena.mice if m.id not in actions),
                            key=lambda m: (m.hp, m.id)):
            if mouse.position in planner._danger and "cap" not in mouse.equipment:
                continue  # do not spend a turn healing on a ball's path
            trap_info = self.memory.traps.get(mouse.position)
            if trap_info is not None and trap_info.reactivate_turn is not None \
                    and trap_info.reactivate_turn <= turn + 2:
                continue  # move off: this cell reactivates at turn start
            if mouse.id in self.memory.in_spawn or (
                    mouse.id in home_paths and len(home_paths[mouse.id]) <= mouse.speed):
                continue
            threat = self._best_threat(mouse, arena.enemies)
            if mouse.cheese > 0 and mouse.hp <= 50:
                actions[mouse.id] = {"id": mouse.id, "heal": 1}
                reserved_endpoints.add(mouse.position)
                continue
            if threat is not None and (mouse.hp <= 70
                                       or (self.farm and mouse.coins >= 3)):
                dmg, incoming, _enemy = threat
                # At hp <= 20 without armour even a frontal hit (20) is lethal,
                # so standing still to turn loses the only chance to flee.
                if dmg >= 30 and mouse.facing != neg(incoming) \
                        and ("armor" in mouse.equipment or mouse.hp > 20) \
                        and (mouse.hp <= 50 or mouse.hp <= dmg + 25
                             or (self.farm and mouse.coins >= 3 and dmg >= 50)):
                    actions[mouse.id] = {"id": mouse.id, "facing": vec_name(neg(incoming))}
                    reserved_endpoints.add(mouse.position)
                    continue

        # 4) Movement: returners first, then the richest, then the weakest.
        # In farm mode, healthy/capped empty scouts move ahead of fragile or
        # loaded mice while far from exits, paving safe walked corridors inward.
        movers = [m for m in arena.mice if m.id not in actions]
        if self.farm and turns_left > 33:
            def _farm_mover_key(m: Mouse) -> tuple:
                h = home_paths.get(m.id)
                near_exit = m.id in returning and h is not None and len(h) <= m.speed * 2
                if near_exit:
                    return (0, -m.coins, m.hp, m.id)
                vanguard = not m.coins and ("cap" in m.equipment or m.hp > 50)
                if vanguard:
                    return (1, "cap" not in m.equipment, -m.hp, m.id)
                return (2 if m.id in returning else 3, -m.coins, -m.hp, m.id)
            movers.sort(key=_farm_mover_key)
        else:
            movers.sort(key=lambda m: (0 if m.id in returning else 1,
                                       -m.coins, m.hp, m.id))
        crossings: set[Vec] = set()
        if hunting:
            movers.sort(key=lambda m: ("cap" not in m.equipment, -m.hp, m.id))
        home_distances: dict[Vec, Optional[int]] = {}
        assignments: list[Vec] = []
        scouts = [m for m in movers if not m.coins and (m.hp > 75 or "cap" in m.equipment)]
        lead_scout, vanguard_ids = (
            self._select_vanguards(arena, center)
            if self.farm else (None, set())
        )
        for mouse in movers:
            if mouse.id in actions:
                continue  # assigned as a scout for an earlier carrier
            planner.active_heat = self._heat_for(mouse.id)
            prefix: Optional[list[Vec]] = None
            goal_used: Optional[Vec] = None

            going_home = mouse.id in returning
            home = home_paths.get(mouse.id)
            fragile_guard = bool(self.memory.size or self.memory.walked) and self._is_fragile_guard(
                mouse, arena, lead_scout.id if lead_scout else None
            )
            reserve_convoy = (
                self.farm and not going_home and len(arena.mice) >= 2
                and mouse.id not in vanguard_ids and not self.memory.exits
                and center is not None and distance(mouse.position, center) > 60
                and lead_scout is not None and lead_scout.id != mouse.id
                and math.dist(lead_scout.position, center) < math.dist(mouse.position, center) - 2
            )
            if not going_home:
                prefix = self._leave_spawn(mouse, planner, turn, reserved_endpoints)
            if hunting and prefix is None:
                prefix = self._patrol(mouse, arena, planner, center, reserved_endpoints) or []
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

            # Carrier discipline: loaded, unthreatened and not already heading
            # home — stay local and quiet instead of roaming (no far loot
            # trips above, no probing, no early cash-in run). Enemy proximity
            # or the home deadline switches the normal behaviour back on.
            quiet_carrier = (not hunting and not self.farm and mouse.coins > 0
                             and not going_home and len(arena.mice) >= 2
                             and self._carrier_waits.get(mouse.id, 0) < 8
                             and turns_left > 32
                             and mouse.position not in planner._danger
                             and not any(distance(mouse.position, e.position) <= 17
                                         for e in arena.enemies))
            need_supplies = turns_left > 4 and (
                (mouse.hp <= 50 and not mouse.cheese and (home is None or len(home) > mouse.speed))
                or (self.farm and turns_left > 15 and (
                    (mouse.hp <= 75 and mouse.cheese < mouse.cheese_capacity)
                    or ("cap" not in mouse.equipment and mouse.coins >= 2)
                ))
            )
            escaping = mouse.id in self._escape_until and mouse.id not in self.memory.in_spawn
            if (prefix is None and (not going_home or need_supplies) and not planner.out_of_time()
                    and (not escaping or need_supplies)):
                loot = self._best_loot(mouse, planner, center, turn,
                                       reserved_endpoints, reserved_targets,
                                       turns_left, home_distances,
                                       supplies_only=going_home or escaping,
                                       squad_size=len(arena.mice),
                                       fragile_guard=fragile_guard,
                                       reserve_only=reserve_convoy)
                if loot is not None:
                    goal_used, cells = loot
                    prefix = [] if not cells else self._prefix(
                        cells, mouse.speed, reserved_endpoints)

            if prefix is None and self.farm and not going_home \
                    and not fragile_guard and not planner.out_of_time():
                prefix = self._intercept(mouse, arena, planner, reserved_endpoints)

            if prefix is None and reserve_convoy and mouse.id not in self.memory.in_spawn \
                    and not planner.out_of_time():
                # Trail behind the point vanguard along walked cells so a fresh
                # scout is immediately ready if point hits a hatch.
                trail_goal = lead_scout.position
                followed = self._follow_walked(mouse, trail_goal, planner, turn,
                                               reserved_endpoints)
                if followed:
                    prefix = followed
                    goal_used = trail_goal

            home_walked = (self.farm and bool(self.memory.exits) and mouse.coins >= 3
                           and home is not None
                           and all(c in self.memory.walked
                                   for c in home[:min(len(home), mouse.speed)]))
            if (prefix is None and center and self.memory.size and not home_walked
                    and not fragile_guard and not reserve_convoy
                    and distance(mouse.position, center) > 24 and not planner.out_of_time()
                    and (not home or any(c not in self.memory.passable for c in home[:min(len(home), mouse.speed)])
                         or ((escaping or mouse.id in self._frontiers) and
                             any(c not in self.memory.passable for c in home)))
                    and not quiet_carrier):
                prefix = self._advance(mouse, planner, center, turn,
                                       reserved_endpoints, assignments,
                                       fragile_guard=fragile_guard,
                                       require_gain=going_home)

            # With nothing worth collecting, cash in nearby partial loads.
            # An empty mouse also scores one point on the last few turns.
            if prefix is None and home is not None and (
                    going_home or len(home) <= mouse.speed or turns_left <= 4
                    or (mouse.coins and self.memory.size and not quiet_carrier)):
                candidate = self._prefix(home, mouse.speed, reserved_endpoints) or []
                trail = self._recent.get(mouse.id, [])
                reverses = (candidate and len(trail) >= 2
                            and (candidate[-1] == trail[-2]
                                 or (escaping and candidate[0] in set(trail[:-1]))))
                if reverses and center:
                    alt = planner.find_path(mouse.position, home[-1], turn,
                                            avoid_endpoints={candidate[0]},
                                            penalized_cells=set(trail[:-1]))
                    if alt is not None and alt.cells:
                        candidate = self._prefix(alt.cells, mouse.speed, reserved_endpoints) or []
                if fragile_guard and candidate and center is not None \
                        and distance(mouse.position, center) > mouse.speed * 2:
                    safe_cand: list[Vec] = []
                    for c in candidate:
                        if c not in self.memory.walked and not self._in_safe_spawn(c):
                            break
                        safe_cand.append(c)
                    candidate = safe_cand
                if candidate or not fragile_guard:
                    prefix = candidate
                    goal_used = home[-1] if home else center

            # Ring-wall bypass: if a 0-coin scout is cycling/stalled and an active
            # teleport (0 damage, jumps up to 10 tiles across walls) is right nearby, use it.
            if (prefix is None and self.farm and mouse.coins == 0 and not fragile_guard
                    and center is not None and (escaping or self._still_turns(mouse.id) >= 5)
                    and not planner.out_of_time()):
                cur_d = distance(mouse.position, center)
                for tp_pos, tp_info in self.memory.traps.items():
                    if tp_info.kind != "teleport":
                        continue
                    if tp_info.reactivate_turn is not None and tp_info.reactivate_turn > turn:
                        continue
                    if distance(mouse.position, tp_pos) > 14:
                        continue
                    if distance(tp_pos, center) > cur_d + 4:
                        continue
                    tp_res = planner.find_path(mouse.position, tp_pos, turn,
                                               avoid_traps=False, max_expansions=400)
                    if tp_res is not None and tp_res.steps > 0:
                        prefix = self._prefix(tp_res.cells, mouse.speed, reserved_endpoints)
                        if prefix:
                            goal_used = tp_pos
                            break

            if prefix is None and not planner.out_of_time() and not quiet_carrier:
                fb = (lead_scout.position if (fragile_guard or reserve_convoy)
                      and lead_scout is not None and lead_scout.id != mouse.id else center)
                prefix = self._explore(mouse, arena, planner, reserved_endpoints,
                                       fragile_guard=fragile_guard,
                                       fallback_target=fb)
            if prefix is None and quiet_carrier:
                if mouse.cheese > 0 and mouse.hp <= 50:
                    actions[mouse.id] = {"id": mouse.id, "heal": 1}
                    reserved_endpoints.add(mouse.position)
                    continue
                prefix = []  # loaded and unthreatened: stand quiet, walk less
                self._carrier_waits[mouse.id] = self._carrier_waits.get(mouse.id, 0) + 1
            if prefix is None:
                prefix = self._safe_step(mouse, planner, center if going_home else None,
                                         turn, reserved_endpoints,
                                         fragile_guard=fragile_guard)

            if self.farm and prefix and mouse.id not in self.memory.in_spawn:
                # Never sprint multiple steps past the known map: stop after
                # the first unseen step to reveal walls and balls safely.
                blind = next((i for i, c in enumerate(prefix)
                              if c not in self.memory.passable), None)
                if blind is not None:
                    prefix = prefix[:blind + 1]

            if "cap" not in mouse.equipment:
                if (hunting or self.farm) and prefix:
                    prefix = self._split_crossing(mouse, prefix, planner, turn, reserved_endpoints, crossings)
                prefix = self._avoid_ball(mouse, prefix or [], planner, turn, reserved_endpoints)
            if self.farm and not prefix and self._still_turns(mouse.id) >= 6 \
                    and (mouse.hp > 75 or self._still_turns(mouse.id) >= 10):
                # Break permanent ball-corridor jails. Never step into a
                # cell on a ball's swept path this turn: that is exactly
                # how the recorded mice died.
                live_balls = {
                    p for p in (parse_position(b) for b in arena.balls)
                    if p is not None
                }
                esc_opts = []
                for dx, dy in DIRS:
                    c = (mouse.position[0] + dx, mouse.position[1] + dy)
                    if (c in self.memory.walls or c in self.memory.spawn_cells
                            or c in reserved_endpoints or c in live_balls
                            or c in planner._danger
                            or not self.memory.in_bounds(c)):
                        continue
                    if fragile_guard and c not in self.memory.walked and not self._in_safe_spawn(c):
                        continue
                    esc_opts.append((
                        0 if (c in self.memory.walked or self._in_safe_spawn(c)) else 1,
                        distance(c, center) if center is not None else 0,
                        c,
                    ))
                if esc_opts:
                    esc_opts.sort()
                    prefix = [esc_opts[0][2]]
            if (hunting or self.farm) and prefix and center is not None and arena.size:
                # The cap protects its wearer only. Reserve its crossing too.
                crossings.update(p for p in prefix if p in self.memory.ball_cells or
                                 (p not in self.memory.walked and
                                  math.dist(p, center) < min(arena.size)/2 - 30))
            if (not hunting and prefix and mouse.coins and "cap" not in mouse.equipment and turns_left > 33
                    and (home is None or len(home) < (turns_left-4)*mouse.speed)
                    and center and distance(mouse.position, center) > 24
                    and goal_used in (center, None) and mouse.position not in planner._danger
                    and not self._best_threat(mouse, arena.enemies)):
                prefix = self._send_scout(mouse, prefix, scouts, planner, turn,
                                          reserved_endpoints, actions)
            if prefix == []:
                # Waiting (pickup/exit queue) on a trap cell that reactivates
                # at next turn start would eat the activation damage before
                # the mouse can move: step off instead.
                trap_info = self.memory.traps.get(mouse.position)
                if trap_info is not None and trap_info.reactivate_turn is not None \
                        and trap_info.reactivate_turn <= turn + 1:
                    step = self._safe_step(mouse, planner, center if going_home else None,
                                           turn, reserved_endpoints)
                    if step:
                        prefix = step
            if prefix:
                if not validate_path(mouse.position, prefix, mouse.speed):
                    continue
                actions[mouse.id] = {"id": mouse.id,
                                     "path": [[x, y] for x, y in prefix]}
                self._carrier_waits.pop(mouse.id, None)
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
