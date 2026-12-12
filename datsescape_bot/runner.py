"""Turn loop: fetch arena -> plan -> post one move -> wait for the next tick.

Robustness rules baked in from the documentation:

* a stale ``turnNo`` is never replanned or resent;
* HTTP 400 on ``POST /api/move`` (usually a stale turn) triggers exactly one
  fresh arena fetch and replan, only if it is still the same turn;
* if planning crashes, the bot sends an empty move (everyone waits) instead
  of dying -- a missed turn is recoverable, a dead process is not;
* timing uses the server-provided ``nextTurnIn`` so we neither poll-burn the
  3 req/s token budget nor oversleep into the next turn;
* between rounds the server answers errCode 23 ("no active game"): instead
  of spamming the arena every second, the bot reads the schedule from
  ``GET /api/rounds`` and sleeps in short chunks until the next start.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from .client import ApiError, GameClient
from .memory import MapMemory
from .state import Arena
from .strategy import Strategy
from .viz_state import build_viz_state, restore_map, write_viz_state

log = logging.getLogger("datsescape_bot")

_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")


def _parse_utc(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_no_active_game(exc: ApiError) -> bool:
    payload = exc.payload
    if isinstance(payload, dict) and payload.get("errCode") == 23:
        return True
    return "no active game" in str(payload).lower()


class RoundTimer:
    """Estimate remaining moves using server UTC and observed tick boundaries."""

    def __init__(self) -> None:
        self.end: Optional[float] = None
        self.first_tick: Optional[tuple[int, float]] = None

    def sync(self, schedule: object, received_at: float) -> None:
        if not isinstance(schedule, dict):
            return
        now = _parse_utc(schedule.get("now"))
        if now is None:
            return
        rounds = schedule.get("rounds")
        if not isinstance(rounds, list):
            return
        for entry in rounds:
            if not isinstance(entry, dict) or entry.get("status") != "active":
                continue
            end = _parse_utc(entry.get("endAt"))
            if end is not None and end > now:
                self.end = received_at + (end - now).total_seconds()
                return

    def turns_left(self, arena: Arena, fetched_at: float) -> Optional[int]:
        if arena.next_turn_in is None:
            return None
        tick = fetched_at + arena.next_turn_in
        if self.first_tick is None:
            self.first_tick = arena.turn_no, tick
        first_turn, first_time = self.first_tick
        elapsed_turns = arena.turn_no - first_turn
        period = 1.5
        if elapsed_turns >= 3:
            measured = (tick - first_time) / elapsed_turns
            if measured > 0:
                period = measured
        if self.end is None:
            return None
        # The current action counts even when this tick ends the round.
        return 1 + max(0, round((self.end - tick) / period))


def watch_round(client: GameClient, path: str, max_turns: Optional[int] = None) -> int:
    """Observe one active round using GET only. Do not infer another bot's plans."""
    timer = RoundTimer()
    memory = MapMemory()
    count = 0
    try:
        schedule = client.get_rounds()
        timer.sync(schedule, time.monotonic())
        if timer.end is None:
            log.warning("Нет активного раунда с известным временем окончания")
            return count
        while max_turns is None or count < max_turns:
            if time.monotonic() + 1.5 >= timer.end:
                break
            arena = client.get_arena()
            now = time.monotonic()
            if count and arena.round_id != memory.round_id:
                break
            if not count:
                memory = restore_map(path, arena) or memory
            if not count or arena.turn_no != memory.turn_no:
                memory.update(arena)
                state = build_viz_state(arena, memory, {})
                state.update(status="watch", turns_left=timer.turns_left(arena, now), interval=1)
                write_viz_state(path, state, record=True)
                count += 1
                log.info("Наблюдение, ход %s, мышей %d, результатов %d, пройдено клеток %d",
                         arena.turn_no, len(arena.mice), len(arena.moves),
                         sum(mv.get("steps", 0) for mv in arena.moves))
            if max_turns is not None and count >= max_turns:
                break
            # Read in the middle of the next tick, away from the player's
            # normal GET/POST burst. The token's limit spans both machines.
            delay = (arena.next_turn_in or 0.8) + 0.7
            time.sleep(max(0, delay - (time.monotonic() - now)))
    except KeyboardInterrupt:
        log.info("Наблюдение остановлено")
    finally:
        client.close()
    return count


class Runner:
    def __init__(self, client: GameClient, strategy: Strategy, *,
                 dry_run: bool = False,
                 max_turns: Optional[int] = None,
                 wait_for_round: bool = True,
                 viz_path: Optional[str] = None,
                 viz_every: int = 1) -> None:
        self.client = client
        self.strategy = strategy
        self.dry_run = dry_run
        self.max_turns = max_turns
        self.wait_for_round = wait_for_round
        self.viz_path = viz_path
        self.viz_every = max(1, viz_every)
        self._pending: Optional[Arena] = None
        self._circle_logged_round: Optional[str] = None
        self._timer = RoundTimer()

    def _sync_timer(self) -> None:
        try:
            schedule = self.client.get_rounds()
            self._timer.sync(schedule, time.monotonic())
        except Exception as exc:
            log.warning("schedule unavailable, using configured turn limit: %r", exc)

    def _next_round_start(self, exc: ApiError) -> Optional[tuple[datetime, str]]:
        now = datetime.now(timezone.utc)
        horizon = now - timedelta(seconds=10)
        try:
            payload = self.client.get_rounds()
        except Exception:
            payload = None
        if isinstance(payload, dict):
            candidates: list[tuple[datetime, str]] = []
            for r in payload.get("rounds") or []:
                if not isinstance(r, dict):
                    continue
                start = _parse_utc(r.get("startAt") or r.get("start_at"))
                if start is not None and start >= horizon:
                    candidates.append((start, str(r.get("name", ""))))
            if candidates:
                return min(candidates)
        # Fallback: the errCode-23 message itself lists the next rounds,
        # e.g. "next rounds: [dats-escape-test-1: 2026-12-11T16:00:00Z -- ...]".
        text = str(exc.payload)
        segment = text.split("next rounds", 1)[-1]
        found: list[datetime] = []
        for m in _ISO_RE.findall(segment):
            dt = _parse_utc(m)
            if dt is not None and dt >= horizon:
                found.append(dt)
        if found:
            return min(found), ""
        return None

    def _wait_for_round_start(self, exc: ApiError) -> None:
        found = self._next_round_start(exc)
        if found is None:
            log.warning("no active game and no future round found; retrying in 5s")
            time.sleep(5.0)
            return
        start, name = found
        remaining = (start - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            log.info("round %r should start now; rechecking arena", name)
            time.sleep(0.5)
            return
        chunk = min(remaining, 20.0)
        log.info("no active round; waiting for %r at %s UTC (in %.0fs), sleeping %.0fs",
                 name, start.strftime("%H:%M:%S"), remaining, chunk)
        time.sleep(chunk)

    def _fetch_arena(self) -> Arena:
        if self._pending is not None:
            arena, self._pending = self._pending, None
            return arena
        return self.client.get_arena()

    def _post(self, arena: Arena, payload: dict) -> str:
        """Post a move, with one same-turn retry after a fresh arena fetch."""
        if not payload.get("mice") and not payload.get("recall"):
            return "waiting"
        if self.dry_run:
            log.info("dry-run turn %s payload=%s", arena.turn_no, payload)
            return "dry-run"
        try:
            response = self.client.post_move(payload)
            if isinstance(response, dict) and response.get("errors"):
                log.warning("move not accepted: %s", response["errors"])
                return "rejected"
            return "accepted"
        except ApiError as exc:
            log.warning("POST /api/move rejected (HTTP %s): %s", exc.status, exc.payload)
        except Exception as exc:  # transport trouble: next turn will resync
            log.warning("POST /api/move failed: %r", exc)
            return "unknown"

        # One recovery attempt, only if the fresh snapshot is the same turn.
        try:
            fresh = self.client.get_arena()
        except Exception as exc:
            log.warning("arena refetch after rejection failed: %r", exc)
            return "rejected"
        if fresh.turn_no != arena.turn_no or fresh.round_id != arena.round_id:
            self._pending = fresh  # already next turn; use it in the main loop
            return "rejected"
        try:
            left = self._timer.turns_left(fresh, time.monotonic())
            fresh_payload, _ = self.strategy.plan_turn(fresh, turns_left=left)
            payload.clear()
            payload.update(fresh_payload)
            if not payload.get("mice") and not payload.get("recall"):
                return "waiting"
            response = self.client.post_move(fresh_payload)
            if isinstance(response, dict) and response.get("errors"):
                return "rejected"
            log.info("recovered turn %s after refetch", fresh.turn_no)
            return "accepted"
        except Exception as exc:
            log.warning("retry after refetch failed: %r", exc)
            return "unknown"

    def run(self) -> int:
        turns_done = 0
        last_turn_key: Optional[tuple[str, int]] = None
        try:
            self._sync_timer()
            while self.max_turns is None or turns_done < self.max_turns:
                try:
                    arena = self._fetch_arena()
                except ApiError as exc:
                    if self.wait_for_round and _is_no_active_game(exc):
                        self._timer = RoundTimer()
                        self._wait_for_round_start(exc)
                        continue
                    log.warning("GET /api/arena HTTP %s: %s (retrying in 1s)",
                                exc.status, exc.payload)
                    time.sleep(1.0)
                    continue
                except Exception as exc:
                    log.warning("GET /api/arena failed: %r (retrying in 1s)", exc)
                    time.sleep(1.0)
                    continue

                key = (arena.round_id, arena.turn_no)
                if key == last_turn_key:
                    # Same snapshot fetched too early; wait out the tick.
                    wait = arena.next_turn_in
                    time.sleep(min(max(wait or 0.2, 0.15), 2.0))
                    continue
                new_round = last_turn_key is None or last_turn_key[0] != arena.round_id
                if last_turn_key is None and self.viz_path:
                    try:
                        saved = restore_map(self.viz_path, arena)
                        if saved:
                            self.strategy.memory = saved
                            log.info("resumed %s mapped cells", len(saved.walls) + len(saved.passable))
                    except Exception as exc:
                        log.warning("skipping unreadable map snapshot: %r", exc)
                if new_round and last_turn_key is not None:
                    self._timer = RoundTimer()
                last_turn_key = key
                fetched_at = time.monotonic()
                left = self._timer.turns_left(arena, fetched_at)
                log.info("turn %s round %r: %d mice, %d enemies, %d coins visible, turns left ~%s",
                         arena.turn_no, arena.round_id, len(arena.mice),
                         len(arena.enemies), len(arena.coins), left if left is not None else "?")

                try:
                    payload, _actions = self.strategy.plan_turn(arena, turns_left=left)
                except Exception:
                    log.exception("planning failed; sending empty move (all wait)")
                    payload = {"roundId": arena.round_id,
                               "turnNo": arena.turn_no, "mice": []}

                mem = self.strategy.memory
                if mem.circle_center is not None and mem.circle_radius is not None \
                        and self._circle_logged_round != arena.round_id:
                    self._circle_logged_round = arena.round_id
                    log.info("circle fit accepted: center=(%.0f, %.0f) radius=%.0f "
                             "coverage=%.2f rms=%s",
                             mem.circle_center[0], mem.circle_center[1],
                             mem.circle_radius, mem.circle_coverage,
                             f"{mem.circle_rms:.2f}" if mem.circle_rms is not None else "?")

                plan_ms = round((time.monotonic() - fetched_at) * 1000, 1)
                log.info("planned %d actions in %.1f ms", len(payload["mice"]), plan_ms)
                status = self._post(arena, payload)
                if status != "accepted":
                    mem.last_paths.clear()
                turns_done += 1
                # On a round transition refresh after sending the first move,
                # keeping the extra request off the decision path.
                if new_round and self._timer.end is None and self._pending is None:
                    self._sync_timer()

                if self.viz_path and turns_done % self.viz_every == 0:
                    try:
                        state = build_viz_state(arena, mem, payload)
                        state.update(turns_left=left, plan_ms=plan_ms, status=status,
                                     interval=self.viz_every)
                        write_viz_state(self.viz_path, state, record=True)
                    except Exception as exc:  # visualisation must never kill the bot
                        log.warning("viz snapshot failed: %r", exc)

                # Sleep until just after the next tick, based on the
                # server's own countdown taken at fetch time.
                if arena.next_turn_in is not None:
                    elapsed = time.monotonic() - fetched_at
                    remaining = arena.next_turn_in - elapsed
                    if remaining > 0:
                        time.sleep(min(remaining + 0.05, 3.0))
        except KeyboardInterrupt:
            log.info("stopped by user after %d turns", turns_done)
        finally:
            self.client.close()
        return turns_done
