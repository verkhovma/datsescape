"""Minimal stdlib HTTP client for the DatsEscape game API.

Only the standard library is used, so the bot runs with a stock Python 3.11+
without pip installs.  Connections are kept alive between calls (the rules
hint that a fresh TLS handshake per request can eat the 1.5 s turn budget),
and all calls share one token bucket honouring the server's
3-requests-per-second-per-token limit.
"""

from __future__ import annotations

import http.client
import json
import time
from typing import Optional
from urllib.parse import urlsplit

from .state import Arena


class ApiError(Exception):
    def __init__(self, status: int, payload: object, message: str = "") -> None:
        super().__init__(message or f"HTTP {status}: {payload!r}")
        self.status = status
        self.payload = payload


class _TokenBucket:
    """At least ``interval`` seconds between any two API calls."""

    def __init__(self, interval: float = 0.34) -> None:
        self.interval = interval
        self._next_allowed = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        if now < self._next_allowed:
            time.sleep(self._next_allowed - now)
        self._next_allowed = time.monotonic() + self.interval


class GameClient:
    def __init__(self, base_url: str, token: str, *,
                 timeout: float = 3.0, min_interval: float = 0.34) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"invalid base URL: {base_url!r}")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.prefix = parts.path.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._bucket = _TokenBucket(min_interval)
        self._conn: Optional[http.client.HTTPConnection] = None

    # -- plumbing -------------------------------------------------------------

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
            self._conn = cls(self.host, self.port, timeout=self.timeout)
        return self._conn

    def _reset_connection(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        self._reset_connection()

    def _request(self, method: str, path: str, body: Optional[dict] = None):
        url = self.prefix + path
        data = None
        headers = {"Accept": "application/json"}
        if self.token:
            headers["X-Auth-Token"] = self.token
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        last_exc: Optional[Exception] = None
        for _attempt in range(2):
            self._bucket.wait()
            try:
                conn = self._connection()
                conn.request(method, url, body=data, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                break
            except (http.client.HTTPException, OSError) as exc:
                # Transport hiccup (stale keep-alive connection etc.):
                # drop the connection and retry once.
                last_exc = exc
                self._reset_connection()
                continue
        else:
            raise ConnectionError(f"{method} {path} failed: {last_exc}") from last_exc

        payload: object = None
        if raw:
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                payload = raw.decode("utf-8", errors="replace")
        if status >= 400:
            raise ApiError(status, payload)
        return payload

    # -- endpoints (see rules document, "Игровой API") --------------------------

    def get_arena_raw(self) -> dict:
        payload = self._request("GET", "/api/arena")
        if not isinstance(payload, dict):
            raise ApiError(0, payload, "arena payload is not an object")
        return payload

    def get_arena(self) -> Arena:
        return Arena.parse(self.get_arena_raw())

    def post_move(self, payload: dict) -> object:
        return self._request("POST", "/api/move", body=payload)

    def get_logs(self) -> object:
        return self._request("GET", "/api/logs")

    def get_rounds(self) -> object:
        return self._request("GET", "/api/rounds")
