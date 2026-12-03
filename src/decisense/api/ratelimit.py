"""Request limits for the expensive endpoints (uploads and analyses)."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable

from decisense.common.errors import RateLimitedError

WINDOW_SECONDS = 3600.0


class RateLimiter:
    """At most `per_hour` hits per client in any rolling hour; 0 means no limit.

    shortcut: counts live in this process, so they reset on restart and are not shared;
    move them to a shared store (for example Redis) if the API runs as several instances.
    """

    def __init__(self, per_hour: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._limit = per_hour
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, client: str) -> None:
        if self._limit <= 0:
            return
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(client, deque())
            while hits and now - hits[0] >= WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= self._limit:
                wait = math.ceil(WINDOW_SECONDS - (now - hits[0]))
                raise RateLimitedError(
                    "Too many requests from this address. "
                    f"Try again in {math.ceil(wait / 60)} minute(s).",
                    details={"retry_after_seconds": wait},
                )
            hits.append(now)
