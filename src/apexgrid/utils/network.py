"""Lightweight network reachability helpers for ApexGrid CLI."""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Tuple

_PROBE_TARGETS: Tuple[Tuple[str, int], ...] = (
    ("api.jolpi.ca", 443),
    ("1.1.1.1", 443),
    ("8.8.8.8", 53),
)

_CACHE_LOCK = threading.Lock()
_CACHED_RESULT: Optional[Tuple[float, bool]] = None
_CACHE_TTL_SECONDS = 15.0


def _probe_host(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (socket.timeout, OSError):
        return False


def is_internet_available(timeout: float = 0.5) -> bool:
    """
    Fast, concurrent TCP reachability probe for CLI online/offline status.
    Returns True if any probe endpoint accepts a connection within `timeout` seconds.
    """
    global _CACHED_RESULT
    now = time.monotonic()
    with _CACHE_LOCK:
        if _CACHED_RESULT is not None and (now - _CACHED_RESULT[0]) < _CACHE_TTL_SECONDS:
            return _CACHED_RESULT[1]

    eff_timeout = min(max(float(timeout), 0.05), 0.5)
    reachable = False
    with ThreadPoolExecutor(max_workers=len(_PROBE_TARGETS)) as pool:
        futures = [pool.submit(_probe_host, host, port, eff_timeout) for host, port in _PROBE_TARGETS]
        for fut in as_completed(futures):
            if fut.result():
                reachable = True
                break

    with _CACHE_LOCK:
        _CACHED_RESULT = (time.monotonic(), reachable)
    return reachable
