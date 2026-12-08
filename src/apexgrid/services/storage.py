"""Pluggable cache and artifact storage protocols for CLI and service deployments."""

import os
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Protocol, Tuple


class CacheBackend(Protocol):
    """Protocol for TTL-aware key-value caching (in-memory or Redis)."""

    def get(self, key: str) -> Optional[Any]: ...
    def set(self, key: str, value: Any, ttl_seconds: float) -> None: ...
    def delete(self, key: str) -> None: ...


class ArtifactStore(Protocol):
    """Protocol for atomic artifact persistence (local disk or object storage)."""

    def put_bytes(self, key: str, data: bytes) -> str: ...
    def get_bytes(self, key: str) -> Optional[bytes]: ...
    def exists(self, key: str) -> bool: ...


class LocalInMemoryCacheBackend:
    """Thread-safe LRU + monotonic TTL cache with lazy expiry and zero deepcopy overhead."""

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        expires_at = time.monotonic() + max(0.0, float(ttl_seconds))
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (expires_at, value)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)


class LocalArtifactStore:
    """Atomic local-filesystem artifact store."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_safe(self, key: str) -> Path:
        rel = Path(key.lstrip("/\\"))
        dest = (self.base_dir / rel).resolve()
        dest.relative_to(self.base_dir)
        return dest

    def put_bytes(self, key: str, data: bytes) -> str:
        dest = self._resolve_safe(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_f:
                tmp_path = Path(tmp_f.name)
                tmp_f.write(data)
            os.replace(tmp_path, dest)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
        return str(dest)

    def get_bytes(self, key: str) -> Optional[bytes]:
        dest = self._resolve_safe(key)
        if not dest.is_file():
            return None
        return dest.read_bytes()

    def exists(self, key: str) -> bool:
        return self._resolve_safe(key).is_file()
