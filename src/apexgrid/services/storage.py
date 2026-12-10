"""Pluggable cache and artifact storage protocols for CLI and service deployments."""

import hashlib
import json
import os
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Tuple

import numpy as np
import pandas as pd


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


def _encode_cache_value(obj: Any) -> Any:
    """Recursively serialize numpy arrays, DataFrames, and scalars for safe JSON storage."""
    if isinstance(obj, pd.DataFrame):
        data: Dict[str, Any] = {}
        for col in obj.columns:
            col_key = str(col)
            series = obj[col]
            if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
                data[col_key] = _encode_cache_value(series.to_numpy())
            else:
                data[col_key] = [None if pd.isna(v) else _encode_cache_value(v) for v in series.tolist()]
        return {
            "__dataframe__": True,
            "columns": [str(c) for c in obj.columns],
            "index": _encode_cache_value(obj.index.tolist()),
            "dtypes": {str(c): str(dt) for c, dt in obj.dtypes.items()},
            "data": data,
        }
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": obj.tolist(), "dtype": str(obj.dtype)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _encode_cache_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_cache_value(v) for v in obj]
    return obj


def _decode_cache_value(obj: Any) -> Any:
    """Recursively restore numpy arrays and DataFrames from JSON-serialized cache payloads."""
    if isinstance(obj, dict):
        if obj.get("__dataframe__") is True and "columns" in obj and "data" in obj:
            cols = [str(c) for c in obj["columns"]]
            dtypes = obj.get("dtypes") or {}
            series_map: Dict[str, pd.Series] = {}
            for c in cols:
                raw_col = _decode_cache_value(obj["data"][c])
                dt_str = dtypes.get(c)
                try:
                    series_map[c] = pd.Series(raw_col, dtype=dt_str) if dt_str else pd.Series(raw_col)
                except (TypeError, ValueError):
                    series_map[c] = pd.Series(raw_col)
            df_out = pd.DataFrame(series_map, columns=cols)
            if "index" in obj:
                df_out.index = pd.Index(_decode_cache_value(obj["index"]))
            return df_out
        if "__ndarray__" in obj and "dtype" in obj and len(obj) == 2:
            return np.asarray(obj["__ndarray__"], dtype=np.dtype(obj["dtype"]))
        return {k: _decode_cache_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_cache_value(v) for v in obj]
    return obj


class DiskCacheBackend:
    """Thread-safe, atomic JSON disk cache with TTL expiration and LRU size/entry bounds."""

    SCHEMA_VERSION = 1
    DEFAULT_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB per cache namespace
    DEFAULT_MAX_ENTRIES = 500

    def __init__(
        self,
        base_dir: Path,
        max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
        max_entries: Optional[int] = DEFAULT_MAX_ENTRIES,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._lock = threading.Lock()

    def _key_path(self, key: str) -> Path:
        digest = hashlib.sha256(str(key).encode("utf-8")).hexdigest()
        dest = (self.base_dir / f"{digest}.json").resolve()
        dest.relative_to(self.base_dir)
        return dest

    def _enforce_limits(self, protected_path: Optional[Path] = None) -> None:
        """Prune expired entries first, then evict least-recently-used files if over bounds."""
        if self.max_bytes is None and self.max_entries is None:
            return
        if not self.base_dir.exists():
            return

        now = time.time()
        entries: list[tuple[float, int, Path]] = []
        total_bytes = 0

        for p in self.base_dir.glob("*.json"):
            try:
                st = p.stat()
            except OSError:
                continue
            if p != protected_path:
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    exp = raw.get("expires_at") if isinstance(raw, dict) else None
                    if exp is None or now >= float(exp):
                        p.unlink(missing_ok=True)
                        continue
                except (OSError, ValueError, TypeError):
                    p.unlink(missing_ok=True)
                    continue
            entries.append((st.st_mtime, st.st_size, p))
            total_bytes += st.st_size

        over_entries = self.max_entries is not None and len(entries) > self.max_entries
        over_bytes = self.max_bytes is not None and total_bytes > self.max_bytes
        if not (over_entries or over_bytes):
            return

        # Evict oldest-used (lowest mtime) entries first, preserving the just-written entry.
        entries.sort(key=lambda item: item[0])
        remaining = len(entries)
        for _mtime, size, p in entries:
            if (self.max_entries is None or remaining <= self.max_entries) and (
                self.max_bytes is None or total_bytes <= self.max_bytes
            ):
                break
            if p == protected_path:
                continue
            try:
                p.unlink(missing_ok=True)
                total_bytes -= size
                remaining -= 1
            except OSError:
                pass

    def get(self, key: str) -> Optional[Any]:
        path = self._key_path(key)
        with self._lock:
            if not path.is_file():
                return None
            try:
                raw: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or raw.get("schema_version") != self.SCHEMA_VERSION:
                    path.unlink(missing_ok=True)
                    return None
                expires_at = raw.get("expires_at")
                if expires_at is None or time.time() >= float(expires_at):
                    path.unlink(missing_ok=True)
                    return None
                payload = _decode_cache_value(raw.get("payload"))
                try:
                    os.utime(path, None)
                except OSError:
                    pass
                return payload
            except (OSError, ValueError, TypeError, KeyError):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                return None

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        path = self._key_path(key)
        envelope = {
            "schema_version": self.SCHEMA_VERSION,
            "expires_at": time.time() + max(0.0, float(ttl_seconds)),
            "payload": _encode_cache_value(value),
        }
        data = json.dumps(envelope, separators=(",", ":"), default=str).encode("utf-8")
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as tmp_f:
                    tmp_path = Path(tmp_f.name)
                    tmp_f.write(data)
                os.replace(tmp_path, path)
            except BaseException:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                raise
            self._enforce_limits(protected_path=path)

    def delete(self, key: str) -> None:
        path = self._key_path(key)
        with self._lock:
            path.unlink(missing_ok=True)

    def clear(self) -> int:
        """Remove all cached entries under base_dir and return count removed."""
        removed = 0
        with self._lock:
            if not self.base_dir.exists():
                return 0
            for p in self.base_dir.glob("*.json"):
                try:
                    p.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        return removed
