"""Structured, atomic JSON disk-cache entries."""

import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from apexgrid.utils.logging_utils import get_logger

logger = get_logger("json_cache")

CACHE_ENTRY_VERSION = 2


@lru_cache(maxsize=32)
def _read_static_json_by_mtime(resolved_path: str, mtime_ns: int) -> Any:
    with open(resolved_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_static_json_cached(path: Path) -> Dict[str, Any]:
    """Read and cache a static JSON config file keyed by (resolved_path, mtime_ns)."""
    if not path.exists():
        return {}
    try:
        mtime_ns = path.stat().st_mtime_ns
        data = _read_static_json_by_mtime(str(path.resolve()), mtime_ns)
        return dict(data) if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read static JSON %s: %s", path, exc)
        return {}


def atomic_write_csv(df: Any, dest: Path) -> None:
    """Atomically write a DataFrame to CSV via a same-directory temp file + os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_path = Path(tmp_f.name)
            df.to_csv(tmp_f, index=False)
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class JSONCacheEntry:
    payload: Any
    context: Dict[str, Any]
    fetched_at: datetime
    ttl_seconds: float
    domain: str = "generic"
    domain_version: int = 1

    def is_fresh(self, now: Optional[datetime] = None) -> bool:
        current_time = now or datetime.now(timezone.utc)
        age_seconds = (current_time - self.fetched_at).total_seconds()
        return 0 <= age_seconds <= self.ttl_seconds


def read_json_cache(path: Path) -> Optional[JSONCacheEntry]:
    """Read a versioned cache entry, returning None for absent or invalid files."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("cache_version") != CACHE_ENTRY_VERSION:
            raise ValueError("Unsupported or missing cache entry version.")

        fetched_at_value = raw.get("fetched_at")
        if not isinstance(fetched_at_value, str):
            raise ValueError("Cache entry has no valid fetched_at timestamp.")
        fetched_at = datetime.fromisoformat(fetched_at_value.replace("Z", "+00:00"))
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)

        ttl_seconds = float(raw.get("ttl_seconds"))
        if not math.isfinite(ttl_seconds) or ttl_seconds < 0:
            raise ValueError("Cache entry has an invalid TTL.")

        context = raw.get("context")
        domain = raw.get("domain")
        domain_version = raw.get("domain_version")
        if (
            not isinstance(context, dict)
            or "payload" not in raw
            or not isinstance(domain, str)
            or not domain
            or not isinstance(domain_version, int)
            or domain_version < 1
        ):
            raise ValueError("Cache entry has invalid context or payload.")

        return JSONCacheEntry(
            payload=raw["payload"],
            context=context,
            fetched_at=fetched_at.astimezone(timezone.utc),
            ttl_seconds=ttl_seconds,
            domain=domain,
            domain_version=domain_version,
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Ignoring invalid JSON cache entry %s: %s", path, exc)
        return None


def write_json_cache(
    path: Path,
    payload: Any,
    *,
    context: Dict[str, Any],
    ttl_seconds: float,
    domain: str = "generic",
    domain_version: int = 1,
) -> None:
    """Atomically write a cache entry with its scope and freshness metadata."""
    ttl = float(ttl_seconds)
    if not math.isfinite(ttl) or ttl < 0:
        raise ValueError("ttl_seconds must be finite and non-negative.")
    if not domain or not isinstance(domain, str):
        raise ValueError("domain must be a non-empty string.")
    if not isinstance(domain_version, int) or domain_version < 1:
        raise ValueError("domain_version must be a positive integer.")

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(
                {
                    "cache_version": CACHE_ENTRY_VERSION,
                    "domain": domain,
                    "domain_version": domain_version,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "ttl_seconds": ttl,
                    "context": context,
                    "payload": payload,
                },
                temp_file,
                ensure_ascii=True,
                separators=(",", ":"),
            )
        os.replace(temp_path, path)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
