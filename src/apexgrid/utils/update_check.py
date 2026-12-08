"""Non-blocking cached PyPI version checker and self-update helpers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Optional

from apexgrid import __version__ as PACKAGE_VERSION
from apexgrid.utils.paths import is_dev_mode

PYPI_PACKAGE_NAME = "apexgrid"
PYPI_JSON_URL = f"https://pypi.org/pypi/{PYPI_PACKAGE_NAME}/json"
DEFAULT_CHECK_TTL_SECONDS = 86400
DISABLE_ENV_VAR = "APEXGRID_NO_UPDATE_CHECK"


@dataclass(frozen=True)
class UpdateCheckResult:
    """Result of checking PyPI for a newer ApexGrid release."""

    current_version: str
    latest_version: Optional[str]
    update_available: bool
    from_cache: bool = False
    error: Optional[str] = None


@dataclass(frozen=True)
class SelfUpdateResult:
    """Result of attempting to upgrade ApexGrid via pip."""

    success: bool
    message: str
    updated_to: Optional[str] = None
    manual_command: Optional[str] = None


def get_update_cache_path() -> Path:
    """Return the user-scoped cache path for PyPI version checks."""
    return Path.home() / ".apexgrid" / "update_check.json"


def _is_disabled_by_env() -> bool:
    raw = os.environ.get(DISABLE_ENV_VAR, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _parse_version(version_str: str) -> tuple[int, ...]:
    """Parse a semantic version string into an integer tuple for comparison."""
    nums = [int(part) for part in re.findall(r"\d+", version_str)]
    return tuple(nums) if nums else (0,)


def is_version_newer(candidate: Optional[str], current: str) -> bool:
    """Return True if ``candidate`` is strictly newer than ``current``."""
    if not candidate:
        return False
    try:
        from packaging.version import Version

        return Version(candidate) > Version(current)
    except Exception:
        return _parse_version(candidate) > _parse_version(current)


def _read_cached_check(cache_path: Path, ttl_seconds: int) -> Optional[str]:
    try:
        if not cache_path.exists():
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        checked_at = float(payload.get("checked_at", 0.0))
        latest = payload.get("latest_version")
        if latest and (time.time() - checked_at) < ttl_seconds:
            return str(latest)
    except Exception:
        return None
    return None


def _write_cached_check(cache_path: Path, latest_version: str) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(
                {
                    "checked_at": time.time(),
                    "latest_version": latest_version,
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp_path, cache_path)
    except Exception:
        pass


def fetch_latest_pypi_version(timeout: float = 1.5, current_version: str = PACKAGE_VERSION) -> str:
    """Fetch the latest published version string from PyPI JSON metadata."""
    req = urllib.request.Request(
        PYPI_JSON_URL,
        headers={
            "Accept": "application/json",
            "User-Agent": f"{PYPI_PACKAGE_NAME}/{current_version}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    version = str(data.get("info", {}).get("version", "")).strip()
    if not version:
        raise ValueError("PyPI response missing info.version")
    return version


def check_for_update(
    current_version: Optional[str] = None,
    force: bool = False,
    timeout: float = 1.5,
    ttl_seconds: int = DEFAULT_CHECK_TTL_SECONDS,
    cache_path: Optional[Path] = None,
) -> UpdateCheckResult:
    """Check PyPI for a newer ApexGrid version using a 24h local cache.

    Never raises; network or parse failures return ``update_available=False``
    with ``error`` populated.
    """
    current = current_version or PACKAGE_VERSION
    if not force and _is_disabled_by_env():
        return UpdateCheckResult(
            current_version=current,
            latest_version=None,
            update_available=False,
        )

    resolved_cache = cache_path or get_update_cache_path()
    if not force:
        cached = _read_cached_check(resolved_cache, ttl_seconds)
        if cached is not None:
            return UpdateCheckResult(
                current_version=current,
                latest_version=cached,
                update_available=is_version_newer(cached, current),
                from_cache=True,
            )

    try:
        latest = fetch_latest_pypi_version(timeout=timeout, current_version=current)
        _write_cached_check(resolved_cache, latest)
        return UpdateCheckResult(
            current_version=current,
            latest_version=latest,
            update_available=is_version_newer(latest, current),
            from_cache=False,
        )
    except Exception as exc:
        return UpdateCheckResult(
            current_version=current,
            latest_version=None,
            update_available=False,
            from_cache=False,
            error=str(exc),
        )


def is_editable_install() -> bool:
    """Return True if running from a local git/editable installation."""
    if is_dev_mode():
        return True
    try:
        dist = metadata.distribution(PYPI_PACKAGE_NAME)
        direct_url_text = dist.read_text("direct_url.json")
        if direct_url_text:
            info = json.loads(direct_url_text)
            if info.get("dir_info", {}).get("editable"):
                return True
    except Exception:
        pass
    return False


def perform_self_update(
    target_version: Optional[str] = None,
    cache_path: Optional[Path] = None,
) -> SelfUpdateResult:
    """Upgrade ApexGrid in the active Python environment via ``pip``."""
    manual_cmd = f'"{sys.executable}" -m pip install --upgrade --no-cache-dir {PYPI_PACKAGE_NAME}'
    if is_editable_install():
        return SelfUpdateResult(
            success=False,
            message="Editable/developer repository checkout detected; self-update via pip is skipped.",
            manual_command="git pull",
        )

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--no-cache-dir",
        PYPI_PACKAGE_NAME,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as exc:
        return SelfUpdateResult(
            success=False,
            message=f"Could not launch pip updater: {exc}",
            manual_command=manual_cmd,
        )

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        summary = detail[-1] if detail else f"pip exited with code {proc.returncode}"
        return SelfUpdateResult(
            success=False,
            message=f"Automatic upgrade failed ({summary}). Run the command below after exiting:",
            manual_command=manual_cmd,
        )

    resolved_cache = cache_path or get_update_cache_path()
    if target_version:
        _write_cached_check(resolved_cache, target_version)

    return SelfUpdateResult(
        success=True,
        message="ApexGrid upgraded successfully. Please restart apexgrid to load the new version.",
        updated_to=target_version,
    )
