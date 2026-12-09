"""Tests for cached PyPI update checking and self-update CLI commands."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from apexgrid.cli.typer_app import app
from apexgrid.utils import update_check


def test_check_for_update_uses_fresh_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(update_check.DISABLE_ENV_VAR, raising=False)
    cache_file = tmp_path / "update_check.json"
    cache_file.write_text(
        json.dumps({"checked_at": time.time(), "latest_version": "1.5.0"}),
        encoding="utf-8",
    )

    res = update_check.check_for_update(current_version="1.4.0", cache_path=cache_file)
    assert res.from_cache is True
    assert res.latest_version == "1.5.0"
    assert res.update_available is True
    assert res.error is None


def test_check_for_update_fetches_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(update_check.DISABLE_ENV_VAR, raising=False)
    cache_file = tmp_path / "update_check.json"
    monkeypatch.setattr(
        update_check,
        "fetch_latest_pypi_version",
        lambda timeout=1.5, current_version="1.4.0": "1.6.0",
    )

    res = update_check.check_for_update(current_version="1.4.0", cache_path=cache_file)
    assert res.from_cache is False
    assert res.latest_version == "1.6.0"
    assert res.update_available is True
    assert cache_file.exists()
    cached = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cached["latest_version"] == "1.6.0"


def test_check_for_update_offline_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(update_check.DISABLE_ENV_VAR, raising=False)
    cache_file = tmp_path / "update_check.json"

    def _boom(*args: Any, **kwargs: Any) -> str:
        raise OSError("Network unreachable")

    monkeypatch.setattr(update_check, "fetch_latest_pypi_version", _boom)

    res = update_check.check_for_update(current_version="1.4.0", cache_path=cache_file)
    assert res.update_available is False
    assert res.latest_version is None
    assert res.error and "Network unreachable" in res.error


def test_check_for_update_respects_disable_env_unless_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(update_check.DISABLE_ENV_VAR, "1")
    cache_file = tmp_path / "update_check.json"
    monkeypatch.setattr(
        update_check,
        "fetch_latest_pypi_version",
        lambda timeout=1.5, current_version="1.4.0": "2.0.0",
    )

    skipped = update_check.check_for_update(current_version="1.4.0", cache_path=cache_file)
    assert skipped.update_available is False
    assert skipped.latest_version is None

    forced = update_check.check_for_update(
        current_version="1.4.0", force=True, cache_path=cache_file
    )
    assert forced.update_available is True
    assert forced.latest_version == "2.0.0"


def test_perform_self_update_skips_editable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update_check, "is_editable_install", lambda: True)
    outcome = update_check.perform_self_update(target_version="1.5.0")
    assert outcome.success is False
    assert outcome.manual_command == "git pull"


def test_perform_self_update_success_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(update_check, "is_editable_install", lambda: False)
    cache_file = tmp_path / "update_check.json"

    ok_proc = MagicMock(returncode=0, stdout="Successfully installed", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: ok_proc)
    ok = update_check.perform_self_update(target_version="1.5.0", cache_path=cache_file)
    assert ok.success is True
    assert ok.updated_to == "1.5.0"
    assert cache_file.exists()

    fail_proc = MagicMock(returncode=1, stdout="", stderr="PermissionError: apexgrid.exe locked")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: fail_proc)
    fail = update_check.perform_self_update(target_version="1.5.0", cache_path=cache_file)
    assert fail.success is False
    assert fail.manual_command is not None and "pip install --upgrade" in fail.manual_command


def test_cli_update_check_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        update_check,
        "get_update_cache_path",
        lambda: tmp_path / "update_check.json",
    )
    monkeypatch.setattr(
        update_check,
        "fetch_latest_pypi_version",
        lambda timeout=1.5, current_version="1.4.0": "9.9.9",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["update", "--check"])
    assert result.exit_code == 0
    assert "9.9.9" in result.stdout
    assert "apexgrid update" in result.stdout
