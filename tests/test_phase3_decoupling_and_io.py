"""Phase 3 tests: CLI decoupling, stderr logging, non-TTY hygiene, caching, and atomic I/O."""

import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from apexgrid.cli import history_commands, terminal_ui
from apexgrid.data.data_loader import DataLoader
from apexgrid.data.data_manager import DataManager
from apexgrid.data.deletion_audit import DeletionAuditLogger
from apexgrid.historical.api_client import HistoricalAPIClient
from apexgrid.services import EvaluationService, ReadinessAuditService, StageAvailabilityService
from apexgrid.utils.json_cache import atomic_write_csv, read_static_json_cached


def test_logging_utils_decoupled_from_cli_and_writes_to_stderr():
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys, apexgrid.utils.logging_utils as lu; "
        "assert 'apexgrid.cli.terminal_ui' not in sys.modules; "
        "log = lu.get_logger('phase3_probe'); "
        "log.info('probe_stderr_only')"
    )
    env = {**os.environ, "PYTHONPATH": src_root}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert proc.stdout == ""
    assert "probe_stderr_only" in proc.stderr


def test_non_tty_clear_screen_and_no_frozen_active_season(monkeypatch):
    called = []
    monkeypatch.setattr(os, "system", lambda cmd: called.append(cmd))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    terminal_ui.clear_screen()
    assert called == []
    assert not hasattr(history_commands, "_ACTIVE_SEASON")
    assert logging.getLogger("phase3_probe").level in (logging.NOTSET, logging.INFO)


def test_headless_services_return_structured_dtos(isolated_root):
    svc = StageAvailabilityService(
        availability_checker=lambda **kw: "YES" if kw["session_name"] == "fp1" else "NO",
        timestamp_lookup=lambda ev, slug: "2026-03-15T10:00:00Z",
    )
    ev = SimpleNamespace(event_name="Australian Grand Prix", circuit_name="Melbourne", event_date="2026-03-15")
    dtos = svc.get_stages(ev, 2026, 1, "melbourne", is_sprint=False, is_online=False)
    assert dtos[0].key == "pre_fp1" and dtos[0].selectable is True
    assert dtos[1].key == "after_fp1" and dtos[1].status == "YES" and dtos[1].selectable is True
    assert dtos[2].key == "after_fp2" and dtos[2].status == "NO" and dtos[2].selectable is False

    loader = DataLoader(root_dir=isolated_root)
    audit_svc = ReadinessAuditService(loader)
    dto = audit_svc.audit("melbourne", 2026, 1, "pre_fp1", is_sprint=False, weekend_only=True)
    assert dto.is_ready is True
    assert dto.items[0].status == "OK"

    pred_path = isolated_root / "outputs" / "melbourne_2026_pred.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"Abbreviation": "VER", "TeamName": "Red Bull Racing", "ExpectedFinish": 1.2, "PredictedPosition": 1, "Top3Probability": 90.0, "DNFProbability": 5.0},
        {"Abbreviation": "NOR", "TeamName": "McLaren", "ExpectedFinish": 2.1, "PredictedPosition": 2, "Top3Probability": 80.0, "DNFProbability": 5.0},
    ]).to_csv(pred_path, index=False)
    actual_df = pd.DataFrame([
        {"Abbreviation": "VER", "Position": 1, "Status": "Finished"},
        {"Abbreviation": "NOR", "Position": 2, "Status": "Finished"},
    ])
    eval_dto = EvaluationService(loader).evaluate_saved_predictions(pred_path, "melbourne", 2026, actual_df=actual_df)
    assert eval_dto.metrics["mae_predicted"] == 0.0
    assert len(eval_dto.comparison_df) == 2


def test_dataloader_reuses_services_and_shared_rate_limiter_and_atomic_io(isolated_root):
    loader = DataLoader(root_dir=isolated_root)
    cs1 = loader.calendar_service
    cs2 = loader.calendar_service
    gr1 = loader.grid_retriever
    gr2 = loader.grid_retriever
    assert cs1 is cs2
    assert gr1 is gr2

    c1 = HistoricalAPIClient()
    c2 = HistoricalAPIClient()
    assert c1.rate_limiter is c2.rate_limiter

    cfg_path = isolated_root / "config" / "settings.json"
    d1 = read_static_json_cached(cfg_path)
    d2 = read_static_json_cached(cfg_path)
    assert d1 == d2 and "paths" in d1

    csv_dest = isolated_root / "outputs" / "atomic_test.csv"
    atomic_write_csv(pd.DataFrame([{"a": 1}]), csv_dest)
    assert csv_dest.exists()
    assert list(csv_dest.parent.glob("*.tmp")) == []

    audit_log = DeletionAuditLogger(root_dir=isolated_root)

    def write_entry(i: int):
        audit_log.log_operation(
            operation_type=f"op_{i}",
            files_identified=[],
            files_deleted=[],
            files_excluded=[],
            failed_deletions=[],
            storage_reclaimed_bytes=i,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_entry, range(24)))

    lines = audit_log.log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 24
    parsed = [json.loads(line) for line in lines]
    assert {row["operation_type"] for row in parsed} == {f"op_{i}" for i in range(24)}


def test_discover_and_delete_historical_circuit_data(isolated_root):
    hist_monza = isolated_root / "data" / "raw" / "tracks" / "monza" / "history"
    hist_monza.mkdir(parents=True, exist_ok=True)
    (hist_monza / "monza_2023_race.csv").write_text("Round,Abbreviation,Position\n1,VER,1\n", encoding="utf-8")
    (hist_monza / "monza_2023_qualifying.csv").write_text("Round,Abbreviation,Position\n1,VER,1\n", encoding="utf-8")

    hist_spa = isolated_root / "data" / "raw" / "tracks" / "spa" / "history"
    hist_spa.mkdir(parents=True, exist_ok=True)
    (hist_spa / "spa_2023_race.csv").write_text("Round,Abbreviation,Position\n1,VER,1\n", encoding="utf-8")

    dm = DataManager(root_dir=isolated_root)
    monza_quali = dm.discover_historical_circuit_data(track_key="monza", categories=["qualifying"])
    assert [p.name for p in monza_quali["qualifying"]] == ["monza_2023_qualifying.csv"]

    plan = dm.build_deletion_preview(
        monza_quali["qualifying"],
        operation_name="Delete Historical Circuit Data (monza)",
        include_historical=True,
        operation_type="historical_circuit",
    )
    rejected = dm.execute_deletion_plan(plan, confirmed=True, confirmation_phrase="WRONG")
    assert rejected["status"] == "REJECTED"
    assert (hist_monza / "monza_2023_qualifying.csv").exists()

    deleted = dm.execute_deletion_plan(plan, confirmed=True, confirmation_phrase="DELETE HISTORICAL DATA")
    assert deleted["status"] == "COMPLETED"
    assert not (hist_monza / "monza_2023_qualifying.csv").exists()
    assert (hist_monza / "monza_2023_race.csv").exists()
    assert (hist_spa / "spa_2023_race.csv").exists()
