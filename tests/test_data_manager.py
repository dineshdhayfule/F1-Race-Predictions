import json
from pathlib import Path

import pytest

from apexgrid.data.data_manager import DataManager
from apexgrid.data.data_loader import DataLoader
from apexgrid.utils.season_utils import get_active_season


def test_safe_read_csv_distinguishes_empty_and_malformed_required_files(tmp_path):
    empty = tmp_path / "empty.csv"
    malformed = tmp_path / "malformed.csv"
    empty.write_text("", encoding="utf-8")
    malformed.write_text('a,b\n1,"unterminated\n', encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        DataLoader.safe_read_csv(empty, strict=True)
    with pytest.raises(ValueError, match="Malformed"):
        DataLoader.safe_read_csv(malformed, strict=True)


def test_synthetic_workspace_discovery(tmp_path):
    ws = tmp_path / "repo"
    (ws / "data" / "cache").mkdir(parents=True)
    (ws / "outputs").mkdir(parents=True)
    (ws / "config").mkdir(parents=True)
    (ws / "config" / "tracks.json").write_text(json.dumps({"tracks": {}}), encoding="utf-8")
    manager = DataManager(root_dir=ws)
    cache = manager.discover_cache_data()
    assert isinstance(cache, list)


def test_historical_data_is_not_selected_by_default(tmp_path):
    manager = DataManager(root_dir=tmp_path)
    active_year = get_active_season()
    historical_file = tmp_path / "data" / "raw" / "season" / str(active_year - 1) / f"{active_year - 1}_round_1_race.csv"
    current_file = tmp_path / "data" / "raw" / "season" / str(active_year) / f"{active_year}_round_1_race.csv"
    historical_file.parent.mkdir(parents=True)
    current_file.parent.mkdir(parents=True)
    historical_file.write_text("Driver,Position\nVER,1\n", encoding="utf-8")
    current_file.write_text("Driver,Position\nNOR,1\n", encoding="utf-8")

    discovered = manager.discover_collected_datasets(categories=["race"], include_historical=False)
    assert discovered["race"] == [current_file]

    preview = manager.build_deletion_preview(
        [historical_file, current_file],
        operation_name="Delete Collected Datasets",
        include_historical=False,
        operation_type="collected",
    )
    assert preview["target_files"] == [current_file.resolve()]
    assert any("historical" in reason.lower() for _, reason in preview["excluded_files"])


def test_preview_does_not_delete_files(tmp_path):
    manager = DataManager(root_dir=tmp_path)
    plan = manager.build_deletion_preview([], operation_name="Preview", include_historical=False)
    assert plan["file_count"] == 0


def test_delete_preview_requires_historical_opt_in(tmp_path):
    manager = DataManager(root_dir=tmp_path)
    plan = manager.build_deletion_preview([], operation_name="Preview", include_historical=False)
    assert plan["historical_included"] is False


def test_discovery_uses_configured_dataset_and_output_directories(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(json.dumps({
        "paths": {
            "raw_data_dir": "warehouse/raw",
            "processed_data_dir": "warehouse/processed",
            "outputs_dir": "reports",
        }
    }), encoding="utf-8")
    manager = DataManager(root_dir=tmp_path)
    active_year = get_active_season()
    raw_season = tmp_path / "warehouse" / "raw" / "season"
    current_file = raw_season / str(active_year) / f"{active_year}_round_1_race.csv"
    historical_file = raw_season / str(active_year - 1) / f"{active_year - 1}_round_1_race.csv"
    processed_file = (
        tmp_path / "warehouse" / "processed" / "season" / str(active_year)
        / f"{active_year}_round_1_features.csv"
    )
    output_file = tmp_path / "reports" / "bahrain" / f"prediction_{active_year}.csv"
    for path in (current_file, historical_file, processed_file, output_file):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Abbreviation,Position\nVER,1\n", encoding="utf-8")

    races = manager.discover_collected_datasets(
        categories=["race"], year=active_year
    )["race"]
    processed = manager.discover_collected_datasets(
        categories=["processed"], year=active_year
    )["processed"]

    assert races == [current_file]
    assert manager.is_protected(historical_file)[0]
    assert processed == [processed_file]
    assert manager.discover_prediction_outputs(year=active_year) == [output_file]


def test_deletion_plan_rejects_empty_or_incomplete_approved_paths(tmp_path):
    manager = DataManager(root_dir=tmp_path)
    first = tmp_path / "outputs" / "first.csv"
    second = tmp_path / "outputs" / "second.csv"
    first.parent.mkdir()
    first.write_text("data", encoding="utf-8")
    second.write_text("data", encoding="utf-8")

    empty_paths = manager.execute_deletion_plan(
        {"target_files": [first], "target_paths": []},
        confirmed=True,
    )
    partial_paths = manager.execute_deletion_plan(
        {
            "target_files": [first, second],
            "target_paths": ["outputs/first.csv"],
        },
        confirmed=True,
    )

    assert empty_paths["status"] == "REJECTED"
    assert partial_paths["status"] == "REJECTED"
    assert first.exists()
    assert second.exists()
