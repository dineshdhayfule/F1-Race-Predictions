import json
from pathlib import Path

from apexgrid.data.data_manager import DataManager
from apexgrid.utils.season_utils import get_active_season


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
