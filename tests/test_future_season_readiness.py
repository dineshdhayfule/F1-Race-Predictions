"""Tests for zero-annual-upgrade future-season readiness (2027+)."""

from unittest.mock import patch

import pandas as pd

from apexgrid.cli.terminal_ui import get_team_colors
from apexgrid.data.data_loader import DataLoader
from apexgrid.data.roster_resolver import RosterResolver
from apexgrid.features.weather_features import WeatherModel
from apexgrid.utils.driver_mapping import DRIVER_CATALOG, normalize_driver_code, register_drivers_from_df
from apexgrid.utils.season_utils import get_active_season, load_cross_season_training_context
from apexgrid.utils.team_mapping import normalize_team_name, register_teams_from_df


def test_cross_season_fallback_for_round_1_and_early_rounds(isolated_root):
    prev_dir = isolated_root / "data" / "raw" / "season" / "2026"
    prev_dir.mkdir(parents=True, exist_ok=True)

    for rnd in range(1, 5):
        race_df = pd.DataFrame(
            [
                {"Round": rnd, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "GridPosition": 1, "Status": "Finished"},
                {"Round": rnd, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2, "GridPosition": 2, "Status": "Finished"},
            ]
        )
        quali_df = pd.DataFrame(
            [
                {"Round": rnd, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1},
                {"Round": rnd, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2},
            ]
        )
        race_df.to_csv(prev_dir / f"2026_round_{rnd}_race.csv", index=False)
        quali_df.to_csv(prev_dir / f"2026_round_{rnd}_qualifying.csv", index=False)

    loader = DataLoader(root_dir=isolated_root)
    races_df, qualis_df, _, train_rounds, eff_target, used_cross = load_cross_season_training_context(
        loader, year=2027, target_round=1
    )
    assert used_cross is True
    assert train_rounds == [1, 2, 3, 4]
    assert eff_target == 5
    assert len(races_df) == 8
    assert not qualis_df.empty


def test_dataloader_unlisted_circuit_falls_back_to_profile(isolated_root):
    loader = DataLoader(root_dir=isolated_root)
    info = loader.get_track_info("portimao_2027")
    assert info["circuit_type"] in {"permanent", "street", "temporary"}
    assert info["laps"] > 0
    assert info["track_length_km"] > 0


def test_dynamic_grid_size_and_auto_learned_drivers_and_teams():
    df = pd.DataFrame(
        [
            {"Abbreviation": f"D{i:02d}", "FullName": f"Driver {i}", "TeamName": f"Future Motorsport {i % 12} F1 Team", "DriverNumber": 40 + i}
            for i in range(1, 25)
        ]
    )
    inferred = RosterResolver.get_expected_grid_size(2027, 1, observed_dfs=[df])
    assert inferred == 24

    register_drivers_from_df(df)
    register_teams_from_df(df)
    assert "D24" in DRIVER_CATALOG
    assert normalize_driver_code("Driver 24") == "D24"
    assert normalize_team_name("Future Motorsport 1 F1 Team") == "Future Motorsport 1 F1 Team"


def test_data_driven_wet_weather_skill_and_ui_fallback():
    races = pd.DataFrame(
        [
            {"Abbreviation": "ROOK", "Position": 4, "GridPosition": 10, "rain_detected": 1.0},
            {"Abbreviation": "ROOK", "Position": 5, "GridPosition": 11, "rain_detected": 1.0},
            {"Abbreviation": "ROOK", "Position": 10, "GridPosition": 10, "rain_detected": 0.0},
        ]
    )
    bonuses = WeatherModel.compute_driver_wet_bonuses(races)
    assert "ROOK" in bonuses
    assert bonuses["ROOK"] < 0.0

    colors = get_team_colors("Future Motorsport 2027")
    assert colors is not None
    assert len(colors) == 2
    assert colors[0].startswith("#")


def test_collect_track_discovers_years_up_to_active_season(isolated_root):
    from apexgrid.data import collect_track

    with patch("apexgrid.utils.season_utils.get_active_season", return_value=2027):
        with patch("apexgrid.utils.paths.enable_fastf1_cache", return_value=None):
            with patch.object(collect_track, "get_event_by_track_id", side_effect=RuntimeError("offline")):
                res = collect_track.collect_historical_track_data("monza", output_dir=isolated_root / "tracks_hist")
                assert res["track"] == "monza"
                assert any("2027" in s for s in res["skips"])
                assert any("2026" in s for s in res["skips"])


def test_check_py_uses_active_season():
    import importlib.util
    from pathlib import Path

    import pytest

    check_path = Path(__file__).resolve().parents[1] / "check.py"
    if not check_path.exists():
        pytest.skip("check.py is not present in this checkout")
    spec = importlib.util.spec_from_file_location("check", check_path)
    assert spec is not None and spec.loader is not None
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)

    assert check._default_active_year() == get_active_season()
