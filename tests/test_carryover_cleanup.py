import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from apexgrid.cli.menu import InteractiveMenu
from apexgrid.data.data_manager import DataManager
from apexgrid.data.grid_retriever import StartingGridRetriever
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.utils.paths import enable_fastf1_cache, get_fastf1_cache_metadata


def test_grid_retriever_refuses_stale_cache_unless_allowed(tmp_path, monkeypatch):
    retriever = StartingGridRetriever(root_dir=tmp_path)
    legacy_path = retriever._legacy_grid_cache_path("openf1", 2026, 1)
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text(json.dumps({
        "season": 2026,
        "round": 1,
        "circuit_key": "monza",
        "grid": [{"driver_number": 1, "position": 1}],
        "drivers": [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"}],
    }), encoding="utf-8")
    monkeypatch.setattr(retriever, "_fetch_openf1_live", lambda **_: None)

    df_blocked, _ = retriever._retrieve_openf1("monza", 2026, 1, "after_qualifying", expected_grid_size=1)
    assert df_blocked is None

    df_allowed, _ = retriever._retrieve_openf1(
        "monza", 2026, 1, "after_qualifying", expected_grid_size=1, allow_stale=True
    )
    assert df_allowed is not None
    assert df_allowed["Abbreviation"].iloc[0] == "VER"


def test_fastf1_cache_metadata_stamp(tmp_path):
    cache_path = enable_fastf1_cache(root_dir=tmp_path)
    assert (cache_path / "fastf1_cache_meta.json").is_file()
    meta = get_fastf1_cache_metadata(root_dir=tmp_path)
    assert meta is not None
    assert meta["schema_version"] == 1
    assert isinstance(meta["fastf1_version"], str) and meta["fastf1_version"]
    dm = DataManager(root_dir=tmp_path)
    status = dm.check_fastf1_cache_metadata()
    assert status["present"] is True
    assert status["is_compatible"] is True


def test_monte_carlo_defaults_and_resets_last_sim_finishes_on_error(tmp_path):
    sim = MonteCarloSimulator({"random_seed": 42}, root_dir=tmp_path)
    assert sim.n_simulations == 10000
    sim.last_sim_finishes = np.array([[1, 2]])
    with pytest.raises(ValueError, match="n_simulations"):
        sim.simulate(pd.DataFrame(), np.array([]), n_simulations=0)
    assert sim.last_sim_finishes.shape == (0, 0)


def test_pipeline_restores_state_on_failure_and_uses_configured_hybrid_weights(tmp_path):
    pipeline = RacePredictionPipeline(root_dir=tmp_path)
    pipeline.model_config["model_selection"]["fixed_rf_weight"] = 0.70
    pipeline.model_config["model_selection"]["fixed_xgb_weight"] = 0.30
    orig_cols = list(pipeline.model_trainer.feature_cols)
    orig_grid_size = pipeline.feature_engineer.expected_grid_size

    with (
        patch("apexgrid.data.calendar_service.CalendarService.get_event_by_round", return_value=type("E", (), {"round_number": 5, "circuit_key": "monza", "event_name": "Italian Grand Prix", "is_sprint": False})()),
        patch.object(pipeline, "_load_and_build_features", side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            pipeline.run(
                track_key="monza",
                year=2026,
                round_num=5,
                capabilities={"tire_degradation_modeling": True, "pit_strategy_simulator": True},
            )
    assert pipeline.feature_engineer.enable_tire_degradation is False
    assert pipeline.feature_engineer.enable_pit_strategy is False
    assert pipeline.feature_engineer.expected_grid_size == orig_grid_size
    assert list(pipeline.model_trainer.feature_cols) == orig_cols

    pipeline.dnf_hazard_model = object()
    ctx = {
        "year": 2026,
        "stage": "after_qualifying",
        "model_choice": "weekend_only",
        "custom_weights": None,
        "weekend_only": True,
        "track_profile": type("P", (), {"circuit_type": "permanent"})(),
    }
    data_ctx = {
        "starting_grid_df": None,
        "training_features": None,
        "target_features": pd.DataFrame([{"Abbreviation": "VER", "TeamName": "Red Bull", "GridPosition": 1}]),
        "effective_features": ["GridPosition"],
    }
    pipeline._fit_and_evaluate_models(ctx, data_ctx)
    assert pipeline.dnf_hazard_model is None


def test_discover_cache_data_namespaces_and_menu_fastf1_only(tmp_path, monkeypatch):
    cache_root = tmp_path / "data" / "cache"
    ff1_file = cache_root / "fastf1" / "http_cache.sqlite"
    grid_file = cache_root / "grids" / "2026" / "monza" / "round_1" / "after_qualifying" / "openf1.json"
    cal_file = cache_root / "calendar" / "schedule_2026.json"
    for p in (ff1_file, grid_file, cal_file):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    dm = DataManager(root_dir=tmp_path)
    assert dm.discover_cache_data(namespaces={"fastf1"}) == [ff1_file]
    assert set(dm.discover_cache_data(namespaces={"grids", "calendar"})) == {grid_file, cal_file}

    menu = InteractiveMenu(root_dir=tmp_path)
    monkeypatch.setattr("apexgrid.cli.menu.clear_screen", lambda: None)
    monkeypatch.setattr("apexgrid.cli.menu.print_banner", lambda *a, **kw: None)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *a, **kw: "1")
    monkeypatch.setattr("apexgrid.cli.menu.prompt_confirm", lambda *a, **kw: True)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_str", lambda *a, **kw: "")
    menu._handle_delete_cached_data()

    assert not ff1_file.exists()
    assert grid_file.exists()
    assert cal_file.exists()
