"""Unmocked regression tests for Batch 1 & 2 audit fixes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apexgrid.data.calendar_service import CalendarService
from apexgrid.data.data_validator import DataValidator
from apexgrid.data.grid_retriever import StartingGridRetriever
from apexgrid.features.build_features import FeatureEngineer
from apexgrid.features.race_pace import extract_stints_from_laps
from apexgrid.features.season_features import compute_season_driver_stats
from apexgrid.features.weekend_features import build_sprint_race_features
from apexgrid.models.evaluate import ModelEvaluator
from apexgrid.models.predict import Predictor
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.utils.circuit_mapping import resolve_circuit_key


ROOT = Path(__file__).resolve().parents[1]


def test_strategy_config_has_no_duplicate_jeddah_key():
    raw_text = (ROOT / "src" / "apexgrid" / "config" / "strategy_config.json").read_text(encoding="utf-8")
    assert raw_text.count('"jeddah":') == 1


def test_madrid_vs_barcelona_disambiguation():
    service = CalendarService(root_dir=ROOT)
    tracks_cfg = json.loads((ROOT / "src" / "apexgrid" / "config" / "tracks.json").read_text(encoding="utf-8"))["tracks"]

    assert service._resolve_event_circuit_key(
        event_name="Spanish Grand Prix",
        official_name="Formula 1 Spanish Grand Prix 2026",
        country="Spain",
        location="Madrid",
        tracks_cfg=tracks_cfg,
    ) == "madrid"
    assert resolve_circuit_key("Barcelona", root_dir=ROOT) == "barcelona"
    assert resolve_circuit_key("Spain", root_dir=ROOT) != "barcelona"


def test_openf1_and_historical_grid_contiguity_with_gaps_and_pit_lane():
    retriever = StartingGridRetriever(root_dir=ROOT)
    # Physical grid gap (P2 missing) + pit-lane starter
    data = {
        "grid": [
            {"driver_number": 1, "position": 1},
            {"driver_number": 4, "position": 3},
            {"driver_number": 16, "position": None, "is_pit_lane_start": 1},
        ],
        "drivers": [
            {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"},
            {"driver_number": 4, "name_acronym": "NOR", "team_name": "McLaren"},
            {"driver_number": 16, "name_acronym": "LEC", "team_name": "Ferrari"},
        ],
    }
    df = retriever._openf1_to_dataframe(data, expected_grid_size=4)
    assert df is not None
    assert df["simulation_start_rank"].tolist() == [1.0, 2.0, 3.0]
    assert df["grid_norm"].max() <= 1.0
    valid, errors = retriever.validate_grid_dataframe(df, expected_grid_size=4)
    assert valid, errors


def test_data_validator_allows_pit_lane_and_reduced_grid():
    train_df = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1, "GridPosition": 1, "races_completed": 0},
        {"Round": 1, "Abbreviation": "NOR", "ActualFinish": 15, "GridPosition": 0, "races_completed": 0},
    ])
    ok_train, errs_train = DataValidator.validate_training_dataset(train_df, expected_grid_size=20)
    assert ok_train, errs_train

    target_df = pd.DataFrame([
        {"Abbreviation": "VER", "ActualStartingGrid": 1, "simulation_start_rank": 1, "is_pit_lane_start": 0},
        {"Abbreviation": "NOR", "ActualStartingGrid": np.nan, "simulation_start_rank": 2, "is_pit_lane_start": 1},
    ])
    ok_tgt, errs_tgt = DataValidator.validate_target_grid(target_df, expected_grid_size=3)
    assert ok_tgt, errs_tgt


def test_pit_lane_zero_grid_not_treated_as_pole_in_season_and_sprint():
    prior = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "Position": 10, "GridPosition": 0, "Points": 1, "Status": "Finished"},
    ])
    stats = compute_season_driver_stats(prior, default_pos=12.0)
    assert stats["VER"]["recent_grid"] > 1.0
    assert stats["VER"]["avg_grid"] > 1.0

    sprint = pd.DataFrame([
        {"Abbreviation": "VER", "Position": 15, "GridPosition": 0},
        {"Abbreviation": "NOR", "Position": 1, "GridPosition": 1},
    ])
    s_feats = build_sprint_race_features(sprint, ["VER", "NOR"])
    ver_delta = s_feats.loc[s_feats["Abbreviation"] == "VER", "sprint_pos_delta"].iloc[0]
    assert ver_delta < 0  # started from back (2) and finished P15 -> lost positions


def test_extract_stints_handles_nan_stint_and_compound():
    laps = pd.DataFrame([
        {"Driver": "VER", "LapNumber": i, "LapTimeSeconds": 85.0, "Stint": np.nan, "Compound": np.nan}
        for i in range(1, 6)
    ])
    stints = extract_stints_from_laps(laps, min_consecutive_laps=4)
    assert len(stints) == 1
    assert stints[0]["lap_count"] == 5


@pytest.mark.slow
def test_evaluate_walk_forward_clips_ridge_and_matches_overtaking_ease():
    rows = []
    # Linear relationship with extreme outlier in round 4 to force Ridge extrapolation if unclipped
    for r in range(1, 5):
        for i, drv in enumerate(["VER", "NOR", "LEC", "PIA"], start=1):
            feat = float(i) if r < 4 else float(i * 100)
            rows.append({
                "Round": r,
                "Abbreviation": drv,
                "TeamName": "TeamA" if i <= 2 else "TeamB",
                "ActualFinish": float(i),
                "PaceEligible": 1,
                "GridPosition": float(i),
                "simulation_start_rank": float(i),
                "circuit_overtaking_ease": 0.10,
                "circuit_type": "permanent",
                "f": feat,
            })
    df = pd.DataFrame(rows)
    cfg = {
        "features": ["f"],
        "random_seed": 42,
        "expected_grid_size": 4,
        "validation": {"min_train_rounds": 3, "min_train_samples": 6},
        "models": {"ridge": {"alpha": 0.01}},
        "blending": {
            "ml_weight": 0.65,
            "grid_weight": 0.35,
            "circuit_aware": True,
            "circuit_weights": {"permanent": {"grid_weight": 0.35, "ml_weight": 0.65}},
        },
    }
    evaluator = ModelEvaluator(cfg)
    res = evaluator.evaluate_walk_forward(df, stage="after_qualifying", apply_grid_blending=True)
    ridge_preds = np.array(res["round_predictions"]["100% Ridge"])
    assert (ridge_preds >= 1.0).all()
    assert (ridge_preds <= 4.0).all()


def test_hybrid_mode_uses_own_residuals_not_winner_residuals(monkeypatch):
    pipeline = RacePredictionPipeline(root_dir=ROOT)
    eval_stub = {
        "validation_rounds": [4, 5],
        "is_out_of_sample": True,
        "validation_status": "CHRONOLOGICAL_WALK_FORWARD",
        "best_model_name": "100% Ridge",
        "best_mae": 1.0,
        "selected_residuals": np.array([9.0, 9.0]),
        "actuals": np.array([1.0, 2.0]),
        "round_predictions": {
            "100% Ridge": [10.0, 11.0],
            "60% RF / 40% XGB": [1.5, 2.5],
        },
        "ensemble_comparisons": [
            {"model_name": "60% RF / 40% XGB", "rf_weight": 0.60, "xgb_weight": 0.40, "mae": 0.5},
        ],
        "empirical_dnf_rate": 0.10,
        "team_residuals": {},
    }
    monkeypatch.setattr(pipeline.model_evaluator, "evaluate_walk_forward", lambda *a, **k: eval_stub)
    monkeypatch.setattr(pipeline.model_trainer, "fit", lambda *a, **k: (None, None, None, None))
    monkeypatch.setattr(pipeline.predictor, "predict_deterministic", lambda *a, **k: (pd.DataFrame(), np.array([1.0, 2.0])))

    class _NoDNF:
        def fit(self, *a, **k):
            raise ValueError("skip")

    monkeypatch.setattr("apexgrid.pipeline.race_prediction_pipeline.DNFHazardModel", lambda **k: _NoDNF())
    from apexgrid.features.track_profile_resolver import TrackProfile

    ctx = {
        "year": 2026,
        "stage": "after_qualifying",
        "model_choice": "hybrid",
        "custom_weights": None,
        "weekend_only": False,
        "track_profile": TrackProfile("bahrain", "Bahrain", "permanent", 57, 5.4, 15, 0.68),
    }
    data_ctx = {
        "starting_grid_df": None,
        "training_features": pd.DataFrame({"Round": [1], "ActualFinish": [1]}),
        "target_features": pd.DataFrame({"Abbreviation": ["VER", "NOR"]}),
        "effective_features": ["f"],
    }
    model_ctx = pipeline._fit_and_evaluate_models(ctx, data_ctx)
    np.testing.assert_allclose(model_ctx["residuals"], np.array([-0.5, -0.5]))


def test_validate_target_grid_rejects_non_finite_values():
    for bad_val in (float("inf"), -float("inf")):
        df_phys = pd.DataFrame({"Abbreviation": ["VER"], "GridPosition": [bad_val]})
        ok, errs = DataValidator.validate_target_grid(df_phys)
        assert ok is False
        assert any("non-finite" in e or "missing" in e for e in errs)

        df_sim = pd.DataFrame({"Abbreviation": ["VER"], "simulation_start_rank": [bad_val]})
        ok_sim, errs_sim = DataValidator.validate_target_grid(df_sim)
        assert ok_sim is False
        assert any("non-finite" in e or "missing" in e for e in errs_sim)


def test_compute_driver_race_pace_does_not_mutate_input_stints():
    from apexgrid.features.race_pace import compute_driver_race_pace

    stints = [
        {
            "driver": "VER",
            "session": "fp2",
            "stint_number": 1,
            "compound": "MEDIUM",
            "lap_count": 10,
            "mean_lap": 90.0,
            "median_lap": 90.0,
            "std_lap": 0.2,
            "fuel_adj_mean_lap": 90.15,
            "deg_slope": 0.05,
            "raw_lap_times": [90.0] * 10,
        }
    ]
    snapshot = dict(stints[0])
    compute_driver_race_pace(stints, ["VER"])
    assert stints[0] == snapshot
    assert "_eff_weight" not in stints[0]


def test_compute_grid_position_delta():
    from apexgrid.cli.menu_helpers import compute_grid_position_delta

    assert compute_grid_position_delta(grid_raw=np.nan, prov_raw=6, raw_pit=0, pred_pos=3) == 3
    assert compute_grid_position_delta(grid_raw=4, prov_raw=np.nan, raw_pit=0, pred_pos=7) == -3
    assert compute_grid_position_delta(grid_raw=2, prov_raw=np.nan, raw_pit=0, pred_pos=2) == 0
    assert compute_grid_position_delta(grid_raw=np.nan, prov_raw=5, raw_pit=1, pred_pos=10) is None
