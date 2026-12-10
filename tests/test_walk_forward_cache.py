"""Tests for persistent disk-backed walk-forward OOF caching."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from apexgrid.pipeline.contracts import CapabilitiesSpec
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.services.storage import DiskCacheBackend
from apexgrid.utils.paths import get_walk_forward_cache_dir


def test_disk_cache_backend_round_trip_corruption_and_ttl(tmp_path):
    cache = DiskCacheBackend(tmp_path / "walk_forward")
    payload = {
        "rf_mae": 2.45,
        "rf_residuals": np.array([0.5, -1.25, 2.0], dtype=float),
        "team_residuals": {"Red Bull": np.array([0.1, -0.2])},
    }
    cache.set("wf:test1", payload, ttl_seconds=60.0)

    loaded = cache.get("wf:test1")
    assert loaded is not None
    assert loaded["rf_mae"] == 2.45
    assert isinstance(loaded["rf_residuals"], np.ndarray)
    np.testing.assert_allclose(loaded["rf_residuals"], payload["rf_residuals"])
    np.testing.assert_allclose(loaded["team_residuals"]["Red Bull"], payload["team_residuals"]["Red Bull"])

    # Corrupt file recovers gracefully (returns None and unlinks)
    cache_files = list((tmp_path / "walk_forward").glob("*.json"))
    assert len(cache_files) == 1
    cache_files[0].write_text("{corrupt-json", encoding="utf-8")
    assert cache.get("wf:test1") is None
    assert not cache_files[0].exists()

    # Expired TTL returns None
    cache.set("wf:expired", {"ok": True}, ttl_seconds=0.0)
    assert cache.get("wf:expired") is None

    # Clear removes entries
    cache.set("wf:keep", {"ok": True}, ttl_seconds=60.0)
    assert cache.clear() == 1
    assert cache.get("wf:keep") is None


def _sample_pipeline_inputs():
    train_df = pd.DataFrame([
        {
            "Round": r,
            "Abbreviation": f"D{i}",
            "TeamName": f"T{i % 2}",
            "ActualFinish": float(i + 1),
            "PaceEligible": 1,
            "DNFTarget": 0,
            "grid_norm": i / 4.0,
            "quali_pos_norm": i / 4.0,
        }
        for r in range(1, 5)
        for i in range(4)
    ])
    target_df = pd.DataFrame([
        {
            "Round": 5,
            "Abbreviation": f"D{i}",
            "TeamName": f"T{i % 2}",
            "GridPosition": float(i + 1),
            "ActualStartingGrid": float(i + 1),
            "grid_norm": i / 4.0,
            "quali_pos_norm": i / 4.0,
        }
        for i in range(4)
    ])
    return train_df, target_df


def test_walk_forward_disk_cache_hit_invalidation_and_bypass(isolated_root, monkeypatch):
    train_df, target_df = _sample_pipeline_inputs()
    stub_eval = {
        "validation_status": "CHRONOLOGICAL_WALK_FORWARD",
        "validation_method": "chronological_walk_forward",
        "is_out_of_sample": True,
        "selected_mae": 1.25,
        "best_model_name": "Validated Multi-Model",
        "selection_method": "Promoted Ensemble",
        "best_w_rf": 0.4,
        "best_w_xgb": 0.3,
        "best_w_ridge": 0.3,
        "best_residuals": np.array([0.2, -0.2, 0.4, -0.4]),
        "rf_residuals": np.array([0.1, -0.1]),
        "xgb_residuals": np.array([0.3, -0.3]),
        "ridge_residuals": np.array([0.2, -0.2]),
        "team_residuals": {"T0": np.array([0.1]), "T1": np.array([-0.1])},
        "ensemble_comparisons": [{"model_name": "Validated Multi-Model", "mae": 1.25}],
        "validation_rounds": [3, 4],
    }

    p1 = RacePredictionPipeline(root_dir=isolated_root)
    p1.model_evaluator.evaluate_walk_forward = MagicMock(return_value=stub_eval)
    p1.model_trainer.fit = MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock(), MagicMock(), np.array(["grid_norm"])))
    p1.predictor.predict_deterministic = MagicMock(return_value=(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])))

    ctx = {
        "year": 2026,
        "target_round": 5,
        "stage": "after_qualifying",
        "model_choice": "ensemble",
        "custom_weights": None,
        "weekend_only": False,
        "capabilities": CapabilitiesSpec(),
        "track_profile": MagicMock(circuit_type="permanent"),
    }
    data_ctx = {
        "effective_features": ["grid_norm", "quali_pos_norm"],
        "starting_grid_df": target_df,
        "training_features": train_df,
        "target_features": target_df,
    }

    # First run -> miss -> calls evaluate_walk_forward and writes disk cache
    p1._fit_and_evaluate_models(ctx, data_ctx)
    assert p1.model_evaluator.evaluate_walk_forward.call_count == 1
    wf_dir = get_walk_forward_cache_dir(isolated_root)
    assert len(list(wf_dir.glob("*.json"))) == 1

    # Second separate pipeline instance -> disk cache hit -> zero evaluate_walk_forward calls
    p2 = RacePredictionPipeline(root_dir=isolated_root)
    p2.model_evaluator.evaluate_walk_forward = MagicMock(return_value=stub_eval)
    p2.model_trainer.fit = MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock(), MagicMock(), np.array(["grid_norm"])))
    p2.predictor.predict_deterministic = MagicMock(return_value=(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])))
    res2 = p2._fit_and_evaluate_models(ctx, data_ctx)
    assert p2.model_evaluator.evaluate_walk_forward.call_count == 0
    assert isinstance(res2["residuals"], np.ndarray)

    # Parameter change (stage) invalidates key -> cache miss
    ctx_fp1 = {**ctx, "stage": "after_fp1"}
    p2._fit_and_evaluate_models(ctx_fp1, data_ctx)
    assert p2.model_evaluator.evaluate_walk_forward.call_count == 1

    # Data change invalidates key -> cache miss
    modified_train = train_df.copy()
    modified_train.loc[0, "ActualFinish"] = 9.0
    p2._fit_and_evaluate_models(ctx, {**data_ctx, "training_features": modified_train})
    assert p2.model_evaluator.evaluate_walk_forward.call_count == 2

    # Env bypass skips cache read/write
    monkeypatch.setenv("APEXGRID_NO_WF_CACHE", "1")
    p2._fit_and_evaluate_models(ctx, data_ctx)
    assert p2.model_evaluator.evaluate_walk_forward.call_count == 3


def test_disk_cache_dataframe_roundtrip(tmp_path):
    cache = DiskCacheBackend(tmp_path / "features")
    df = pd.DataFrame(
        {
            "Abbreviation": ["VER", "NOR", "LEC"],
            "Round": [1, 1, 2],
            "grid_norm": [0.05, np.nan, 0.15],
            "is_rookie": [False, False, True],
        },
        index=[10, 20, 30],
    )
    cache.set("feat_df", df, ttl_seconds=60.0)
    reloaded = DiskCacheBackend(tmp_path / "features").get("feat_df")
    assert isinstance(reloaded, pd.DataFrame)
    pd.testing.assert_frame_equal(reloaded, df)


def test_training_features_cache_key_invalidation(isolated_root):
    p = RacePredictionPipeline(root_dir=isolated_root)
    races = pd.DataFrame({"Round": [1, 2], "Abbreviation": ["VER", "NOR"], "Position": [1, 2]})
    qualis = pd.DataFrame({"Round": [1, 2], "Abbreviation": ["VER", "NOR"], "Position": [1, 2]})
    sess = {1: {"fp1": pd.DataFrame({"Abbreviation": ["VER"], "LapTime": [90.1]})}}

    k_base = p._training_features_cache_key(
        year=2026,
        train_rounds=[1, 2],
        used_cross_season=False,
        stage="after_qualifying",
        capabilities=CapabilitiesSpec(),
        expected_grid_size=22,
        races_df=races,
        season_qualis_df=qualis,
        sessions_by_round=sess,
    )
    k_same = p._training_features_cache_key(
        year=2026,
        train_rounds=[1, 2],
        used_cross_season=False,
        stage="after_qualifying",
        capabilities=CapabilitiesSpec(),
        expected_grid_size=22,
        races_df=races.copy(),
        season_qualis_df=qualis.copy(),
        sessions_by_round={1: {"fp1": sess[1]["fp1"].copy()}},
    )
    assert k_base == k_same

    # Any stage, round, or raw data change produces a different key
    k_stage = p._training_features_cache_key(
        year=2026,
        train_rounds=[1, 2],
        used_cross_season=False,
        stage="pre_fp1",
        capabilities=CapabilitiesSpec(),
        expected_grid_size=22,
        races_df=races,
        season_qualis_df=qualis,
        sessions_by_round=sess,
    )
    assert k_stage != k_base

    modified_races = races.copy()
    modified_races.loc[0, "Position"] = 5
    k_data = p._training_features_cache_key(
        year=2026,
        train_rounds=[1, 2],
        used_cross_season=False,
        stage="after_qualifying",
        capabilities=CapabilitiesSpec(),
        expected_grid_size=22,
        races_df=modified_races,
        season_qualis_df=qualis,
        sessions_by_round=sess,
    )
    assert k_data != k_base


def test_disk_cache_prunes_expired_and_evicts_lru_over_bounds(tmp_path):
    import time

    cache = DiskCacheBackend(tmp_path / "lru_cache", max_bytes=1024 * 1024, max_entries=2)
    cache.set("expired_key", {"x": 1}, ttl_seconds=-1.0)
    cache.set("k1", {"x": 1}, ttl_seconds=60.0)
    time.sleep(0.02)
    cache.set("k2", {"x": 2}, ttl_seconds=60.0)

    # Touch k1 so k2 becomes least-recently-used.
    time.sleep(0.02)
    assert cache.get("k1") == {"x": 1}

    # Adding k3 prunes expired_key and evicts k2 (oldest mtime) to stay within max_entries=2.
    time.sleep(0.02)
    cache.set("k3", {"x": 3}, ttl_seconds=60.0)

    assert cache.get("expired_key") is None
    assert cache.get("k1") == {"x": 1}
    assert cache.get("k2") is None
    assert cache.get("k3") == {"x": 3}
