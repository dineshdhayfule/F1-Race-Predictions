"""Regression tests for Phase 1 correctness and leakage remediation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from apexgrid.data.collect_season import validate_and_format_practice_laps
from apexgrid.data.data_loader import DataLoader
from apexgrid.features.build_features import FeatureEngineer, load_prior_circuit_history
from apexgrid.features.season_features import build_season_form
from apexgrid.models.train import compute_race_sample_weights
from apexgrid.pipeline.qualifying_pipeline import _coerce_numeric_features
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.simulation.race_control_model import RaceControlModel


def test_pipeline_preserves_season_qualis_for_training_and_pre_quali(isolated_root, monkeypatch):
    """Ensure target_quali_df never shadows season_qualis_df in _load_and_build_features."""
    pipeline = RacePredictionPipeline(root_dir=isolated_root)

    season_races = pd.DataFrame([
        {"Year": 2026, "Round": 1, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "GridPosition": 1, "Status": "Finished", "Points": 25.0, "Race": "Bahrain Grand Prix"},
        {"Year": 2026, "Round": 1, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2, "GridPosition": 2, "Status": "Finished", "Points": 18.0, "Race": "Bahrain Grand Prix"},
        {"Year": 2026, "Round": 2, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "GridPosition": 1, "Status": "Finished", "Points": 25.0, "Race": "Saudi Arabian Grand Prix"},
        {"Year": 2026, "Round": 2, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2, "GridPosition": 2, "Status": "Finished", "Points": 18.0, "Race": "Saudi Arabian Grand Prix"},
    ])
    season_qualis = pd.DataFrame([
        {"Year": 2026, "Round": 1, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "Q1": 89.0},
        {"Year": 2026, "Round": 1, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2, "Q1": 89.2},
        {"Year": 2026, "Round": 2, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "Q1": 88.0},
        {"Year": 2026, "Round": 2, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2, "Q1": 88.3},
    ])
    target_quali = pd.DataFrame([
        {"Year": 2026, "Round": 3, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 2, "Q1": 76.5},
        {"Year": 2026, "Round": 3, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 1, "Q1": 76.3},
    ])

    monkeypatch.setattr(
        "apexgrid.pipeline.race_prediction_pipeline.load_cross_season_training_context",
        lambda loader, year, target_round: (season_races, season_qualis, {1: {}, 2: {}}, [1, 2], 3, False),
    )
    monkeypatch.setattr(pipeline.data_loader, "load_weekend_sessions", lambda **kwargs: {"fp1": None, "fp2": None, "fp3": None})
    monkeypatch.setattr(pipeline.data_loader, "load_target_qualifying", lambda *args, **kwargs: target_quali)
    monkeypatch.setattr(
        pipeline.data_loader,
        "load_starting_grid",
        lambda **kwargs: (
            pd.DataFrame([
                {"Abbreviation": "NOR", "TeamName": "McLaren", "QualifyingPosition": 1, "ActualStartingGrid": 1, "simulation_start_rank": 1, "is_pit_lane_start": 0, "StartingGridStatus": "CLASSIFIED", "GridPenalty": 0, "grid_penalty_places": 0, "grid_vs_quali_delta": 0},
                {"Abbreviation": "VER", "TeamName": "Red Bull Racing", "QualifyingPosition": 2, "ActualStartingGrid": 2, "simulation_start_rank": 2, "is_pit_lane_start": 0, "StartingGridStatus": "CLASSIFIED", "GridPenalty": 0, "grid_penalty_places": 0, "grid_vs_quali_delta": 0},
            ]),
            {"provenance": "official_manifest", "publication_status": "FINAL", "document_reference": "Doc 1"},
        ),
    )

    seen_train_qualis = []
    seen_target_season_qualis = []

    orig_build_train = pipeline.feature_engineer.build_training_dataset
    orig_build_target = pipeline.feature_engineer.build_target_dataset

    def spy_build_train(*args, **kwargs):
        seen_train_qualis.append(kwargs.get("qualis_df"))
        return orig_build_train(*args, **kwargs)

    def spy_build_target(*args, **kwargs):
        seen_target_season_qualis.append(kwargs.get("season_qualis_df"))
        return orig_build_target(*args, **kwargs)

    monkeypatch.setattr(pipeline.feature_engineer, "build_training_dataset", spy_build_train)
    monkeypatch.setattr(pipeline.feature_engineer, "build_target_dataset", spy_build_target)

    ctx = {
        "track_key": "melbourne",
        "year": 2026,
        "stage": "after_qualifying",
        "model_choice": "ensemble",
        "custom_weights": None,
        "weekend_only": False,
        "tracks": pipeline.tracks_config.get("tracks", {}),
        "track_profile": SimpleNamespace(track_key="melbourne", circuit_type="permanent", laps=58, track_length_km=5.278, turns=14, overtaking_ease=0.5),
        "track_name": "Australian Grand Prix",
        "target_round": 3,
        "penalties": {},
    }
    data_ctx = pipeline._load_and_build_features(ctx)

    assert len(seen_train_qualis) == 1
    assert set(seen_train_qualis[0]["Round"].unique()) == {1, 2}
    assert len(seen_target_season_qualis) == 1
    assert set(seen_target_season_qualis[0]["Round"].unique()) == {1, 2}
    assert data_ctx["training_features"]["QualifyingDataAvailable"].eq(1).all()


def test_load_prior_circuit_history_deduplicates_and_blocks_future(isolated_root):
    prev_dir = isolated_root / "data" / "raw" / "season" / "2025"
    prev_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"Year": 2025, "Round": 5, "Abbreviation": "VER", "Position": 1, "Status": "Finished", "Race": "Monaco Grand Prix"},
        {"Year": 2025, "Round": 5, "Abbreviation": "NOR", "Position": 2, "Status": "Finished", "Race": "Monaco Grand Prix"},
    ]).to_csv(prev_dir / "2025_round_5_race.csv", index=False)

    overlapping_races = pd.DataFrame([
        {"Year": 2025, "Round": 5, "Abbreviation": "VER", "Position": 1, "Status": "Finished", "Race": "Monaco Grand Prix"},
        {"Year": 2026, "Round": 1, "Abbreviation": "VER", "Position": 3, "Status": "Finished", "Race": "Bahrain Grand Prix"},
        {"Year": 2026, "Round": 2, "Abbreviation": "VER", "Position": 1, "Status": "Finished", "Race": "Monaco Grand Prix"},
        {"Year": 2026, "Round": 3, "Abbreviation": "VER", "Position": 4, "Status": "Finished", "Race": "Spanish Grand Prix"},
    ])

    hist = load_prior_circuit_history(
        races_df=overlapping_races,
        target_year=2026,
        target_round=2,
        root_dir=isolated_root,
    )
    ver_2025_r5 = hist[(hist["Year"] == 2025) & (hist["Round"] == 5) & (hist["Abbreviation"] == "VER")]
    assert len(ver_2025_r5) == 1
    assert ((hist["Year"] == 2026) & (hist["Round"] >= 2)).sum() == 0


def test_circuit_history_ewma_consistent_between_train_and_target(isolated_root):
    prev_dir = isolated_root / "data" / "raw" / "season" / "2025"
    prev_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"Year": 2025, "Round": 1, "Abbreviation": "VER", "Position": 2, "Status": "Finished", "Race": "Bahrain Grand Prix"},
        {"Year": 2025, "Round": 1, "Abbreviation": "NOR", "Position": 1, "Status": "Finished", "Race": "Bahrain Grand Prix"},
    ]).to_csv(prev_dir / "2025_round_1_race.csv", index=False)

    curr_races = pd.DataFrame([
        {"Year": 2026, "Round": 9, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "GridPosition": 1, "Status": "Finished", "Points": 25.0, "Race": "Bahrain Grand Prix"},
        {"Year": 2026, "Round": 9, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2, "GridPosition": 2, "Status": "Finished", "Points": 18.0, "Race": "Bahrain Grand Prix"},
    ])
    curr_qualis = pd.DataFrame([
        {"Year": 2026, "Round": 9, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "Q1": 90.0},
        {"Year": 2026, "Round": 9, "Abbreviation": "NOR", "TeamName": "McLaren", "Position": 2, "Q1": 90.2},
    ])

    fe = FeatureEngineer(root_dir=isolated_root)
    train_df = fe.build_training_dataset(curr_races, curr_qualis, {9: {}}, train_rounds=[9])
    ver_hist_train = train_df.loc[train_df["Abbreviation"] == "VER", "driver_circuit_history_ewma"].iloc[0]
    assert ver_hist_train == pytest.approx(2.0)


def test_sample_weights_default_unbiased_and_season_form_scoped_to_target_year():
    df = pd.DataFrame({"Round": [1, 1, 5, 5], "ActualFinish": [1, 15, 1, 15]})
    w = compute_race_sample_weights(df, recency_lambda=0.05)
    assert w[0] == pytest.approx(w[1])
    assert w[2] == pytest.approx(w[3])
    assert w[2] > w[0]

    races = pd.DataFrame([
        {"Year": 2025, "Round": 20, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1, "GridPosition": 1, "Status": "Finished", "Points": 25.0},
        {"Year": 2026, "Round": 1, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 2, "GridPosition": 2, "Status": "Finished", "Points": 18.0},
    ])
    dform, tform = build_season_form(target_round=2, races_df=races, target_year=2026)
    assert dform["VER"]["races_completed"] == 1
    assert dform["VER"]["total_points"] == pytest.approx(18.0)
    assert tform["Red Bull Racing"]["team_points"] == pytest.approx(18.0)


def test_monte_carlo_100_pct_dnf_and_sc_unit_alignment(isolated_root, fast_mc_config):
    sim = MonteCarloSimulator(fast_mc_config, root_dir=isolated_root)
    target = pd.DataFrame([
        {"Abbreviation": f"D{i:02d}", "TeamName": f"Team{i % 5}", "GridPosition": i + 1, "QualifyingPosition": i + 1}
        for i in range(12)
    ])
    scores = np.arange(1.0, 13.0)
    dnf_probs = np.full(12, 0.05)
    dnf_probs[0] = 1.0  # 100% DNF active entrant

    res, _ = sim.simulate(target, scores, driver_dnf_probs=dnf_probs, n_simulations=40, seed=42)
    assert res["ExpFinishClassified"].notna().all()

    pipeline = RacePredictionPipeline(root_dir=isolated_root)
    pipeline._audit_prediction_integrity(res, "bahrain", 2026, "after_qualifying")

    rc = RaceControlModel()
    base = np.tile(np.arange(8.0), (10, 1))
    mask = np.ones_like(base, dtype=bool)
    sc_scores = rc.simulate_race_control_disruptions_batch(
        base, mask, p_sc=1.0, p_vsc=0.0, p_red_flag=0.0, rng=np.random.default_rng(42), sc_gain_scale=0.15
    )
    compressed = base.mean(axis=1, keepdims=True) + 0.75 * (base - base.mean(axis=1, keepdims=True))
    diffs = compressed - sc_scores
    assert np.all(diffs >= -1e-9)
    assert np.all(diffs <= 3.0 * 0.15 + 1e-9)


def test_qualifying_numeric_coercion_and_practice_fallback_rejection(isolated_root):
    raw = pd.DataFrame({"f1": ["1.5", np.inf, -np.inf, "bad"], "f2": [2, "3.0", None, 4]})
    coerced = _coerce_numeric_features(raw, ["f1", "f2"])
    assert coerced["f1"].iloc[0] == pytest.approx(1.5)
    assert pd.isna(coerced["f1"].iloc[1])
    assert pd.isna(coerced["f1"].iloc[2])
    assert pd.isna(coerced["f1"].iloc[3])

    fake_session = SimpleNamespace(
        f1_api_support=True,
        event=SimpleNamespace(F1ApiSupport=True, EventDate="2026-03-15"),
        laps=pd.DataFrame(),
        results=pd.DataFrame([{"Abbreviation": "VER", "Position": 1, "GridPosition": 1, "Status": "Finished"}]),
        date="2026-03-15",
    )
    ok, _, df_out = validate_and_format_practice_laps(
        fake_session, 2026, 1, "Australian Grand Prix", "Melbourne", "Australia", "fp1"
    )
    assert ok is False
    assert df_out is None

    fp1_path = isolated_root / "data" / "raw" / "season" / "2026" / "2026_round_1_fp1.csv"
    fp1_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"Abbreviation": "VER", "Position": 1, "GridPosition": 1, "Status": "Finished"}
    ]).to_csv(fp1_path, index=False)
    loader = DataLoader(root_dir=isolated_root)
    loaded = loader.load_weekend_sessions(track_key="melbourne", year=2026, stage="after_fp1", round_num=1, is_sprint=False)
    assert loaded["fp1"] is None
