"""Tests for stage-gated feature engineering, leakage prevention, and domain feature builders."""

import numpy as np
import pandas as pd
import pytest

from apexgrid.data.data_validator import DataValidator
from apexgrid.features.build_features import (
    SUPPORTED_FEATURE_STAGES,
    FeatureEngineer,
    apply_stage_feature_mask,
    get_effective_feature_columns,
    validate_stage_feature_contract,
)
from apexgrid.features.grid_conversion import compute_grid_conversion_map, get_conversion_features_for_grid
from apexgrid.features.grid_features import (
    StartingGridStatus,
    apply_grid_penalties,
    normalize_starting_grid_status,
    resolve_fia_starting_grid,
)
from apexgrid.features.race_pace import extract_stints_from_laps
from apexgrid.features.season_features import (
    build_season_form,
    classify_race_status,
    compute_season_driver_stats,
    is_classified_finish,
    is_dnf,
)
from apexgrid.features.tire_degradation import TIRE_FEATURE_COLUMNS, build_tire_degradation_features
from apexgrid.features.weather_features import WeatherModel
from apexgrid.features.weekend_features import build_sprint_race_features


def test_effective_feature_counts_and_leakage_gates_across_all_stages(model_config):
    configured = list(model_config["features"])
    assert len(configured) == 32

    pre_fp1 = get_effective_feature_columns(configured, "pre_fp1")
    after_fp1 = get_effective_feature_columns(configured, "after_fp1")
    after_sq = get_effective_feature_columns(configured, "after_sprint_qualifying")
    after_sr = get_effective_feature_columns(configured, "after_sprint_race")
    after_fp2 = get_effective_feature_columns(configured, "after_fp2")
    after_fp3 = get_effective_feature_columns(configured, "after_fp3")
    after_quali = get_effective_feature_columns(configured, "after_qualifying")
    before_race = get_effective_feature_columns(configured, "before_race")

    assert len(pre_fp1) == 13
    assert len(after_fp1) < len(after_fp2) < len(after_quali)
    assert "practice_gap_pct" not in pre_fp1
    assert "practice_gap_pct" in after_fp1
    assert "fp2_gap_pct" not in after_fp1
    assert "fp2_gap_pct" in after_fp2
    assert "sprint_finish_pos" not in after_sq
    assert "sprint_finish_pos" in after_sr
    assert "grid_norm" not in after_fp3
    assert "quali_pos_norm" not in after_fp3
    assert after_quali == configured
    assert before_race == configured
    assert model_config["features"] == configured


@pytest.mark.parametrize(
    "stage",
    [
        "pre_fp1",
        "after_fp1",
        "after_sprint_qualifying",
        "after_sprint_race",
        "after_fp2",
        "after_fp3",
    ],
)
def test_pre_qualifying_stages_nan_mask_grid_actual_and_qualifying(model_config, stage):
    row = {c: 1.0 for c in model_config["features"]}
    row.update({"GridPosition": 1.0, "ActualStartingGrid": 1.0, "QualifyingPosition": 1.0})
    masked = apply_stage_feature_mask(pd.DataFrame([row]), stage)

    for col in ("GridPosition", "ActualStartingGrid", "QualifyingPosition", "grid_norm", "quali_pos_norm"):
        assert pd.isna(masked[col].iloc[0]), f"{col} leaked at stage={stage}"


def test_after_qualifying_and_before_race_preserve_grid_and_quali(model_config):
    row = {c: 1.0 for c in model_config["features"]}
    row.update({"GridPosition": 3.0, "ActualStartingGrid": 3.0, "QualifyingPosition": 3.0})
    for stage in ("after_qualifying", "before_race"):
        masked = apply_stage_feature_mask(pd.DataFrame([row]), stage)
        assert masked["GridPosition"].iloc[0] == pytest.approx(3.0)
        assert masked["ActualStartingGrid"].iloc[0] == pytest.approx(3.0)
        assert masked["grid_norm"].iloc[0] == pytest.approx(1.0)
        assert masked["quali_pos_norm"].iloc[0] == pytest.approx(1.0)


def test_stage_contract_and_leakage_validators(model_config):
    assert set(SUPPORTED_FEATURE_STAGES) == {
        "pre_fp1",
        "after_fp1",
        "after_sprint_qualifying",
        "after_sprint_race",
        "after_sprint",
        "after_fp2",
        "after_fp3",
        "after_qualifying",
        "before_race",
        "post_race",
    }

    with pytest.raises(ValueError, match="Unknown model features"):
        validate_stage_feature_contract(
            pd.DataFrame(), "after_qualifying", model_config["features"] + ["future_lap_feature"]
        )
    with pytest.raises(ValueError, match="outcome features"):
        validate_stage_feature_contract(pd.DataFrame(), "before_race", ["ActualFinish"])
    with pytest.raises(ValueError, match="weekend_only"):
        validate_stage_feature_contract(
            pd.DataFrame(), "after_qualifying", ["driver_finish_ewma"], weekend_only=True
        )

    valid, errors = DataValidator.validate_leakage(
        pd.DataFrame({"fastest_lap_time": [90.0], "total_laps_completed": [50]}),
        stage="before_race",
    )
    assert valid is False
    assert len(errors) == 2

    report = DataValidator.audit_leakage(
        pd.DataFrame({"Round": [1], "practice_gap_pct": [0.2]}),
        pd.DataFrame({"Abbreviation": ["VER"], "practice_gap_pct": [0.2]}),
        target_round=2,
        stage="pre_fp1",
    )
    assert report["is_clean"] is False
    assert any("training_df" in v for v in report["violations"])
    assert any("Stage-unavailable" in v for v in report["violations"])


def test_feature_engineer_handles_sprint_driver_swap_and_reduced_grid(synthetic_season_data):
    races, qualis, sessions = synthetic_season_data
    engineer = FeatureEngineer(expected_grid_size=20)

    # Build training across rounds 1-4 (Round 2 is sprint without FP2/FP3; Round 4 has BEA replacing COL)
    training = engineer.build_training_dataset(
        races[races["Round"] <= 4],
        qualis[qualis["Round"] <= 4],
        sessions,
        [1, 2, 3, 4],
        stage="after_qualifying",
    )
    assert len(training) == 80
    bea_r4 = training[(training["Round"] == 4) & (training["Abbreviation"] == "BEA")]
    assert len(bea_r4) == 1
    assert bea_r4["races_completed"].iloc[0] == 0

    # Pre-FP1 training must mask same-weekend features
    pre_fp1_train = engineer.build_training_dataset(
        races[races["Round"] <= 2], qualis[qualis["Round"] <= 2], sessions, [1, 2], stage="pre_fp1"
    )
    for col in ("GridPosition", "QualifyingPosition", "practice_gap_pct", "fp1_gap_pct", "long_run_pace_rank"):
        assert pre_fp1_train[col].isna().all()

    # Reduced 18-car grid is accepted; > expected_grid_size is rejected
    reduced_quali = qualis[qualis["Round"] == 5].iloc[:18].copy()
    target_18 = engineer.build_target_dataset(
        target_round=5,
        track_name="Baku",
        quali_df=reduced_quali,
        practice_sessions=sessions[5],
        season_races_df=races[races["Round"] <= 4],
        expected_grid_size=20,
    )
    assert len(target_18) == 18

    with pytest.raises(ValueError, match=r"Target feature count is 18 \(expected 1\.\.10\)"):
        engineer.build_target_dataset(
            target_round=5,
            track_name="Baku",
            quali_df=reduced_quali,
            practice_sessions=sessions[5],
            season_races_df=races[races["Round"] <= 4],
            expected_grid_size=10,
        )


def test_weekend_only_provisional_grid_parses_laptimes_filters_deleted_and_normalizes_compound():
    engineer = FeatureEngineer(expected_grid_size=2)
    fp1 = pd.DataFrame(
        [
            {"Abbreviation": "VER", "TeamName": "Red Bull", "LapTimeSeconds": 78.0, "Compound": "SOFT", "Deleted": True},
            {"Abbreviation": "VER", "TeamName": "Red Bull", "LapTime": "1:20.000", "Compound": "HARD", "Deleted": False},
            {"Abbreviation": "NOR", "TeamName": "McLaren", "LapTime": "1:19.800", "Compound": "SOFT", "Deleted": False},
        ]
    )
    target = engineer.build_target_dataset(
        target_round=1,
        track_name="Bahrain",
        quali_df=None,
        practice_sessions={"fp1": fp1},
        stage="after_fp1",
        expected_grid_size=2,
        weekend_only=True,
    )
    assert target.loc[target["Abbreviation"] == "VER", "provisional_grid_position"].iloc[0] == 1.0
    assert target.loc[target["Abbreviation"] == "NOR", "provisional_grid_position"].iloc[0] == 2.0

    # Extra FP1 rookie driver (> expected_grid_size) should trim cleanly in weekend_only mode
    fp1_with_rookie = pd.concat([
        fp1,
        pd.DataFrame([{"Abbreviation": "BEA", "TeamName": "Haas F1 Team", "LapTime": "1:22.000", "Compound": "MEDIUM", "Deleted": False}]),
    ], ignore_index=True)
    trimmed = engineer.build_target_dataset(
        target_round=1,
        track_name="Bahrain",
        quali_df=None,
        practice_sessions={"fp1": fp1_with_rookie},
        stage="after_fp1",
        expected_grid_size=2,
        weekend_only=True,
    )
    assert len(trimmed) == 2

    # Pre-qualifying stages must not leak Position-only actual qualifying (without Q1/Q2/Q3)
    leak_quali = pd.DataFrame([
        {"Abbreviation": "VER", "TeamName": "Red Bull", "Position": 2},
        {"Abbreviation": "NOR", "TeamName": "McLaren", "Position": 1},
    ])
    no_leak = engineer.build_target_dataset(
        target_round=1,
        track_name="Bahrain",
        quali_df=leak_quali,
        practice_sessions={"fp1": fp1},
        stage="after_fp1",
        expected_grid_size=2,
        weekend_only=True,
    )
    assert "provisional_grid_position" not in no_leak.columns or no_leak["provisional_grid_position"].isna().all()


def test_rolling_teammate_h2h_separates_years_on_same_round():
    from apexgrid.features.teammate_features import compute_rolling_teammate_h2h

    prior_races = pd.DataFrame([
        {"Year": 2025, "Round": 1, "Abbreviation": "VER", "TeamName": "Red Bull", "Position": 1, "Status": "Finished"},
        {"Year": 2025, "Round": 1, "Abbreviation": "LAW", "TeamName": "Red Bull", "Position": 10, "Status": "Finished"},
        {"Year": 2026, "Round": 1, "Abbreviation": "VER", "TeamName": "Red Bull", "Position": 5, "Status": "Finished"},
        {"Year": 2026, "Round": 1, "Abbreviation": "LAW", "TeamName": "Red Bull", "Position": 2, "Status": "Finished"},
    ])
    lineup = pd.DataFrame([
        {"Abbreviation": "VER", "TeamName": "Red Bull"},
        {"Abbreviation": "LAW", "TeamName": "Red Bull"},
    ])
    h2h = compute_rolling_teammate_h2h(prior_races, lineup, prior_weight=2.0)
    # 1 win in 2025 R1 + 0 wins in 2026 R1 -> 1 / 2 raw -> (1 + 1.0) / (2 + 2.0) = 0.50
    assert h2h["VER"] == pytest.approx(0.50)


def test_weather_tire_and_race_pace_subsystems(isolated_root):
    # Tire degradation empty & partial driver coverage
    empty_tire = build_tire_degradation_features({}, ["VER", "HAM"], circuit_key="las_vegas")
    assert list(empty_tire.columns) == TIRE_FEATURE_COLUMNS
    assert empty_tire["Abbreviation"].tolist() == ["VER", "HAM"]

    partial_tire = build_tire_degradation_features(
        {"fp1": pd.DataFrame([{"Abbreviation": "VER", "LapTimeSeconds": 90.0, "Stint": 1, "Compound": "MEDIUM"}])},
        ["VER", "HAM"],
        circuit_key="las_vegas",
    )
    assert partial_tire["Abbreviation"].tolist() == ["VER", "HAM"]

    # Weather stage confidence & rain_probability without Rainfall col
    model = WeatherModel(root_dir=isolated_root)
    obs = pd.DataFrame({"AirTemp": [18.0], "TrackTemp": [26.0]})
    pre = model.build_weather_features_for_stage(["VER"], "spa", [obs], stage="pre_fp1")
    after = model.build_weather_features_for_stage(["VER"], "spa", [obs], stage="after_fp1")
    assert pre["weather_confidence"].iloc[0] == pytest.approx(0.30)
    assert after["weather_confidence"].iloc[0] == pytest.approx(0.85)
    assert after["rain_probability"].iloc[0] == pytest.approx(0.50)

    # Race pace stint extraction with NaN stint/compound
    laps = pd.DataFrame(
        [
            {"Driver": "VER", "LapNumber": i, "LapTimeSeconds": 85.0, "Stint": np.nan, "Compound": np.nan}
            for i in range(1, 6)
        ]
    )
    stints = extract_stints_from_laps(laps, min_consecutive_laps=4)
    assert len(stints) == 1
    assert stints[0]["lap_count"] == 5


def test_season_form_status_classification_and_grid_conversion():
    assert classify_race_status("Finished") == "FINISHED"
    assert is_classified_finish("Finished") is True
    assert is_dnf("Finished") is False

    assert classify_race_status("Engine") == "RETIRED"
    assert is_classified_finish("Engine") is False
    assert is_dnf("Engine") is True

    assert classify_race_status("Did not start") == "DNS"
    assert is_dnf("Did not start") is False
    assert classify_race_status("Disqualified") == "DSQ"
    assert classify_race_status("Not classified") == "NC"

    r1 = pd.DataFrame(
        [
            {"Round": 1, "Abbreviation": "VER", "TeamName": "Red Bull", "Position": 1, "GridPosition": 1, "Status": "Finished", "Points": 25},
            {"Round": 1, "Abbreviation": "PER", "TeamName": "Red Bull", "Position": 5, "GridPosition": 5, "Status": "Finished", "Points": 10},
            {"Round": 2, "Abbreviation": "VER", "TeamName": "Red Bull", "Position": np.nan, "GridPosition": 0, "Status": "Engine", "Points": 0},
            {"Round": 2, "Abbreviation": "PER", "TeamName": "Red Bull", "Position": 3, "GridPosition": 4, "Status": "Finished", "Points": 15},
        ]
    )
    d1, t1 = build_season_form(target_round=3, races_df=r1)
    d2, t2 = build_season_form(target_round=3, races_df=r1.iloc[[1, 0, 3, 2]])
    assert t1["Red Bull"]["team_finish_ewma"] == pytest.approx(t2["Red Bull"]["team_finish_ewma"])
    assert d1["VER"]["driver_dnf_rate"] == pytest.approx(0.5)

    stats = compute_season_driver_stats(
        pd.DataFrame([{"Round": 1, "Abbreviation": "VER", "Position": 10, "GridPosition": 0, "Points": 1, "Status": "Finished"}]),
        default_pos=12.0,
    )
    assert stats["VER"]["recent_grid"] > 1.0

    sprint = pd.DataFrame(
        [{"Abbreviation": "VER", "Position": 15, "GridPosition": 0}, {"Abbreviation": "NOR", "Position": 1, "GridPosition": 1}]
    )
    s_feats = build_sprint_race_features(sprint, ["VER", "NOR"])
    assert s_feats.loc[s_feats["Abbreviation"] == "VER", "sprint_pos_delta"].iloc[0] < 0

    conv = compute_grid_conversion_map(
        pd.DataFrame(
            [
                {"Abbreviation": "VER", "GridPosition": 1, "Position": 2, "Status": "Finished"},
                {"Abbreviation": "NOR", "GridPosition": 2, "Position": 1, "Status": "Not classified"},
            ]
        ),
        expected_grid_size=2,
        shrinkage_m=1.0,
    )
    assert conv[1]["grid_retention_prob"] == pytest.approx(0.25)
    assert conv[2]["grid_retention_prob"] == pytest.approx(0.375)
    assert get_conversion_features_for_grid(None, conv, expected_grid_size=2) == {
        "expected_grid_finish": 1.5,
        "grid_retention_prob": 0.5,
    }


def test_fia_starting_grid_status_penalties_and_pit_lane():
    assert normalize_starting_grid_status("did not start") is StartingGridStatus.DNS
    with pytest.raises(ValueError, match="Unknown starting-grid status"):
        normalize_starting_grid_status("NOT SURE")

    grid = resolve_fia_starting_grid(
        pd.DataFrame(
            [
                {"Abbreviation": "VER", "Position": 1, "StartingGridStatus": "classified"},
                {"Abbreviation": "NOR", "Position": 2, "StartingGridStatus": "did not start"},
            ]
        ),
        expected_grid_size=2,
    )
    dns = grid.loc[grid["Abbreviation"] == "NOR"].iloc[0]
    assert dns["StartingGridStatus"] == StartingGridStatus.DNS.value
    assert pd.isna(dns["simulation_start_rank"])

    pen_df = pd.DataFrame(
        [
            {"Abbreviation": "VER", "TeamName": "Red Bull", "QualifyingPosition": 1, "GridPosition": 1},
            {"Abbreviation": "NOR", "TeamName": "McLaren", "QualifyingPosition": 2, "GridPosition": 2},
        ]
    )
    penalized = apply_grid_penalties(pen_df, {"VER": 1}, expected_grid_size=2)
    assert float(penalized.loc[penalized["Abbreviation"] == "VER", "ActualStartingGrid"].iloc[0]) == 2.0

    pit_df = pd.DataFrame(
        [
            {"Abbreviation": "NOR", "TeamName": "McLaren", "QualifyingPosition": 3, "GridPosition": 3, "is_pit_lane_start": 1},
            {"Abbreviation": "VER", "TeamName": "Red Bull", "QualifyingPosition": 1, "GridPosition": 1},
        ]
    )
    pit_res = apply_grid_penalties(pit_df, {}, expected_grid_size=2)
    assert int(pit_res.loc[pit_res["Abbreviation"] == "NOR", "is_pit_lane_start"].iloc[0]) == 1
