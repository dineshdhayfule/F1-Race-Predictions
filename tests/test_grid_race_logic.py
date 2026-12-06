import numpy as np
import pandas as pd
import pytest

from apexgrid.features.grid_conversion import compute_grid_conversion_map, get_conversion_features_for_grid
from apexgrid.features.grid_features import (
    StartingGridStatus,
    apply_grid_penalties,
    normalize_starting_grid_status,
    resolve_fia_starting_grid,
)
from apexgrid.features.season_features import classify_race_status, is_classified_finish, is_dnf
from apexgrid.pipeline.post_race_evaluator import PostRaceEvaluator
from apexgrid.simulation.monte_carlo import MonteCarloSimulator


def test_starting_grid_status_normalization_rejects_unknown_values():
    assert normalize_starting_grid_status("did not start") is StartingGridStatus.DNS
    with pytest.raises(ValueError, match="Unknown starting-grid status"):
        normalize_starting_grid_status("NOT SURE")
    with pytest.raises(ValueError, match="Unknown starting-grid status"):
        normalize_starting_grid_status(pd.NA)


def test_noncanonical_dns_grid_status_is_excluded_from_active_ranks():
    grid = resolve_fia_starting_grid(pd.DataFrame([
        {"Abbreviation": "VER", "Position": 1, "StartingGridStatus": "classified"},
        {"Abbreviation": "NOR", "Position": 2, "StartingGridStatus": "did not start"},
    ]), expected_grid_size=2)

    dns = grid.loc[grid["Abbreviation"] == "NOR"].iloc[0]
    assert dns["StartingGridStatus"] == StartingGridStatus.DNS.value
    assert pd.isna(dns["simulation_start_rank"])


def test_finished_status_is_classified():
    assert classify_race_status("Finished") == "FINISHED"
    assert is_classified_finish("Finished") is True
    assert is_dnf("Finished") is False


def test_retired_status_is_dnf_but_not_classified():
    assert classify_race_status("Engine") == "RETIRED"
    assert is_classified_finish("Engine") is False
    assert is_dnf("Engine") is True


def test_dns_status_is_not_finish():
    assert classify_race_status("Did not start") == "DNS"
    assert is_classified_finish("Did not start") is False
    assert is_dnf("Did not start") is False


def test_dsq_status_is_not_finish():
    assert classify_race_status("Disqualified") == "DSQ"
    assert is_classified_finish("Disqualified") is False


def test_nc_status_is_not_finish():
    assert classify_race_status("Not classified") == "NC"
    assert is_classified_finish("Not classified") is False


def test_grid_conversion_maps_classified_finishes_and_excludes_dnfs():
    df = pd.DataFrame([
        {"Abbreviation": "VER", "GridPosition": 1, "Position": 1, "Status": "Finished"},
        {"Abbreviation": "NOR", "GridPosition": 2, "Position": 2, "Status": "Retired"},
    ])
    converted = compute_grid_conversion_map(df, expected_grid_size=2)
    assert converted[1]["expected_grid_finish"] == 1.0
    assert converted[2]["expected_grid_finish"] == 1.833


def test_grid_retention_and_shrinkage_use_classified_results_only():
    df = pd.DataFrame([
        {"Abbreviation": "VER", "GridPosition": 1, "Position": 2, "Status": "Finished"},
        {"Abbreviation": "NOR", "GridPosition": 2, "Position": 1, "Status": "Not classified"},
    ])

    converted = compute_grid_conversion_map(df, expected_grid_size=2, shrinkage_m=1.0)

    assert converted[1]["grid_retention_prob"] == 0.25
    assert converted[2]["grid_retention_prob"] == 0.375


def test_missing_status_uses_safe_fallback():
    df = pd.DataFrame([{"Abbreviation": "VER", "GridPosition": 1, "Position": 1}])
    converted = compute_grid_conversion_map(df, expected_grid_size=2)
    assert set(converted[1]) == {"expected_grid_finish", "grid_retention_prob"}


def test_grid_conversion_handles_missing_grid_columns_and_values():
    converted = compute_grid_conversion_map(
        pd.DataFrame([{"Position": 1}]), expected_grid_size=2
    )
    assert converted[1]["expected_grid_finish"] == 1.0
    missing_position = get_conversion_features_for_grid(None, converted, expected_grid_size=2)
    assert missing_position == {
        "expected_grid_finish": 1.5,
        "grid_retention_prob": 0.5,
    }


def test_post_race_metrics_ignore_missing_expected_finish_and_dnf_probability():
    simulated = pd.DataFrame([
        {
            "Abbreviation": "VER",
            "ExpectedFinish": 1.0,
            "PredictedPosition": 1,
            "Top3Probability": 80.0,
            "DNFProbability": np.nan,
        },
        {
            "Abbreviation": "HAM",
            "ExpectedFinish": np.nan,
            "PredictedPosition": 2,
            "Top3Probability": 20.0,
            "DNFProbability": 90.0,
        },
    ])
    actual = pd.DataFrame([
        {"Abbreviation": "VER", "Position": 1, "Status": "Finished"},
        {"Abbreviation": "HAM", "Position": np.nan, "Status": "Engine"},
    ])

    metrics = PostRaceEvaluator().evaluate(simulated, actual)

    assert metrics["mae_expected"] == 0.0
    assert metrics["dnf_brier_score"] == pytest.approx(0.01)
    assert metrics["dnf_accuracy"] == 1.0


def test_penalty_shifts_qualifying_grid_position():
    df = pd.DataFrame([{
        "Abbreviation": "VER",
        "TeamName": "Red Bull",
        "QualifyingPosition": 1,
        "GridPosition": 1,
    }, {
        "Abbreviation": "NOR",
        "TeamName": "McLaren",
        "QualifyingPosition": 2,
        "GridPosition": 2,
    }])
    result = apply_grid_penalties(df, {"VER": 1}, expected_grid_size=2)
    assert float(result.loc[result["Abbreviation"] == "VER", "ActualStartingGrid"].iloc[0]) == 2


def test_pit_lane_start_does_not_replace_physical_grid():
    df = pd.DataFrame([{
        "Abbreviation": "NOR",
        "TeamName": "McLaren",
        "QualifyingPosition": 3,
        "GridPosition": 3,
        "is_pit_lane_start": 1,
    }, {
        "Abbreviation": "VER",
        "TeamName": "Red Bull",
        "QualifyingPosition": 1,
        "GridPosition": 1,
    }])
    result = apply_grid_penalties(df, {}, expected_grid_size=2)
    assert int(result.loc[result["Abbreviation"] == "NOR", "is_pit_lane_start"].iloc[0]) == 1


def test_duplicate_grid_positions_are_rejected():
    df = pd.DataFrame([
        {"Abbreviation": "VER", "GridPosition": 1, "ActualStartingGrid": 1,
         "simulation_start_rank": 1, "is_pit_lane_start": 0},
        {"Abbreviation": "NOR", "GridPosition": 1, "ActualStartingGrid": 1,
         "simulation_start_rank": 2, "is_pit_lane_start": 0},
    ])
    from apexgrid.data.grid_retriever import StartingGridRetriever
    valid, error = StartingGridRetriever().validate_grid_dataframe(df)
    assert valid is False
    assert error


def test_duplicate_driver_entries_are_rejected():
    df = pd.DataFrame([
        {"Abbreviation": "VER", "GridPosition": 1, "ActualStartingGrid": 1,
         "simulation_start_rank": 1, "is_pit_lane_start": 0},
        {"Abbreviation": "VER", "GridPosition": 2, "ActualStartingGrid": 2,
         "simulation_start_rank": 2, "is_pit_lane_start": 0},
    ])
    from apexgrid.data.grid_retriever import StartingGridRetriever
    valid, error = StartingGridRetriever().validate_grid_dataframe(df)
    assert valid is False
    assert error


def test_monte_carlo_preserves_grid_size():
    config = {
        "monte_carlo": {"default_simulations": 100},
        "random_seed": 42,
    }
    simulator = MonteCarloSimulator(config)
    target = pd.DataFrame({
        "Abbreviation": [f"D{i}" for i in range(1, 23)],
        "TeamName": [f"T{i//2}" for i in range(1, 23)],
        "GridPosition": list(range(1, 23)),
        "StartingGridStatus": ["CLASSIFIED"] * 22,
        "is_pit_lane_start": [0] * 22,
    })
    result, _ = simulator.simulate(target, np.arange(1.0, 23.0), n_simulations=100)
    assert len(result) == 22
