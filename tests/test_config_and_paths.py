"""Tests for configuration schemas, track/circuit resolution, timing, and dual-mode paths."""

import json
from pathlib import Path

import numpy as np
import pytest

from apexgrid.data.calendar_service import CalendarService
from apexgrid.features.track_profile_resolver import (
    TrackProfile,
    TrackProfileResolver,
    resolve_circuit_prior,
)
from apexgrid.utils import paths as paths_mod
from apexgrid.utils.circuit_mapping import resolve_circuit_key, resolve_ergast_circuit_id
from apexgrid.utils.paths import (
    enable_fastf1_cache,
    get_cache_dir,
    get_fastf1_cache_metadata,
    is_dev_mode,
    is_fastf1_cache_active,
    resolve_config_file,
)
from apexgrid.utils.timing import seconds_to_laptime, timedelta_to_seconds


def test_model_config_feature_and_ensemble_contracts(model_config):
    assert len(model_config["features"]) == 32
    pruned = {
        "sprint_quali_pos",
        "circuit_laps",
        "circuit_length_km",
        "circuit_turns",
        "GridPosition",
        "grid_retention_prob",
        "QualifyingPosition",
        "q1_gap_pct",
        "q2_gap_pct",
        "q3_gap_pct",
        "practice_rank",
        "fp1_gap_pct",
        "fp3_gap_pct",
        "recent_finish",
        "recent_grid",
        "recent_points",
        "avg_finish",
        "avg_grid",
        "total_points",
    }
    assert pruned.isdisjoint(set(model_config["features"]))
    assert {"driver_teammate_h2h_ratio", "teammate_grid_delta", "is_pit_lane_start"}.issubset(
        model_config["features"]
    )

    sel = model_config["model_selection"]
    assert sel["promoted_ensemble"] == {"rf_weight": 0.40, "xgb_weight": 0.30, "ridge_weight": 0.30}
    assert sel["stage_weights"]["after_qualifying"] == {
        "rf_weight": 0.25,
        "xgb_weight": 0.25,
        "ridge_weight": 0.50,
    }
    assert sel["stage_weights"]["before_race"] == {
        "rf_weight": 0.25,
        "xgb_weight": 0.25,
        "ridge_weight": 0.50,
    }
    assert sel["fixed_rf_weight"] == pytest.approx(0.60)
    assert sel["fixed_xgb_weight"] == pytest.approx(0.40)

    blending = model_config["blending"]
    assert blending["provisional_grid_discount"] == pytest.approx(0.5)
    assert blending["circuit_weights"]["street"] == {"grid_weight": 0.50, "ml_weight": 0.50}
    assert blending["circuit_weights"]["permanent"] == {"grid_weight": 0.35, "ml_weight": 0.65}
    assert blending["circuit_weights"]["temporary"] == {"grid_weight": 0.45, "ml_weight": 0.55}


def test_tracks_and_strategy_configs_are_consistent(tracks_config, strategy_config):
    tracks = tracks_config["tracks"]
    priors = strategy_config["circuit_priors"]

    assert all(isinstance(t.get("laps"), int) and t["laps"] > 0 for t in tracks.values())
    assert all(
        not any(k.startswith(("round_", "sprint_weekend_", "known_penalties_")) for k in t)
        for t in tracks.values()
    )
    missing_priors = set(tracks.keys()) - set(priors.keys())
    assert missing_priors == set(), f"Missing circuit_priors for: {sorted(missing_priors)}"

    raw_strategy = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "apexgrid"
        / "config"
        / "strategy_config.json"
    ).read_text(encoding="utf-8")
    assert raw_strategy.count('"jeddah":') == 1


@pytest.mark.parametrize(
    ("raw_name", "expected_id"),
    [
        ("qatar", "losail"),
        ("lusail", "losail"),
        ("  Qatar ", "losail"),
        ("austin", "americas"),
        ("cota", "americas"),
        ("abu dhabi", "yas_marina"),
        ("abu_dhabi", "yas_marina"),
        ("nurburgring", "nurburgring"),
        ("hockenheimring", "hockenheimring"),
        ("brands_hatch", "brands_hatch"),
    ],
)
def test_resolve_ergast_circuit_id_mappings(raw_name, expected_id):
    assert resolve_ergast_circuit_id(raw_name) == expected_id


def test_madrid_vs_barcelona_disambiguation(isolated_root, tracks_config):
    service = CalendarService(root_dir=isolated_root)
    assert (
        service._resolve_event_circuit_key(
            event_name="Spanish Grand Prix",
            official_name="Formula 1 Spanish Grand Prix 2026",
            country="Spain",
            location="Madrid",
            tracks_cfg=tracks_config["tracks"],
        )
        == "madrid"
    )
    assert resolve_circuit_key("Barcelona", root_dir=isolated_root) == "barcelona"
    assert resolve_circuit_key("Spain", root_dir=isolated_root) != "barcelona"


def test_track_profile_resolver_catalog_synthetic_and_root_override(tmp_path):
    spa = TrackProfileResolver.get_profile("spa")
    suzuka = TrackProfileResolver.get_profile("suzuka")
    assert spa.track_key == "spa"
    assert spa.laps == 44
    assert not spa.is_synthetic
    assert suzuka.track_key == "japan"
    assert suzuka.circuit_type == "permanent"

    synthetic = TrackProfileResolver.get_profile("Portimao Street Replacement")
    assert synthetic.track_key == "portimao_street_replacement"
    assert synthetic.circuit_type == "street"
    assert synthetic.laps == 55
    assert synthetic.track_length_km == pytest.approx(5.0)
    assert synthetic.turns == 16
    assert synthetic.overtaking_ease == pytest.approx(0.50)
    assert synthetic.is_synthetic

    cfg_dir = tmp_path / "src" / "apexgrid" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "tracks.json").write_text(
        json.dumps(
            {
                "tracks": {
                    "custom_circuit": {
                        "display_name": "Custom Circuit",
                        "aliases": ["my circuit"],
                        "circuit_type": "temporary",
                        "laps": 60,
                        "track_length_km": 4.8,
                        "turns": 15,
                        "overtaking_ease": 0.6,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    custom = TrackProfileResolver.get_profile("my circuit", root_dir=tmp_path)
    assert custom.track_key == "custom_circuit"
    assert custom.circuit_type == "temporary"
    assert custom.laps == 60
    assert not custom.is_synthetic


def test_resolve_circuit_prior_merges_layout_and_circuit_overrides():
    priors = {
        "default": {"pit_loss_seconds": 22.0, "deg_multiplier": 1.0, "sc_probability": 0.5},
        "default_street": {"pit_loss_seconds": 25.0, "deg_multiplier": 1.2, "sc_probability": 0.7},
        "replacement_street": {"deg_multiplier": 1.4},
    }
    street_profile = TrackProfile(
        track_key="replacement_street",
        display_name="Replacement Street",
        circuit_type="street",
        laps=55,
        track_length_km=5.0,
        turns=16,
        overtaking_ease=0.5,
    )
    assert resolve_circuit_prior(priors, street_profile.track_key, track_profile=street_profile) == {
        "pit_loss_seconds": 25.0,
        "deg_multiplier": 1.4,
        "sc_probability": 0.7,
    }

    temp_profile = TrackProfile(
        track_key="temporary_venue",
        display_name="Temporary Venue",
        circuit_type="temporary",
        laps=55,
        track_length_km=5.0,
        turns=16,
        overtaking_ease=0.5,
    )
    assert resolve_circuit_prior(priors, temp_profile.track_key, track_profile=temp_profile)[
        "pit_loss_seconds"
    ] == pytest.approx(25.0)


def test_timing_conversions_and_edge_cases():
    assert timedelta_to_seconds("1:30.000") == pytest.approx(90.0)
    assert np.isnan(timedelta_to_seconds(90000))
    assert np.isnan(timedelta_to_seconds("999:00.000"))
    assert np.isnan(timedelta_to_seconds("not-a-lap"))

    assert seconds_to_laptime(119.9996) == "2:00.000"
    assert seconds_to_laptime(59.9996) == "1:00.000"
    assert seconds_to_laptime(None) == "No Time"
    assert seconds_to_laptime(np.nan) == "No Time"
    assert seconds_to_laptime(float("inf")) == "No Time"


def test_paths_resolution_and_fastf1_cache_activation(isolated_root):
    assert is_dev_mode() is True
    assert paths_mod.get_runtime_root() == isolated_root

    custom_cfg = isolated_root / "config" / "settings.json"
    assert resolve_config_file("settings.json", root_dir=isolated_root) == custom_cfg
    assert get_cache_dir(isolated_root) == (isolated_root / "data" / "cache").resolve()

    cache_path = enable_fastf1_cache(root_dir=isolated_root)
    assert cache_path == (isolated_root / "data" / "cache" / "fastf1").resolve()
    assert is_fastf1_cache_active(cache_path) is True
    meta = get_fastf1_cache_metadata(root_dir=isolated_root)
    assert meta is not None
    assert meta["schema_version"] == 1
    assert isinstance(meta["fastf1_version"], str) and meta["fastf1_version"]
