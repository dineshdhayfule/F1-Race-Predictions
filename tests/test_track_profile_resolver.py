import json

from apexgrid.features.track_profile_resolver import (
    TrackProfile,
    TrackProfileResolver,
    resolve_circuit_prior,
)


def test_catalogued_profile_resolves_canonical_key_and_alias():
    spa = TrackProfileResolver.get_profile("spa")
    suzuka = TrackProfileResolver.get_profile("suzuka")

    assert spa.track_key == "spa"
    assert spa.laps == 44
    assert not spa.is_synthetic
    assert suzuka.track_key == "japan"
    assert suzuka.circuit_type == "permanent"


def test_unknown_replacement_uses_requested_synthetic_defaults():
    profile = TrackProfileResolver.get_profile("Portimao Street Replacement")

    assert profile.track_key == "portimao_street_replacement"
    assert profile.circuit_type == "street"
    assert profile.laps == 55
    assert profile.track_length_km == 5.0
    assert profile.turns == 16
    assert profile.overtaking_ease == 0.50
    assert profile.overtake_difficulty == 0.50
    assert profile.is_synthetic
    assert profile.confidence == 0.5


def test_root_specific_track_config_and_alias_are_used(tmp_path):
    config_dir = tmp_path / "src" / "apexgrid" / "config"
    config_dir.mkdir(parents=True)
    (config_dir / "tracks.json").write_text(
        json.dumps({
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
        }),
        encoding="utf-8",
    )

    profile = TrackProfileResolver.get_profile("my circuit", root_dir=tmp_path)

    assert profile.track_key == "custom_circuit"
    assert profile.circuit_type == "temporary"
    assert profile.laps == 60
    assert not profile.is_synthetic


def test_circuit_prior_merges_global_layout_and_circuit_values():
    priors = {
        "default": {"pit_loss_seconds": 22.0, "deg_multiplier": 1.0, "sc_probability": 0.5},
        "default_street": {"pit_loss_seconds": 25.0, "deg_multiplier": 1.2, "sc_probability": 0.7},
        "replacement_street": {"deg_multiplier": 1.4},
    }
    profile = TrackProfile(
        track_key="replacement_street",
        display_name="Replacement Street",
        circuit_type="street",
        laps=55,
        track_length_km=5.0,
        turns=16,
        overtaking_ease=0.5,
    )

    resolved = resolve_circuit_prior(priors, profile.track_key, track_profile=profile)

    assert resolved == {
        "pit_loss_seconds": 25.0,
        "deg_multiplier": 1.4,
        "sc_probability": 0.7,
    }


def test_temporary_profile_uses_street_layout_prior():
    priors = {
        "default": {"pit_loss_seconds": 22.0},
        "default_street": {"pit_loss_seconds": 25.0},
        "default_permanent": {"pit_loss_seconds": 20.0},
    }
    profile = TrackProfile(
        track_key="temporary_venue",
        display_name="Temporary Venue",
        circuit_type="temporary",
        laps=55,
        track_length_km=5.0,
        turns=16,
        overtaking_ease=0.5,
    )

    assert resolve_circuit_prior(
        priors,
        profile.track_key,
        track_profile=profile,
    )["pit_loss_seconds"] == 25.0
