"""Tests for local-first and online-fallback target race/qualifying loading."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from apexgrid.data.data_loader import DataLoader
from apexgrid.historical.models import RaceResultEntry


def _make_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, round_num: int = 1) -> DataLoader:
    loader = DataLoader(root_dir=tmp_path)
    monkeypatch.setattr(loader, "_resolve_round_number", lambda *args, **kwargs: round_num)
    return loader


def test_load_target_race_prefers_local_csv_over_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = _make_loader(tmp_path, monkeypatch, round_num=1)
    race_dir = loader.raw_data_dir / "tracks" / "australia" / "1997"
    race_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"Abbreviation": "COU", "FullName": "David Coulthard", "Position": 1, "GridPosition": 4}]
    ).to_csv(race_dir / "1997_australia_race.csv", index=False)

    online_called = {"value": False}

    def _fail_if_called(*args, **kwargs):
        online_called["value"] = True
        raise AssertionError("Online fallback should not be called when local CSV exists")

    monkeypatch.setattr(loader, "_fetch_online_race_results", _fail_if_called)

    df = loader.load_target_race("australia", year=1997)
    assert df is not None
    assert not df.empty
    assert online_called["value"] is False
    assert int(df.iloc[0]["Position"]) == 1


def test_load_target_race_falls_back_to_jolpica_when_fastf1_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = _make_loader(tmp_path, monkeypatch, round_num=1)
    monkeypatch.setattr(loader, "_fetch_online_session_results", lambda *args, **kwargs: None)

    fake_entries = [
        RaceResultEntry(
            position=1,
            position_text="1",
            driver_id="coulthard",
            driver_name="David Coulthard",
            driver_number="10",
            constructor_id="mclaren",
            constructor_name="McLaren",
            grid_position=4,
            raw_grid_value="4",
            positions_gained=3,
            race_time_or_gap="1:30:28.718",
            laps_completed=58,
            points=10.0,
            status="Finished",
        )
    ]

    import apexgrid.historical.classification_service as cls_mod

    monkeypatch.setattr(
        cls_mod,
        "HistoricalClassificationService",
        lambda: SimpleNamespace(get_race_classification=lambda y, r: fake_entries),
    )

    df = loader.load_target_race("australia", year=1997)
    assert df is not None
    assert len(df) == 1
    assert int(df.iloc[0]["Position"]) == 1
    assert int(df.iloc[0]["GridPosition"]) == 4
    assert "Abbreviation" in df.columns


def test_load_target_race_respects_allow_online_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = _make_loader(tmp_path, monkeypatch, round_num=1)
    monkeypatch.setattr(
        loader,
        "_fetch_online_race_results",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Should not fetch online")),
    )
    assert loader.load_target_race("australia", year=1997, allow_online=False) is None


def test_load_target_qualifying_falls_back_to_online_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = _make_loader(tmp_path, monkeypatch, round_num=1)
    expected = pd.DataFrame([{"Abbreviation": "VIL", "Position": 1}])
    monkeypatch.setattr(
        loader,
        "_fetch_online_session_results",
        lambda year, round_num, code: expected if (year == 1997 and round_num == 1 and code == "Q") else None,
    )

    df = loader.load_target_qualifying("australia", year=1997)
    assert df is not None
    assert df.iloc[0]["Abbreviation"] == "VIL"


def test_track_profile_resolver_caches_online_discovered_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import apexgrid.historical.circuits_service as cs_mod
    from apexgrid.features.track_profile_resolver import TrackProfileResolver

    monkeypatch.setattr(
        cs_mod,
        "HistoricalCircuitsService",
        lambda: SimpleNamespace(
            get_circuit=lambda key: SimpleNamespace(name="Portimao Street Circuit")
            if key == "portimao_new"
            else None
        ),
    )

    profile = TrackProfileResolver.get_profile(
        "portimao_new",
        root_dir=tmp_path,
        allow_online=True,
    )
    assert profile.display_name == "Portimao Street Circuit"
    assert profile.circuit_type == "street"
    assert profile.confidence == 0.75

    # Second call with allow_online=False still loads the cached auto-discovered metadata.
    cached = TrackProfileResolver.get_profile("portimao_new", root_dir=tmp_path, allow_online=False)
    assert cached.display_name == "Portimao Street Circuit"
    assert cached.circuit_type == "street"
