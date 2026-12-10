"""Tests for Dataset Inventory summarization and season deletion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from apexgrid.cli.screens.data_collection import DataCollectionMixin


class _DummyCollectionScreen(DataCollectionMixin):
    def __init__(self, raw_dir: Path) -> None:
        self.loader = SimpleNamespace(raw_data_dir=raw_dir)


def test_summarize_season_dir_counts_rounds_sessions_and_bytes(tmp_path: Path) -> None:
    season_dir = tmp_path / "season" / "1997"
    season_dir.mkdir(parents=True)
    (season_dir / "1997_round_1_qualifying.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (season_dir / "1997_round_1_race.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (season_dir / "1997_round_2_race.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    summary = DataCollectionMixin._summarize_season_dir(season_dir)
    assert summary["year"] == 1997
    assert summary["rounds"] == [1, 2]
    assert summary["sessions"] == ["Quali", "Race"]
    assert len(summary["files"]) == 3
    assert summary["bytes"] > 0


def test_inspect_data_inventory_deletes_selected_season(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "data" / "raw"
    s1997 = raw_dir / "season" / "1997"
    s2026 = raw_dir / "season" / "2026"
    s1997.mkdir(parents=True)
    s2026.mkdir(parents=True)
    (s1997 / "1997_round_1_race.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (s2026 / "2026_round_1_race.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    screen = _DummyCollectionScreen(raw_dir)

    import apexgrid.cli.menu as menu_mod

    prompts = iter(["d", "", ""])
    monkeypatch.setattr(menu_mod, "prompt_str", lambda *a, **k: next(prompts, ""))
    monkeypatch.setattr(menu_mod, "prompt_int", lambda *a, **k: 1997)
    monkeypatch.setattr(menu_mod, "prompt_confirm", lambda *a, **k: True)

    screen._inspect_data_inventory()

    assert not s1997.exists()
    assert s2026.exists()
