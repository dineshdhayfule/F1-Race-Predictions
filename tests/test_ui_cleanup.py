"""Unit tests for UI, terminal rendering, and static analytics display cleanup."""

from pathlib import Path
from types import SimpleNamespace
import os
import time

import pandas as pd
from typer.testing import CliRunner

from apexgrid.cli import historical_menu, history_commands, menu, typer_app
from apexgrid.historical.analytics.records import AllTimeRecordsService
from apexgrid.historical.analytics.reliability import ReliabilityAnalyticsService


def test_render_probability_bar_handles_nan():
    assert typer_app.render_probability_bar(float("nan")) == "N/A"
    assert "50.0%" in typer_app.render_probability_bar(50.0, width=6)


def test_menu_display_prediction_results_handles_nan_probabilities(tmp_path, monkeypatch, capsys):
    m = menu.InteractiveMenu(root_dir=tmp_path)
    df = pd.DataFrame([
        {
            "PredictedPosition": 1,
            "Abbreviation": "VER",
            "TeamName": "Red Bull",
            "ActualStartingGrid": 1,
            "ExpectedFinish": 1.4,
            "WinProbability": float("nan"),
            "Top3Probability": float("nan"),
            "PointsProbability": float("nan"),
            "FinishRange": "P1-P3",
        }
    ])
    results = {
        "predictions": df,
        "track_name": "monza",
        "year": 2025,
        "stage": "after_qualifying",
        "selected_model": "ensemble",
        "selection_method": "promoted",
        "selected_mae": 2.1,
        "grid_meta": {},
        "output_dir": str(tmp_path),
    }
    monkeypatch.setattr(menu, "print_table", lambda headers, rows, **kwargs: print("ROWS:", rows))
    m._display_prediction_results(results, top_n=1)
    out = capsys.readouterr().out
    assert "nan%" not in out.lower()
    assert out.count("N/A") >= 3


def test_typer_predict_handles_nan_probabilities(monkeypatch):
    runner = CliRunner()
    df = pd.DataFrame([
        {
            "PredictedPosition": 1,
            "Abbreviation": "VER",
            "TeamName": "Red Bull",
            "ActualStartingGrid": 1,
            "ExpectedFinish": 1.4,
            "WinProbability": float("nan"),
            "Top3Probability": float("nan"),
            "PointsProbability": float("nan"),
            "FinishRange": "P1-P3",
        }
    ])

    class FakePipeline:
        def __init__(self, root_dir=None):
            pass

        def run(self, **kwargs):
            return {
                "predictions": df,
                "selected_model": "ensemble",
                "selected_mae": 2.1,
                "selection_method": "promoted",
                "simulation_used": True,
                "warnings": [],
                "grid_meta": {},
                "stage": "after_qualifying",
                "track_name": "monza",
                "year": 2025,
                "weather_info": {},
                "output_paths": {},
            }

    monkeypatch.setattr("apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline", FakePipeline)
    res = runner.invoke(typer_app.app, ["predict", "--track", "monza", "--year", "2025", "--simulations", "5000"])
    assert res.exit_code == 0, res.output
    assert "nan%" not in res.output.lower()
    assert "N/A" in res.output


def test_history_standings_defaults_to_active_season(monkeypatch):
    runner = CliRunner()
    captured = {}

    class FakeSeasonAnalyticsService:
        def __init__(self, client):
            pass

        def get_season_summary(self, year):
            captured["year"] = year
            return SimpleNamespace(top_drivers_standings=[], full_drivers_standings=[])

    monkeypatch.setattr(history_commands, "get_active_season", lambda: 2027)
    monkeypatch.setattr("apexgrid.historical.api_client.HistoricalAPIClient", lambda: object())
    monkeypatch.setattr("apexgrid.historical.analytics.season_analytics.SeasonAnalyticsService", FakeSeasonAnalyticsService)

    res = runner.invoke(history_commands.history_app, ["standings"])
    assert res.exit_code == 0, res.output
    assert captured["year"] == 2027


def test_menu_view_outputs_uses_data_manager_outputs_dir(tmp_path, monkeypatch, capsys):
    m = menu.InteractiveMenu(root_dir=tmp_path)
    custom_out = tmp_path / "custom_outputs"
    (custom_out / "monza").mkdir(parents=True)
    (custom_out / "monza" / "pred.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    m.data_manager.outputs_dir = custom_out

    monkeypatch.setattr(menu, "clear_screen", lambda: None)
    monkeypatch.setattr(menu, "print_banner", lambda **kwargs: None)
    monkeypatch.setattr(menu, "print_header", lambda *args, **kwargs: None)
    monkeypatch.setattr(menu, "prompt_choice", lambda *args, **kwargs: "0")

    m.menu_view_outputs()
    out = capsys.readouterr().out
    assert "MONZA" in out


def test_browse_track_outputs_sorts_newest_first(tmp_path, monkeypatch, capsys):
    m = menu.InteractiveMenu(root_dir=tmp_path)
    track_dir = tmp_path / "monza"
    track_dir.mkdir()
    older = track_dir / "a_older.csv"
    newer = track_dir / "z_newer.csv"
    older.write_text("old", encoding="utf-8")
    newer.write_text("new", encoding="utf-8")
    now = time.time()
    os.utime(older, (now - 100, now - 100))
    os.utime(newer, (now, now))

    monkeypatch.setattr(menu, "clear_screen", lambda: None)
    monkeypatch.setattr(menu, "print_header", lambda *args, **kwargs: None)
    monkeypatch.setattr(menu, "prompt_choice", lambda *args, **kwargs: "0")

    m._browse_track_outputs(track_dir)
    out = capsys.readouterr().out
    assert out.index("z_newer.csv") < out.index("a_older.csv")


def test_historical_menu_reliability_header_interpolates_active_season(monkeypatch):
    headers_seen = []
    choices = iter(["1", "0"])

    monkeypatch.setattr(historical_menu, "get_active_season", lambda: 2028)
    monkeypatch.setattr(historical_menu, "prompt_choice", lambda *args, **kwargs: next(choices))
    monkeypatch.setattr(historical_menu, "print_header", lambda title, subtitle="": headers_seen.append(title))
    monkeypatch.setattr(historical_menu, "print_table", lambda *args, **kwargs: None)
    monkeypatch.setattr(historical_menu, "prompt_str", lambda *args, **kwargs: "")

    hm = historical_menu.HistoricalStatsMenu()
    hm.view_reliability_stats()
    assert any("1950–2028" in h for h in headers_seen)


def test_static_historical_snapshots_labeled_explicitly():
    streaks = AllTimeRecordsService().get_consecutive_records("consecutive_starts")
    assert any("static ref" in str(r.get("races", "")) for r in streaks)
    eras = ReliabilityAnalyticsService().get_season_attrition_rates()
    assert any("static ref" in str(e.get("era", "")) for e in eras)
    constructors = ReliabilityAnalyticsService().get_most_reliable_constructors()
    assert all("static ref" in str(c.get("era", "")) for c in constructors)
