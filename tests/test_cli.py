"""Tests for Typer CLI commands, InteractiveMenu, history commands, and terminal UI guards."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from typer.main import get_command
from typer.testing import CliRunner

from apexgrid.cli import history_commands
from apexgrid.cli.menu import InteractiveMenu
from apexgrid.cli.resize_guard import DEFAULT_DEBOUNCE_SECONDS, TerminalResizeWatcher
from apexgrid.cli.typer_app import app
from apexgrid.historical.analytics.models import CircuitAnalyticsSummary
from apexgrid.historical.models import QualifyingResultEntry

runner = CliRunner()


def test_cli_registers_core_and_history_subcommands_and_clean_flags():
    root_cmds = set(get_command(app).commands.keys())
    for cmd in ("predict", "evaluate", "validate", "collect", "clean", "circuits", "health", "menu", "history"):
        assert cmd in root_cmds

    hist_cmds = set(get_command(app).commands["history"].commands.keys())
    assert hist_cmds == {
        "driver",
        "h2h",
        "qualifying",
        "race",
        "circuit",
        "standings",
        "session",
        "dominance",
        "records",
        "reliability",
        "eras",
    }

    clean_opts = {opt.name: opt.opts for opt in get_command(app).commands["clean"].params}
    assert clean_opts["force"] == ["--force", "-f"]
    assert "-y" in clean_opts["year"]
    assert "-y" not in clean_opts["force"]


def test_predict_rejects_invalid_custom_weight_sum():
    res = runner.invoke(
        app,
        ["predict", "-t", "melbourne", "-m", "hybrid", "--rf-weight", "70", "--xgb-weight", "20"],
    )
    assert res.exit_code == 2
    assert "Weight sum must equal 100%" in res.output


def test_evaluate_command_shows_training_rounds(monkeypatch):
    pipeline = SimpleNamespace(
        tracks_config={"tracks": {"test_track": {}}},
        data_loader=SimpleNamespace(
            load_season_rounds=MagicMock(return_value=(None, None)),
            load_all_practice_sessions=MagicMock(return_value={}),
        ),
        feature_engineer=SimpleNamespace(build_training_dataset=MagicMock(return_value=object())),
        model_evaluator=SimpleNamespace(
            evaluate_walk_forward=MagicMock(
                return_value={
                    "ensemble_comparisons": [
                        {"model_name": "ensemble", "mae": 1.0, "medae": 1.0, "rmse": 1.0, "spearman": 1.0}
                    ],
                    "empirical_dnf_rate": 0.1,
                }
            )
        ),
    )
    monkeypatch.setattr("apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline", lambda root_dir: pipeline)
    event = SimpleNamespace(round_number=4, circuit_key="test_track")
    calendar = SimpleNamespace(
        get_event_by_circuit=lambda year, key: event,
        get_event_by_round=lambda year, rnd: event,
    )
    monkeypatch.setattr("apexgrid.data.calendar_service.CalendarService", lambda root_dir: calendar)

    res = runner.invoke(app, ["evaluate", "--track", "test_track", "--year", "2026"])
    assert res.exit_code == 0
    assert "Rounds 1–3" in res.output


def test_evaluate_accepts_circuit_alias():
    # Alias 'cota' -> 'austin' passes validation before loader runs
    cota_event = SimpleNamespace(round_number=5, circuit_key="austin")
    with (
        patch("apexgrid.data.calendar_service.CalendarService", return_value=SimpleNamespace(get_event_by_round=lambda y, r: cota_event)),
        patch("apexgrid.data.data_loader.DataLoader.load_season_rounds", side_effect=RuntimeError("STOP_AFTER_LOOKUP")),
    ):
        alias_res = runner.invoke(app, ["evaluate", "-t", "cota", "-y", "2026", "-r", "5"])
        assert "is not present in the" not in alias_res.output
        assert "STOP_AFTER_LOOKUP" in alias_res.output


def test_validate_command(monkeypatch):
    feature_engineer = SimpleNamespace(
        build_training_dataset=MagicMock(return_value=pd.DataFrame()),
        build_target_dataset=MagicMock(return_value=pd.DataFrame()),
    )
    audit_leakage = MagicMock(
        return_value={"is_clean": True, "training_samples": 1, "target_drivers": 1, "violations": []}
    )
    pipeline = SimpleNamespace(
        tracks_config={"tracks": {"bahrain": {"display_name": "Bahrain Circuit"}}},
        data_loader=SimpleNamespace(
            load_season_rounds=MagicMock(return_value=(pd.DataFrame(), pd.DataFrame())),
            load_all_practice_sessions=MagicMock(return_value={}),
            load_weekend_sessions=MagicMock(return_value={}),
            load_target_qualifying=MagicMock(return_value=pd.DataFrame({"Abbreviation": ["VER"], "Position": [1]})),
        ),
        feature_engineer=feature_engineer,
        data_validator=SimpleNamespace(audit_leakage=audit_leakage),
    )
    event = SimpleNamespace(round_number=2)
    monkeypatch.setattr("apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline", lambda root_dir: pipeline)
    monkeypatch.setattr(
        "apexgrid.data.calendar_service.CalendarService",
        lambda root_dir: SimpleNamespace(get_event_by_circuit=lambda y, k: event),
    )

    res = runner.invoke(app, ["validate", "--track", "bahrain", "--year", "2026"])
    assert res.exit_code == 0, res.output
    assert "PASSED" in res.output
    assert feature_engineer.build_target_dataset.call_args.kwargs["track_name"] == "Bahrain Circuit"
    assert audit_leakage.call_args.kwargs["stage"] == "after_qualifying"


def test_predict_quali_command():
    mock_quali = {
        "track_name": "Qatar Grand Prix",
        "year": 2026,
        "stage": "after_fp3",
        "calibrated_sigma": 2.1,
        "calibration_source": "walk_forward_oof",
        "output_dir": "",
        "predictions": pd.DataFrame(
            [
                {
                    "PredictedPosition": 1,
                    "Abbreviation": "NOR",
                    "TeamName": "McLaren",
                    "ExpectedQualifyingPosition": 2.10,
                    "PoleProbability": 38.5,
                    "Top3Probability": 72.0,
                    "Top5Probability": 88.0,
                    "P5": 1,
                    "P95": 6,
                }
            ]
        ),
    }
    with patch("apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline.predict_qualifying", return_value=mock_quali) as mock_pq:
        pq_res = runner.invoke(app, ["predict-quali", "-t", "qatar", "-y", "2026", "-s", "after_fp3"])
        assert pq_res.exit_code == 0
        assert mock_pq.call_count == 1
        assert "NOR" in pq_res.output


def test_history_circuit_and_session_commands(monkeypatch):
    mock_summary = CircuitAnalyticsSummary(
        circuit_id="losail",
        circuit_name="Lusail International Circuit",
        locality="Lusail",
        country="Qatar",
        first_gp_year=2021,
        last_gp_year=2025,
        total_races_hosted=4,
        top_winning_drivers=[("Max Verstappen", 2)],
        top_winning_constructors=[("Red Bull", 2)],
        top_podium_drivers=[("Max Verstappen", 3)],
        recent_winners=[(2025, "Max Verstappen", "Red Bull")],
    )
    with patch("apexgrid.historical.analytics.circuit_analytics.CircuitAnalyticsService.get_circuit_history", return_value=mock_summary):
        res = runner.invoke(app, ["history", "circuit", "qatar"])
        assert res.exit_code == 0
        assert "Technical Specs" in res.output
        assert "16 turns" in res.output

    svc = MagicMock()
    svc.get_practice_classification.return_value = [
        {"position": 1, "driver": "VER", "best_lap_time": "1:30.000", "gap": "P1", "laps_completed": 20}
    ]
    svc.get_sprint_qualifying_results.return_value = [
        QualifyingResultEntry(
            position=1,
            driver_id="norris",
            driver_name="Lando Norris",
            driver_code="NOR",
            constructor_id="mclaren",
            constructor_name="McLaren",
            best_lap_time="1:28.000",
            gap_to_pole="P1",
        )
    ]
    monkeypatch.setattr("apexgrid.historical.analytics.session_results.SessionResultsService", lambda: svc)

    with history_commands.console.capture() as cap_fp2:
        history_commands.history_session(2024, 7, "fp2")
    assert "1:30.000" in cap_fp2.get()

    with history_commands.console.capture() as cap_sq:
        history_commands.history_session(2024, 7, "sprint_qualifying")
    assert "Lando Norris" in cap_sq.get()


def test_interactive_menu_display_post_actions_and_fastf1_only_cleanup(isolated_root, monkeypatch, capsys):
    menu = InteractiveMenu(root_dir=isolated_root)
    menu._display_prediction_results(
        {
            "predictions": pd.DataFrame(
                [
                    {
                        "PredictedPosition": 1,
                        "Abbreviation": "VER",
                        "TeamName": None,
                        "ExpectedFinish": 1.0,
                        "WinProbability": 70.0,
                        "Top3Probability": 90.0,
                        "PointsProbability": 98.0,
                        "P5": 1,
                        "P95": 3,
                        "RecommendedStrategy": "1-Stop",
                        "OptimalStops": np.nan,
                        "StrategyDeltaSec": None,
                    }
                ]
            ),
            "track_name": "Bahrain",
            "year": 2026,
            "stage": "after_qualifying",
            "output_dir": "",
        }
    )
    out = capsys.readouterr().out
    assert "VER" in out
    assert "1-Stop" in out

    # Post-prediction menu dispatches to model comparison when CSV exists
    comp_csv = isolated_root / "outputs" / "qatar_2026_model_comparison.csv"
    pd.DataFrame(
        [{"model_name": "Validated Multi-Model", "mae": 2.53, "medae": 2.01, "rmse": 3.12, "spearman": 0.74}]
    ).to_csv(comp_csv, index=False)
    menu._show_model_comparison = MagicMock()
    choices = iter(["5", "0"])
    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *a, **kw: next(choices))
    monkeypatch.setattr("apexgrid.cli.menu.prompt_str", lambda *a, **kw: "")
    menu._handle_post_prediction_actions(
        {
            "output_dir": str(isolated_root / "outputs"),
            "track_key": "qatar",
            "track_name": "Qatar Grand Prix",
            "year": 2026,
            "stage": "after_qualifying",
            "predictions": pd.DataFrame([{"Abbreviation": "VER"}]),
        }
    )
    menu._show_model_comparison.assert_called_once()

    # Cache menu option 1 deletes only fastf1 cache, preserving grids/ and calendar/
    ff1_file = isolated_root / "data" / "cache" / "fastf1" / "http_cache.sqlite"
    grid_file = isolated_root / "data" / "cache" / "grids" / "2026" / "monza" / "round_1" / "after_qualifying" / "openf1.json"
    cal_file = isolated_root / "data" / "cache" / "calendar" / "schedule_2026.json"
    for p in (ff1_file, grid_file, cal_file):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    monkeypatch.setattr("apexgrid.cli.menu.clear_screen", lambda: None)
    monkeypatch.setattr("apexgrid.cli.menu.print_banner", lambda *a, **kw: None)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *a, **kw: "1")
    monkeypatch.setattr("apexgrid.cli.menu.prompt_confirm", lambda *a, **kw: True)
    menu._handle_delete_cached_data()

    assert not ff1_file.exists()
    assert grid_file.exists()
    assert cal_file.exists()


def test_terminal_resize_watcher_debounce_and_cancel():
    state = {"size": (80, 24), "t": 0.0}
    triggered = []
    watcher = TerminalResizeWatcher(
        debounce_seconds=1.9,
        on_resize=triggered.append,
        size_provider=lambda: state["size"],
        time_provider=lambda: state["t"],
    )
    state["size"], state["t"] = (90, 24), 0.5
    assert watcher.poll_once() is None
    state["size"], state["t"] = (105, 30), 1.0
    assert watcher.poll_once() is None
    state["t"] = 2.0
    assert watcher.poll_once() is None
    state["t"] = 3.0
    assert watcher.poll_once() == (105, 30)
    assert triggered == [(105, 30)]

    # Dragged back to original size before debounce expires -> cancelled
    triggered.clear()
    state["size"], state["t"] = (80, 24), 4.0
    assert watcher.poll_once() is None
    state["size"], state["t"] = (105, 30), 6.0
    assert watcher.poll_once() is None
    assert triggered == []
    assert DEFAULT_DEBOUNCE_SECONDS > 0


def test_menu_reexports_prompt_int_for_prediction_wizard(isolated_root, monkeypatch):
    import apexgrid.cli.menu as menu_mod

    for attr in ("prompt_int", "prompt_choice", "prompt_confirm", "prompt_str", "print_success"):
        assert hasattr(menu_mod, attr)

    menu = InteractiveMenu(root_dir=isolated_root)
    called = []
    monkeypatch.setattr("apexgrid.cli.menu.clear_screen", lambda: None)
    monkeypatch.setattr("apexgrid.cli.menu.print_banner", lambda *a, **kw: None)
    monkeypatch.setattr(
        "apexgrid.cli.menu.prompt_int",
        lambda *a, **kw: called.append(True) or 0,
    )
    assert menu.menu_predict_race() is None
    assert called == [True]
