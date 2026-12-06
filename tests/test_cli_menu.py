import pytest
from typer.testing import CliRunner

from apexgrid.cli.typer_app import app

runner = CliRunner()


def test_root_help_lists_core_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("predict", "evaluate", "validate", "collect", "clean", "circuits", "health", "menu", "history"):
        assert command in result.output


def test_history_help_lists_subcommands():
    result = runner.invoke(app, ["history", "--help"])
    assert result.exit_code == 0
    for command in ("driver", "h2h", "qualifying", "race", "circuit", "standings", "session", "dominance", "records", "reliability", "eras"):
        assert command in result.output


def test_predict_help():
    result = runner.invoke(app, ["predict", "--help"])
    assert result.exit_code == 0
    assert "Usage" in result.output


def test_clean_force_option_uses_unambiguous_short_flag():
    from typer.main import get_command

    clean_command = get_command(app).commands["clean"]
    options = {option.name: option.opts for option in clean_command.params}

    assert options["force"] == ["--force", "-f"]
    assert "-y" in options["year"]
    assert "-y" not in options["force"]


def test_evaluate_title_shows_actual_training_rounds(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    pipeline = SimpleNamespace(
        tracks_config={"tracks": {"test_track": {}}},
        data_loader=SimpleNamespace(
            load_season_rounds=MagicMock(return_value=(None, None)),
            load_all_practice_sessions=MagicMock(return_value={}),
        ),
        feature_engineer=SimpleNamespace(build_training_dataset=MagicMock(return_value=object())),
        model_evaluator=SimpleNamespace(
            evaluate_walk_forward=MagicMock(return_value={
                "ensemble_comparisons": [{
                    "model_name": "ensemble",
                    "mae": 1.0,
                    "medae": 1.0,
                    "rmse": 1.0,
                    "spearman": 1.0,
                }],
                "empirical_dnf_rate": 0.1,
            })
        ),
    )
    monkeypatch.setattr(
        "apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline",
        lambda root_dir: pipeline,
    )
    event = SimpleNamespace(round_number=4, circuit_key="test_track")
    calendar = SimpleNamespace(
        get_event_by_circuit=lambda year, track_key: event,
        get_event_by_round=lambda year, round_number: event,
    )
    monkeypatch.setattr("apexgrid.data.calendar_service.CalendarService", lambda root_dir: calendar)

    result = runner.invoke(app, ["evaluate", "--track", "test_track", "--year", "2026"])
    assert result.exit_code == 0
    assert "Rounds 1–3" in result.output


def test_validate_command_builds_target_features_without_undefined_track_info(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import pandas as pd

    feature_engineer = SimpleNamespace(
        build_training_dataset=MagicMock(return_value=pd.DataFrame()),
        build_target_dataset=MagicMock(return_value=pd.DataFrame()),
    )
    audit_leakage = MagicMock(return_value={
        "is_clean": True,
        "training_samples": 1,
        "target_drivers": 1,
        "violations": [],
    })
    pipeline = SimpleNamespace(
        tracks_config={"tracks": {"bahrain": {"display_name": "Bahrain Circuit"}}},
        data_loader=SimpleNamespace(
            load_season_rounds=MagicMock(return_value=(pd.DataFrame(), pd.DataFrame())),
            load_all_practice_sessions=MagicMock(return_value={}),
            load_weekend_sessions=MagicMock(return_value={}),
            load_target_qualifying=MagicMock(
                return_value=pd.DataFrame({"Abbreviation": ["VER"], "Position": [1]})
            ),
        ),
        feature_engineer=feature_engineer,
        data_validator=SimpleNamespace(audit_leakage=audit_leakage),
    )
    event = SimpleNamespace(round_number=2)
    monkeypatch.setattr(
        "apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline",
        lambda root_dir: pipeline,
    )
    monkeypatch.setattr(
        "apexgrid.data.calendar_service.CalendarService",
        lambda root_dir: SimpleNamespace(get_event_by_circuit=lambda year, key: event),
    )

    result = runner.invoke(app, ["validate", "--track", "bahrain", "--year", "2026"])

    assert result.exit_code == 0, result.output
    assert "PASSED" in result.output
    assert feature_engineer.build_target_dataset.call_args.kwargs["track_name"] == "Bahrain Circuit"
    assert audit_leakage.call_args.kwargs["stage"] == "after_qualifying"


def test_prediction_results_display_missing_team_name(tmp_path, capsys):
    import pandas as pd

    from apexgrid.cli.menu import InteractiveMenu

    menu = InteractiveMenu(root_dir=tmp_path)
    menu._display_prediction_results({
        "predictions": pd.DataFrame([{
            "PredictedPosition": 1,
            "Abbreviation": "VER",
            "TeamName": None,
            "ExpectedFinish": 1.0,
            "WinProbability": 80.0,
            "Top3Probability": 95.0,
            "PointsProbability": 99.0,
            "P5": 1,
            "P95": 3,
        }]),
        "track_name": "Test Track",
        "year": 2026,
        "stage": "after_qualifying",
        "output_dir": "",
    })
    output = capsys.readouterr().out
    assert "VER" in output
    assert "Team" in output


def test_predict_display_handles_missing_strategy_values(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import pandas as pd

    predictions = pd.DataFrame([{
        "PredictedPosition": 1,
        "Abbreviation": "VER",
        "TeamName": "Red Bull",
        "ActualStartingGrid": 1,
        "ExpectedFinish": 1.0,
        "WinProbability": 80.0,
        "Top3Probability": 95.0,
        "PointsProbability": 99.0,
        "P5": 1,
        "P95": 3,
        "RecommendedStrategy": "1-Stop",
        "OptimalStops": float("nan"),
        "StrategyDeltaSec": None,
    }])
    pipeline = SimpleNamespace(run=MagicMock(return_value={
        "predictions": predictions,
        "track_name": "Test Track",
        "selected_model": "ensemble",
        "selected_mae": 1.0,
        "grid_meta": {},
        "output_dir": "",
    }))
    monkeypatch.setattr(
        "apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline",
        lambda root_dir: pipeline,
    )

    result = runner.invoke(app, ["predict", "--track", "test_track", "--year", "2026", "--top", "1"])

    assert result.exit_code == 0
    assert "1-Stop" in result.output
    assert "-" in result.output


def test_cancelled_year_prompts_stop_collectors_and_deletions(tmp_path, monkeypatch):
    from apexgrid.cli.menu import InteractiveMenu

    menu = InteractiveMenu(root_dir=tmp_path)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_int", lambda *args, **kwargs: None)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_str", lambda *args, **kwargs: "austin")
    monkeypatch.setattr(
        "apexgrid.data.collect_season.collect_season_data",
        lambda *args, **kwargs: pytest.fail("cancelled year must not run full season collector"),
    )
    monkeypatch.setattr(
        "apexgrid.data.collect_season.collect_grand_prix",
        lambda *args, **kwargs: pytest.fail("cancelled year must not run track collector"),
    )
    monkeypatch.setattr(
        menu.data_manager,
        "discover_grand_prix_data",
        lambda *args, **kwargs: pytest.fail("cancelled year must not discover grand prix data for deletion"),
    )

    menu._run_full_season_collector()
    menu._run_track_collector()
    menu._run_season_collector()
    menu._handle_delete_grand_prix_data()

    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *args, **kwargs: "2")
    monkeypatch.setattr(
        menu.data_manager,
        "discover_cache_data",
        lambda **kwargs: pytest.fail("cancelled cache year must not broaden to all years"),
    )
    menu._handle_delete_cached_data()


def test_round_session_zero_returns_to_circuit_list(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from apexgrid.cli.menu import InteractiveMenu

    menu = InteractiveMenu(root_dir=tmp_path)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *args, **kwargs: "0")
    event = SimpleNamespace(
        event_name="Test Grand Prix",
        circuit_name="Test Circuit",
        round_number=1,
        sessions={"Practice 1": None},
    )
    monkeypatch.setattr(menu, "_check_session_dataset_availability", lambda *args, **kwargs: "UNKNOWN")
    assert menu._display_round_session_availability(event, 2026) == "back"


def test_typer_predict_auto_model_routing(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import pandas as pd
    from typer.testing import CliRunner

    from apexgrid.cli.typer_app import app

    runner = CliRunner()
    predictions = pd.DataFrame([{
        "PredictedPosition": 1,
        "Abbreviation": "VER",
        "TeamName": "Red Bull",
        "ActualStartingGrid": 1,
        "ExpectedFinish": 1.0,
        "WinProbability": 80.0,
        "Top3Probability": 95.0,
        "PointsProbability": 99.0,
        "P5": 1,
        "P95": 3,
    }])
    pipeline = SimpleNamespace(run=MagicMock(return_value={
        "predictions": predictions,
        "track_name": "Test Track",
        "selected_model": "100% Ridge",
        "selected_mae": 2.95,
        "grid_meta": {},
        "output_dir": "",
    }))
    monkeypatch.setattr(
        "apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline",
        lambda root_dir: pipeline,
    )

    result = runner.invoke(
        app,
        ["predict", "--track", "test_track", "--year", "2026", "--model", "auto", "--top", "1"],
    )

    assert result.exit_code == 0
    assert pipeline.run.call_args.kwargs["model"] == "auto"


def test_menu_option_8_routes_to_auto_model(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import pandas as pd

    from apexgrid.cli.menu import InteractiveMenu

    menu = InteractiveMenu(root_dir=tmp_path)
    event = SimpleNamespace(
        event_name="Italian Grand Prix",
        circuit_name="Autodromo Nazionale Monza",
        circuit_key="monza",
        country="Italy",
        event_date="2026-09-06",
        round_number=13,
        is_sprint=False,
        sessions={"Practice 1": "2026-09-04", "Qualifying": "2026-09-05", "Race": "2026-09-06"},
    )
    monkeypatch.setattr("apexgrid.cli.menu.clear_screen", lambda: None)
    monkeypatch.setattr("apexgrid.cli.menu.print_banner", lambda *a, **kw: None)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_int", lambda *a, **kw: 2026)
    monkeypatch.setattr(menu.calendar_service, "get_calendar", lambda y: [event])
    monkeypatch.setattr(menu, "_get_default_circuit_for_season", lambda y: ("monza", 13))
    monkeypatch.setattr(menu, "_get_stage_availability_metadata", lambda *a, **kw: [
        {"num": "1", "key": "after_qualifying", "label": "After Qualifying", "desc": "After Qualifying", "selectable": True, "badge": "[READY]", "block_reason": ""}
    ])
    monkeypatch.setattr("apexgrid.cli.menu.is_internet_available", lambda: False)
    monkeypatch.setattr(menu, "_audit_prediction_readiness", lambda *a, **kw: (True, [("OK", "Ready")]))
    monkeypatch.setattr("apexgrid.cli.menu.prompt_confirm", lambda *a, **kw: False)
    monkeypatch.setattr("apexgrid.cli.menu.prompt_str", lambda *a, **kw: "")

    # Step 2 event ("1"), Step 3 stage ("1"), Step 5 model ("8" -> auto), Step 7 display ("1")
    choices = iter(["1", "1", "8", "1"])
    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *a, **kw: next(choices))

    mock_pipeline = SimpleNamespace(run=MagicMock(return_value={
        "predictions": pd.DataFrame([{"PredictedPosition": 1, "Abbreviation": "VER", "TeamName": "Red Bull"}]),
        "track_name": "Italian Grand Prix",
        "selected_model": "100% Ridge",
        "selected_mae": 2.95,
        "output_dir": str(tmp_path),
    }))
    monkeypatch.setattr(menu, "_get_pipeline", lambda: mock_pipeline)
    monkeypatch.setattr(menu, "_display_prediction_results", lambda *a, **kw: None)
    monkeypatch.setattr(menu, "_handle_post_prediction_actions", lambda *a, **kw: None)

    menu.menu_predict_race()

    assert mock_pipeline.run.call_args.kwargs["model"] == "auto"


def test_circuits_command():
    result = runner.invoke(app, ["circuits"])
    assert result.exit_code == 0
    assert "World Championship Calendar" in result.output


def test_health_command():
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0
    assert "ApexGrid System Health" in result.output


def test_clean_requires_target():
    result = runner.invoke(app, ["clean"])
    assert result.exit_code == 2
    assert "Must specify" in result.output


def test_predict_requires_track():
    result = runner.invoke(app, ["predict"])
    assert result.exit_code != 0


def test_invalid_model_is_rejected():
    result = runner.invoke(app, ["predict", "-t", "melbourne", "-m", "invalid"])
    assert result.exit_code != 0


def test_default_menu_route():
    from unittest.mock import patch
    with patch("apexgrid.cli.menu.InteractiveMenu.run", return_value=None) as mock_run:
        result = runner.invoke(app, [])
        assert result.exit_code == 0
        assert mock_run.call_count == 1


def test_predict_stage_before_race_readiness(tmp_path):
    from apexgrid.cli.menu import InteractiveMenu
    menu = InteractiveMenu(root_dir=tmp_path)
    ready, details = menu._audit_prediction_readiness(
        track_key="melbourne",
        year=2026,
        round_num=1,
        stage="before_race",
        is_sprint=False,
    )
    assert ready is False
    assert len(details) >= 2
    statuses = [status for status, _ in details]
    assert "MISSING" in statuses
    assert any("Round 1" in msg or "Qualifying" in msg or "Grid" in msg for _, msg in details)


def test_forecast_mode_prompt_conditional_on_pre_quali_stages(tmp_path, monkeypatch):
    from apexgrid.cli.menu import InteractiveMenu

    menu = InteractiveMenu(root_dir=tmp_path)
    prompt_calls = []

    def fake_prompt_choice(prompt_text, valid_choices, default=None):
        prompt_calls.append(prompt_text)
        return "2"

    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", fake_prompt_choice)

    for stg in ["pre_fp1", "after_fp1", "after_fp2", "after_fp3", "after_sprint_qualifying", "after_sprint_race"]:
        prompt_calls.clear()
        mode = menu._prompt_forecast_mode(2026, round_num=5, track_display="Qatar", stage=stg)
        assert mode == "quali_only"
        assert len(prompt_calls) == 1

    for stg in ["after_qualifying", "before_race", "post_race"]:
        prompt_calls.clear()
        mode = menu._prompt_forecast_mode(2026, round_num=5, track_display="Qatar", stage=stg)
        assert mode == "full"
        assert len(prompt_calls) == 0


def test_post_prediction_actions_shows_qualifying_when_csv_exists(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    import pandas as pd

    from apexgrid.cli.menu import InteractiveMenu

    menu = InteractiveMenu(root_dir=tmp_path)
    quali_csv = tmp_path / "qatar_2026_qualifying_predictions.csv"
    pd.DataFrame([{
        "PredictedPosition": 1,
        "Abbreviation": "VER",
        "TeamName": "Red Bull Racing",
        "ExpectedQualifyingPosition": 1.85,
        "PoleProbability": 42.0,
        "Top3Probability": 78.0,
        "Top5Probability": 91.0,
        "P5": 1,
        "P95": 5,
    }]).to_csv(quali_csv, index=False)

    menu._display_qualifying_results = MagicMock()
    choices = iter(["5", "0"])
    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *args, **kwargs: next(choices))
    monkeypatch.setattr("apexgrid.cli.menu.prompt_str", lambda *args, **kwargs: "")

    results = {
        "output_dir": str(tmp_path),
        "track_key": "qatar",
        "track_name": "Qatar Grand Prix",
        "year": 2026,
        "stage": "after_fp2",
        "predictions": pd.DataFrame([{"Abbreviation": "VER"}]),
    }
    menu._handle_post_prediction_actions(results)
    menu._display_qualifying_results.assert_called_once()


def test_predict_quali_cli_rejects_post_qualifying_stage():
    for stg in ["after_qualifying", "before_race", "post_race"]:
        result = runner.invoke(app, ["predict-quali", "-t", "qatar", "-s", stg])
        assert result.exit_code == 2
        assert "not a pre-qualifying stage" in result.output


def test_predict_quali_cli_runs_pre_qualifying_stage(tmp_path):
    from unittest.mock import patch

    import pandas as pd

    mock_res = {
        "track_key": "qatar",
        "track_name": "Qatar Grand Prix",
        "year": 2026,
        "stage": "after_fp3",
        "selected_mae": None,
        "calibrated_sigma": 2.85,
        "output_dir": str(tmp_path),
        "predictions": pd.DataFrame([{
            "PredictedPosition": 1,
            "Abbreviation": "NOR",
            "TeamName": "McLaren",
            "ExpectedQualifyingPosition": 2.10,
            "PoleProbability": 38.5,
            "Top3Probability": 72.0,
            "Top5Probability": 88.0,
            "P5": 1,
            "P95": 6,
        }]),
    }
    with patch("apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline.predict_qualifying", return_value=mock_res) as mock_pq:
        result = runner.invoke(app, ["predict-quali", "-t", "qatar", "-y", "2026", "-s", "after_fp3"])
        assert result.exit_code == 0
        assert mock_pq.call_count == 1
        assert "QUALIFYING & POLE PREDICTION" in result.output
        assert "NOR" in result.output


def test_evaluate_accepts_circuit_alias():
    from types import SimpleNamespace
    from unittest.mock import patch
    # 'cota' resolves to 'austin'; stop after calendar-backed circuit validation.
    calendar_event = SimpleNamespace(round_number=5, circuit_key="austin")
    calendar = SimpleNamespace(get_event_by_round=lambda year, round_number: calendar_event)
    with (
        patch("apexgrid.data.calendar_service.CalendarService", return_value=calendar),
        patch("apexgrid.data.data_loader.DataLoader.load_season_rounds", side_effect=RuntimeError("STOP_AFTER_LOOKUP")),
    ):
        result = runner.invoke(app, ["evaluate", "-t", "cota", "-y", "2026", "-r", "5"])
        assert "is not present in the" not in result.output
        assert "STOP_AFTER_LOOKUP" in result.output


def test_history_circuit_renders_track_spec_card():
    from unittest.mock import patch

    from apexgrid.historical.analytics.models import CircuitAnalyticsSummary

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
        result = runner.invoke(app, ["history", "circuit", "qatar"])
        assert result.exit_code == 0
        assert "Technical Specs" in result.output
        assert "1:22.384" in result.output
        assert "16 turns" in result.output


def test_post_prediction_actions_shows_model_comparison_when_csv_exists(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    import pandas as pd

    from apexgrid.cli.menu import InteractiveMenu

    menu = InteractiveMenu(root_dir=tmp_path)
    comp_csv = tmp_path / "qatar_2026_model_comparison.csv"
    pd.DataFrame([{
        "model_name": "Validated Multi-Model (40% RF / 30% XGB / 30% Ridge)",
        "mae": 2.5324,
        "medae": 2.0100,
        "rmse": 3.1200,
        "spearman": 0.7420,
    }]).to_csv(comp_csv, index=False)

    menu._show_model_comparison = MagicMock()
    choices = iter(["5", "0"])
    monkeypatch.setattr("apexgrid.cli.menu.prompt_choice", lambda *args, **kwargs: next(choices))
    monkeypatch.setattr("apexgrid.cli.menu.prompt_str", lambda *args, **kwargs: "")

    results = {
        "output_dir": str(tmp_path),
        "track_key": "qatar",
        "track_name": "Qatar Grand Prix",
        "year": 2026,
        "stage": "after_qualifying",
        "predictions": pd.DataFrame([{"Abbreviation": "VER"}]),
    }
    menu._handle_post_prediction_actions(results)
    menu._show_model_comparison.assert_called_once()


@pytest.mark.slow
def test_validate_command_unmocked_multi_round_integration(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pandas as pd

    from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline

    season_dir = tmp_path / "data" / "raw" / "season" / "2025"
    season_dir.mkdir(parents=True, exist_ok=True)
    drivers = [(f"D{i:02d}", f"Team_{i // 2}") for i in range(1, 21)]
    for rnd in (1, 2):
        pd.DataFrame([
            {
                "Round": rnd,
                "Year": 2025,
                "Abbreviation": drv,
                "TeamName": team,
                "Position": idx,
                "GridPosition": idx,
                "Status": "Finished",
                "Points": 26 - idx * 4,
                "Race": "Bahrain Grand Prix",
            }
            for idx, (drv, team) in enumerate(drivers, start=1)
        ]).to_csv(season_dir / f"2025_round_{rnd}_race.csv", index=False)
        pd.DataFrame([
            {"Round": rnd, "Abbreviation": drv, "TeamName": team, "Position": idx, "Q1": f"1:30.{idx}00"}
            for idx, (drv, team) in enumerate(drivers, start=1)
        ]).to_csv(season_dir / f"2025_round_{rnd}_qualifying.csv", index=False)
        pd.DataFrame([
            {"Abbreviation": drv, "TeamName": team, "LapNumber": 5, "LapTimeSeconds": 82.0 + idx * 0.2}
            for idx, (drv, team) in enumerate(drivers, start=1)
        ]).to_csv(season_dir / f"2025_round_{rnd}_fp1.csv", index=False)

    pd.DataFrame([
        {"Abbreviation": drv, "TeamName": team, "Position": idx, "Q1": f"1:30.{idx}00"}
        for idx, (drv, team) in enumerate(drivers, start=1)
    ]).to_csv(season_dir / "2025_round_3_qualifying.csv", index=False)

    real_pipeline = RacePredictionPipeline(root_dir=tmp_path)
    monkeypatch.setattr(
        "apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline",
        lambda root_dir: real_pipeline,
    )
    events = [
        SimpleNamespace(round_number=1, circuit_key="bahrain", event_name="Bahrain Grand Prix", is_sprint=False),
        SimpleNamespace(round_number=2, circuit_key="bahrain", event_name="Bahrain Grand Prix", is_sprint=False),
        SimpleNamespace(round_number=3, circuit_key="bahrain", event_name="Bahrain Grand Prix", is_sprint=False),
    ]
    monkeypatch.setattr(
        "apexgrid.data.calendar_service.CalendarService",
        lambda root_dir: SimpleNamespace(
            get_event_by_circuit=lambda year, key: events[2],
            get_event_by_round=lambda year, round_number: events[round_number - 1] if 1 <= round_number <= 3 else None,
            get_season_schedule=lambda year: events,
        ),
    )

    result = runner.invoke(app, ["validate", "--track", "bahrain", "--year", "2025", "--stage", "after_qualifying"])
    assert result.exit_code == 0, result.output
    assert "PASSED" in result.output
