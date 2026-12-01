from unittest.mock import MagicMock

from apexgrid.cli import history_commands
from apexgrid.historical.models import QualifyingResultEntry


def test_practice_command_uses_classification_service(monkeypatch):
    service = MagicMock()
    service.get_practice_classification.return_value = [{
        "position": 1,
        "driver": "VER",
        "best_lap_time": "1:30.000",
        "gap": "P1",
        "laps_completed": 20,
    }]
    monkeypatch.setattr(
        "apexgrid.historical.analytics.session_results.SessionResultsService",
        lambda: service,
    )

    with history_commands.console.capture() as capture:
        history_commands.history_session(2024, 7, "fp2")

    service.get_practice_classification.assert_called_once_with(2024, 7, session_type="fp2")
    assert "1:30.000" in capture.get()


def test_sprint_qualifying_command_displays_entry_attributes(monkeypatch):
    service = MagicMock()
    service.get_sprint_qualifying_results.return_value = [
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
    monkeypatch.setattr(
        "apexgrid.historical.analytics.session_results.SessionResultsService",
        lambda: service,
    )

    with history_commands.console.capture() as capture:
        history_commands.history_session(2024, 7, "sprint_qualifying")

    output = capture.get()
    assert "Lando Norris" in output
    assert "1:28.000" in output
