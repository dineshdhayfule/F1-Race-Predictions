"""Tests for the full 78-circuit F1 catalog and enriched drill-down in Circuit History."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from apexgrid.cli import historical_menu as hm_mod
from apexgrid.cli.historical_menu import HistoricalStatsMenu
from apexgrid.historical.analytics.circuit_analytics import CircuitAnalyticsService
from apexgrid.historical.analytics.models import CircuitAnalyticsSummary


def _make_menu(
    monkeypatch: pytest.MonkeyPatch,
    active_keys: set[str] | None = None,
) -> tuple[HistoricalStatsMenu, list[str]]:
    menu = HistoricalStatsMenu.__new__(HistoricalStatsMenu)
    queried: list[str] = []

    def _fake_history(ergast_id: str):
        queried.append(ergast_id)
        return None

    menu.circuit_service = SimpleNamespace(get_circuit_history=_fake_history)
    if active_keys is None:
        active_keys = {
            "abu_dhabi", "austin", "australia", "austria", "bahrain", "baku",
            "barcelona", "canada", "china", "hungary", "japan", "jeddah",
            "las_vegas", "madrid", "mexico", "miami", "monaco", "monza",
            "qatar", "sao_paulo", "silverstone", "singapore", "spa", "zandvoort",
        }
    monkeypatch.setattr(menu, "_get_active_calendar_keys", lambda _cfg: active_keys)
    monkeypatch.setattr(hm_mod, "print_header", lambda *a, **k: None)
    monkeypatch.setattr(hm_mod, "print_info", lambda *a, **k: None)
    monkeypatch.setattr(hm_mod, "print_warning", lambda *a, **k: None)
    monkeypatch.setattr(hm_mod, "print_table", lambda *a, **k: None)
    monkeypatch.setattr(hm_mod, "HAS_RICH", False)
    return menu, queried


def test_load_circuits_catalog_status_and_records_accuracy(monkeypatch: pytest.MonkeyPatch) -> None:
    menu, _ = _make_menu(monkeypatch)
    catalog = menu._load_circuits_catalog()

    assert len(catalog) == 78
    by_id = {c["ergast_id"]: c for c in catalog}

    assert by_id["silverstone"]["status"] == "Active"
    assert by_id["silverstone"]["has_records"] is True

    assert by_id["madring"]["status"] == "Active"
    assert by_id["madring"]["has_records"] is False

    assert by_id["sepang"]["status"] == "Historic"
    assert by_id["sepang"]["has_records"] is False

    assert by_id["nurburgring"]["status"] == "Historic"
    assert by_id["nurburgring"]["has_records"] is False

    active = [c for c in catalog if c["status"] == "Active"]
    historic = [c for c in catalog if c["status"] == "Historic"]
    assert len(active) == 24
    assert len(historic) == 54


def test_view_circuit_stats_selects_by_index_id_and_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    menu, queried = _make_menu(monkeypatch)
    catalog = menu._load_circuits_catalog()
    nurburgring_idx = next(i for i, c in enumerate(catalog, start=1) if c["ergast_id"] == "nurburgring")

    prompts = iter([str(nurburgring_idx), ""])
    monkeypatch.setattr(hm_mod, "prompt_str", lambda *a, **k: next(prompts, ""))
    menu.view_circuit_stats()
    assert queried[-1] == "nurburgring"

    prompts = iter(["brands_hatch", ""])
    monkeypatch.setattr(hm_mod, "prompt_str", lambda *a, **k: next(prompts, ""))
    menu.view_circuit_stats()
    assert queried[-1] == "brands_hatch"

    prompts = iter(["cota", ""])
    monkeypatch.setattr(hm_mod, "prompt_str", lambda *a, **k: next(prompts, ""))
    menu.view_circuit_stats()
    assert queried[-1] == "americas"


def test_view_circuit_stats_supports_filter_and_exit_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    menu, queried = _make_menu(monkeypatch)
    rendered_counts: list[int] = []
    orig_render = menu._render_circuits_catalog_table

    def _spy_render(circuits, title):
        rendered_counts.append(len(circuits))
        return orig_render(circuits, title)

    monkeypatch.setattr(menu, "_render_circuits_catalog_table", _spy_render)
    prompts = iter(["active", "historic", "all", "0"])
    monkeypatch.setattr(hm_mod, "prompt_str", lambda *a, **k: next(prompts, "0"))

    menu.view_circuit_stats()
    assert rendered_counts == [78, 24, 54, 78]
    assert queried == []


def test_view_circuit_stats_enriched_drilldown_and_no_records_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    menu, _ = _make_menu(monkeypatch)
    tables_printed: list[tuple[list[str], list[list[str]]]] = []
    info_msgs: list[str] = []
    monkeypatch.setattr(hm_mod, "print_table", lambda h, r, **k: tables_printed.append((h, r)))
    monkeypatch.setattr(hm_mod, "print_info", lambda msg: info_msgs.append(str(msg)))

    summary = CircuitAnalyticsSummary(
        circuit_id="silverstone",
        circuit_name="Silverstone Circuit",
        locality="Silverstone",
        country="UK",
        total_races_hosted=10,
        first_gp_year=2015,
        last_gp_year=2024,
        top_winning_drivers=[("Lewis Hamilton", 6)],
        top_winning_constructors=[("Mercedes", 6)],
        top_podium_drivers=[("Lewis Hamilton", 9)],
        recent_winners=[(2024 - i, f"Driver {i}", "Team") for i in range(8)],
        avg_dnf_rate=0.15,
        pole_to_win_rate=0.60,
    )
    menu.circuit_service = SimpleNamespace(get_circuit_history=lambda _eid: summary)

    prompts = iter(["silverstone", ""])
    monkeypatch.setattr(hm_mod, "prompt_str", lambda *a, **k: next(prompts, ""))
    menu.view_circuit_stats()

    # Spec card + Historical Race Context + Top Drivers + Top Constructors + Recent Winners (8 rows)
    assert any(h == ["Metric", "Value"] and any("15.0%" in row for row in r) for h, r in tables_printed)
    assert any(h == ["Year", "Winning Driver", "Constructor"] and len(r) == 8 for h, r in tables_printed)
    assert any(
        h == ["Specification", "Details"] and any("Pole / Qualifying Record" in row for row in r)
        for h, r in tables_printed
    )

    # Now test Records: No fallback when get_circuit_history returns None
    tables_printed.clear()
    info_msgs.clear()
    menu.circuit_service = SimpleNamespace(get_circuit_history=lambda _eid: None)
    prompts = iter(["madring", ""])
    monkeypatch.setattr(hm_mod, "prompt_str", lambda *a, **k: next(prompts, ""))
    menu.view_circuit_stats()

    assert any("not loaded yet" in m.lower() for m in info_msgs)
    assert not any(h == ["Year", "Winning Driver", "Constructor"] for h, _ in tables_printed)


def test_circuit_analytics_computes_dnf_pole_to_win_and_10_recent_winners() -> None:
    races = [
        {"season": str(2014 + i), "round": "1"}
        for i in range(12)
    ]
    results_payload = []
    for i in range(12):
        # Alternate pole-winner and P2-winner; 1 DNF out of 2 entries per race (50% DNF, 50% pole-to-win)
        winner_grid = "1" if i % 2 == 0 else "2"
        results_payload.append(
            {
                "season": str(2014 + i),
                "round": "1",
                "Results": [
                    {
                        "position": "1",
                        "positionText": "1",
                        "grid": winner_grid,
                        "status": "Finished",
                        "Driver": {"givenName": "Test", "familyName": f"Winner{i}"},
                        "Constructor": {"name": "TeamA"},
                    },
                    {
                        "position": "2",
                        "positionText": "R",
                        "grid": "2" if winner_grid == "1" else "1",
                        "status": "Engine",
                        "Driver": {"givenName": "Test", "familyName": f"DNF{i}"},
                        "Constructor": {"name": "TeamB"},
                    },
                ],
            }
        )

    fake_api = SimpleNamespace(
        get_all_pages=lambda endpoint, **kw: races if endpoint.endswith("/races") else results_payload
    )
    svc = CircuitAnalyticsService(api_client=fake_api)
    svc.circuits_service = SimpleNamespace(get_circuit=lambda _cid: None)

    summary = svc.get_circuit_history("silverstone")
    assert summary is not None
    assert len(summary.recent_winners) == 10
    assert summary.recent_winners[0][0] == 2025
    assert summary.avg_dnf_rate == pytest.approx(0.5)
    assert summary.pole_to_win_rate == pytest.approx(0.5)
