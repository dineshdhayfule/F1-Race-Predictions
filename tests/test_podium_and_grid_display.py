"""
Unit tests for Phase 7:
1. Separate ExpectedFinish ranking from probability-based podium showcase.
2. Provisional grid position visibility and formatting (~P<number>).
3. Preservation of underlying Monte Carlo ExpectedFinish rankings and DataFrame immutability.
"""

import numpy as np
import pandas as pd
import pytest

from apexgrid.cli.menu import format_grid_display, select_probability_podium
from apexgrid.simulation.monte_carlo import MonteCarloSimulator


# =====================================================================
# 1. Tests for select_probability_podium
# =====================================================================

def test_select_probability_podium_orders_by_win_and_podium():
    """
    Test that podium selection orders by WinProbability desc,
    then Top3Probability desc, then ExpectedFinish asc.
    """
    # Create sample DataFrame where ExpectedFinish order differs from WinProbability order
    data = {
        "Abbreviation": ["NOR", "ANT", "VER", "PIA", "RUS"],
        "TeamName": ["McLaren", "Mercedes", "Red Bull", "McLaren", "Mercedes"],
        "ExpectedFinish": [2.10, 2.50, 2.80, 4.00, 5.00],
        "PredictedPosition": [1, 2, 3, 4, 5],
        "WinProbability": [25.0, 35.0, 30.0, 5.0, 5.0],
        "Top3Probability": [80.0, 70.0, 75.0, 40.0, 30.0],
    }
    df = pd.DataFrame(data)
    df_copy = df.copy()

    podium = select_probability_podium(df)
    assert len(podium) == 3

    # Win% descending: ANT (35%), VER (30%), NOR (25%)
    assert podium[0]["Abbreviation"] == "ANT"
    assert podium[1]["Abbreviation"] == "VER"
    assert podium[2]["Abbreviation"] == "NOR"

    # Verify input DataFrame was NOT mutated or reordered
    pd.testing.assert_frame_equal(df, df_copy)
    assert df["Abbreviation"].tolist() == ["NOR", "ANT", "VER", "PIA", "RUS"]
    assert df["ExpectedFinish"].tolist() == [2.10, 2.50, 2.80, 4.00, 5.00]


def test_select_probability_podium_tie_breaking():
    """
    Test tie-breaking when WinProbability is identical:
    Tie-break 1: Top3Probability descending
    Tie-break 2: ExpectedFinish ascending
    """
    # Case A: Same Win%, different Top3%
    df_tie_win = pd.DataFrame({
        "Abbreviation": ["A", "B", "C"],
        "ExpectedFinish": [3.0, 2.0, 1.0],
        "WinProbability": [20.0, 20.0, 20.0],
        "Top3Probability": [60.0, 75.0, 70.0],
    })
    podium_a = select_probability_podium(df_tie_win)
    # B (75%), C (70%), A (60%)
    assert [d["Abbreviation"] for d in podium_a] == ["B", "C", "A"]

    # Case B: Same Win%, same Top3%, different ExpectedFinish
    df_tie_both = pd.DataFrame({
        "Abbreviation": ["X", "Y", "Z"],
        "ExpectedFinish": [4.5, 2.3, 3.1],
        "WinProbability": [10.0, 10.0, 10.0],
        "Top3Probability": [50.0, 50.0, 50.0],
    })
    podium_b = select_probability_podium(df_tie_both)
    # ExpectedFinish ascending: Y (2.3), Z (3.1), X (4.5)
    assert [d["Abbreviation"] for d in podium_b] == ["Y", "Z", "X"]


def test_select_probability_podium_edge_cases():
    """
    Test edge cases: empty DataFrame, fewer than 3 drivers, NaNs in columns, missing columns.
    """
    # Empty
    assert select_probability_podium(pd.DataFrame()) == []
    assert select_probability_podium(None) == []

    # Single driver
    df_one = pd.DataFrame({
        "Abbreviation": ["HAM"],
        "ExpectedFinish": [1.0],
        "WinProbability": [100.0],
        "Top3Probability": [100.0],
    })
    podium_one = select_probability_podium(df_one)
    assert len(podium_one) == 1
    assert podium_one[0]["Abbreviation"] == "HAM"

    # NaNs in probabilities
    df_nans = pd.DataFrame({
        "Abbreviation": ["A", "B", "C"],
        "ExpectedFinish": [1.0, 2.0, 3.0],
        "WinProbability": [np.nan, 20.0, np.nan],
        "Top3Probability": [50.0, np.nan, 40.0],
    })
    podium_nans = select_probability_podium(df_nans)
    assert len(podium_nans) == 3
    # B has 20% win (others 0.0), so B is P1
    assert podium_nans[0]["Abbreviation"] == "B"

    # Missing probability columns entirely
    df_missing = pd.DataFrame({
        "Abbreviation": ["A", "B", "C"],
        "ExpectedFinish": [3.0, 1.0, 2.0],
    })
    podium_missing = select_probability_podium(df_missing)
    assert len(podium_missing) == 3
    # Falls back to ExpectedFinish ascending: B, C, A
    assert [d["Abbreviation"] for d in podium_missing] == ["B", "C", "A"]


# =====================================================================
# 2. Tests for format_grid_display
# =====================================================================

def test_format_grid_display_priority():
    """
    Test grid display formatting:
    1) Pit lane start -> 'PL'
    2) Official ActualStartingGrid -> 'P<num>'
    3) Provisional grid -> '~P<num>'
    4) None -> '-'
    """
    # 1. Pit lane start takes precedence
    assert format_grid_display(grid_raw=5, prov_raw=4, raw_pit=1) == "PL"
    assert format_grid_display(grid_raw=np.nan, prov_raw=10, raw_pit=True) == "PL"

    # 2. Official grid available
    assert format_grid_display(grid_raw=1, prov_raw=3, raw_pit=0) == "P1"
    assert format_grid_display(grid_raw=14.0, prov_raw=np.nan, raw_pit=0) == "P14"

    # 3. Provisional grid only (pre-qualifying stages)
    assert format_grid_display(grid_raw=np.nan, prov_raw=2, raw_pit=0) == "~P2"
    assert format_grid_display(grid_raw=None, prov_raw=11.0, raw_pit=0) == "~P11"

    # 4. Neither available
    assert format_grid_display(grid_raw=np.nan, prov_raw=np.nan, raw_pit=0) == "-"
    assert format_grid_display(grid_raw=None, prov_raw=None, raw_pit=None) == "-"


# =====================================================================
# 3. Tests for Monte Carlo preservation of provisional grid position
# =====================================================================

def test_monte_carlo_preserves_provisional_grid():
    """
    Verify that MonteCarloSimulator preserves provisional_grid_position
    in the output predictions DataFrame without mutating official grid.
    """
    cfg = {
        "random_seed": 42,
        "monte_carlo": {
            "default_simulations": 500,
            "fallback_sigma": 2.85,
            "fallback_dnf_prob": 0.158,
        },
    }
    mc = MonteCarloSimulator(cfg)

    target_df = pd.DataFrame([
        {
            "Abbreviation": "VER",
            "TeamName": "Red Bull",
            "provisional_grid_position": 2,
            "simulation_start_rank": 2,
            "StartingGridStatus": "CLASSIFIED",
            "is_pit_lane_start": 0,
        },
        {
            "Abbreviation": "NOR",
            "TeamName": "McLaren",
            "provisional_grid_position": 1,
            "simulation_start_rank": 1,
            "StartingGridStatus": "CLASSIFIED",
            "is_pit_lane_start": 0,
        },
        {
            "Abbreviation": "BEA",
            "TeamName": "Haas",
            "provisional_grid_position": 18,
            "simulation_start_rank": 18,
            "StartingGridStatus": "DNS",
            "is_pit_lane_start": 0,
        },
    ])
    scores = np.array([1.5, 2.0, 18.0])

    results, summary = mc.simulate(
        target_df=target_df,
        deterministic_scores=scores,
        n_simulations=500,
        circuit_key="bahrain",
    )

    # Predictions DataFrame checks
    assert "provisional_grid_position" in results.columns
    assert "ActualStartingGrid" in results.columns

    # Active drivers have their provisional grid preserved
    ver_row = results[results["Abbreviation"] == "VER"].iloc[0]
    nor_row = results[results["Abbreviation"] == "NOR"].iloc[0]
    bea_row = results[results["Abbreviation"] == "BEA"].iloc[0]

    assert ver_row["provisional_grid_position"] == 2
    assert nor_row["provisional_grid_position"] == 1
    assert bea_row["provisional_grid_position"] == 18

    # ActualStartingGrid should remain NaN because official qualifying hasn't run
    assert pd.isna(ver_row["ActualStartingGrid"])
    assert pd.isna(nor_row["ActualStartingGrid"])

    # Main ranking is ordered by ExpectedFinish ascending
    active_preds = results.dropna(subset=["ExpectedFinish"])
    assert active_preds["ExpectedFinish"].is_monotonic_increasing
    assert active_preds["PredictedPosition"].tolist() == list(range(1, len(active_preds) + 1))
    assert {"P10", "P90", "ExpFinishClassified"}.issubset(active_preds.columns)


def test_monte_carlo_tie_breaking_and_outcome_percentiles(monkeypatch):
    """Equal ExpectedFinish ties must break deterministically by Win% desc, Podium% desc, Abbreviation asc."""
    cfg = {
        "random_seed": 42,
        "monte_carlo": {
            "default_simulations": 4,
            "fallback_sigma": 2.0,
            "fallback_dnf_prob": 0.0,
        },
    }
    mc = MonteCarloSimulator(cfg)
    target_df = pd.DataFrame([
        {"Abbreviation": "AAA", "TeamName": "T1", "simulation_start_rank": 1, "StartingGridStatus": "CLASSIFIED", "is_pit_lane_start": 0},
        {"Abbreviation": "BBB", "TeamName": "T2", "simulation_start_rank": 2, "StartingGridStatus": "CLASSIFIED", "is_pit_lane_start": 0},
    ])
    # Craft deterministic sim_scores where AAA finishes [2, 2, 2, 2] (mean=2.0, Win=0%)
    # and BBB finishes [1, 3, 1, 3] (mean=2.0, Win=50%)
    # Wait: with 2 cars [1, 3] isn't possible, so use 3 cars where AAA=[2,2,2,2] (mean=2.0, Win=0%),
    # BBB=[1,3,1,3] (mean=2.0, Win=50%), CCC=[3,1,3,1]... wait CCC=[3,1,3,1] also has Win=50%,
    # so use 4 cars: AAA=[2,2,3,3] (mean=2.5, Win=0%), BBB=[1,4,1,4] (mean=2.5, Win=50%)
    target_df = pd.DataFrame([
        {"Abbreviation": "AAA", "TeamName": "T1", "simulation_start_rank": 1, "StartingGridStatus": "CLASSIFIED", "is_pit_lane_start": 0},
        {"Abbreviation": "BBB", "TeamName": "T2", "simulation_start_rank": 2, "StartingGridStatus": "CLASSIFIED", "is_pit_lane_start": 0},
        {"Abbreviation": "CCC", "TeamName": "T3", "simulation_start_rank": 3, "StartingGridStatus": "CLASSIFIED", "is_pit_lane_start": 0},
        {"Abbreviation": "DDD", "TeamName": "T4", "simulation_start_rank": 4, "StartingGridStatus": "CLASSIFIED", "is_pit_lane_start": 0},
    ])
    # Scores where lower = better:
    # Sim 0: BBB=1, AAA=2, CCC=3, DDD=4
    # Sim 1: CCC=1, AAA=2, DDD=3, BBB=4
    # Sim 2: BBB=1, DDD=2, AAA=3, CCC=4
    # Sim 3: DDD=1, CCC=2, AAA=3, BBB=4
    # Means: AAA=(2+2+3+3)/4=2.5 (Win=0%, Pod=100%), BBB=(1+4+1+4)/4=2.5 (Win=50%, Pod=50%)
    custom_scores = np.array([
        [2.0, 1.0, 3.0, 4.0],
        [2.0, 4.0, 1.0, 3.0],
        [3.0, 1.0, 4.0, 2.0],
        [3.0, 4.0, 2.0, 1.0],
    ])

    class _FakeRNG:
        def random(self, shape):
            return np.ones(shape, dtype=float)

        def normal(self, loc, scale, size=None):
            return custom_scores.copy()

        def uniform(self, low, high, size=None):
            return np.zeros(size, dtype=float)

    mc.enable_race_control = False
    mc.enable_pit_strategy = False
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: _FakeRNG())
    results, _ = mc.simulate(
        target_df=target_df,
        deterministic_scores=np.zeros(4),
        n_simulations=4,
        circuit_key="bahrain",
    )
    # BBB and AAA both have ExpectedFinish == 2.5, but BBB has 50% Win vs AAA 0% Win
    bbb_pos = int(results.loc[results["Abbreviation"] == "BBB", "PredictedPosition"].iloc[0])
    aaa_pos = int(results.loc[results["Abbreviation"] == "AAA", "PredictedPosition"].iloc[0])
    assert bbb_pos < aaa_pos
    assert {"P10", "P90", "ExpFinishClassified"}.issubset(results.columns)


def test_render_probability_bar_subblock_precision_and_alignment():
    from apexgrid.cli.terminal_ui import render_probability_bar, strip_ansi
    import re

    def _strip_rich(s: str) -> str:
        return re.sub(r"\[/?[^\]]+\]", "", strip_ansi(s))

    bar_149 = _strip_rich(render_probability_bar(14.9, width=10))
    bar_170 = _strip_rich(render_probability_bar(17.0, width=10))
    bar_49 = _strip_rich(render_probability_bar(4.9, width=10))
    bar_52 = _strip_rich(render_probability_bar(5.2, width=10))

    # Exact fixed total width (10 bar chars + 1 space + 6 pct chars = 17)
    assert len(bar_149) == len(bar_170) == len(bar_49) == len(bar_52) == 17
    # 14.9% and 17.0% must be visually distinct via sub-block precision
    assert bar_149[:10] != bar_170[:10]
    # 4.9% must not collapse to all-empty when > 0
    assert bar_49[0] != "░"


def test_report_writer_includes_classified_finish_and_p10_p90_range(tmp_path):
    from apexgrid.pipeline.report_writer import PredictionReportWriter

    writer = PredictionReportWriter(model_config={})
    report_path = tmp_path / "race_report.md"
    sim_df = pd.DataFrame([
        {
            "PredictedPosition": 1,
            "Abbreviation": "VER",
            "TeamName": "Red Bull",
            "ActualStartingGrid": 1,
            "is_pit_lane_start": 0,
            "ExpectedFinish": 2.40,
            "ExpFinishClassified": 1.35,
            "MedianFinish": 1,
            "WinProbability": 62.0,
            "Top3Probability": 85.0,
            "Top5Probability": 90.0,
            "PointsProbability": 92.0,
            "P5": 1,
            "P10": 1,
            "P90": 4,
            "P95": 19,
        }
    ])
    writer.write_markdown_report(
        report_path=report_path,
        track_name="Bahrain",
        year=2026,
        stage="after_qualifying",
        target_round=1,
        penalties={},
        sim_results=sim_df,
        comp_df=pd.DataFrame(),
        sim_meta={"selected_model": "Ridge", "is_out_of_sample": True, "selected_mae": 1.2},
    )
    content = report_path.read_text(encoding="utf-8")
    assert "Cls. Finish" in content
    assert "1.35" in content
    assert "P10-P90 Range" in content
    assert "P1-P4" in content


def test_normalize_team_key_and_colors_for_all_11_constructors():
    from apexgrid.cli.terminal_ui import TEAM_COLORS, _normalize_team_key, get_team_colors

    cases = {
        "Mercedes": ("mercedes", "#00D2BE"),
        "Ferrari": ("ferrari", "#E80020"),
        "Red Bull Racing": ("red_bull", "#3671C6"),
        "McLaren": ("mclaren", "#FF8000"),
        "Racing Bulls": ("racing_bulls", "#6692FF"),
        "Visa Cash App RB": ("racing_bulls", "#6692FF"),
        "BWT Alpine F1 Team": ("alpine", "#0090FF"),
        "Haas F1 Team": ("haas", "#B6BABD"),
        "Audi": ("audi", "#E00613"),
        "Kick Sauber": ("audi", "#E00613"),
        "Atlassian Williams Racing": ("williams", "#005AFF"),
        "Aston Martin Aramco": ("aston_martin", "#229971"),
        "Cadillac": ("cadillac", "#E5C100"),
    }
    assert len(TEAM_COLORS) == 11
    for raw_name, (expected_key, expected_primary) in cases.items():
        assert _normalize_team_key(raw_name) == expected_key
        palette = get_team_colors(raw_name)
        assert palette is not None
        assert palette[0] == expected_primary
        assert palette[0] != "#000000"


def test_render_probability_bar_team_colors_and_stacked_podium_depth(monkeypatch):
    import re
    from apexgrid.cli import terminal_ui as tui

    monkeypatch.setattr(tui, "HAS_RICH", True)
    monkeypatch.setattr(tui, "_supports_color", lambda: True)
    monkeypatch.setattr(tui, "get_terminal_width", lambda: 120)

    rendered = tui.render_probability_bar(
        22.6,
        width=10,
        scale_max=40.0,
        team_name="Ferrari",
        podium_pct=75.0,
    )
    assert "#E80020" in rendered
    assert "#A30016" in rendered
    plain = re.sub(r"\[/?[^\]]+\]", "", tui.strip_ansi(rendered))
    assert len(plain) == 17
    assert plain.endswith(" 22.6%")
    assert "▒" in plain


def test_win_pct_header_is_left_aligned_in_typer_app(monkeypatch):
    import io
    from rich.console import Console
    from typer.testing import CliRunner
    from apexgrid.cli import typer_app

    buf = io.StringIO()
    captured_tables = []
    real_console = Console(file=buf, force_terminal=True, width=130)
    orig_print = real_console.print

    def _capture_print(obj, *args, **kwargs):
        if hasattr(obj, "columns") and hasattr(obj, "rows"):
            captured_tables.append(obj)
        return orig_print(obj, *args, **kwargs)

    monkeypatch.setattr(real_console, "print", _capture_print)
    monkeypatch.setattr(typer_app, "console", real_console)

    sim_df = pd.DataFrame([
        {
            "PredictedPosition": 1,
            "Abbreviation": "ANT",
            "TeamName": "Mercedes",
            "ActualStartingGrid": 2,
            "is_pit_lane_start": 0,
            "ExpectedFinish": 4.5,
            "ExpFinishClassified": 3.1,
            "WinProbability": 27.0,
            "Top3Probability": 65.0,
            "PointsProbability": 92.0,
            "P10": 1,
            "P90": 9,
        }
    ])

    class _StubPipeline:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *args, **kwargs):
            return {
                "predictions": sim_df,
                "selected_model": "Ridge",
                "selected_mae": 2.1,
                "track_name": "Bahrain",
                "year": 2026,
                "stage": "after_fp2",
            }

    monkeypatch.setattr("apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline", _StubPipeline)
    res = CliRunner().invoke(typer_app.app, ["predict", "--track", "bahrain", "--year", "2026", "--stage", "after_fp2"])
    assert res.exit_code == 0, res.output
    assert captured_tables
    win_col = [c for c in captured_tables[0].columns if c.header == "Win %"][0]
    assert win_col.justify == "left"


def test_render_probability_bar_low_single_digit_steps(monkeypatch):
    import re
    from apexgrid.cli import terminal_ui as tui

    monkeypatch.setattr(tui, "HAS_RICH", False)
    monkeypatch.setattr(tui, "get_terminal_width", lambda: 120)

    bars = [
        re.sub(r"\[/?[^\]]+\]", "", tui.render_probability_bar(p, width=10, scale_max=40.0))[:10]
        for p in (2.6, 1.6, 0.9, 0.7, 0.4)
    ]
    assert len(set(bars)) == 5
