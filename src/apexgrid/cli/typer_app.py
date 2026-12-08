"""
ApexGrid — Standalone Motorsport Intelligence CLI Application
=============================================================
Fast, modern, app-like terminal interface powered by Typer and Rich.
Tagline: Predicting the Race Beyond the Grid.
"""

import math
import sys
import traceback
from typing import TYPE_CHECKING, List, Optional

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:
    pass

from apexgrid.cli.terminal_ui import get_console
from apexgrid.utils.paths import get_runtime_root
from apexgrid.utils.season_utils import MissingSessionTelemetryError, get_active_season

PROJECT_ROOT = get_runtime_root()

# Color Palette Constants (FIA Motorsport Aesthetic)
APEX_RED = "#E10600"
TELEMETRY_CYAN = "#00B4D8"
TIMING_PURPLE = "#9D4EDD"
GREEN_FLAG = "#00D26A"
FLAG_YELLOW = "#FFCC00"
TITANIUM_WHITE = "#F0F0F2"
MUTED_GREY = "#8A8A93"

console = get_console() or Console()

from apexgrid.cli.history_commands import history_app

app = typer.Typer(
    name="apexgrid",
    help="ApexGrid — Predicting the Race Beyond the Grid (Formula 1 Motorsport Intelligence & Inference Engine)",
    no_args_is_help=False,
    rich_markup_mode="rich",
)

app.add_typer(history_app, name="history")


# ==============================================================================
# Helper Functions
# ==============================================================================

def print_error(message: str, exc: Optional[Exception] = None, debug: bool = False) -> None:
    """Displays formatted motorsport error alert."""
    console.print(f"[bold {APEX_RED}]Error:[/] [white]{rich_escape(str(message))}[/]")
    if debug and exc is not None:
        console.print(f"\n[dim]{rich_escape(traceback.format_exc())}[/dim]")


def render_probability_bar(
    prob_pct: float,
    width: int = 10,
    scale_max: float = 100.0,
    team_name: Optional[str] = None,
    podium_pct: Optional[float] = None,
) -> str:
    """Renders visual horizontal probability bar with sub-block precision."""
    if prob_pct is None or (isinstance(prob_pct, float) and math.isnan(prob_pct)):
        return "N/A"
    from apexgrid.cli.terminal_ui import render_probability_bar as _render_ui_bar
    return _render_ui_bar(
        float(prob_pct or 0.0),
        width=width,
        scale_max=scale_max,
        team_name=team_name,
        podium_pct=podium_pct,
    )


# ==============================================================================
# Root Landing Callback
# ==============================================================================

@app.callback(invoke_without_command=True)
def main_landing(
    ctx: typer.Context,
    menu: bool = typer.Option(False, "--menu", "-m", help="Launch classic interactive terminal menu"),
    classic: bool = typer.Option(False, "--classic", help="Launch classic text-based interactive menu"),
) -> None:
    """Master ApexGrid CLI entrypoint."""
    if menu or classic or ctx.invoked_subcommand is None:
        from apexgrid.cli.menu import InteractiveMenu
        InteractiveMenu(root_dir=PROJECT_ROOT).run()
        raise typer.Exit()


# ==============================================================================
# Subcommand: predict-quali
# ==============================================================================

@app.command("predict-quali", help="Predict Saturday Qualifying & Pole Position probabilities for a pre-qualifying stage")
def cmd_predict_quali(
    track: str = typer.Option(..., "--track", "-t", help="Canonical circuit key (e.g. qatar, monza, austin)"),
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Championship season year (defaults to current season)"),
    stage: str = typer.Option("after_fp3", "--stage", "-s", help="Pre-qualifying stage cutoff (e.g. pre_fp1, after_fp1, after_fp3, after_sprint_race)"),
    round_num: Optional[int] = typer.Option(None, "--round", "-r", help="Championship round number"),
    top: int = typer.Option(10, "--top", help="Number of qualifying positions to display"),
    debug: bool = typer.Option(False, "--debug", help="Display diagnostic traceback on execution error"),
) -> None:
    """Predicts Saturday Qualifying & Pole Position probabilities."""
    from apexgrid.features.build_features import PRE_QUALI_STAGES
    from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline

    year = year or get_active_season()
    stage_clean = stage.lower().strip()
    if stage_clean not in PRE_QUALI_STAGES:
        print_error(
            f"Stage '{stage}' is not a pre-qualifying stage. "
            f"Allowed stages for 'predict-quali': {sorted(PRE_QUALI_STAGES)}"
        )
        raise typer.Exit(code=2)

    pipeline = RacePredictionPipeline(root_dir=PROJECT_ROOT)
    with console.status(f"[bold {TELEMETRY_CYAN}]Running Qualifying & Pole simulation for {track.title()} {year} [{stage_clean}]...[/]"):
        try:
            quali_res = pipeline.predict_qualifying(
                track_key=track,
                year=year,
                stage=stage_clean,
                round_num=round_num,
            )
        except MissingSessionTelemetryError as e:
            print_error(str(e), debug=False)
            raise typer.Exit(code=1)
        except Exception as e:
            print_error(f"Qualifying prediction failed: {e}", exc=e, debug=debug)
            raise typer.Exit(code=1)

    df = quali_res["predictions"].iloc[:top]
    mae_val = quali_res.get("selected_mae")
    mae_str = f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else "N/A (Prior)"
    console.print(
        Panel(
            f"[bold {TITANIUM_WHITE}]{quali_res['track_name']} {year}[/]  |  Stage: [bold {TELEMETRY_CYAN}]{stage_clean.upper()}[/]  |  "
            f"MAE: [bold]{mae_str}[/]  |  Sigma: [bold]{quali_res['calibrated_sigma']:.2f}[/]",
            title=f"[bold {FLAG_YELLOW}]QUALIFYING & POLE PREDICTION[/]",
            border_style=TELEMETRY_CYAN,
        )
    )

    table = Table(title=f"Projected Qualifying Order (Top {len(df)})", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
    table.add_column("Pos", justify="right", style="bold")
    table.add_column("Driver", style="bold")
    table.add_column("Team")
    table.add_column("ExpQuali", justify="right")
    table.add_column("Pole %", justify="right")
    table.add_column("Top 3 %", justify="right")
    table.add_column("Top 5 %", justify="right")
    table.add_column("Range", justify="center")

    import pandas as pd

    for _, row in df.iterrows():
        raw_pos = row.get("PredictedPosition")
        pos_display = f"P{int(raw_pos)}" if pd.notna(raw_pos) else "-"
        p5_raw = row.get("P5")
        p95_raw = row.get("P95")
        rng_str = f"P{int(p5_raw)}-P{int(p95_raw)}" if pd.notna(p5_raw) and pd.notna(p95_raw) else "-"
        exp_q = row.get("ExpectedQualifyingPosition")
        exp_q_str = f"{exp_q:.2f}" if pd.notna(exp_q) else "-"
        pole_p = row.get("PoleProbability")
        pole_str = f"{pole_p:.1f}%" if pd.notna(pole_p) else "-"
        top3_p = row.get("Top3Probability")
        top3_str = f"{top3_p:.1f}%" if pd.notna(top3_p) else "-"
        top5_p = row.get("Top5Probability")
        top5_str = f"{top5_p:.1f}%" if pd.notna(top5_p) else "-"
        table.add_row(
            pos_display,
            str(row["Abbreviation"]),
            str(row["TeamName"]),
            exp_q_str,
            pole_str,
            top3_str,
            top5_str,
            rng_str,
        )

    console.print(table)
    console.print(f"[{MUTED_GREY}]Qualifying artifacts written to: {quali_res['output_dir']}[/]")


# ==============================================================================
# Subcommand: predict
# ==============================================================================

@app.command("predict", help="Execute end-to-end race prediction pipeline with Monte Carlo simulation")
def cmd_predict(
    track: str = typer.Option(..., "--track", "-t", help="Circuit identifier (e.g. melbourne, sepang, monza, baku)"),
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Championship season year (defaults to current season)"),
    round_num: Optional[int] = typer.Option(None, "--round", "-r", help="Championship round number"),
    stage: str = typer.Option("after_qualifying", "--stage", "-s", help="Prediction timeline stage cutoff"),
    model: str = typer.Option("ensemble", "--model", "-m", help="Prediction model: 'rf', 'xgb', 'ridge', 'hybrid', 'ensemble'/'multi', 'auto', 'weekend_only'"),
    rf_weight: Optional[float] = typer.Option(None, "--rf-weight", help="Custom Random Forest weight percentage (0-100)"),
    xgb_weight: Optional[float] = typer.Option(None, "--xgb-weight", help="Custom XGBoost weight percentage (0-100)"),
    enhanced: bool = typer.Option(False, "--enhanced", help="Enable 5 ML Enhancements (Pace, Tires, Pit Strategy, Safety Car, Weather)"),
    weekend_only: bool = typer.Option(False, "--weekend-only", help="Predict strictly from active weekend telemetry without prior season history"),
    top: int = typer.Option(10, "--top", help="Number of finishing positions to display"),
    simulations: Optional[int] = typer.Option(None, "--simulations", help="Monte Carlo iterations (e.g. 10000 default, 25000 publication)"),
    debug: bool = typer.Option(False, "--debug", help="Display diagnostic traceback on execution error"),
) -> None:
    """Executes prediction simulation and displays classification table."""
    from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline

    year = year or get_active_season()
    model_clean = model.strip().lower()
    if weekend_only:
        model_clean = "weekend_only"
    elif model_clean not in ("rf", "xgb", "ridge", "hybrid", "ensemble", "multi", "auto", "weekend_only"):
        print_error(f"Invalid model architecture: '{model}'. Choose from 'rf', 'xgb', 'ridge', 'hybrid', 'ensemble', 'multi', 'auto', 'weekend_only'.")
        raise typer.Exit(code=2)

    # Validate custom weights
    if (rf_weight is None) != (xgb_weight is None):
        print_error("Both --rf-weight and --xgb-weight must be supplied together for custom weights.")
        raise typer.Exit(code=2)

    if rf_weight is not None and xgb_weight is not None:
        if not (0.0 <= rf_weight <= 100.0 and 0.0 <= xgb_weight <= 100.0):
            print_error("Weights must each be between 0 and 100.")
            raise typer.Exit(code=2)
        if abs((rf_weight + xgb_weight) - 100.0) > 1e-4:
            print_error(f"Weight sum must equal 100% (got {rf_weight} + {xgb_weight} = {rf_weight + xgb_weight}%).")
            raise typer.Exit(code=2)
        if model_clean in ("rf", "xgb", "ridge", "ensemble", "multi", "auto"):
            print_error(f"Custom weights cannot be used with '{model_clean}' model (use with 'hybrid').")
            raise typer.Exit(code=2)

    caps = None
    if enhanced:
        caps = {
            "race_pace_intelligence": True,
            "tire_degradation_modeling": True,
            "pit_strategy_simulator": True,
            "race_control_model": True,
            "weather_aware_prediction": True,
        }

    stage_clean = stage.lower().strip()
    if stage_clean == "after_sprint":
        stage_clean = "after_sprint_race"

    pipeline = RacePredictionPipeline(root_dir=PROJECT_ROOT)
    if weekend_only and year < 2018:
        console.print(
            f"[bold {FLAG_YELLOW}]INFO:[/] [white]Pre-2018 races lack practice lap telemetry. "
            f"Predictions in weekend-only mode rely strictly on starting grid / historical baseline signals.[/]"
        )
    
    sim_display = f"{simulations:,}" if simulations is not None else "10,000"
    with console.status(f"[bold {TELEMETRY_CYAN}]Executing {sim_display} Monte Carlo draws for {track.title()} {year} [{stage_clean}]...[/]"):
        try:
            results = pipeline.run(
                track_key=track,
                year=year,
                round_num=round_num,
                stage=stage_clean,
                model=model_clean,
                rf_weight=rf_weight,
                xgb_weight=xgb_weight,
                capabilities=caps,
                n_simulations=simulations,
                weekend_only=weekend_only,
            )
        except MissingSessionTelemetryError as e:
            print_error(str(e), debug=False)
            raise typer.Exit(code=1)
        except Exception as e:
            print_error(f"Prediction pipeline halted: {e}", exc=e, debug=debug)
            raise typer.Exit(code=1)

    import pandas as pd

    df: pd.DataFrame = results["predictions"]
    track_name = results["track_name"].upper()
    top_df = df.iloc[:top]

    # Starting grid provenance
    grid_meta = results.get("grid_meta", {})
    from apexgrid.features.grid_features import format_grid_provenance_display
    if results.get("is_provisional_quali"):
        grid_source = "Provisional Qualifying Model"
    elif grid_meta:
        grid_source = format_grid_provenance_display(grid_meta)
    else:
        grid_source = "Actual Observed Qualifying Session"

    mae_val = results.get('selected_mae')
    mae_str = f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else str(mae_val)

    # Top summary panel
    meta_text = (
        f"Circuit: [bold white]{track_name}[/] ({year}) | Stage: [bold white]{stage_clean.upper()}[/]\n"
        f"Model: [bold cyan]{results.get('selected_model')}[/] (MAE: [bold]{mae_str}[/]) | "
        f"Grid Source: [bold white]{grid_source}[/]"
    )
    console.print(Panel(meta_text, title=f"[bold {APEX_RED}]PREDICTION RESULTS[/]", border_style=APEX_RED))

    # Results Table
    table = Table(
        title=f"Grand Prix Predicted Classification (Top {top})",
        caption="Ordered by ExpFinish (ties: Win% -> Podium%) | ClsFin = Classified ExpFinish | Range = P10-P90",
        border_style="dim",
        header_style=f"bold {TITANIUM_WHITE}",
    )
    table.add_column("Pos", justify="right", style="bold")
    table.add_column("Driver", style="bold")
    table.add_column("Team", style=MUTED_GREY)
    table.add_column("Grid", justify="right")
    table.add_column("+/-", justify="right")
    table.add_column("ExpFinish", justify="right", style=TELEMETRY_CYAN)
    table.add_column("ClsFin", justify="right", style=MUTED_GREY)
    table.add_column("Win %", justify="left")
    table.add_column("Podium %", justify="right")
    table.add_column("Points %", justify="right")
    table.add_column("80% Range", justify="center", style=MUTED_GREY)

    win_series = pd.to_numeric(top_df["WinProbability"], errors="coerce").dropna() if "WinProbability" in top_df.columns else pd.Series(dtype=float)
    win_scale_max = max(40.0, float(win_series.max())) if not win_series.empty else 100.0

    for _, r in top_df.iterrows():
        raw_pos = r.get("PredictedPosition")
        if pd.notna(raw_pos):
            pos_int = int(raw_pos)
            pos_display = f"P{pos_int:02d}"
            if pos_int == 1:
                pos_style = f"bold {FLAG_YELLOW}"
            elif pos_int == 2:
                pos_style = f"bold {TITANIUM_WHITE}"
            elif pos_int == 3:
                pos_style = "bold #CD7F32"  # Bronze
            elif pos_int <= 10:
                pos_style = f"bold {GREEN_FLAG}"
            else:
                pos_style = MUTED_GREY
        else:
            pos_display = str(r.get("StartingGridStatus", "-"))
            pos_style = MUTED_GREY

        grid_raw = r.get("ActualStartingGrid")
        prov_raw = r.get("provisional_grid_position")
        raw_pit = r.get("is_pit_lane_start", 0)
        from apexgrid.cli.menu import format_grid_display
        from apexgrid.cli.menu_helpers import compute_grid_position_delta
        grid_str = format_grid_display(grid_raw, prov_raw, raw_pit)
        delta = compute_grid_position_delta(grid_raw, prov_raw, raw_pit, raw_pos)
        if delta is None or delta == 0:
            delta_str = f"[{MUTED_GREY}]-[/]"
        elif delta > 0:
            delta_str = f"[{GREEN_FLAG}]+{delta}[/]"
        else:
            delta_str = f"[{APEX_RED}]{delta}[/]"

        exp_raw = r.get("ExpectedFinish")
        exp_str = f"{exp_raw:.2f}" if pd.notna(exp_raw) else "-"
        cls_raw = r.get("ExpFinishClassified")
        cls_str = f"{float(cls_raw):.2f}" if pd.notna(cls_raw) else "-"
        win_val = r.get('WinProbability')
        pod_val = r.get('Top3Probability')
        pts_val = r.get('PointsProbability')
        team_raw = r.get("TeamName")
        win_str = (
            render_probability_bar(
                win_val,
                width=6,
                scale_max=win_scale_max,
                team_name=str(team_raw) if pd.notna(team_raw) else None,
                podium_pct=float(pod_val) if pd.notna(pod_val) else None,
            )
            if pd.notna(win_val)
            else "N/A"
        )
        pod_str = f"{float(pod_val):.1f}%" if pd.notna(pod_val) else "N/A"
        pts_str = f"{float(pts_val):.1f}%" if pd.notna(pts_val) else "N/A"
        p_low, p_high = r.get("P10"), r.get("P90")
        if pd.isna(p_low) or pd.isna(p_high):
            p_low, p_high = r.get("P5"), r.get("P95")
        rng_str = f"P{int(p_low)}-P{int(p_high)}" if (pd.notna(p_low) and pd.notna(p_high)) else "-"

        table.add_row(
            f"[{pos_style}]{pos_display}[/]",
            f"[{pos_style}]{r.get('Abbreviation', '')}[/]",
            str(r.get("TeamName", ""))[:20],
            grid_str,
            delta_str,
            exp_str,
            cls_str,
            win_str,
            pod_str,
            pts_str,
            rng_str,
        )

    console.print(table)

    # Environmental & Strategy Panel
    if "RecommendedStrategy" in top_df.columns:
        strat_table = Table(border_style="dim", header_style="bold cyan")
        strat_table.add_column("Driver")
        strat_table.add_column("Strategy")
        strat_table.add_column("Stops", justify="right")
        strat_table.add_column("Delta to Alt", justify="right")

        for _, r in top_df.iterrows():
            stops = pd.to_numeric(r.get("OptimalStops", 1), errors="coerce")
            delta = pd.to_numeric(r.get("StrategyDeltaSec", 0.0), errors="coerce")
            strat_table.add_row(
                r.get("Abbreviation", ""),
                str(r.get("RecommendedStrategy", "1-Stop")),
                str(int(stops)) if pd.notna(stops) else "-",
                f"{delta:.1f}s" if pd.notna(delta) else "-",
            )
        console.print(Panel(strat_table, title=f"[bold {TELEMETRY_CYAN}]Strategic & Environmental Intelligence[/]", border_style=TELEMETRY_CYAN))

    out_dir = results.get("output_dir", "")
    if out_dir:
        console.print(f"\n[dim]Reports and full dataset written to: {out_dir}[/dim]\n")


# ==============================================================================
# Subcommand: evaluate
# ==============================================================================

@app.command("evaluate", help="Run chronological walk-forward cross-validation on completed season rounds")
def cmd_evaluate(
    track: str = typer.Option(..., "--track", "-t", help="Target circuit identifier"),
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Championship season year (defaults to current season)"),
    round_num: Optional[int] = typer.Option(None, "--round", "-r", help="Championship round number"),
    ablate: bool = typer.Option(False, "--ablate", help="Compare walk-forward MAE across capability combinations"),
) -> None:
    """Executes model walk-forward evaluation and prints metrics scorecard."""
    from apexgrid.data.calendar_service import CalendarService, CalendarUnavailableError
    from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
    from apexgrid.utils.circuit_mapping import resolve_circuit_key

    year = year or get_active_season()

    pipeline = RacePredictionPipeline(root_dir=PROJECT_ROOT)
    track_key = resolve_circuit_key(track) or track.lower().strip()
    calendar = CalendarService(root_dir=PROJECT_ROOT)
    try:
        event = (
            calendar.get_event_by_round(year, round_num)
            if round_num is not None
            else calendar.get_event_by_circuit(year, track_key)
        )
    except CalendarUnavailableError as exc:
        print_error(f"Calendar unavailable for {year}: {exc}")
        raise typer.Exit(code=1)
    if event is None:
        print_error(f"Circuit '{track_key}' is not present in the {year} season schedule.")
        raise typer.Exit(code=1)
    if event.circuit_key and resolve_circuit_key(track_key) and event.circuit_key != resolve_circuit_key(track_key):
        print_error(f"Round {event.round_number} in {year} is {event.circuit_key}, not {track_key}.")
        raise typer.Exit(code=1)
    target_round = event.round_number

    train_rounds = list(range(1, target_round))
    if not train_rounds:
        print_error(f"Cannot run walk-forward evaluation for Round {target_round} (requires completed earlier rounds).")
        raise typer.Exit(code=1)

    with console.status(f"[bold {TELEMETRY_CYAN}]Evaluating models across completed {year} rounds {train_rounds}...[/]"):
        try:
            from apexgrid.data.roster_resolver import RosterResolver
            expected_grid_size = RosterResolver.get_expected_grid_size(year, target_round)
            pipeline.feature_engineer.expected_grid_size = expected_grid_size
            races_df, qualis_df = pipeline.data_loader.load_season_rounds(year, train_rounds)
            sessions_by_round = pipeline.data_loader.load_all_practice_sessions(year, train_rounds)
            training_features = pipeline.feature_engineer.build_training_dataset(
                races_df=races_df,
                qualis_df=qualis_df,
                practice_sessions_by_round=sessions_by_round,
                train_rounds=train_rounds,
            )
            eval_results = pipeline.model_evaluator.evaluate_walk_forward(training_features)
        except Exception as e:
            print_error(f"Evaluation failed: {e}", exc=e)
            raise typer.Exit(code=1)

    table = Table(
        title=f"Chronological Walk-Forward Model Evaluation (Rounds {train_rounds[0]}–{train_rounds[-1]})",
        border_style="dim",
        header_style=f"bold {TITANIUM_WHITE}",
    )
    table.add_column("Model Configuration", style="bold")
    table.add_column("MAE", justify="right", style=TELEMETRY_CYAN)
    table.add_column("MedAE", justify="right")
    table.add_column("RMSE", justify="right")
    table.add_column("Spearman Rank", justify="right", style=GREEN_FLAG)

    for row in eval_results["ensemble_comparisons"]:
        mae_str = f"{row['mae']:.3f}" if row.get("mae") is not None else "BLOCKED"
        medae_str = f"{row['medae']:.3f}" if row.get("medae") is not None else "N/A"
        rmse_str = f"{row['rmse']:.3f}" if row.get("rmse") is not None else "N/A"
        spearman_str = f"{row['spearman']:.3f}" if row.get("spearman") is not None else "N/A"
        table.add_row(
            row["model_name"],
            mae_str,
            medae_str,
            rmse_str,
            spearman_str,
        )

    console.print(table)
    console.print(f"[dim]Empirical DNF Hazard Rate: {eval_results['empirical_dnf_rate']*100:.1f}%[/dim]\n")

    if ablate:
        ablation = pipeline.evaluate_capability_ablation(
            races_df=races_df,
            qualis_df=qualis_df,
            practice_sessions_by_round=sessions_by_round,
            train_rounds=train_rounds,
        )
        ab_table = Table(
            title="Walk-Forward Capability Ablation",
            border_style="dim",
            header_style=f"bold {TITANIUM_WHITE}",
        )
        ab_table.add_column("Profile", style="bold")
        ab_table.add_column("Best Model")
        ab_table.add_column("MAE", justify="right", style=TELEMETRY_CYAN)
        ab_table.add_column("Status")
        for item in ablation["profiles"]:
            mae_val = f"{item['best_mae']:.3f}" if item.get("best_mae") is not None else "N/A"
            ab_table.add_row(
                item["profile"],
                str(item.get("best_model_name") or "N/A"),
                mae_val,
                str(item.get("validation_status") or "UNKNOWN"),
            )
        console.print(ab_table)


# ==============================================================================
# Subcommand: validate
# ==============================================================================

@app.command("validate", help="Audit datasets and feature pipeline for future leakage and data integrity")
def cmd_validate(
    track: str = typer.Option(..., "--track", "-t", help="Target circuit identifier"),
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Championship season year (defaults to current season)"),
    stage: str = typer.Option("after_qualifying", "--stage", "-s", help="Prediction stage cutoff"),
) -> None:
    """Executes dataset integrity and future leakage verification."""
    from apexgrid.data.calendar_service import CalendarService, CalendarUnavailableError
    from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
    from apexgrid.utils.circuit_mapping import resolve_circuit_key

    year = year or get_active_season()

    pipeline = RacePredictionPipeline(root_dir=PROJECT_ROOT)
    track_key = resolve_circuit_key(track) or track.lower().strip()
    tracks = pipeline.tracks_config.get("tracks", {})
    track_info = tracks.get(track_key, {})
    try:
        event = CalendarService(root_dir=PROJECT_ROOT).get_event_by_circuit(year, track_key)
    except CalendarUnavailableError as exc:
        print_error(f"Calendar unavailable for {year}: {exc}")
        raise typer.Exit(code=1)
    if event is None or int(event.round_number) <= 1:
        target_round = event.round_number if event is not None else None
        print_error(f"Cannot run walk-forward validation for {track_key} {year} (round={target_round}): requires Round >= 2.")
        raise typer.Exit(code=1)
    target_round = int(event.round_number)

    with console.status(f"[bold {TELEMETRY_CYAN}]Auditing anti-leakage constraints for {track.title()} {year} [{stage}]...[/]"):
        try:
            from apexgrid.data.roster_resolver import RosterResolver
            expected_grid_size = RosterResolver.get_expected_grid_size(year, target_round)
            pipeline.feature_engineer.expected_grid_size = expected_grid_size
            train_rounds = list(range(1, target_round))
            races_df, qualis_df = pipeline.data_loader.load_season_rounds(year, train_rounds)
            sessions_by_round = pipeline.data_loader.load_all_practice_sessions(year, train_rounds)
            weekend_sessions = pipeline.data_loader.load_weekend_sessions(
                track_key, year, stage=stage, round_num=target_round
            )
            target_quali_df = pipeline.data_loader.load_target_qualifying(track_key, year, round_num=target_round)
            if target_quali_df is None or target_quali_df.empty:
                provisional_meta = pipeline.predict_qualifying(track_key=track_key, year=year, stage=stage, round_num=target_round)
                target_quali_df = provisional_meta["predictions"][["Abbreviation", "TeamName", "PredictedPosition"]].copy()
                target_quali_df.rename(columns={"PredictedPosition": "Position"}, inplace=True)
                target_quali_df["QualifyingPosition"] = target_quali_df["Position"]

            train_feats = pipeline.feature_engineer.build_training_dataset(
                races_df=races_df, qualis_df=qualis_df, practice_sessions_by_round=sessions_by_round, train_rounds=train_rounds, stage=stage
            )
            target_feats = pipeline.feature_engineer.build_target_dataset(
                target_round=target_round,
                track_name=track_info.get("display_name", track_key.title()),
                quali_df=target_quali_df,
                practice_sessions=weekend_sessions,
                season_races_df=races_df,
                season_qualis_df=qualis_df,
                stage=stage,
                expected_grid_size=expected_grid_size,
                track_key=track_key,
            )
            report = pipeline.data_validator.audit_leakage(
                train_feats,
                target_feats,
                target_round,
                stage=stage,
            )
        except Exception as e:
            print_error(f"Validation failed: {e}", exc=e)
            raise typer.Exit(code=1)

    status_str = f"[bold {GREEN_FLAG}]PASSED (Zero Leakage)[/]" if report["is_clean"] else f"[bold {APEX_RED}]FAILED[/]"
    content = (
        f"Validation Status: {status_str}\n"
        f"Training Samples : [bold]{report['training_samples']}[/]\n"
        f"Target Lineup    : [bold]{report['target_drivers']} drivers[/]"
    )
    if report["violations"]:
        content += "\n\n[bold red]Violations Detected:[/bold red]\n"
        for v in report["violations"]:
            content += f"  • {v}\n"

    console.print(Panel(content, title=f"[bold]Data Integrity Audit: {track.upper()} {year}[/]", border_style=GREEN_FLAG if report["is_clean"] else APEX_RED))


# ==============================================================================
# Subcommand: collect
# ==============================================================================

@app.command("collect", help="Ingest official practice, qualifying, sprint, and race sessions via FastF1")
def cmd_collect(
    track: Optional[str] = typer.Option(None, "--track", "-t", help="Target circuit identifier (if omitted, collects full season)"),
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Championship season year (defaults to current active season)"),
    rounds: Optional[List[int]] = typer.Option(None, "--rounds", help="Explicit round numbers to collect"),
    session_mode: Optional[str] = typer.Option(None, "--session-mode", help="Session mode: full, prediction_only, practice_only"),
    include_practice: bool = typer.Option(False, "--include-practice", help="Include practice sessions (FP1, FP2, FP3)"),
    force: bool = typer.Option(False, "--force", help="Force re-collection of existing session files"),
) -> None:
    """Executes FastF1 session telemetry collection."""
    from apexgrid.data.collect_season import collect_grand_prix, collect_season_data

    year = year or get_active_season()

    mode = session_mode or ("full" if include_practice else "prediction_only")

    with console.status(f"[bold {TELEMETRY_CYAN}]Ingesting FastF1 session datasets (Year={year}, Mode={mode})...[/]"):
        try:
            if track:
                collect_grand_prix(track_id=track, year=year, force=force, verbose=True, session_mode=mode)
            else:
                collect_season_data(year=year, rounds=rounds, force=force, verbose=True, session_mode=mode)
            console.print(f"[bold {GREEN_FLAG}]Telemetry collection completed successfully.[/]\n")
        except Exception as e:
            print_error(f"Collection failed: {e}", exc=e)
            raise typer.Exit(code=1)


# ==============================================================================
# Subcommand: clean
# ==============================================================================

@app.command("clean", help="Safely manage and selectively delete cached data or prediction outputs")
def cmd_clean(
    cache: bool = typer.Option(
        False,
        "--cache",
        help="Delete configured disposable caches; scoped filters exclude the shared FastF1 cache",
    ),
    outputs: bool = typer.Option(False, "--outputs", help="Delete prediction outputs and generated reports"),
    collected: bool = typer.Option(False, "--collected", help="Delete collected session datasets"),
    track: Optional[str] = typer.Option(None, "--track", "-t", help="Target circuit identifier"),
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Season championship year"),
    round_num: Optional[int] = typer.Option(None, "--round", "-r", help="Championship round number"),
    clean_all: bool = typer.Option(False, "--all", help="Delete all project-generated data"),
    include_historical: bool = typer.Option(False, "--include-historical", help="Opt-in to include historical training data"),
    preview: bool = typer.Option(False, "--preview", help="Dry run: preview files without deleting"),
    force: bool = typer.Option(False, "--force", "-f", help="Bypass confirmation prompt"),
    audit_log: bool = typer.Option(False, "--audit-log", help="Display recent deletion audit log"),
) -> None:
    """Safely manages project-generated storage cleanup with mandatory dry-run verification."""
    from apexgrid.data.data_manager import DataManager

    dm = DataManager(root_dir=PROJECT_ROOT)

    if audit_log:
        records = dm.audit_logger.get_audit_history(limit=15)
        table = Table(title="Deletion Audit History", border_style="dim", header_style="bold cyan")
        table.add_column("Timestamp")
        table.add_column("Status")
        table.add_column("Operation")
        table.add_column("Files Reclaimed", justify="right")
        table.add_column("Storage", justify="right")

        for r in reversed(records):
            table.add_row(
                r.get("timestamp", "-")[:19].replace("T", " "),
                r.get("status", "Verified"),
                r.get("operation_type", "-"),
                str(r.get("files_deleted_count", 0)),
                dm.format_size(r.get("storage_reclaimed_bytes", 0)),
            )
        console.print(table)
        return

    if not any([clean_all, cache, outputs, collected, track, round_num]):
        print_error("Must specify a target to clean: --cache, --outputs, --collected, --all, or --track")
        raise typer.Exit(code=2)

    # File discovery
    if clean_all:
        all_dict = dm.discover_all_project_generated_data(include_historical=include_historical)
        target_files = [f for flist in all_dict.values() for f in flist]
        op_name = "Delete all project-generated data"
        op_type = "all_generated_data"
    elif cache:
        target_files = dm.discover_cache_data(year=year, track=track)
        op_name = f"Delete Cached Data ({year if year else 'All Seasons'})"
        op_type = "cache"
        if year is not None or track is not None:
            console.print(
                "[dim]Scoped cache cleanup targets calendar/grid entries. "
                "The shared FastF1 HTTP cache is only included when no year/track filter is used.[/dim]"
            )
    elif outputs:
        target_files = dm.discover_prediction_outputs(track_key=track, year=year)
        op_name = f"Delete Prediction Outputs ({track.title() if track else 'All Circuits'})"
        op_type = "outputs"
    elif collected:
        cat_dict = dm.discover_collected_datasets(include_historical=include_historical, year=year)
        target_files = [f for flist in cat_dict.values() for f in flist]
        op_name = "Delete Collected Datasets"
        op_type = "collected"
    elif track or round_num:
        eff_year = year or get_active_season()
        gp_dict = dm.discover_grand_prix_data(track_key=track or "", year=eff_year, round_num=round_num, include_historical=include_historical)
        target_files = [f for flist in gp_dict.values() for f in flist]
        op_name = f"Delete Grand Prix Data ({track or f'Round {round_num}'} {eff_year})"
        op_type = "grand_prix"
    else:
        target_files = []
        op_name = "Data Deletion"
        op_type = "custom"

    plan = dm.build_deletion_preview(target_files, operation_name=op_name, include_historical=include_historical, operation_type=op_type)

    # Preview Table
    table = Table(title=f"Deletion Preview Plan: {plan['operation']}", border_style=APEX_RED, header_style=f"bold {TITANIUM_WHITE}")
    table.add_column("Category")
    table.add_column("Target Files", justify="right")
    table.add_column("Estimated Space Reclaimed", justify="right", style=TELEMETRY_CYAN)

    for cat, cnt in plan.get("categories", {}).items():
        table.add_row(cat, str(cnt), "-")
    table.add_row("[bold]TOTAL[/]", f"[bold]{plan['file_count']}[/]", f"[bold]{plan['storage_formatted']}[/]")
    console.print(table)
    console.print("[dim]Safety: Source code, configs, tests, and audit logs are permanently protected.[/dim]\n")

    if plan["file_count"] == 0:
        console.print("[yellow]No eligible files discovered for deletion.[/yellow]\n")
        return

    if preview:
        console.print("[green]Dry run complete. No files were removed.[/green]\n")
        return

    req_phrase = plan.get("required_confirmation_phrase")
    entered_phrase = None
    if req_phrase:
        entered_phrase = typer.prompt(f"Type '{req_phrase}' to confirm permanent deletion")
    elif not force:
        confirm = typer.confirm(f"Are you sure you want to permanently delete these {plan['file_count']} files?")
        if not confirm:
            console.print("[yellow]Operation cancelled by user. No files were deleted.[/yellow]\n")
            return

    res = dm.execute_deletion_plan(plan, confirmed=True, confirmation_phrase=entered_phrase)
    if res.get("status") != "COMPLETED":
        print_error(f"Deletion {res.get('status', 'FAILED')}: {res.get('message', 'Confirmation check failed.')}")
        raise typer.Exit(code=1)
    console.print(f"[bold {GREEN_FLAG}]Deletion complete: {res.get('files_deleted_count', 0)} files deleted ({res.get('storage_reclaimed_formatted', '0 B')} reclaimed).[/]\n")


# ==============================================================================
# Subcommand: circuits
# ==============================================================================

@app.command("circuits", help="List championship circuits in the FIA Formula 1 Calendar")
def cmd_circuits() -> None:
    """Displays the authoritative championship calendar."""
    from apexgrid.data.calendar_service import CalendarService, CalendarUnavailableError
    from apexgrid.data.data_loader import DataLoader

    active_year = get_active_season()
    loader = DataLoader(root_dir=PROJECT_ROOT)
    tracks_cfg = loader.tracks_config

    table = Table(title=f"{active_year} FIA Formula 1 World Championship Calendar", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
    table.add_column("Rnd", justify="right", style=TELEMETRY_CYAN)
    table.add_column("Circuit Name", style="bold")
    table.add_column("Country")
    table.add_column("Key", style=MUTED_GREY)
    table.add_column("Length (km)", justify="right")
    table.add_column("Type")
    table.add_column("Overtaking", justify="right")
    table.add_column("Speed Bias", justify="right")
    table.add_column("Sprint", justify="center")

    try:
        events = CalendarService(root_dir=PROJECT_ROOT).get_season_schedule(active_year)
    except CalendarUnavailableError as exc:
        console.print(f"[yellow]Calendar unavailable for {active_year}: {exc}[/yellow]")
        events = []

    rows = []
    for event in events:
        tk = event.circuit_key or "-"
        tinfo = tracks_cfg.get(tk, {})
        rnd = event.round_number
        name = event.event_name or event.circuit_name or tk.title()
        country = event.country
        length = f"{tinfo.get('track_length_km', 0.0):.3f}"
        ctype = str(tinfo.get("circuit_type", "permanent")).title()
        overtaking = f"{tinfo.get('overtaking_ease', 0.5):.2f}"
        speed = f"{tinfo.get('speed_bias', 0.5):.2f}"
        sprint = f"[{TIMING_PURPLE}]Yes[/]" if event.is_sprint else "No"
        rows.append((rnd, name, country, tk, length, ctype, overtaking, speed, sprint))

    for r in rows:
        table.add_row(f"R{r[0]:02d}", r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8])

    console.print(table)


# ==============================================================================
# Subcommand: health
# ==============================================================================

@app.command("health", help="Audit local environment, FastF1 cache, datasets, and ML package dependencies")
def cmd_health() -> None:
    """Executes system health and dependency readiness checks."""
    from apexgrid.data.data_loader import DataLoader

    loader = DataLoader(root_dir=PROJECT_ROOT)
    table = Table(title="ApexGrid System Health & Diagnostic Readiness", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
    table.add_column("Status", justify="center")
    table.add_column("Subsystem")
    table.add_column("Component")
    table.add_column("Diagnostic Details")

    # Runtime
    table.add_row(f"[{GREEN_FLAG}]OK[/]", "Runtime", "Python Interpreter", f"v{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} ({sys.executable})")

    # Packages
    packages = [
        ("fastf1", "FastF1 Telemetry Engine"),
        ("pandas", "Data Manipulation Core"),
        ("scikit-learn", "Scikit-Learn ML"),
        ("xgboost", "XGBoost Engine"),
        ("rich", "Rich Terminal Engine"),
        ("typer", "Typer CLI Framework"),
    ]
    for pkg, desc in packages:
        try:
            mod_name = "sklearn" if pkg == "scikit-learn" else pkg
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", "Available")
            table.add_row(f"[{GREEN_FLAG}]OK[/]", "Dependencies", desc, f"{pkg} v{ver}")
        except ImportError:
            table.add_row(f"[{APEX_RED}]FAIL[/]", "Dependencies", desc, f"Missing: {pkg}")

    # Cache state distinguishes configured disk storage from active FastF1 use.
    from apexgrid.data.data_manager import DataManager

    cache_status = DataManager(root_dir=PROJECT_ROOT).get_cache_status()
    root_state = "Present" if cache_status["root_exists"] else "Not created"
    table.add_row(
        f"[{GREEN_FLAG if cache_status['root_exists'] else MUTED_GREY}]INFO[/]",
        "Storage",
        "Cache Root",
        f"{root_state}: {cache_status['root']}",
    )
    for namespace, details in cache_status["namespaces"].items():
        namespace_state = "Present" if details["exists"] else "Not created"
        if namespace == "fastf1":
            activation = "enabled in this process" if cache_status["fastf1_active"] else "not enabled in this process"
        else:
            activation = "disk cache available"
        table.add_row(
            f"[{GREEN_FLAG if details['exists'] else MUTED_GREY}]INFO[/]",
            "Storage",
            f"{namespace.title()} Cache",
            f"{namespace_state}; {activation}; {details['file_count']} files "
            f"({details['size_bytes'] / (1024 * 1024):.1f} MB) at {details['path']}",
        )

    # Circuit Registry
    active_year = get_active_season()
    if len(loader.tracks_config) >= 23:
        table.add_row(f"[{GREEN_FLAG}]OK[/]", "Configuration", f"{active_year} Circuit Registry", f"All {len(loader.tracks_config)} Grand Prix circuits loaded")
    else:
        table.add_row(f"[{APEX_RED}]WARN[/]", "Configuration", f"{active_year} Circuit Registry", f"{len(loader.tracks_config)} circuits found")

    # Raw telemetry
    if loader.raw_data_dir.exists():
        file_count = len(list(loader.raw_data_dir.glob("**/*.csv")))
        table.add_row(f"[{GREEN_FLAG}]OK[/]", "Storage", "Raw Telemetry Datasets", f"{file_count} session files found in {loader.raw_data_dir}")
    else:
        table.add_row(f"[{APEX_RED}]WARN[/]", "Storage", "Raw Telemetry Datasets", f"Directory missing: {loader.raw_data_dir}")

    console.print(table)


@app.command("update", help="Check PyPI for a newer ApexGrid release and upgrade")
def cmd_update(
    check_only: bool = typer.Option(False, "--check", help="Only check PyPI without installing"),
    force: bool = typer.Option(False, "--force", help="Run upgrade even if version already matches"),
) -> None:
    """Check PyPI for newer ApexGrid versions and optionally self-update via pip."""
    from apexgrid.utils.update_check import check_for_update, perform_self_update

    res = check_for_update(force=True)
    console.print(f"[bold]Installed:[/] v{res.current_version}")
    if res.error:
        console.print(f"[{APEX_RED}]Failed to check PyPI:[/] {res.error}")
        raise typer.Exit(code=1)

    console.print(f"[bold]Latest on PyPI:[/] v{res.latest_version}")
    if not res.update_available and not force:
        console.print(f"[{GREEN_FLAG}]ApexGrid is up to date.[/]")
        return

    if check_only:
        console.print(
            f"[yellow]Update available: v{res.current_version} -> v{res.latest_version}. "
            "Run `apexgrid update` to upgrade.[/]"
        )
        return

    outcome = perform_self_update(target_version=res.latest_version)
    if outcome.success:
        console.print(f"[{GREEN_FLAG}]{outcome.message}[/]")
    else:
        console.print(f"[yellow]{outcome.message}[/]")
        if outcome.manual_command:
            console.print(f"  [bold]{outcome.manual_command}[/]")
        raise typer.Exit(code=1)


# ==============================================================================
# Subcommand: menu
# ==============================================================================

@app.command("menu", help="Launch classic interactive terminal menu")
def cmd_menu() -> None:
    """Launches classic text-based interactive menu."""
    from apexgrid.cli.menu import InteractiveMenu
    InteractiveMenu(root_dir=PROJECT_ROOT).run()


if __name__ == "__main__":
    app()
