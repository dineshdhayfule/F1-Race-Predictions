"""
ApexGrid — Historical Formula 1 Analytics CLI Subcommands
=========================================================
Typer sub-application (`apexgrid history ...`) covering 1950–Present driver,
teammate, qualifying, race craft, circuit, standings, session, dominance,
records, reliability, and regulatory era analytics.
"""

import traceback
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from apexgrid.cli.terminal_ui import get_console
from apexgrid.utils.season_utils import get_active_season

APEX_RED = "#E10600"
TELEMETRY_CYAN = "#00B4D8"
TIMING_PURPLE = "#9D4EDD"
GREEN_FLAG = "#00D26A"
FLAG_YELLOW = "#FFCC00"
TITANIUM_WHITE = "#F0F0F2"
MUTED_GREY = "#8A8A93"

console = get_console() or Console()

history_app = typer.Typer(
    name="history",
    help="Explore verified historical Formula 1 statistics and analytics across 1950–Present",
    no_args_is_help=False,
    rich_markup_mode="rich",
)


def _print_error(message: str, exc: Optional[Exception] = None, debug: bool = False) -> None:
    """Displays formatted motorsport error alert."""
    console.print(f"[bold {APEX_RED}]Error:[/] [white]{message}[/]")
    if debug and exc is not None:
        console.print(f"\n[dim]{traceback.format_exc()}[/dim]")


@history_app.callback(invoke_without_command=True)
def history_landing(ctx: typer.Context) -> None:
    """Historical Formula 1 statistics subsystem (1950–Present)."""
    if ctx.invoked_subcommand is None:
        from apexgrid.cli.historical_menu import HistoricalStatsMenu
        HistoricalStatsMenu().run()


@history_app.command("driver", help="Query career and season driver statistics")
def history_driver(
    driver_id: str = typer.Argument(..., help="Driver canonical ID or surname (e.g. alonso, senna, hamilton)"),
    season: Optional[int] = typer.Option(None, "--season", "-y", help="Optional championship season filter"),
) -> None:
    """Fetches driver career stats from provider archive."""
    from apexgrid.historical.analytics.driver_analytics import DriverAnalyticsService
    from apexgrid.historical.api_client import HistoricalAPIClient

    svc = DriverAnalyticsService(HistoricalAPIClient())
    with console.status(f"[bold {TELEMETRY_CYAN}]Fetching historical driver record for '{driver_id}'...[/]"):
        try:
            stats = svc.get_driver_stats(driver_id=driver_id, season=season)
        except Exception as e:
            _print_error(f"Failed to query driver records: {e}", exc=e)
            raise typer.Exit(code=1)

    if not stats:
        console.print(f"[yellow]No historical records found for '{driver_id}'.[/yellow]")
        return

    table = Table(title=f"Driver Profile: {stats.driver_name.upper()} ({stats.nationality or 'Unknown'})", border_style="dim")
    table.add_column("Starts", justify="right", style="bold")
    table.add_column("Wins", justify="right", style=f"bold {APEX_RED}")
    table.add_column("Podiums", justify="right", style=f"bold {GREEN_FLAG}")
    table.add_column("Poles (Session P1)", justify="right", style=f"bold {TIMING_PURPLE}")
    table.add_column("Total Points", justify="right")
    table.add_column("DNFs", justify="right", style=MUTED_GREY)

    poles_str = str(stats.qualifying_session_p1s) if stats.qualifying_session_p1s is not None else "N/A"
    table.add_row(
        str(stats.total_starts),
        str(stats.wins),
        str(stats.podiums),
        poles_str,
        f"{stats.total_points:.1f}",
        str(stats.dnf_count),
    )
    console.print(table)

    if stats.seasons_breakdown:
        breakdown_table = Table(title="Seasons Breakdown", border_style="dim", header_style="bold cyan")
        breakdown_table.add_column("Season", justify="right")
        breakdown_table.add_column("Constructor")
        breakdown_table.add_column("Starts", justify="right")
        breakdown_table.add_column("Wins", justify="right")
        breakdown_table.add_column("Podiums", justify="right")
        breakdown_table.add_column("Poles", justify="right")
        breakdown_table.add_column("Points", justify="right")
        breakdown_table.add_column("Avg Finish", justify="right")

        for sb in stats.seasons_breakdown:
            pole_val = str(sb.poles) if sb.poles is not None else ("N/A" if sb.season < 1994 else "Error")
            s_label = f"{sb.season} (Prov)" if sb.is_provisional else str(sb.season)
            breakdown_table.add_row(
                s_label,
                sb.constructor_name[:20],
                str(sb.starts),
                str(sb.wins),
                str(sb.podiums),
                pole_val,
                f"{sb.points:.1f}",
                f"P{sb.avg_finish:.1f}" if sb.avg_finish else "-",
            )
        console.print(breakdown_table)


@history_app.command("h2h", help="Compare two drivers entered as teammates in the same season")
def history_h2h(
    driver1: str = typer.Argument(..., help="First driver ID (e.g. verstappen)"),
    driver2: str = typer.Argument(..., help="Second driver ID (e.g. perez)"),
    season: int = typer.Option(2023, "--season", "-y", help="Championship season to compare"),
) -> None:
    """Compares teammates under identical machinery constraints."""
    from apexgrid.historical.analytics.teammate_analytics import TeammateAnalyticsService
    from apexgrid.historical.api_client import HistoricalAPIClient

    svc = TeammateAnalyticsService(HistoricalAPIClient())
    with console.status(f"[bold {TELEMETRY_CYAN}]Computing verified teammate head-to-head for {driver1} vs {driver2} ({season})...[/]"):
        try:
            stats = svc.compare_teammates(driver1_id=driver1, driver2_id=driver2, season=season)
        except Exception as e:
            _print_error(f"Teammate comparison failed: {e}", exc=e)
            raise typer.Exit(code=1)

    if not stats:
        console.print(f"[yellow]No shared constructor cohabitation found for {driver1} and {driver2} in {season}.[/yellow]")
        return

    table = Table(
        title=f"Teammate Comparison: {stats.driver1_name} vs {stats.driver2_name} ({stats.constructor_name}, {season})",
        border_style="dim",
        header_style=f"bold {TITANIUM_WHITE}",
    )
    table.add_column("Performance Dimension", style="bold")
    table.add_column(stats.driver1_name, justify="right", style=TELEMETRY_CYAN)
    table.add_column(stats.driver2_name, justify="right", style=APEX_RED)
    table.add_column("Differential / Context", style=MUTED_GREY)

    table.add_row("Races as Teammates", str(stats.races_cohabited), str(stats.races_cohabited), f"{stats.both_finished_count} both finished")
    table.add_row("Race Head-to-Head", str(stats.race_h2h[0]), str(stats.race_h2h[1]), "Ahead when both classified")
    table.add_row("Qualifying Head-to-Head", str(stats.qualifying_h2h[0]), str(stats.qualifying_h2h[1]), f"{stats.qualifying_sessions_compared} sessions compared")
    table.add_row("Grand Prix Wins", str(stats.wins_comparison[0]), str(stats.wins_comparison[1]), "")
    table.add_row("Podium Finishes", str(stats.podiums_comparison[0]), str(stats.podiums_comparison[1]), "")
    table.add_row("Championship Points", f"{stats.points_comparison[0]:.1f}", f"{stats.points_comparison[1]:.1f}", "")
    table.add_row("Retirements (DNFs)", str(stats.dnfs_comparison[0]), str(stats.dnfs_comparison[1]), "")

    console.print(table)


@history_app.command("qualifying", help="Query driver qualifying analytics and pole position stats")
def history_qualifying(
    driver_id: str = typer.Argument(..., help="Driver ID (e.g. hamilton, senna, verstappen)"),
    season: Optional[int] = typer.Option(None, "--season", "-y", help="Optional season filter"),
) -> None:
    """Fetches qualifying performance records."""
    from apexgrid.historical.analytics.qualifying_analytics import QualifyingAnalyticsService
    from apexgrid.historical.api_client import HistoricalAPIClient

    svc = QualifyingAnalyticsService(HistoricalAPIClient())
    with console.status(f"[bold {TELEMETRY_CYAN}]Fetching qualifying analytics for '{driver_id}'...[/]"):
        try:
            summary = svc.get_driver_qualifying_summary(driver_id=driver_id, season=season)
        except Exception as e:
            _print_error(f"Qualifying query failed: {e}", exc=e)
            raise typer.Exit(code=1)

    if not summary or summary.total_sessions == 0:
        console.print(f"[yellow]No qualifying records found for '{driver_id}'.[/yellow]")
        return

    table = Table(title=f"Qualifying Intelligence: {summary.driver_name or driver_id.title()}", border_style="dim", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Context", style=MUTED_GREY)

    table.add_row("Total Qualifying Sessions", str(summary.total_sessions), f"Season: {summary.season or 'Career'}")
    table.add_row("Pole Positions (P1)", str(summary.pole_positions), "")
    table.add_row("Front Row Starts (P1-P2)", str(summary.front_row_starts), "")
    table.add_row("Top 10 Starts", str(summary.top_10_starts), "")
    avg_pos = f"P{summary.avg_qualifying_position:.2f}" if summary.avg_qualifying_position else "-"
    table.add_row("Average Qualifying Pos", avg_pos, "")
    delta = f"{summary.avg_grid_drop_or_gain:+.2f} pos" if summary.avg_grid_drop_or_gain is not None else "-"
    table.add_row("Avg Grid Drop/Gain", delta, "Net penalties / changes")

    console.print(table)


@history_app.command("race", help="Query race craft, positions gained, and retirement records")
def history_race(
    driver_id: str = typer.Argument(..., help="Driver ID (e.g. leclerc, alonso, prost)"),
    season: Optional[int] = typer.Option(None, "--season", "-y", help="Optional season filter"),
) -> None:
    """Fetches race execution and craft summary."""
    from apexgrid.historical.analytics.race_analytics import RacePerformanceAnalyticsService
    from apexgrid.historical.api_client import HistoricalAPIClient

    svc = RacePerformanceAnalyticsService(HistoricalAPIClient())
    with console.status(f"[bold {TELEMETRY_CYAN}]Fetching race performance data for '{driver_id}'...[/]"):
        try:
            summary = svc.get_driver_race_performance(driver_id=driver_id, season=season)
        except Exception as e:
            _print_error(f"Race performance query failed: {e}", exc=e)
            raise typer.Exit(code=1)

    if not summary or summary.total_races == 0:
        console.print(f"[yellow]No race entries found for '{driver_id}'.[/yellow]")
        return

    table = Table(title=f"Race Execution Profile: {summary.driver_name or driver_id.title()}", border_style="dim", header_style="bold green")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Details", style=MUTED_GREY)

    table.add_row("Total Races / Starts", f"{summary.total_races} / {summary.starts}", f"{summary.classified_finishes} classified")
    table.add_row("Wins / Podiums", f"{summary.wins} / {summary.podiums}", f"Win rate: {(summary.wins / max(1, summary.starts)) * 100:.1f}%")
    table.add_row("Points Finishes", str(summary.points_finishes), f"Total Points: {summary.total_points:.1f}")
    table.add_row("Retirements (DNFs)", f"{summary.dnfs} ({summary.dnf_rate_pct:.1f}%)", "")
    pos_gained = str(summary.positions_gained_total) if summary.positions_gained_total is not None else "-"
    avg_gained = f"{summary.avg_positions_gained:+.2f} per start" if summary.avg_positions_gained is not None else "-"
    table.add_row("Net Positions Gained", pos_gained, avg_gained)

    console.print(table)


@history_app.command("circuit", help="Query circuit Grand Prix hosting history, record winners, and pole conversion")
def history_circuit(
    circuit_id: str = typer.Argument(..., help="Circuit identifier (e.g. monza, silverstone, spa, monaco)"),
) -> None:
    """Fetches circuit venue history and technical specifications."""
    from apexgrid.historical.analytics.circuit_analytics import CircuitAnalyticsService
    from apexgrid.historical.api_client import HistoricalAPIClient
    from apexgrid.utils.circuit_mapping import load_tracks_config, resolve_circuit_key, resolve_ergast_circuit_id

    tracks_cfg = load_tracks_config()
    canonical_key = resolve_circuit_key(circuit_id)
    ergast_id = resolve_ergast_circuit_id(circuit_id)
    track_info = tracks_cfg.get(canonical_key) if canonical_key else None
    if track_info is None:
        for info in tracks_cfg.values():
            if str(info.get("ergast_circuit_id", "")).strip().lower() == ergast_id:
                track_info = info
                break

    svc = CircuitAnalyticsService(HistoricalAPIClient())
    with console.status(f"[bold {TELEMETRY_CYAN}]Fetching circuit history for '{circuit_id}'...[/]"):
        try:
            summary = svc.get_circuit_history(circuit_id=circuit_id)
        except Exception as e:
            _print_error(f"Circuit query failed: {e}", exc=e)
            raise typer.Exit(code=1)

    if track_info:
        c_type = str(track_info.get("circuit_type", "N/A")).title()
        length_val = track_info.get("track_length_km")
        length_str = f"{length_val} km" if length_val is not None else "N/A"
        turns_str = str(track_info.get("turns", "N/A"))
        drs_str = str(track_info.get("drs_zones", "N/A"))
        first_gp_str = str(track_info.get("first_gp_year", "N/A"))
        lr = track_info.get("lap_record")
        if isinstance(lr, dict) and lr.get("time"):
            lap_record_str = f"{lr['time']} ({lr.get('driver', 'Unknown')}, {lr.get('year', 'N/A')})"
        else:
            lap_record_str = "N/A"
        downforce_str = str(track_info.get("downforce_level", "N/A"))
        tyre_stress_str = str(track_info.get("tyre_stress", "N/A"))
        throttle_val = track_info.get("full_throttle_pct")
        throttle_str = f"{throttle_val}%" if throttle_val is not None else "N/A"

        spec_grid = Table.grid(padding=(0, 2))
        spec_grid.add_column(style=f"bold {TELEMETRY_CYAN}")
        spec_grid.add_column()
        spec_grid.add_column(style=f"bold {TELEMETRY_CYAN}")
        spec_grid.add_column()
        spec_grid.add_row("Type / Length:", f"{c_type} ({length_str})", "First GP:", first_gp_str)
        spec_grid.add_row("Turns / DRS:", f"{turns_str} turns | {drs_str} DRS zones", "Lap Record:", lap_record_str)
        spec_grid.add_row("Downforce:", downforce_str, "Tyre Stress:", f"{tyre_stress_str} | Full Throttle: {throttle_str}")
        title = track_info.get("circuit_name") or track_info.get("display_name") or "Track Specifications"
        console.print(Panel(spec_grid, title=f"[bold {APEX_RED}]{title} — Technical Specs[/]", border_style=TELEMETRY_CYAN))

    if not summary or summary.total_races_hosted == 0:
        console.print(f"[yellow]No Grand Prix records found for circuit '{circuit_id}'.[/yellow]")
        return

    table = Table(title=f"Circuit History: {summary.circuit_name} ({summary.locality}, {summary.country})", border_style="dim", header_style="bold yellow")
    table.add_column("Category", style="bold")
    table.add_column("Detail")
    table.add_column("Record / Count", justify="right")

    table.add_row("Hosting Era", f"{summary.first_gp_year} – {summary.last_gp_year}", f"{summary.total_races_hosted} GPs")

    for d_name, wins in (summary.top_winning_drivers or [])[:3]:
        table.add_row("Most Wins (Driver)", d_name, f"{wins} wins")

    for c_name, wins in (summary.top_winning_constructors or [])[:3]:
        table.add_row("Most Wins (Constructor)", c_name, f"{wins} wins")

    for yr, d_name, c_name in (summary.recent_winners or [])[:5]:
        table.add_row(f"Winner {yr}", d_name, c_name)

    console.print(table)


@history_app.command("standings", help="Query Formula 1 World Championship standings (1950–Present)")
def history_standings(
    season: Optional[int] = typer.Argument(None, help="Championship season year (defaults to active season)"),
    show_all: bool = typer.Option(False, "--all", "-a", help="Display full grid standings with gap to leader, podiums, poles, and DNFs"),
    constructors: bool = typer.Option(False, "--constructors", "-c", help="Include Constructors Championship standings"),
) -> None:
    """Fetches official championship standings."""
    from apexgrid.historical.analytics.season_analytics import SeasonAnalyticsService
    from apexgrid.historical.api_client import HistoricalAPIClient

    season = get_active_season() if season is None else season
    svc = SeasonAnalyticsService(HistoricalAPIClient())
    with console.status(f"[bold {TELEMETRY_CYAN}]Fetching championship standings for {season}...[/]"):
        try:
            summary = svc.get_season_summary(year=season)
        except Exception as e:
            _print_error(f"Standings query failed: {e}", exc=e)
            raise typer.Exit(code=1)

    if not summary or not getattr(summary, "top_drivers_standings", None):
        console.print(f"[yellow]No driver standings available for season {season}.[/yellow]")
        return

    full_drivers = getattr(summary, "full_drivers_standings", None) or []
    if show_all and full_drivers:
        table = Table(title=f"FIA Formula 1 World Drivers' Championship — {season} (Full Grid)", border_style="dim", header_style="bold cyan")
        table.add_column("Pos", justify="right", style="bold")
        table.add_column("Driver", style="bold")
        table.add_column("Constructor", style=MUTED_GREY)
        table.add_column("Points", justify="right", style=TELEMETRY_CYAN)
        table.add_column("Gap", justify="right", style=MUTED_GREY)
        table.add_column("Wins", justify="right", style=APEX_RED)
        table.add_column("Podiums", justify="right")
        table.add_column("Poles", justify="right")
        table.add_column("DNFs", justify="right")
        table.add_column("DNS", justify="right")

        for s in full_drivers:
            gap_str = "-" if s.gap_to_leader <= 0.0 else f"-{s.gap_to_leader:.1f}"
            table.add_row(
                str(s.rank),
                s.driver_name,
                s.team_name,
                f"{s.points:.1f}",
                gap_str,
                str(s.wins),
                str(s.podiums),
                str(s.poles),
                str(s.dnfs),
                str(s.dns),
            )
    else:
        table = Table(title=f"FIA Formula 1 World Championship Standings — {season}", border_style="dim", header_style="bold cyan")
        table.add_column("Pos", justify="right", style="bold")
        table.add_column("Driver", style="bold")
        table.add_column("Constructor", style=MUTED_GREY)
        table.add_column("Points", justify="right", style=TELEMETRY_CYAN)
        table.add_column("Wins", justify="right", style=APEX_RED)

        for rank, name, team, pts, wins in summary.top_drivers_standings:
            table.add_row(
                str(rank),
                name,
                team,
                f"{pts:.1f}",
                str(wins),
            )

    console.print(table)

    if constructors:
        full_constructors = getattr(summary, "full_constructors_standings", None) or []
        if show_all and full_constructors:
            c_table = Table(title=f"FIA Formula 1 World Constructors' Championship — {season} (Full Grid)", border_style="dim", header_style="bold cyan")
            c_table.add_column("Pos", justify="right", style="bold")
            c_table.add_column("Constructor", style="bold")
            c_table.add_column("Points", justify="right", style=TELEMETRY_CYAN)
            c_table.add_column("Gap", justify="right", style=MUTED_GREY)
            c_table.add_column("Wins", justify="right", style=APEX_RED)
            c_table.add_column("Podiums", justify="right")
            for cs in full_constructors:
                c_gap = "-" if cs.gap_to_leader <= 0.0 else f"-{cs.gap_to_leader:.1f}"
                c_table.add_row(str(cs.rank), cs.team_name, f"{cs.points:.1f}", c_gap, str(cs.wins), str(cs.podiums))
            console.print(c_table)
        elif getattr(summary, "top_constructors_standings", None):
            c_table = Table(title=f"FIA Formula 1 World Constructors' Championship — {season}", border_style="dim", header_style="bold cyan")
            c_table.add_column("Pos", justify="right", style="bold")
            c_table.add_column("Constructor", style="bold")
            c_table.add_column("Points", justify="right", style=TELEMETRY_CYAN)
            c_table.add_column("Wins", justify="right", style=APEX_RED)
            for rank, team, pts, wins in summary.top_constructors_standings:
                c_table.add_row(str(rank), team, f"{pts:.1f}", str(wins))
            console.print(c_table)


@history_app.command("session", help="Query official Grand Prix, qualifying, sprint, or practice results")
def history_session(
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Championship season year (1950–Present)"),
    round_num: int = typer.Option(1, "--round", "-r", help="Championship round number"),
    session_type: str = typer.Option("race", "--session", "-s", help="Session type: race, qualifying, sprint, sprint_qualifying, fp1, fp2, fp3"),
) -> None:
    """Queries official FIA session classifications and telemetry lap times."""
    from apexgrid.historical.analytics.session_results import SessionResultsService

    year = year or get_active_season()

    svc = SessionResultsService()
    stype_clean = session_type.strip().lower()

    with console.status(f"[bold {TELEMETRY_CYAN}]Fetching session classification for {year} Round {round_num} ({stype_clean})...[/]"):
        try:
            if stype_clean in ("race", "gp"):
                results = svc.get_race_results(year, round_num)
                if not results:
                    console.print(f"[yellow]No race classification recorded for {year} Round {round_num}.[/yellow]")
                    return
                table = Table(title=f"Grand Prix Race Classification — {year} Round {round_num}", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Pos", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Constructor", style=MUTED_GREY)
                table.add_column("Grid", justify="right")
                table.add_column("Laps", justify="right")
                table.add_column("Time/Gap")
                table.add_column("Status")
                table.add_column("Pts", justify="right", style=TELEMETRY_CYAN)

                for r in results:
                    pos = str(getattr(r, "position", None) or getattr(r, "position_text", "-"))
                    grid = str(getattr(r, "grid_position", getattr(r, "grid", None)) or "-")
                    time_disp = getattr(r, "race_time_or_gap", getattr(r, "time_str", None)) or ("Leader" if pos == "1" else "")
                    pts_val = getattr(r, "points", 0.0) or 0.0
                    table.add_row(
                        pos,
                        getattr(r, "driver_name", "") or getattr(r, "driver_id", "-"),
                        getattr(r, "constructor_name", "") or getattr(r, "constructor_id", "-"),
                        grid,
                        str(getattr(r, "laps_completed", getattr(r, "laps", "-"))),
                        time_disp,
                        getattr(r, "status", "-"),
                        f"{pts_val:.1f}" if isinstance(pts_val, (int, float)) else str(pts_val),
                    )
                console.print(table)

            elif stype_clean in ("qualifying", "quali"):
                quali_results = svc.get_qualifying_results(year, round_num)
                if not quali_results:
                    console.print(f"[yellow]No qualifying classification recorded for {year} Round {round_num}.[/yellow]")
                    return
                table = Table(title=f"Official Qualifying Classification — {year} Round {round_num}", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Pos", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Constructor", style=MUTED_GREY)
                table.add_column("Q1")
                table.add_column("Q2")
                table.add_column("Q3", style=TELEMETRY_CYAN)
                table.add_column("Laps", justify="right")

                for qr in quali_results:
                    table.add_row(
                        str(getattr(qr, "position", "-")),
                        getattr(qr, "driver_name", "") or getattr(qr, "driver_id", "-"),
                        getattr(qr, "constructor_name", "") or getattr(qr, "constructor_id", "-"),
                        getattr(qr, "q1", "-") or "-",
                        getattr(qr, "q2", "-") or "-",
                        getattr(qr, "q3", "-") or "-",
                        str(getattr(qr, "laps", "-")),
                    )
                console.print(table)

            elif stype_clean in ("sprint", "sprint_race"):
                sprint_results = svc.get_sprint_results(year, round_num)
                if not sprint_results:
                    console.print(f"[yellow]No sprint race classification recorded for {year} Round {round_num}.[/yellow]")
                    return
                table = Table(title=f"Sprint Race Classification — {year} Round {round_num}", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Pos", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Constructor", style=MUTED_GREY)
                table.add_column("Grid", justify="right")
                table.add_column("Laps", justify="right")
                table.add_column("Time/Gap")
                table.add_column("Status")
                table.add_column("Pts", justify="right", style=TELEMETRY_CYAN)

                for sr in sprint_results:
                    pos = str(getattr(sr, "position", None) or getattr(sr, "position_text", "-"))
                    grid = str(getattr(sr, "grid_position", getattr(sr, "grid", None)) or "-")
                    time_disp = getattr(sr, "race_time_or_gap", getattr(sr, "time_str", None)) or ("Leader" if pos == "1" else "")
                    pts_val = getattr(sr, "points", 0.0) or 0.0
                    table.add_row(
                        pos,
                        getattr(sr, "driver_name", "") or getattr(sr, "driver_id", "-"),
                        getattr(sr, "constructor_name", "") or getattr(sr, "constructor_id", "-"),
                        grid,
                        str(getattr(sr, "laps_completed", getattr(sr, "laps", "-"))),
                        time_disp,
                        getattr(sr, "status", "-"),
                        f"{pts_val:.1f}" if isinstance(pts_val, (int, float)) else str(pts_val),
                    )
                console.print(table)

            elif stype_clean in ("sq", "sprint_qualifying", "shootout"):
                sq_results = svc.get_sprint_qualifying_results(year, round_num)
                if not sq_results:
                    console.print(f"[yellow]No sprint qualifying data recorded for {year} Round {round_num}.[/yellow]")
                    return
                table = Table(title=f"Sprint Qualifying (SQ) Classification — {year} Round {round_num}", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Pos", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Best Lap", style=TELEMETRY_CYAN)
                table.add_column("Gap")
                table.add_column("Laps", justify="right")

                for sqr in sq_results:
                    table.add_row(
                        str(getattr(sqr, "position", "-")),
                        getattr(sqr, "driver_name", "") or getattr(sqr, "driver_id", "-"),
                        getattr(sqr, "best_lap_time", None) or getattr(sqr, "q1", None) or "-",
                        getattr(sqr, "gap_to_pole", None) or "-",
                        str(getattr(sqr, "laps", "-")),
                    )
                console.print(table)

            elif stype_clean in ("fp1", "fp2", "fp3", "practice"):
                sess_name = stype_clean if stype_clean.startswith("fp") else "fp1"
                practice_rows = svc.get_practice_classification(year, round_num, session_type=sess_name)
                if not practice_rows:
                    console.print(f"[yellow]No {sess_name.upper()} practice telemetry recorded for {year} Round {round_num}.[/yellow]")
                    return
                table = Table(title=f"{sess_name.upper()} Practice Classification — {year} Round {round_num}", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Pos", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Best Lap", style=TELEMETRY_CYAN)
                table.add_column("Gap")
                table.add_column("Laps", justify="right")

                for pr in practice_rows:
                    table.add_row(str(pr["position"]), pr["driver"], pr["best_lap_time"], pr["gap"], str(pr["laps_completed"]))
                console.print(table)
            else:
                _print_error(f"Unknown session type: '{session_type}'. Choose from race, qualifying, sprint, sprint_qualifying, fp1, fp2, fp3.")
                raise typer.Exit(code=2)
        except typer.Exit:
            raise
        except Exception as e:
            _print_error(f"Session query failed: {e}", exc=e)
            raise typer.Exit(code=1)


@history_app.command("dominance", help="Query constructor and engine historical dominance rankings")
def history_dominance(
    metric: str = typer.Option("all_time", "--metric", "-m", help="Dominance metric: all_time, win_rate, one_two"),
    top: int = typer.Option(15, "--top", "-t", help="Number of records to display"),
) -> None:
    """Queries all-time constructor supremacy, single-season win rates, and 1-2 finish records."""
    from apexgrid.historical.analytics.dominance import DominanceAnalyticsService

    svc = DominanceAnalyticsService()
    metric_clean = metric.strip().lower()

    with console.status(f"[bold {TELEMETRY_CYAN}]Computing constructor dominance analytics ({metric_clean})...[/]"):
        try:
            if metric_clean in ("all_time", "constructors", "championships"):
                records = svc.get_constructor_dominance()[:top]
                table = Table(title="All-Time Formula 1 Constructor Supremacy Rankings", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Constructor", style="bold")
                table.add_column("Championships", justify="right", style=APEX_RED)
                table.add_column("Wins", justify="right", style=TELEMETRY_CYAN)
                table.add_column("Poles", justify="right")
                table.add_column("Podiums", justify="right")
                table.add_column("1-2s", justify="right")
                table.add_column("Starts", justify="right", style=MUTED_GREY)
                table.add_column("Win %", justify="right")

                for r in records:
                    table.add_row(
                        str(r["rank"]),
                        r["constructor"],
                        str(r["championships"]),
                        str(r["wins"]),
                        str(r["poles"]),
                        str(r["podiums"]),
                        str(r["one_twos"]),
                        str(r["starts"]),
                        f"{r['win_percentage']:.1f}%",
                    )
                console.print(table)

            elif metric_clean in ("win_rate", "seasons", "dominant"):
                seasons = svc.get_highest_win_rate_seasons(top_n=top)
                table = Table(title=f"Top {len(seasons)} Most Dominant Single Seasons in F1 History", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Season", justify="center")
                table.add_column("Constructor", style="bold")
                table.add_column("Wins/Races", justify="right")
                table.add_column("Win %", justify="right", style=TELEMETRY_CYAN)
                table.add_column("Champion Driver", style=APEX_RED)
                table.add_column("Historical Context", style=MUTED_GREY)

                for s in seasons:
                    table.add_row(
                        str(s["rank"]),
                        str(s["season"]),
                        s["constructor"],
                        f"{s['wins']}/{s['races']}",
                        f"{s['win_pct']:.1f}%",
                        s["driver_champs"],
                        s["notes"][:45],
                    )
                console.print(table)

            elif metric_clean in ("one_two", "1-2", "one_twos"):
                teams = svc.get_one_two_finish_rankings(top_n=top)
                table = Table(title=f"All-Time Constructor 1-2 Finish Rankings (Top {len(teams)})", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Constructor", style="bold")
                table.add_column("1-2 Finishes", justify="right", style=APEX_RED)
                table.add_column("Total Wins", justify="right", style=TELEMETRY_CYAN)
                table.add_column("1-2 % of Wins", justify="right")

                for t in teams:
                    table.add_row(
                        str(t["rank"]),
                        t["constructor"],
                        str(t["one_twos"]),
                        str(t["wins"]),
                        f"{t['one_two_pct_of_wins']:.1f}%",
                    )
                console.print(table)
            else:
                _print_error(f"Unknown dominance metric: '{metric}'. Choose from all_time, win_rate, one_two.")
                raise typer.Exit(code=2)
        except typer.Exit:
            raise
        except Exception as e:
            _print_error(f"Dominance query failed: {e}", exc=e)
            raise typer.Exit(code=1)


@history_app.command("records", help="Query all-time F1 records, streaks, and milestones")
def history_records(
    category: str = typer.Option("wins", "--category", "-c", help="Records category: wins, poles, podiums, streaks, milestones"),
    streak_type: str = typer.Option("wins", "--streak-type", help="Streak type (if category=streaks): wins, podiums, points, starts"),
    top: int = typer.Option(20, "--top", "-t", help="Number of records to display"),
) -> None:
    """Queries all-time driver records, unbroken streaks, and age milestones."""
    from apexgrid.historical.analytics.records import AllTimeRecordsService

    svc = AllTimeRecordsService()
    cat_clean = category.strip().lower()

    with console.status(f"[bold {TELEMETRY_CYAN}]Querying all-time Formula 1 records ({cat_clean})...[/]"):
        try:
            if cat_clean == "wins":
                records = svc.get_all_time_wins(top_n=top)
                table = Table(title=f"All-Time Grand Prix Winners (Top {len(records)})", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Nationality", style=MUTED_GREY)
                table.add_column("Wins", justify="right", style=APEX_RED)
                table.add_column("Starts", justify="right")
                table.add_column("Win %", justify="right", style=TELEMETRY_CYAN)

                for r in records:
                    table.add_row(str(r["rank"]), r["driver"], r["nationality"], str(r["wins"]), str(r["starts"]), f"{r['win_pct']:.1f}%")
                console.print(table)

            elif cat_clean in ("poles", "pole_positions"):
                records = svc.get_all_time_poles(top_n=top)
                table = Table(title=f"All-Time Pole Position Records (Top {len(records)})", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Nationality", style=MUTED_GREY)
                table.add_column("Poles", justify="right", style=APEX_RED)
                table.add_column("Starts", justify="right")
                table.add_column("Pole %", justify="right", style=TELEMETRY_CYAN)

                for r in records:
                    table.add_row(str(r["rank"]), r["driver"], r["nationality"], str(r["poles"]), str(r["starts"]), f"{r['pole_pct']:.1f}%")
                console.print(table)

            elif cat_clean in ("podiums", "podium"):
                records = svc.get_all_time_podiums(top_n=top)
                table = Table(title=f"All-Time Podium Finishes (Top {len(records)})", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Nationality", style=MUTED_GREY)
                table.add_column("Podiums", justify="right", style=APEX_RED)
                table.add_column("Starts", justify="right")
                table.add_column("Podium %", justify="right", style=TELEMETRY_CYAN)

                for r in records:
                    table.add_row(str(r["rank"]), r["driver"], r["nationality"], str(r["podiums"]), str(r["starts"]), f"{r['podium_pct']:.1f}%")
                console.print(table)

            elif cat_clean in ("streaks", "streak"):
                streak_map = {
                    "wins": "consecutive_wins",
                    "podiums": "consecutive_podiums",
                    "points": "consecutive_points",
                    "starts": "consecutive_starts",
                }
                st_clean = streak_type.strip().lower()
                if st_clean not in streak_map:
                    _print_error(
                        f"Unknown streak type: '{streak_type}'. Choose from wins, podiums, points, starts."
                    )
                    raise typer.Exit(code=2)
                st_key = streak_map[st_clean]
                streaks = svc.get_consecutive_records(st_key)[:top]
                title = st_key.replace("_", " ").title()
                table = Table(title=f"All-Time Streaks: {title}", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Driver", style="bold")
                table.add_column("Streak Count", justify="right", style=APEX_RED)
                table.add_column("Season", justify="center")
                table.add_column("Grand Prix Span", style=MUTED_GREY)

                for s in streaks:
                    table.add_row(str(s["rank"]), s["driver"], str(s["count"]), s["season"], s["races"])
                console.print(table)

            elif cat_clean in ("milestones", "age"):
                milestones = svc.get_age_milestones()
                table_y = Table(title="Youngest Grand Prix Winners", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table_y.add_column("Rank", justify="right", style="bold")
                table_y.add_column("Driver", style="bold")
                table_y.add_column("Age", style=TELEMETRY_CYAN)
                table_y.add_column("Event")
                for x in milestones["youngest_winners"]:
                    table_y.add_row(str(x["rank"]), x["driver"], x["age"], x["event"])
                console.print(table_y)

                table_o = Table(title="Oldest Grand Prix Winners", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table_o.add_column("Rank", justify="right", style="bold")
                table_o.add_column("Driver", style="bold")
                table_o.add_column("Age", style=TELEMETRY_CYAN)
                table_o.add_column("Event")
                for x in milestones["oldest_winners"]:
                    table_o.add_row(str(x["rank"]), x["driver"], x["age"], x["event"])
                console.print(table_o)

                table_u = Table(title="Most Race Starts Without a Grand Prix Win", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table_u.add_column("Rank", justify="right", style="bold")
                table_u.add_column("Driver", style="bold")
                table_u.add_column("Starts", justify="right", style=APEX_RED)
                table_u.add_column("Best Finish")
                for x in milestones["most_starts_no_win"]:
                    table_u.add_row(str(x["rank"]), x["driver"], str(x["starts"]), x["best_finish"])
                console.print(table_u)
            else:
                _print_error(f"Unknown records category: '{category}'. Choose from wins, poles, podiums, streaks, milestones.")
                raise typer.Exit(code=2)
        except typer.Exit:
            raise
        except Exception as e:
            _print_error(f"Records query failed: {e}", exc=e)
            raise typer.Exit(code=1)


@history_app.command("reliability", help="Query historical mechanical attrition and constructor reliability")
def history_reliability(
    view: str = typer.Option("eras", "--view", "-v", help="Reliability view: eras, attritional_races, constructors"),
    top: int = typer.Option(10, "--top", "-t", help="Number of records to display"),
) -> None:
    """Queries historical mechanical attrition rates, race finish percentages, and constructor reliability."""
    from apexgrid.historical.analytics.reliability import ReliabilityAnalyticsService

    svc = ReliabilityAnalyticsService()
    v_clean = view.strip().lower()

    with console.status(f"[bold {TELEMETRY_CYAN}]Querying reliability analytics ({v_clean})...[/]"):
        try:
            if v_clean in ("eras", "trends", "attrition"):
                eras = svc.get_season_attrition_rates()[:top]
                table = Table(title=f"Historical Attrition Evolution Across Eras (1950–{get_active_season()})", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Era", style="bold")
                table.add_column("Races", justify="right")
                table.add_column("Finish Rate %", justify="right", style=GREEN_FLAG)
                table.add_column("Mech. DNF %", justify="right", style=APEX_RED)
                table.add_column("Accident %", justify="right", style=FLAG_YELLOW)
                table.add_column("Avg Finishers", justify="right")

                for e in eras:
                    table.add_row(
                        e["era"],
                        str(e["races"]),
                        f"{e['finish_rate_pct']:.1f}%",
                        f"{e['mech_dnf_pct']:.1f}%",
                        f"{e['accident_dnf_pct']:.1f}%",
                        f"{e['avg_finishers']:.1f}",
                    )
                console.print(table)

            elif v_clean in ("attritional_races", "races", "carnage"):
                races = svc.get_most_attritional_races(top_n=top)
                table = Table(title="Most Attritional Races in F1 History (Fewest Checkered Flag Finishers)", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Grand Prix", style="bold")
                table.add_column("Year", justify="center")
                table.add_column("Starters", justify="right")
                table.add_column("Finishers", justify="right", style=APEX_RED)
                table.add_column("Winner", style=TELEMETRY_CYAN)
                table.add_column("Race Context", style=MUTED_GREY)

                for r in races:
                    table.add_row(r["race"], str(r["year"]), str(r["starters"]), str(r["finishers"]), r["winner"], r["notes"][:45])
                console.print(table)

            elif v_clean in ("constructors", "teams", "reliable"):
                constructors = svc.get_most_reliable_constructors(top_n=top)
                table = Table(title="Constructor Reliability Rankings (Modern V6 Turbo-Hybrid Era)", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
                table.add_column("Rank", justify="right", style="bold")
                table.add_column("Constructor", style="bold")
                table.add_column("Regulatory Era", style=MUTED_GREY)
                table.add_column("Race Starts", justify="right")
                table.add_column("Finish Rate %", justify="right", style=GREEN_FLAG)
                table.add_column("Engine PU")

                for c in constructors:
                    table.add_row(str(c["rank"]), c["constructor"], c["era"], str(c["starts"]), f"{c['finish_rate_pct']:.1f}%", c["engine"])
                console.print(table)
            else:
                _print_error(f"Unknown reliability view: '{view}'. Choose from eras, attritional_races, constructors.")
                raise typer.Exit(code=2)
        except typer.Exit:
            raise
        except Exception as e:
            _print_error(f"Reliability query failed: {e}", exc=e)
            raise typer.Exit(code=1)


@history_app.command("eras", help="Query regulatory eras and macro-metrics comparison (1950–Present)")
def history_eras() -> None:
    """Queries technical and regulatory era comparisons across Formula 1 history."""
    from apexgrid.historical.analytics.eras import EraAnalyticsService

    svc = EraAnalyticsService()
    with console.status(f"[bold {TELEMETRY_CYAN}]Computing regulatory era comparisons...[/]"):
        try:
            eras = svc.get_era_overview()
        except Exception as e:
            _print_error(f"Era query failed: {e}", exc=e)
            raise typer.Exit(code=1)

    table = Table(title=f"The 8 Canonical Technical Eras of Formula 1 (1950–{get_active_season()})", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
    table.add_column("Era", style="bold")
    table.add_column("Period", justify="center")
    table.add_column("Avg Races/Yr", justify="right")
    table.add_column("Avg Grid", justify="right")
    table.add_column("Finish Rate %", justify="right", style=GREEN_FLAG)
    table.add_column("Winners/Yr", justify="right", style=APEX_RED)
    table.add_column("Teams/Yr", justify="right", style=TELEMETRY_CYAN)

    for era in eras:
        table.add_row(
            era["name"],
            era["period"],
            f"{era['avg_races_per_year']:.1f}",
            f"{era['avg_grid_size']:.1f}",
            f"{era['finish_rate_pct']:.1f}%",
            f"{era['unique_winners_per_year']:.1f}",
            f"{era['unique_winning_teams_per_yr']:.1f}",
        )
    console.print(table)

    console.print(f"\n[bold {TITANIUM_WHITE}]Technical Architecture & Defining Innovations:[/bold {TITANIUM_WHITE}]")
    for era in eras:
        console.print(f"  • [bold {TELEMETRY_CYAN}]{era['name']} ({era['period']}):[/bold {TELEMETRY_CYAN}] {era['defining_characteristics']}")
