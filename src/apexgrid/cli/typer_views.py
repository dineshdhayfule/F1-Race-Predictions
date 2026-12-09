"""Rich terminal rendering helpers for Typer CLI subcommands."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

APEX_RED = "#E10600"
TELEMETRY_CYAN = "#00B4D8"
TIMING_PURPLE = "#9D4EDD"
GREEN_FLAG = "#00D26A"
FLAG_YELLOW = "#FFCC00"
TITANIUM_WHITE = "#F0F0F2"
MUTED_GREY = "#8A8A93"


def render_predict_results(
    console: Console,
    results: Dict[str, Any],
    year: int,
    stage_clean: str,
    top: int,
    render_bar_fn: Any,
) -> None:
    """Render prediction classification and strategy Rich tables."""
    import pandas as pd

    from apexgrid.cli.menu_helpers import compute_grid_position_delta, format_grid_display
    from apexgrid.features.grid_features import format_grid_provenance_display

    df: pd.DataFrame = results["predictions"]
    track_name = results["track_name"].upper()
    top_df = df.iloc[:top]

    grid_meta = results.get("grid_meta", {})
    if results.get("is_provisional_quali"):
        grid_source = "Provisional Qualifying Model"
    elif grid_meta:
        grid_source = format_grid_provenance_display(grid_meta)
    else:
        grid_source = "Actual Observed Qualifying Session"

    mae_val = results.get("selected_mae")
    mae_str = f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else str(mae_val)

    meta_text = (
        f"Circuit: [bold white]{track_name}[/] ({year}) | Stage: [bold white]{stage_clean.upper()}[/]\n"
        f"Model: [bold cyan]{results.get('selected_model')}[/] (MAE: [bold]{mae_str}[/]) | "
        f"Grid Source: [bold white]{grid_source}[/]"
    )
    console.print(Panel(meta_text, title=f"[bold {APEX_RED}]PREDICTION RESULTS[/]", border_style=APEX_RED))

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
                pos_style = "bold #CD7F32"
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
        win_val = r.get("WinProbability")
        pod_val = r.get("Top3Probability")
        pts_val = r.get("PointsProbability")
        team_raw = r.get("TeamName")
        win_str = (
            render_bar_fn(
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


def render_circuits_table(
    console: Console,
    active_year: int,
    events: List[Any],
    tracks_cfg: Dict[str, Any],
) -> None:
    """Render the championship calendar Rich table."""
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
        table.add_row(f"R{rnd:02d}", name, country, tk, length, ctype, overtaking, speed, sprint)

    console.print(table)


def render_health_table(
    console: Console,
    project_root: Path,
    active_year: int,
    loader: Any,
    cache_status: Dict[str, Any],
) -> None:
    """Render system health & diagnostic readiness Rich table."""
    table = Table(title="ApexGrid System Health & Diagnostic Readiness", border_style="dim", header_style=f"bold {TITANIUM_WHITE}")
    table.add_column("Status", justify="center")
    table.add_column("Subsystem")
    table.add_column("Component")
    table.add_column("Diagnostic Details")

    table.add_row(f"[{GREEN_FLAG}]OK[/]", "Runtime", "Python Interpreter", f"v{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} ({sys.executable})")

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

    if len(loader.tracks_config) >= 23:
        table.add_row(f"[{GREEN_FLAG}]OK[/]", "Configuration", f"{active_year} Circuit Registry", f"All {len(loader.tracks_config)} Grand Prix circuits loaded")
    else:
        table.add_row(f"[{APEX_RED}]WARN[/]", "Configuration", f"{active_year} Circuit Registry", f"{len(loader.tracks_config)} circuits found")

    if loader.raw_data_dir.exists():
        file_count = len(list(loader.raw_data_dir.glob("**/*.csv")))
        table.add_row(f"[{GREEN_FLAG}]OK[/]", "Storage", "Raw Telemetry Datasets", f"{file_count} session files found in {loader.raw_data_dir}")
    else:
        table.add_row(f"[{APEX_RED}]WARN[/]", "Storage", "Raw Telemetry Datasets", f"Directory missing: {loader.raw_data_dir}")

    console.print(table)
