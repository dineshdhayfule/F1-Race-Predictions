"""Race prediction wizard and result/comparison screens for InteractiveMenu."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import pandas as pd

from apexgrid.cli.menu_helpers import (
    format_grid_display,
    prompt_custom_weights_only,
    select_probability_podium,
)
from apexgrid.cli.terminal_ui import (
    HAS_RICH,
    Colors,
    _supports_color,
    clear_screen,
    get_console,
    print_banner,
    print_error,
    print_header,
    print_info,
    print_podium,
    print_success,
    print_table,
    print_warning,
    render_probability_bar,
)
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.network import is_internet_available
from apexgrid.utils.season_utils import MissingSessionTelemetryError, get_active_season

logger = get_logger("menu")


class RacePredictionMixin:
    """Mixin providing the guided race prediction wizard and result screens."""

    if TYPE_CHECKING:
        calendar_service: Any
        loader: Any
        tracks_cfg: Dict[str, Any]
        model_cfg: Dict[str, Any]

        def _get_stage_availability_metadata(self, *args: Any, **kwargs: Any) -> Any: ...
        def _audit_prediction_readiness(self, *args: Any, **kwargs: Any) -> Any: ...
        def _run_data_collection_wizard(self, *args: Any, **kwargs: Any) -> Any: ...
        def _get_pipeline(self) -> Any: ...
        def _view_markdown_file(self, path: Path) -> None: ...
        root_dir: Path
        _loader: Any

    def _get_default_circuit_for_season(
        self, year: int, calendar: Optional[List[Any]] = None
    ) -> Tuple[Optional[str], Optional[int]]:
        """
        Calculates the dynamic default circuit for a season:
        Finds the first uncompleted round in chronological order.
        If all rounds are completed, returns the last completed round.
        """
        from apexgrid.data.calendar_service import CalendarUnavailableError

        if calendar is None:
            try:
                calendar = self.calendar_service.get_season_schedule(year)
            except CalendarUnavailableError as exc:
                print_warning(f"Calendar unavailable for {year}; cannot choose a default event: {exc}")
                calendar = []

        if calendar:
            existing_loader = getattr(self, "_loader", None)
            if existing_loader is not None:
                raw_dir = existing_loader.raw_data_dir
                proc_dir = existing_loader.processed_data_dir
            else:
                base_root = getattr(self, "root_dir", Path.cwd())
                raw_dir = base_root / "data" / "raw"
                proc_dir = base_root / "data" / "processed"
            season_raw = raw_dir / "season" / str(year)
            season_proc = proc_dir / "season" / str(year)

            for ev in calendar:
                r_num = ev.round_number
                k = ev.circuit_key
                has_race = (
                    (season_raw / f"{year}_round_{r_num}_race.csv").exists()
                    or (season_proc / f"{year}_round_{r_num}_race.csv").exists()
                    or (k and (raw_dir / "tracks" / k / str(year) / "race.csv").exists())
                )
                if not has_race:
                    return k, r_num

            last_ev = calendar[-1]
            return last_ev.circuit_key, last_ev.round_number

        return None, None

    def _prompt_forecast_mode(self, year: int, round_num: int, track_display: str, stage: str) -> Optional[str]:
        """Prompts for Full Weekend vs Qualifying & Pole Only when stage is pre-qualifying."""
        import apexgrid.cli.menu as menu_mod
        from apexgrid.features.build_features import PRE_QUALI_STAGES

        stage_clean = str(stage or "").lower().strip()
        if stage_clean not in PRE_QUALI_STAGES:
            return "full"

        print_header("Step 4: Select Forecast Target", f"{track_display} {year} [{stage_clean.upper()}]")
        print("  1. Full Weekend Forecast (Race + Qualifying)")
        print("  2. Qualifying & Pole Only (Faster — skips Sunday race simulation)")
        print("  0. Back\n")

        while True:
            mode_choice = menu_mod.prompt_choice("Select forecast target", ["1", "2", "0"], default="1")
            if mode_choice == "0":
                return None
            if mode_choice == "2":
                if round_num <= 1:
                    print_warning(
                        f"Qualifying & Pole Only requires at least 1 prior completed round (Round {round_num} has no prior rounds)."
                    )
                    continue
                return "quali_only"
            return "full"

    def _display_qualifying_results(
        self,
        quali_df: pd.DataFrame,
        track_name: str,
        year: int,
        stage: str,
        top_n: Optional[int] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Renders Qualifying & Pole Position predictions with Rich panels and tables."""
        import pandas as pd_local

        if quali_df is None or quali_df.empty:
            print_warning("No qualifying prediction rows available.")
            return

        print_header(f"QUALIFYING & POLE PREDICTION: {str(track_name).upper()} {year} [{str(stage).upper()}]")
        if meta:
            mae_val = meta.get("selected_mae")
            mae_str = f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else "N/A (Prior)"
            sigma_val = meta.get("calibrated_sigma")
            sigma_str = f"{sigma_val:.2f}" if isinstance(sigma_val, (int, float)) else "N/A"
            print(f" Model Selected  : {meta.get('selected_model', '3-Way Qualifying Ensemble (40% RF / 30% XGB / 30% Ridge)')}")
            print(f" Calibration     : {meta.get('calibration_source', 'walk_forward')} (MAE: {mae_str} | Sigma: {sigma_str})\n")

        sorted_df = quali_df.sort_values("ExpectedQualifyingPosition").reset_index(drop=True)
        console = get_console()
        if len(sorted_df) >= 3:
            pole_sorted = sorted_df.sort_values(["PoleProbability", "Top3Probability"], ascending=[False, False]).reset_index(drop=True)
            p1 = pole_sorted.iloc[0]
            p2 = pole_sorted.iloc[1]
            p3 = pole_sorted.iloc[2]
            if HAS_RICH and console and _supports_color():
                from rich.columns import Columns
                from rich.panel import Panel

                cards = [
                    Panel(
                        f"[bold]{p2['Abbreviation']}[/] ({p2.get('TeamName', '')})\nPole: [bold]{p2['PoleProbability']:.1f}%[/] | Top3: {p2['Top3Probability']:.1f}%",
                        title="P2 FRONT ROW",
                        border_style="white",
                    ),
                    Panel(
                        f"[bold #FFCC00]{p1['Abbreviation']}[/] ({p1.get('TeamName', '')})\nPole: [bold #00D26A]{p1['PoleProbability']:.1f}%[/] | Top3: {p1['Top3Probability']:.1f}%",
                        title="[bold #FFCC00]P1 POLE CONTENDER[/]",
                        border_style="#FFCC00",
                    ),
                    Panel(
                        f"[bold]{p3['Abbreviation']}[/] ({p3.get('TeamName', '')})\nPole: [bold]{p3['PoleProbability']:.1f}%[/] | Top3: {p3['Top3Probability']:.1f}%",
                        title="P3 SECOND ROW",
                        border_style="cyan",
                    ),
                ]
                console.print(Columns(cards, equal=True))
            else:
                print(
                    f" Top Pole Contenders: P1 {p1['Abbreviation']} ({p1['PoleProbability']:.1f}%) | "
                    f"P2 {p2['Abbreviation']} ({p2['PoleProbability']:.1f}%) | "
                    f"P3 {p3['Abbreviation']} ({p3['PoleProbability']:.1f}%)\n"
                )

        sub_df = sorted_df if top_n is None else sorted_df.iloc[:top_n]
        headers = ["Pos", "Driver", "Team", "ExpQuali", "Pole%", "Top3%", "Top5%", "Range"]
        rows = []
        for idx, r in sub_df.iterrows():
            pos_val = int(r["PredictedPosition"]) if "PredictedPosition" in r and pd_local.notna(r["PredictedPosition"]) else (idx + 1)
            exp_num = pd_local.to_numeric(r.get("ExpectedQualifyingPosition"), errors="coerce")
            pole_num = pd_local.to_numeric(r.get("PoleProbability"), errors="coerce")
            top3_num = pd_local.to_numeric(r.get("Top3Probability"), errors="coerce")
            top5_num = pd_local.to_numeric(r.get("Top5Probability"), errors="coerce")
            p5_num = pd_local.to_numeric(r.get("P5"), errors="coerce")
            p95_num = pd_local.to_numeric(r.get("P95"), errors="coerce")
            rows.append([
                f"P{pos_val}",
                str(r.get("Abbreviation", "")),
                str(r.get("TeamName", ""))[:20],
                f"{float(exp_num):.2f}" if pd_local.notna(exp_num) else "-",
                f"{float(pole_num):.1f}%" if pd_local.notna(pole_num) else "N/A",
                f"{float(top3_num):.1f}%" if pd_local.notna(top3_num) else "N/A",
                f"{float(top5_num):.1f}%" if pd_local.notna(top5_num) else "N/A",
                f"P{int(p5_num)}-P{int(p95_num)}" if (pd_local.notna(p5_num) and pd_local.notna(p95_num)) else "-",
            ])
        print_table(headers, rows, align_right=[True, False, False, True, True, True, True, False])

    def menu_predict_race(self) -> None:
        import apexgrid.cli.menu as menu_mod
        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        default = get_active_season()
        step = 1
        year = default
        calendar_events = []
        round_num = 1
        track_display = ""
        is_sprint = False
        selected_event = None
        track_key = "unknown"
        stage = "after_qualifying"
        forecast_mode = "full"
        selected_weekend_only = False
        selected_model_opt = "hybrid"
        selected_custom_rf = None
        selected_custom_xgb = None
        caps = None
        top_n: Optional[int] = 10

        while step <= 7:
            if step == 1:
                clear_screen()
                print_banner(season=default, status_text="Prediction Wizard")
                print_header("Step 1: Select Season & Championship Year")
                print("  0. Back\n")
                year_opt = menu_mod.prompt_int("Enter Season Year", min_val=1950, max_val=default, default=default, allow_zero_back=True)
                if year_opt is None or year_opt == 0:
                    return
                year = year_opt
                if year < 1950:
                    print_warning("Please enter a valid championship year (1950 or later).")
                    menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
                    continue

                print(f"\n{Colors.CYAN}Discovering {year} F1 calendar...{Colors.RESET}")
                try:
                    calendar_events = self.calendar_service.get_calendar(year)
                except Exception as e:
                    logger.error(f"Calendar retrieval failure for season {year}: {e}")
                    print_error(f"Failed to retrieve F1 calendar for season {year}: {e}")
                    menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                    continue

                if not calendar_events:
                    print_error(f"No championship Grand Prix events found for season {year}.")
                    menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                    continue
                step = 2

            elif step == 2:
                print_header("Step 2: Select Grand Prix Event", f"Championship Season: {year}")
                print(f"\n{Colors.BOLD}Available Grand Prix events:{Colors.RESET}\n")

                _, default_round = self._get_default_circuit_for_season(year, calendar=calendar_events)
                default_choice = "1"
                rows = []
                key_map = {}

                for idx, ev in enumerate(calendar_events, start=1):
                    r_num = ev.round_number
                    d_name = ev.event_name
                    country = ev.country
                    sprint_tag = "[SPRINT]" if ev.is_sprint else "Normal"
                    circ_key = ev.circuit_key or "-"
                    rows.append([idx, f"Round {r_num}", d_name, country, sprint_tag, circ_key])
                    key_map[str(idx)] = ev
                    if ev.circuit_key:
                        key_map[ev.circuit_key] = ev
                    if default_round and ev.round_number == default_round:
                        default_choice = str(idx)

                def _render_step2(year: int = year, rows: List[List[str]] = rows) -> None:
                    clear_screen()
                    print_header(f"Step 2: Select Grand Prix ({year})")
                    print_table(["#", "Round", "Grand Prix", "Country", "Format", "Circuit Key"], rows)
                    print("  0. Back\n")

                print_table(["#", "Round", "Grand Prix", "Country", "Format", "Circuit Key"], rows)
                print("  0. Back\n")

                selected_input = menu_mod.prompt_choice(
                    "Select Grand Prix (# or key)",
                    list(key_map.keys()) + ["0"],
                    default=default_choice,
                    on_resize=lambda _sz: _render_step2(),
                )
                if selected_input == "0":
                    step = 1
                    continue

                selected_event = key_map[selected_input]
                round_num = selected_event.round_number
                track_display = selected_event.event_name
                is_sprint = selected_event.is_sprint
                track_key = selected_event.circuit_key or resolve_circuit_key(selected_event.event_name) or "unknown"
                step = 3

            elif step == 3:
                is_online = is_internet_available()
                fmt_badge = "[bold magenta][SPRINT][/bold magenta]" if is_sprint else "[bold cyan][NORMAL][/bold cyan]"
                net_badge = "[bold green][ONLINE][/bold green]" if is_online else "[bold red][OFFLINE][/bold red]"
                console = get_console()
                print_header("Step 3: Select Prediction Timeline Stage", f"{track_display} (Round {round_num})")
                if HAS_RICH and console and _supports_color():
                    console.print(f"  Format: {fmt_badge}  |  Network: {net_badge}\n")
                else:
                    fmt_txt = "[SPRINT]" if is_sprint else "[NORMAL]"
                    net_txt = "[ONLINE]" if is_online else "[OFFLINE]"
                    print(f"  Format: {fmt_txt}  |  Network: {net_txt}\n")

                stage_items = self._get_stage_availability_metadata(
                    selected_event=selected_event,
                    year=year,
                    round_num=round_num,
                    track_key=track_key,
                    is_sprint=is_sprint,
                    is_online=is_online,
                )
                selectable_items = [item for item in stage_items if item["selectable"]]
                default_stage_choice = "1" if year < 2018 else (
                    selectable_items[-1]["num"] if selectable_items else "1"
                )

                for item in stage_items:
                    if HAS_RICH and console and _supports_color():
                        console.print(f"  {item['num']}. {item['key']:<24} {item['badge']:<38} - {item['desc']}")
                    else:
                        plain_badge = re.sub(r"\[/?[^\]]+\]", "", item["badge"])
                        print(f"  {item['num']}. {item['key']:<24} {plain_badge:<18} - {item['desc']}")
                print("  0. Cancel / Back\n")

                stage_choice_keys = [item["num"] for item in stage_items] + [item["key"] for item in stage_items] + ["0"]
                stage_lookup = {}
                for item in stage_items:
                    stage_lookup[item["num"]] = item
                    stage_lookup[item["key"]] = item

                def _render_step3(
                    track_display: str = track_display,
                    round_num: int = round_num,
                    console: Any = console,
                    fmt_badge: str = fmt_badge,
                    net_badge: str = net_badge,
                    is_sprint: bool = is_sprint,
                    is_online: bool = is_online,
                    stage_items: List[Dict[str, Any]] = stage_items,
                ) -> None:
                    clear_screen()
                    print_header("Step 3: Select Prediction Timeline Stage", f"{track_display} (Round {round_num})")
                    if HAS_RICH and console and _supports_color():
                        console.print(f"  Format: {fmt_badge}  |  Network: {net_badge}\n")
                    else:
                        fmt_txt = "[SPRINT]" if is_sprint else "[NORMAL]"
                        net_txt = "[ONLINE]" if is_online else "[OFFLINE]"
                        print(f"  Format: {fmt_txt}  |  Network: {net_txt}\n")
                    for item in stage_items:
                        if HAS_RICH and console and _supports_color():
                            console.print(f"  {item['num']}. {item['key']:<24} {item['badge']:<38} - {item['desc']}")
                        else:
                            plain_badge = re.sub(r"\[/?[^\]]+\]", "", item["badge"])
                            print(f"  {item['num']}. {item['key']:<24} {plain_badge:<18} - {item['desc']}")
                    print("  0. Cancel / Back\n")

                while True:
                    chosen_stage_val = menu_mod.prompt_choice(
                        "Select Stage (# or name)",
                        stage_choice_keys,
                        default=default_stage_choice,
                        on_resize=lambda _sz: _render_step3(),
                    )
                    if chosen_stage_val == "0":
                        chosen_item = None
                        break
                    chosen_item = stage_lookup.get(chosen_stage_val)
                    if chosen_item and not chosen_item["selectable"]:
                        if HAS_RICH and console and _supports_color():
                            console.print(f"[bold yellow]▲ WARNING:[/bold yellow] {chosen_item['block_reason']}")
                            console.print("[dim]→ Tip: Select 'pre_fp1' for a pre-weekend forecast or the latest cached/available stage.[/dim]")
                        else:
                            print_warning(str(chosen_item["block_reason"]))
                            print("  -> Tip: Select 'pre_fp1' for a pre-weekend forecast or the latest cached/available stage.")
                        continue
                    break

                if chosen_item is None:
                    step = 2
                    continue

                stage = chosen_item["key"]
                selected_weekend_only = False
                forecast_mode_opt = self._prompt_forecast_mode(year, round_num, track_display, stage)
                if forecast_mode_opt is None:
                    continue
                forecast_mode = forecast_mode_opt
                step = 7 if forecast_mode == "quali_only" else 4

            elif step == 4:
                clear_screen()
                print_banner(season=year)
                print_header("Step 4: Data Readiness Audit", f"Circuit: {track_display} | Stage: {stage}")

                audit_res = self._audit_prediction_readiness(track_key, year, round_num, stage, is_sprint)
                ready, details = audit_res
                classification = getattr(audit_res, "classification", "VALIDATED" if ready else "BLOCKED")

                for status, msg in details:
                    if status in ["OK", "VALIDATED"]:
                        print_success(msg)
                    elif status in ["WARN", "EXPERIMENTAL"]:
                        print_warning(msg)
                    elif status in ["MISSING", "BLOCKED", "INVALID"]:
                        print_error(msg)
                    else:
                        print_info(msg)

                if classification == "VALIDATED":
                    print(f"\n{Colors.BOLD}Prediction Readiness:{Colors.RESET} {Colors.GREEN}VALIDATED (Full Historical Dataset & Walk-Forward Validation Verified){Colors.RESET}")
                elif classification == "EXPERIMENTAL":
                    print(f"\n{Colors.BOLD}Prediction Readiness:{Colors.RESET} {Colors.YELLOW}EXPERIMENTAL (Technical Execution Possible, Statistical Validation Limited){Colors.RESET}")
                else:
                    print(f"\n{Colors.BOLD}Prediction Readiness:{Colors.RESET} {Colors.RED}BLOCKED (Required Training or Target Data Unavailable){Colors.RESET}")

                if not ready:
                    historical_only_missing = all(
                        status in ["OK", "INFO", "WARN"] or ("Round 1" in msg or "prior" in msg or "completed round" in msg or "Historical Training" in msg)
                        for status, msg in details
                    )
                    print("\nRequired session data is missing for the selected stage.")
                    print("  1. Collect missing session data via FastF1")
                    print("  2. Proceed anyway using fallback provisional models (if permissible)")
                    print("  3. Change stage")
                    if historical_only_missing:
                        print(f"  4. {Colors.GREEN}Proceed with Weekend-Only Mode (uses active weekend session telemetry without prior season history){Colors.RESET}")
                    print("  0. Back to Stage Selection\n")
                    allowed_actions = ["1", "2", "3", "0"] + (["4"] if historical_only_missing else [])
                    action = menu_mod.prompt_choice("Select action", allowed_actions, default="4" if historical_only_missing else "1")
                    if action == "4":
                        selected_weekend_only = True
                        ready = True
                    elif action == "1":
                        self._run_data_collection_wizard(track_key, year, round_num, stage=stage, is_sprint=is_sprint)
                        ready, new_details = self._audit_prediction_readiness(track_key, year, round_num, stage, is_sprint)
                        if not ready:
                            new_missing = [msg for status, msg in new_details if status in ["MISSING", "INVALID"]]
                            only_r1 = len(new_missing) == 1 and any("Round 1" in m for m in new_missing)
                            if only_r1 or all("Round 1" in m or "prior" in m or "completed round" in m for m in new_missing):
                                print_info("Target session and starting grid data verified successfully.")
                                if menu_mod.prompt_confirm("Run prediction using Weekend-Only Mode (uses active weekend telemetry)?", default=True):
                                    selected_weekend_only = True
                                    ready = True
                                else:
                                    print_warning(
                                        f"Predictive model training remains unavailable because Round 1 ({year}) has no prior completed championship rounds."
                                    )
                                    step = 3
                                    continue
                            else:
                                print_error("Required data remains unverified after collection.")
                                if stage == "after_qualifying":
                                    print_error("Cannot proceed: Stage 'after_qualifying' strictly requires verified official qualifying results.")
                                    step = 3
                                    continue
                                if not menu_mod.prompt_confirm("Proceed with fallback model?", default=False):
                                    step = 3
                                    continue
                    elif action == "2":
                        if stage == "after_qualifying":
                            print_warning("Provisional fallback models cannot be used for 'after_qualifying'. Switching to stage selection...")
                            step = 3
                            continue
                        else:
                            print_warning("Proceeding with provisional fallback model. Actual starting grid will NOT be used.")
                    else:
                        step = 3
                        continue
                step = 5

            elif step == 5:
                print_header("Step 5: Select Prediction Model", f"Circuit: {track_display} | Stage: {stage}")
                model_table_rows = [
                    ["1", "Random Forest (100%)", "Non-linear feature interactions, robust to outliers", "Single-Model"],
                    ["2", "XGBoost (100%)", "Gradient-boosted decision trees, fast convergence", "Single-Model"],
                    ["3", "Ridge Regression (100%)", "L2 regularized linear model, baseline stability", "Linear Baseline"],
                    ["4", "Hybrid Ensemble (60% RF / 40% XGB)", "Default balanced dual-model ensemble", "Dual-Model"],
                    ["5", "Hybrid Ensemble (Custom Weights)", "User-configured percentage weights", "Custom"],
                    ["6", "Validated Multi-Model Ensemble", "Promoted benchmark: 40% RF / 30% XGB / 30% Ridge", "Promoted Default"],
                    ["7", "Weekend-Only Analytical Telemetry Scorer", "Active weekend telemetry only (zero prior season history)", "Telemetry-Only"],
                    ["8", "Walk-Forward Auto Winner", "Dynamically deploys lowest-MAE walk-forward CV model", "Auto (CV)"],
                ]

                def _render_step5(
                    track_display: str = track_display,
                    stage: str = stage,
                    model_table_rows: List[List[str]] = model_table_rows,
                ) -> None:
                    clear_screen()
                    print_header("Step 5: Select Prediction Model", f"Circuit: {track_display} | Stage: {stage}")
                    print_table(
                        ["#", "Model Architecture", "Description", "Mode / Role"],
                        model_table_rows,
                        align_right=[True, False, False, True],
                        show_lines=True,
                    )
                    print(f"{Colors.DIM}Note: Track-specific CV MAE is evaluated dynamically per circuit during pipeline execution.{Colors.RESET}\n")
                    print("  0. Cancel / Back\n")

                print_table(
                    ["#", "Model Architecture", "Description", "Mode / Role"],
                    model_table_rows,
                    align_right=[True, False, False, True],
                    show_lines=True,
                )
                print(f"{Colors.DIM}Note: Track-specific CV MAE is evaluated dynamically per circuit during pipeline execution.{Colors.RESET}\n")
                print("  0. Cancel / Back\n")
                model_choice_input = menu_mod.prompt_choice(
                    "Select Model",
                    ["1", "2", "3", "4", "5", "6", "7", "8", "0"],
                    default="7" if selected_weekend_only else "6",
                    on_resize=lambda _sz: _render_step5(),
                )
                if model_choice_input == "0":
                    step = 3
                    continue
                selected_custom_rf = None
                selected_custom_xgb = None
                if model_choice_input == "1":
                    selected_model_opt = "rf"
                elif model_choice_input == "2":
                    selected_model_opt = "xgb"
                elif model_choice_input == "3":
                    selected_model_opt = "ridge"
                elif model_choice_input == "4":
                    selected_model_opt = "hybrid"
                elif model_choice_input == "5":
                    model_opt, selected_custom_rf, selected_custom_xgb = prompt_custom_weights_only()
                    if model_opt is None:
                        continue
                    selected_model_opt = model_opt
                elif model_choice_input == "6":
                    selected_model_opt = "ensemble"
                elif model_choice_input == "7":
                    selected_model_opt = "weekend_only"
                    selected_weekend_only = True
                elif model_choice_input == "8":
                    selected_model_opt = "auto"
                else:
                    selected_model_opt = "hybrid"
                step = 6

            elif step == 6:
                print_header("Step 6: Enhanced Simulation Capabilities")
                cap_rows = [
                    ["[X]", "Race Pace Intelligence", "FP1/FP2/FP3 long-run stint pace & fuel correction"],
                    ["[X]", "Tire Degradation Modeling", "Compound wear curves & thermal degradation slopes"],
                    ["[X]", "Dynamic Pit Strategy Simulator", "1/2-stop optimization & FIA 2-dry-compound rule"],
                    ["[X]", "Safety Car & Race Control Hazard Model", "Incident probabilities, field pack bunching & cheap stops"],
                    ["[X]", "Weather & Microclimate Integration", "Rain probability variance & wet weather driver rating"],
                ]
                print_table(["Active", "Capability Module", "Computational Role"], cap_rows)
                enable_enhanced = menu_mod.prompt_confirm("Enable Five Major ML Capabilities?", default=True)
                caps = {
                    "race_pace_intelligence": enable_enhanced,
                    "tire_degradation_modeling": enable_enhanced,
                    "pit_strategy_simulator": enable_enhanced,
                    "race_control_model": enable_enhanced,
                    "weather_aware_prediction": enable_enhanced,
                }
                step = 7

            elif step == 7:
                from apexgrid.data.roster_resolver import RosterResolver

                expected_count = RosterResolver.get_expected_grid_size(year, round_num)
                print_header("Step 7: Output Display Options")
                print("  1. Top 3 (Podium prediction)")
                print("  2. Top 10 (Points scoring positions)")
                print(f"  3. Full Grid (All {expected_count} classified positions)")
                print("  0. Back\n")
                disp_choice = menu_mod.prompt_choice("Select display scope", ["1", "2", "3", "0"], default="2")
                if disp_choice == "0":
                    step = 3 if forecast_mode == "quali_only" else 6
                    continue
                top_n = 3 if disp_choice == "1" else (10 if disp_choice == "2" else None)
                break

        pipeline = self._get_pipeline()
        console = get_console()
        default_sims = int(self.model_cfg.get("monte_carlo", {}).get("default_simulations", 10000))
        if forecast_mode == "quali_only":
            print_header("Executing Qualifying & Pole Prediction", f"Running {default_sims:,} Qualifying Monte Carlo Simulations...")
            try:
                if HAS_RICH and console and _supports_color():
                    with console.status(f"[bold #00B4D8]Simulating Qualifying & Pole ({default_sims:,} draws)...[/]"):
                        quali_res = pipeline.predict_qualifying(
                            track_key=track_key,
                            year=year,
                            stage=stage,
                            round_num=round_num,
                        )
                else:
                    quali_res = pipeline.predict_qualifying(
                        track_key=track_key,
                        year=year,
                        stage=stage,
                        round_num=round_num,
                    )
            except (ValueError, MissingSessionTelemetryError, Exception) as e:
                logger.error(f"Qualifying prediction error: {e}", exc_info=True)
                print_error(f"Qualifying prediction error [{type(e).__name__}]: {e}")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

            self._display_qualifying_results(
                quali_res["predictions"],
                track_name=quali_res["track_name"],
                year=year,
                stage=stage,
                top_n=top_n,
                meta=quali_res,
            )
            print(f"Qualifying artifacts written to:\n  {Colors.DIM}{quali_res['output_dir']}{Colors.RESET}\n")
            menu_mod.prompt_str("Press [Enter] to return to Main Menu", allow_empty=True)
            return

        print_header("Executing Prediction Pipeline", f"Running {default_sims:,} Monte Carlo Simulations...")
        try:
            if HAS_RICH and console and _supports_color():
                with console.status(f"[bold #E10600]Simulating Grand Prix ({default_sims:,} Monte Carlo draws)...[/]"):
                    results = pipeline.run(
                        track_key=track_key,
                        year=year,
                        round_num=round_num,
                        stage=stage,
                        model=selected_model_opt,
                        rf_weight=selected_custom_rf,
                        xgb_weight=selected_custom_xgb,
                        capabilities=caps,
                        weekend_only=selected_weekend_only,
                    )
            else:
                results = pipeline.run(
                    track_key=track_key,
                    year=year,
                    round_num=round_num,
                    stage=stage,
                    model=selected_model_opt,
                    rf_weight=selected_custom_rf,
                    xgb_weight=selected_custom_xgb,
                    capabilities=caps,
                    weekend_only=selected_weekend_only,
                )
        except Exception as e:
            logger.error(f"Pipeline execution error: {e}", exc_info=True)
            print_error(f"Pipeline execution error [{type(e).__name__}]: {e}")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        display_top_n = len(results.get("predictions", [])) if top_n is None else top_n
        self._display_prediction_results(results, top_n=display_top_n)
        self._handle_post_prediction_actions(results)

    def _display_prediction_results(self, results: Dict[str, Any], top_n: int = 10) -> None:
        """Formats and displays prediction tables to terminal."""
        import pandas as pd_local

        from apexgrid.features.grid_features import format_grid_provenance_display

        df = results["predictions"]
        track_name = results["track_name"]
        year = results["year"]
        stage = results["stage"]

        if results.get("is_provisional_quali") and stage in ["after_qualifying", "post_race"]:
            print_warning("Actual qualifying results were not found. Provisional model used.")

        print_header(f"GRAND PRIX RACE TOP {min(top_n, len(df))} PREDICTION: {track_name.upper()} {year} [{stage.upper()}]")
        mae_val = results.get("selected_mae")
        mae_str = f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else str(mae_val)
        grid_meta = results.get("grid_meta", {})
        grid_source = format_grid_provenance_display(grid_meta)
        print(f" Model Selected  : {results.get('selected_model', 'N/A')}")
        print(f" Selection Method: {results.get('selection_method', 'N/A')} (MAE: {mae_str})")
        print(f" Starting Grid   : {Colors.BOLD}{grid_source}{Colors.RESET}\n")

        if len(df) >= 3 and top_n >= 3:
            podium_drivers = select_probability_podium(df)
            p1_dict = podium_drivers[0] if len(podium_drivers) > 0 else df.iloc[0].to_dict()
            p2_dict = podium_drivers[1] if len(podium_drivers) > 1 else df.iloc[1].to_dict()
            p3_dict = podium_drivers[2] if len(podium_drivers) > 2 else df.iloc[2].to_dict()
            print(f" {Colors.BOLD}{Colors.YELLOW}★ MOST LIKELY PODIUM (Probability-Based){Colors.RESET}")
            print(f" {Colors.DIM}Banner: Top 3 by Win% -> Podium% | Table: Ordered by ExpFinish (ties: Win% -> Podium%){Colors.RESET}\n")
            print_podium(p1_dict, p2_dict, p3_dict, title="")

        sub_df = df.iloc[:top_n]
        headers = ["Pos", "Driver", "Team", "Grid", "+/-", "ExpFinish", "ClsFin", "Win%", "Podium%", "Points%", "80% Range"]
        rows = []
        use_color = _supports_color()
        win_series = pd_local.to_numeric(sub_df["WinProbability"], errors="coerce").dropna() if "WinProbability" in sub_df.columns else pd_local.Series(dtype=float)
        win_scale_max = max(40.0, float(win_series.max())) if not win_series.empty else 100.0
        for _, r in sub_df.iterrows():
            raw_pos = r.get("PredictedPosition")
            pos = int(raw_pos) if pd_local.notna(raw_pos) else str(r.get("StartingGridStatus", "-"))
            drv = r["Abbreviation"]
            team_value = r.get("TeamName")
            team = "" if pd_local.isna(team_value) else str(team_value)[:20]
            grid_raw = r.get("ActualStartingGrid")
            prov_raw = r.get("provisional_grid_position")
            raw_pit = r.get("is_pit_lane_start", 0)
            grid = format_grid_display(grid_raw, prov_raw, raw_pit)
            from apexgrid.cli.menu_helpers import compute_grid_position_delta

            delta = compute_grid_position_delta(grid_raw, prov_raw, raw_pit, raw_pos)
            use_rich_markup = HAS_RICH and use_color
            if delta is None or delta == 0:
                delta_str = "[dim]-[/]" if use_rich_markup else (f"{Colors.DIM}-{Colors.RESET}" if use_color else "-")
            elif delta > 0:
                delta_str = f"[green]+{delta}[/]" if use_rich_markup else (f"{Colors.GREEN}+{delta}{Colors.RESET}" if use_color else f"+{delta}")
            else:
                delta_str = f"[red]{delta}[/]" if use_rich_markup else (f"{Colors.RED}{delta}{Colors.RESET}" if use_color else f"{delta}")
            exp = f"{r['ExpectedFinish']:.2f}" if pd_local.notna(r.get("ExpectedFinish")) else "-"
            cls_val = r.get("ExpFinishClassified")
            cls_fin = f"{float(cls_val):.2f}" if pd_local.notna(cls_val) else "-"
            win_val = r["WinProbability"]
            pod_val = r["Top3Probability"]
            pts_val = r["PointsProbability"]
            if pd_local.notna(win_val):
                win = (
                    render_probability_bar(
                        win_val,
                        scale_max=win_scale_max,
                        team_name=team_value if pd_local.notna(team_value) else None,
                        podium_pct=pod_val if pd_local.notna(pod_val) else None,
                    )
                    if (HAS_RICH and use_color)
                    else f"{float(win_val):.1f}%"
                )
            else:
                win = "N/A"
            pod = f"{float(pod_val):.1f}%" if pd_local.notna(pod_val) else "N/A"
            pts = f"{float(pts_val):.1f}%" if pd_local.notna(pts_val) else "N/A"
            p_low, p_high = r.get("P10"), r.get("P90")
            if pd_local.isna(p_low) or pd_local.isna(p_high):
                p_low, p_high = r.get("P5"), r.get("P95")
            rng = f"P{int(p_low)}-P{int(p_high)}" if (pd_local.notna(p_low) and pd_local.notna(p_high)) else "-"
            rows.append([pos, drv, team, grid, delta_str, exp, cls_fin, win, pod, pts, rng])

        align_right = [True, False, False, True, True, True, True, False, True, True, False]
        print_table(headers, rows, align_right=align_right)

        if "RecommendedStrategy" in df.columns:
            print_header("STRATEGIC & ENVIRONMENTAL RACE INTELLIGENCE")
            sim_meta = results.get("simulation_meta", {})
            sc_p = sim_meta.get("p_safety_car", "N/A")
            rain_p = sim_meta.get("rain_probability", "N/A")
            print(f" Safety Car Probability: {Colors.BOLD}{sc_p}{Colors.RESET} | Rain Probability: {Colors.BOLD}{rain_p}{Colors.RESET}\n")
            strat_headers = ["Driver", "Recommended Strategy", "Stops", "Delta to Alt"]
            strat_rows = []
            for _, r in sub_df.iterrows():
                rec_strat = str(r.get("RecommendedStrategy", "1-Stop"))
                raw_stops = pd_local.to_numeric(r.get("OptimalStops"), errors="coerce")
                stops = str(int(raw_stops)) if pd_local.notna(raw_stops) else "-"
                raw_delta = pd_local.to_numeric(r.get("StrategyDeltaSec"), errors="coerce")
                delta_sec = f"{float(raw_delta):.1f}s" if pd_local.notna(raw_delta) else "-"
                strat_rows.append([r["Abbreviation"], rec_strat, stops, delta_sec])
            print_table(strat_headers, strat_rows, align_right=[False, False, True, True])

        if results.get("post_race_metrics"):
            m = results["post_race_metrics"]
            wf_mae = results.get("selected_mae")
            wf_suffix = f" (Walk-Forward MAE: {wf_mae:.4f})" if isinstance(wf_mae, (int, float)) and results.get("is_out_of_sample") else ""
            print_header("POST-RACE OUT-OF-SAMPLE EVALUATION SCORECARD")
            fmt_opt = lambda v: f"{float(v):.4f}" if pd_local.notna(v) else "N/A"
            scorecard_rows = [
                ["MAE (Expected Finish)", f"{fmt_opt(m.get('mae_expected'))}{wf_suffix}"],
                ["MAE (Predicted Pos)", fmt_opt(m.get("mae_predicted"))],
                ["Spearman Rank Corr", fmt_opt(m.get("spearman_rank_corr"))],
                ["Top 10 Points Overlap", f"{m['top10_overlap']} / 10 ({m['top10_overlap']*10:.1f}%)"],
                ["Top 3 Podium Overlap", f"{m['top3_overlap']} / 3 ({m['top3_overlap']/3*100:.1f}%)"],
                ["Podium Brier Score", fmt_opt(m.get("podium_brier_score"))],
            ]
            print_table(["Evaluation Dimension", "Scorecard Result"], scorecard_rows, align_right=[False, True])

        print(f"Artifacts and Markdown reports written to:\n  {Colors.DIM}{results['output_dir']}{Colors.RESET}\n")

    def _handle_post_prediction_actions(self, results: Dict[str, Any]) -> None:
        """Offers actions after prediction generation."""
        import pandas as pd_local

        import apexgrid.cli.menu as menu_mod

        out_dir = Path(results["output_dir"])
        track_key = results["track_key"]
        year = results["year"]
        stage = results["stage"]

        n_drivers = len(results.get("predictions", []))
        eval_report_path = out_dir / f"{track_key}_{year}_post_race_evaluation.md"
        quali_csv_path = out_dir / f"{track_key}_{year}_qualifying_predictions.csv"
        comp_csv_path = out_dir / f"{track_key}_{year}_model_comparison.csv"
        while True:
            has_quali = quali_csv_path.is_file()
            comp_df_mem = results.get("model_comparison")
            has_comp = comp_csv_path.is_file() or (isinstance(comp_df_mem, pd_local.DataFrame) and not comp_df_mem.empty)
            has_eval = eval_report_path.is_file()

            dynamic_actions: List[Tuple[str, Any]] = []
            if has_quali:
                dynamic_actions.append(("View Qualifying & Pole Prediction", "quali"))
            if has_comp:
                dynamic_actions.append(("View Walk-Forward Model Comparison", "comp"))
            if has_eval:
                dynamic_actions.append(("View Post-Race Evaluation Report", "eval"))
            dynamic_actions.append(("Compare Predicted Grid vs Actual Grid & Finish", "grid"))

            print(f"{Colors.BOLD}Post-Prediction Options:{Colors.RESET}")
            print(f"  1. View full prediction table (All {n_drivers} drivers)")
            print("  2. View Top 3 Race Report")
            print("  3. View Top 10 Race Report")
            print("  4. View full Markdown summary report")
            opt_map: Dict[str, str] = {}
            for idx, (label, action_key) in enumerate(dynamic_actions, start=5):
                print(f"  {idx}. {label}")
                opt_map[str(idx)] = action_key
            print("  0. Return to Main Menu\n")

            valid_choices = ["1", "2", "3", "4"] + list(opt_map.keys()) + ["0"]
            choice = menu_mod.prompt_choice("Select option", valid_choices, default="0")
            if choice == "0":
                break
            elif choice == "1":
                self._display_prediction_results(results, top_n=n_drivers)
            elif choice == "2":
                self._display_prediction_results(results, top_n=3)
            elif choice == "3":
                self._display_prediction_results(results, top_n=10)
            elif choice == "4":
                p = out_dir / f"{track_key}_{year}_{stage}_report.md"
                self._view_markdown_file(p)
            elif choice in opt_map:
                action = opt_map[choice]
                if action == "quali":
                    q_df = pd_local.read_csv(quali_csv_path)
                    self._display_qualifying_results(
                        q_df,
                        track_name=results.get("track_name", track_key),
                        year=year,
                        stage=stage,
                        meta=results.get("qualifying_meta"),
                    )
                    menu_mod.prompt_str("Press [Enter] to return to options", allow_empty=True)
                elif action == "comp":
                    c_df = pd_local.read_csv(comp_csv_path) if comp_csv_path.is_file() else comp_df_mem
                    self._show_model_comparison(
                        c_df,
                        track_name=results.get("track_name", track_key),
                        year=year,
                        stage=stage,
                    )
                    menu_mod.prompt_str("Press [Enter] to return to options", allow_empty=True)
                elif action == "eval":
                    self._view_markdown_file(eval_report_path)
                elif action == "grid":
                    self._show_grid_comparison(results)

    def _show_model_comparison(
        self,
        comp_df: Optional[pd.DataFrame],
        track_name: str,
        year: int,
        stage: str,
    ) -> None:
        """Displays walk-forward model comparison metrics (MAE, MedAE, RMSE, Spearman)."""
        import numpy as np
        import pandas as pd_local

        if comp_df is None or comp_df.empty:
            print_warning("Walk-forward model comparison data is unavailable.")
            return

        print_header(f"WALK-FORWARD MODEL COMPARISON: {str(track_name).upper()} {year} [{str(stage).upper()}]")

        def _fmt_num(val: Any) -> str:
            num = pd_local.to_numeric(val, errors="coerce")
            return f"{float(num):.4f}" if pd_local.notna(num) and np.isfinite(num) else "N/A"

        headers = ["Model Configuration", "MAE", "MedAE", "RMSE", "Spearman"]
        rows = []
        for _, r in comp_df.iterrows():
            rows.append([
                str(r.get("model_name", "-")),
                _fmt_num(r.get("mae")),
                _fmt_num(r.get("medae")),
                _fmt_num(r.get("rmse")),
                _fmt_num(r.get("spearman")),
            ])
        print_table(headers, rows, align_right=[False, True, True, True, True])

    def _show_grid_comparison(self, results: Dict[str, Any]) -> None:
        """Displays driver-by-driver Predicted vs Actual Grid and Race Finish comparison."""
        import numpy as np
        import pandas as pd_local

        import apexgrid.cli.menu as menu_mod

        df_pred = results.get("predictions")
        if df_pred is None or len(df_pred) == 0:
            print_warning("Prediction data is unavailable.")
            return

        actual_df = results.get("actual_race_df")
        if actual_df is None or (isinstance(actual_df, pd_local.DataFrame) and actual_df.empty):
            actual_df = self.loader.load_target_race(
                results["track_key"],
                results["year"],
                round_num=results.get("round_num"),
            )

        if actual_df is None or actual_df.empty:
            print_warning("Actual race results are not available for this Grand Prix yet.")
            return

        act_lookup: Dict[str, pd_local.Series] = {}
        act_name_lookup: Dict[str, pd_local.Series] = {}
        for _, arow in actual_df.iterrows():
            abbr = str(arow.get("Abbreviation", "")).strip().upper()
            if abbr:
                act_lookup[abbr] = arow
            full_name = str(arow.get("FullName", "")).strip().upper()
            if full_name:
                act_name_lookup[full_name] = arow

        grid_df = results.get("starting_grid_df")
        if grid_df is None or (isinstance(grid_df, pd_local.DataFrame) and grid_df.empty):
            try:
                grid_df, _ = self.loader.load_starting_grid(
                    results["track_key"],
                    results["year"],
                    stage="after_qualifying",
                )
            except Exception:
                grid_df = None

        grid_lookup: Dict[str, pd_local.Series] = {}
        grid_name_lookup: Dict[str, pd_local.Series] = {}
        if grid_df is not None and not grid_df.empty:
            for _, grow in grid_df.iterrows():
                abbr = str(grow.get("Abbreviation", "")).strip().upper()
                if abbr:
                    grid_lookup[abbr] = grow
                full_name = str(grow.get("FullName", "")).strip().upper()
                if full_name:
                    grid_name_lookup[full_name] = grow

        pos_col = "Position" if "Position" in actual_df.columns else "ActualFinish"

        def _parse_pos(val: Any) -> Optional[int]:
            num = pd_local.to_numeric(val, errors="coerce")
            if pd_local.notna(num) and np.isfinite(num) and num > 0:
                return int(round(float(num)))
            return None

        track_name = results.get("track_name", results.get("track_key", ""))
        year = results.get("year", "")
        stage = str(results.get("stage", "")).upper()
        print_header(f"PREDICTED VS ACTUAL GRID & FINISH: {str(track_name).upper()} {year} [{stage}]")

        headers = ["Actual Finish", "Driver", "Team", "Actual Grid", "Pred Finish", "Track +/-", "Pred Error"]
        sortable_rows = []
        exact_finish_matches = 0
        finish_abs_errors = []

        for _, r in df_pred.iterrows():
            abbr = str(r.get("Abbreviation", "")).strip().upper()
            full_name = str(r.get("FullName", "")).strip().upper()
            team = str(r.get("TeamName", ""))[:20]
            pred_pos = _parse_pos(r.get("PredictedPosition"))
            pred_finish_str = f"P{pred_pos}" if pred_pos is not None else "-"

            arow = act_lookup.get(abbr) or (act_name_lookup.get(full_name) if full_name else None)
            act_grid_num = None
            act_finish_num = None
            act_grid_str = "-"
            act_finish_str = "-"
            if arow is not None:
                raw_ag = arow.get("GridPosition")
                act_grid_num = _parse_pos(raw_ag)
                if act_grid_num is not None:
                    act_grid_str = f"P{act_grid_num}"
                elif pd_local.notna(raw_ag) and str(raw_ag).strip() in {"0", "0.0"}:
                    act_grid_str = "PIT"

                raw_af = arow.get(pos_col)
                act_finish_num = _parse_pos(raw_af)
                if act_finish_num is not None:
                    act_finish_str = f"P{act_finish_num}"
                elif pd_local.notna(raw_af) and str(raw_af).strip():
                    raw_af_s = str(raw_af).strip()
                    act_finish_str = "DNF" if raw_af_s.upper() in {"R", "RET", "DNF"} else raw_af_s
                elif pd_local.notna(arow.get("Status")) and str(arow.get("Status")).strip():
                    act_finish_str = "DNF"

            if act_grid_str == "-":
                grow = grid_lookup.get(abbr) or (grid_name_lookup.get(full_name) if full_name else None)
                if grow is not None:
                    raw_g_pit = grow.get("is_pit_lane_start", 0)
                    if pd_local.notna(raw_g_pit) and int(round(float(raw_g_pit))) == 1:
                        act_grid_str = "PIT"
                    else:
                        act_grid_num = _parse_pos(grow.get("ActualStartingGrid")) or _parse_pos(grow.get("simulation_start_rank"))
                        if act_grid_num is not None:
                            act_grid_str = f"P{act_grid_num}"

            if act_grid_num is not None and act_finish_num is not None:
                track_delta = act_grid_num - act_finish_num
                track_delta_str = f"+{track_delta}" if track_delta > 0 else ("0" if track_delta == 0 else str(track_delta))
            else:
                track_delta_str = "-"

            if pred_pos is not None and act_finish_num is not None:
                pred_error = abs(act_finish_num - pred_pos)
                pred_error_str = str(pred_error)
                if pred_error == 0:
                    exact_finish_matches += 1
                finish_abs_errors.append(pred_error)
            else:
                pred_error_str = "-"

            sort_key = (
                0 if act_finish_num is not None else 1,
                act_finish_num if act_finish_num is not None else 999,
                pred_pos if pred_pos is not None else 999,
                abbr,
            )
            sortable_rows.append((
                sort_key,
                [
                    act_finish_str,
                    abbr,
                    team,
                    act_grid_str,
                    pred_finish_str,
                    track_delta_str,
                    pred_error_str,
                ],
            ))

        sortable_rows.sort(key=lambda item: item[0])
        rows = [item[1] for item in sortable_rows]

        align_right = [True, False, False, True, True, True, True]
        print_table(headers, rows, align_right=align_right)

        if finish_abs_errors:
            mean_finish_err = sum(finish_abs_errors) / len(finish_abs_errors)
            print(
                f" Summary: {Colors.BOLD}{exact_finish_matches}/{len(finish_abs_errors)}{Colors.RESET} exact finish matches | "
                f"Mean Absolute Finish Error: {Colors.BOLD}{mean_finish_err:.2f}{Colors.RESET} places\n"
            )
        else:
            print(" Summary: Classified finish positions unavailable for error calculation.\n")

        menu_mod.prompt_str("Press [Enter] to return to options", allow_empty=True)
