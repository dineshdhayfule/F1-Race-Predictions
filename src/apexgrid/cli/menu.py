"""
Interactive Terminal Menu for ApexGrid — Motorsport Intelligence & Race Prediction Platform.
Predicting the Race Beyond the Grid.
Provides complete guided workflows for:
1. Predict a Race
2. Load / Collect Data
3. View Previous Predictions & Reports
4. Evaluate a Prediction
5. System Health & Data Readiness
6. Configuration & Supported Circuits
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import pandas as pd

    from apexgrid.data.calendar_service import CalendarService
    from apexgrid.data.data_loader import DataLoader
    from apexgrid.data.data_manager import DataManager
    from apexgrid.data.data_validator import DataValidator
    from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline

from apexgrid.cli.menu_helpers import (
    ReadinessAuditResult,
    format_grid_display,
    get_available_stages_for_event,
    prompt_custom_weights_only,
    select_probability_podium,
)
from apexgrid.cli.terminal_ui import (
    HAS_RICH,
    Colors,
    _supports_color,
    clear_screen,
    format_menu_divider,
    get_console,
    get_terminal_width,
    paginate_text,
    print_banner,
    print_error,
    print_header,
    print_info,
    print_podium,
    print_success,
    print_table,
    print_warning,
    prompt_choice,
    prompt_confirm,
    prompt_int,
    prompt_str,
    render_probability_bar,
)
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.network import is_internet_available
from apexgrid.utils.paths import get_cache_dir, get_runtime_root, resolve_config_file
from apexgrid.utils.season_utils import MissingSessionTelemetryError, get_active_season

ROOT = get_runtime_root()
logger = get_logger("menu")


class InteractiveMenu:
    """Master controller for the interactive CLI prediction engine menu."""

    def __init__(self, root_dir: Optional[Path] = None):
        self.root_dir = root_dir or ROOT
        self._loader: Optional[DataLoader] = None
        self._validator: Optional[DataValidator] = None
        self.tracks_cfg = self._load_tracks_config()
        self.model_cfg = self._load_model_config()
        self.pipeline: Optional[RacePredictionPipeline] = None
        self._data_manager: Optional[DataManager] = None
        self._calendar_service: Optional[CalendarService] = None
        self._update_check_result = None
        self._update_checked = False

    def _get_update_notice(self):
        if not self._update_checked:
            from apexgrid.utils.update_check import check_for_update

            self._update_check_result = check_for_update()
            self._update_checked = True
        return self._update_check_result

    @property
    def loader(self) -> DataLoader:
        if self._loader is None:
            from apexgrid.data.data_loader import DataLoader

            self._loader = DataLoader(root_dir=self.root_dir)
        return self._loader

    @loader.setter
    def loader(self, value: Optional[DataLoader]) -> None:
        self._loader = value

    @property
    def validator(self) -> DataValidator:
        if self._validator is None:
            from apexgrid.data.data_validator import DataValidator

            self._validator = DataValidator()
        return self._validator

    @validator.setter
    def validator(self, value: Optional[DataValidator]) -> None:
        self._validator = value

    @property
    def data_manager(self) -> DataManager:
        if self._data_manager is None:
            from apexgrid.data.data_manager import DataManager

            self._data_manager = DataManager(root_dir=self.root_dir)
        return self._data_manager

    @data_manager.setter
    def data_manager(self, value: Optional[DataManager]) -> None:
        self._data_manager = value

    @property
    def calendar_service(self) -> CalendarService:
        if self._calendar_service is None:
            from apexgrid.data.calendar_service import CalendarService

            self._calendar_service = CalendarService(root_dir=self.root_dir)
        return self._calendar_service

    @calendar_service.setter
    def calendar_service(self, value: Optional[CalendarService]) -> None:
        self._calendar_service = value

    def _get_pipeline(self) -> RacePredictionPipeline:
        if self.pipeline is None:
            from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline

            self.pipeline = RacePredictionPipeline(root_dir=self.root_dir)
        return self.pipeline

    def _load_tracks_config(self) -> Dict[str, Any]:
        cfg_path = resolve_config_file("tracks.json", self.root_dir)
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f).get("tracks", {})
        return {}

    def _load_model_config(self) -> Dict[str, Any]:
        cfg_path = resolve_config_file("model_config.json", self.root_dir)
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _render_main_menu(self) -> None:
        """Clears the screen and renders the main menu dynamically to terminal width."""
        clear_screen()
        from apexgrid.utils.season_utils import get_active_season
        active_season = get_active_season()
        print_banner(season=active_season, status_text="Ready")
        update_res = self._get_update_notice()
        if update_res and update_res.update_available and update_res.latest_version:
            print_warning(
                f"New version available: v{update_res.current_version} -> v{update_res.latest_version} "
                "(select 9 to update or run: apexgrid update)"
            )
        console = get_console()
        if HAS_RICH and console and _supports_color():
            # console.print("[bold #F5F5F7]MAIN MENU[/]\n")
            console.print(f"  {format_menu_divider('Core Pipeline', 'bold #00B4D8')}")
            console.print("  [bold white]1.[/] Predict a Race")
            console.print("  [bold white]2.[/] Load / Collect Data")
            console.print("  [bold white]3.[/] Evaluate a Prediction")
            console.print(f"\n  {format_menu_divider('Analytics & History', 'bold #B138DD')}")
            console.print("  [bold white]4.[/] View Previous Predictions & Reports")
            console.print(f"  [bold white]5.[/] Historical Statistics & Analytics (1950–{active_season})")
            console.print(f"\n  {format_menu_divider('System & Admin', 'bold #8E8E93')}")
            console.print("  [bold white]6.[/] System Health & Data Readiness")
            console.print("  [bold white]7.[/] Configuration & Supported Circuits")
            console.print("  [bold white]8.[/] Data Management & Deletion")
            console.print("  [bold white]9.[/] Check for Updates / Upgrade ApexGrid")
            console.print("\n  [bold red]0.[/] Exit\n")
        else:
            # print(f"{Colors.BOLD}MAIN MENU{Colors.RESET}\n")
            print(f"  {format_menu_divider('Core Pipeline')}")
            print("  1. Predict a Race")
            print("  2. Load / Collect Data")
            print("  3. Evaluate a Prediction")
            print(f"\n  {format_menu_divider('Analytics & History')}")
            print("  4. View Previous Predictions & Reports")
            print(f"  5. Historical Statistics & Analytics (1950–{active_season})")
            print(f"\n  {format_menu_divider('System & Admin')}")
            print("  6. System Health & Data Readiness")
            print("  7. Configuration & Supported Circuits")
            print("  8. Data Management & Deletion")
            print("  9. Check for Updates / Upgrade ApexGrid")
            print("\n  0. Exit\n")

    def run(self) -> None:
        """Main event loop."""
        while True:
            try:
                self._render_main_menu()
                choice = prompt_choice(
                    "Enter your choice",
                    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
                    default="1",
                    on_resize=lambda _size: self._render_main_menu(),
                )

                if choice == "0":
                    print("\nExiting ApexGrid. Goodbye!\n")
                    sys.exit(0)
                elif choice == "1":
                    self.menu_predict_race()
                elif choice == "2":
                    self.menu_collect_data()
                elif choice == "3":
                    self.menu_evaluate_prediction()
                elif choice == "4":
                    self.menu_view_outputs()
                elif choice == "5":
                    self.menu_historical_stats()
                elif choice == "6":
                    self.menu_system_health()
                elif choice == "7":
                    self.menu_configuration()
                elif choice == "8":
                    self.menu_data_management()
                elif choice == "9":
                    self.menu_check_updates()

            except (KeyboardInterrupt, EOFError):
                print("\n\nOperation interrupted by user. Exiting.\n")
                sys.exit(0)
            except Exception as e:
                print_error(f"Unexpected error: {e}")
                prompt_str("\nPress [Enter] to return to Main Menu", allow_empty=True)

    # =========================================================================
    # OPTION 1: PREDICT A RACE (Guided Workflow)
    # =========================================================================
    def _get_default_circuit_for_season(self, year: int) -> Tuple[Optional[str], Optional[int]]:
        """
        Calculates the dynamic default circuit for a season:
        Finds the first uncompleted round in chronological order.
        If all rounds are completed, returns the last completed round.
        If no rounds completed, returns round 1.
        Returns (track_key, round_num).
        """
        from apexgrid.data.calendar_service import CalendarUnavailableError

        try:
            calendar = self.calendar_service.get_season_schedule(year)
        except CalendarUnavailableError as exc:
            print_warning(f"Calendar unavailable for {year}; cannot choose a default event: {exc}")
            calendar = []

        if calendar:
            season_raw = self.loader.raw_data_dir / "season" / str(year)
            season_proc = self.loader.processed_data_dir / "season" / str(year)

            for ev in calendar:
                r_num = ev.round_number
                k = ev.circuit_key
                has_race = (
                    (season_raw / f"{year}_round_{r_num}_race.csv").exists()
                    or (season_proc / f"{year}_round_{r_num}_race.csv").exists()
                    or (k and (self.loader.raw_data_dir / "tracks" / k / str(year) / "race.csv").exists())
                )
                if not has_race:
                    return k, r_num

            last_ev = calendar[-1]
            return last_ev.circuit_key, last_ev.round_number

        return None, None

    def _prompt_forecast_mode(self, year: int, round_num: int, track_display: str, stage: str) -> Optional[str]:
        """Prompts for Full Weekend vs Qualifying & Pole Only when stage is pre-qualifying."""
        from apexgrid.features.build_features import PRE_QUALI_STAGES

        stage_clean = str(stage or "").lower().strip()
        if stage_clean not in PRE_QUALI_STAGES:
            return "full"

        print_header("Step 4: Select Forecast Target", f"{track_display} {year} [{stage_clean.upper()}]")
        print("  1. Full Weekend Forecast (Race + Qualifying)")
        print("  2. Qualifying & Pole Only (Faster — skips Sunday race simulation)")
        print("  0. Back\n")

        while True:
            mode_choice = prompt_choice("Select forecast target", ["1", "2", "0"], default="1")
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
        import pandas as pd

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
            pos_val = int(r["PredictedPosition"]) if "PredictedPosition" in r and pd.notna(r["PredictedPosition"]) else (idx + 1)
            rows.append([
                f"P{pos_val}",
                str(r.get("Abbreviation", "")),
                str(r.get("TeamName", ""))[:20],
                f"{float(r['ExpectedQualifyingPosition']):.2f}",
                f"{float(r['PoleProbability']):.1f}%",
                f"{float(r['Top3Probability']):.1f}%",
                f"{float(r['Top5Probability']):.1f}%",
                f"P{int(r['P5'])}-P{int(r['P95'])}",
            ])
        print_table(headers, rows, align_right=[True, False, False, True, True, True, True, False])

    def menu_predict_race(self) -> None:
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
        top_n = 10

        while step <= 7:
            if step == 1:
                clear_screen()
                print_banner(season=default, status_text="Prediction Wizard")
                print_header("Step 1: Select Season & Championship Year")
                print("  0. Back\n")
                year = prompt_int("Enter Season Year", min_val=1950, max_val=default, default=default, allow_zero_back=True)
                if year is None or year == 0:
                    return
                if year < 1950:
                    print_warning("Please enter a valid championship year (1950 or later).")
                    prompt_str("Press [Enter] to continue", allow_empty=True)
                    continue

                print(f"\n{Colors.CYAN}Discovering {year} F1 calendar...{Colors.RESET}")
                try:
                    calendar_events = self.calendar_service.get_calendar(year)
                except Exception as e:
                    logger.error(f"Calendar retrieval failure for season {year}: {e}")
                    print_error(f"Failed to retrieve F1 calendar for season {year}: {e}")
                    prompt_str("Press [Enter] to return", allow_empty=True)
                    continue

                if not calendar_events:
                    print_error(f"No championship Grand Prix events found for season {year}.")
                    prompt_str("Press [Enter] to return", allow_empty=True)
                    continue
                step = 2

            elif step == 2:
                print_header("Step 2: Select Grand Prix Event", f"Championship Season: {year}")
                print(f"\n{Colors.BOLD}Available Grand Prix events:{Colors.RESET}\n")

                default_track_key, default_round = self._get_default_circuit_for_season(year)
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

                selected_input = prompt_choice(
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
                    chosen_stage_val = prompt_choice(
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
                forecast_mode = self._prompt_forecast_mode(year, round_num, track_display, stage)
                if forecast_mode is None:
                    continue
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
                    action = prompt_choice("Select action", allowed_actions, default="4" if historical_only_missing else "1")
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
                                if prompt_confirm("Run prediction using Weekend-Only Mode (uses active weekend telemetry)?", default=True):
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
                                if not prompt_confirm("Proceed with fallback model?", default=False):
                                    step = 3
                                    continue
                    elif action == "2":
                        if stage == "after_qualifying":
                            print_warning("Provisional fallback models cannot be used for 'after_qualifying'. Switching to stage selection...")
                            step = 3
                            continue
                        else:
                            print_warning("Proceeding with provisional fallback model. Actual starting grid will NOT be used.")
                    elif action == "3":
                        step = 3
                        continue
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
                model_choice_input = prompt_choice(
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
                    selected_model_opt, selected_custom_rf, selected_custom_xgb = prompt_custom_weights_only()
                    if selected_model_opt is None:
                        continue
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
                enable_enhanced = prompt_confirm("Enable Five Major ML Capabilities?", default=True)
                caps = {
                    "race_pace_intelligence": True,
                    "tire_degradation_modeling": True,
                    "pit_strategy_simulator": True,
                    "race_control_model": True,
                    "weather_aware_prediction": True,
                } if enable_enhanced else None
                step = 7

            elif step == 7:
                from apexgrid.data.roster_resolver import RosterResolver
                expected_count = RosterResolver.get_expected_grid_size(year, round_num)
                print_header("Step 7: Output Display Options")
                print("  1. Top 3 (Podium prediction)")
                print("  2. Top 10 (Points scoring positions)")
                print(f"  3. Full Grid (All {expected_count} classified positions)")
                print("  0. Back\n")
                disp_choice = prompt_choice("Select display scope", ["1", "2", "3", "0"], default="2")
                if disp_choice == "0":
                    step = 3 if forecast_mode == "quali_only" else 6
                    continue
                top_n = 3 if disp_choice == "1" else (10 if disp_choice == "2" else None)
                break

        # Step 8: Execute Prediction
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
                prompt_str("Press [Enter] to return", allow_empty=True)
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
            prompt_str("Press [Enter] to return to Main Menu", allow_empty=True)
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
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        # Display Results
        display_top_n = len(results.get("predictions", [])) if top_n is None else top_n
        self._display_prediction_results(results, top_n=display_top_n)

        # Step 8: Post-Prediction Actions
        self._handle_post_prediction_actions(results)

    def _historical_round_is_future(self, year: int, round_num: int) -> Optional[bool]:
        """Return whether the calendar places a prior round in the future, or None if unverified."""
        import pandas as pd

        try:
            event = next(
                (ev for ev in self.calendar_service.get_calendar(year) if ev.round_number == round_num),
                None,
            )
        except (OSError, ValueError, RuntimeError, KeyError, AttributeError) as exc:
            logger.warning(
                "Could not verify calendar status for %s round %s: %s",
                year,
                round_num,
                exc,
            )
            return None
        if event is None:
            return False
        date_value = event.sessions.get("Race") if event.sessions else None
        date_value = date_value or event.event_date
        if not date_value:
            return False
        try:
            timestamp = pd.to_datetime(date_value)
            if pd.isna(timestamp):
                return False
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize(timezone.utc)
            else:
                timestamp = timestamp.tz_convert(timezone.utc)
            return timestamp > datetime.now(timezone.utc)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _is_valid_session_dataset(df: Optional[pd.DataFrame], slug: str) -> bool:
        """Validate the minimum ApexGrid schema for one exported session type."""
        from apexgrid.data.session_validation import validate_session_dataframe

        valid, _ = validate_session_dataframe(df, slug)
        return valid

    _STAGE_TO_SESSION_SLUG: Dict[str, Optional[str]] = {
        "pre_fp1": None,
        "after_fp1": "fp1",
        "after_fp2": "fp2",
        "after_fp3": "fp3",
        "after_sprint_qualifying": "sprint_qualifying",
        "after_sprint": "sprint",
        "after_sprint_race": "sprint",
        "after_qualifying": "qualifying",
        "before_race": "qualifying",
        "post_race": "race",
    }

    @staticmethod
    def _lookup_session_timestamp(selected_event: Any, session_slug: Optional[str]) -> Any:
        """Resolves the scheduled session timestamp from CalendarEvent.sessions."""
        if selected_event is None or not session_slug:
            return None
        sessions = getattr(selected_event, "sessions", None) or {}
        if not isinstance(sessions, dict):
            return None

        aliases = {
            "fp1": ("practice 1", "fp1", "practice"),
            "fp2": ("practice 2", "fp2"),
            "fp3": ("practice 3", "fp3"),
            "sprint_qualifying": ("sprint qualifying", "sprint shootout", "sprint quali", "sq"),
            "sprint": ("sprint", "sprint race", "sr"),
            "qualifying": ("qualifying", "quali", "q"),
            "race": ("race", "r"),
        }.get(session_slug, (session_slug,))

        for k, val in sessions.items():
            if str(k).lower().strip() in aliases and val is not None and str(val).strip() not in ("", "None", "nan", "NaT"):
                return val
        return None

    def _get_stage_availability_metadata(
        self,
        selected_event: Any,
        year: int,
        round_num: int,
        track_key: str,
        is_sprint: bool,
        is_online: bool,
    ) -> List[Dict[str, Any]]:
        """
        Enriches get_available_stages_for_event(year, is_sprint) with live local-cache,
        UTC schedule timing, and online/offline availability metadata.
        """
        from apexgrid.services.stage_availability import StageAvailabilityService

        svc = StageAvailabilityService(
            availability_checker=self._check_session_dataset_availability,
            timestamp_lookup=self._lookup_session_timestamp,
        )
        dtos = svc.get_stages(
            selected_event=selected_event,
            year=year,
            round_num=round_num,
            track_key=track_key,
            is_sprint=is_sprint,
            is_online=is_online,
            base_stages=get_available_stages_for_event(year, is_sprint=is_sprint),
        )
        badge_map = {
            "READY": "[bold green][READY][/bold green]",
            "YES": "[bold cyan][CACHED][/bold cyan]",
            "RECENT_DELAY": "[yellow][RECENT / INGEST LAG][/yellow]",
            "FUTURE": "[dim yellow][FUTURE][/dim yellow]",
        }
        enriched: List[Dict[str, Any]] = []
        for dto in dtos:
            if dto.status == "NO":
                badge = "[bold blue][ONLINE][/bold blue]" if is_online else "[bold red][OFFLINE - NO DATA][/bold red]"
            else:
                badge = badge_map.get(dto.status, "[dim][UNVERIFIED][/dim]")
            enriched.append({
                "num": dto.num,
                "key": dto.key,
                "desc": dto.desc,
                "status": dto.status,
                "session_slug": dto.session_slug,
                "badge": badge,
                "selectable": dto.selectable,
                "block_reason": dto.block_reason,
            })
        return enriched

    def _audit_prediction_readiness(
        self, track_key: str, year: int, round_num: int, stage: str, is_sprint: bool, weekend_only: bool = False
    ) -> Tuple[bool, List[tuple]]:
        """Inspects disk files and validates schemas to determine if the pipeline is ready to run."""
        from apexgrid.data.roster_resolver import RosterResolver
        expected_grid_size = RosterResolver.get_expected_grid_size(year, round_num)

        details = []
        is_ready = True

        # 1. Historical training rounds (1 .. round_num-1)
        train_rounds = list(range(1, round_num))
        completed_historical = 0
        invalid_historical = []
        future_historical = []
        for r in train_rounds:
            race_df, _ = self.loader.load_season_rounds(year, [r])
            if race_df is not None and not race_df.empty:
                validation_df = race_df.copy()
                if "ActualFinish" not in validation_df.columns:
                    finish_column = next(
                        (column for column in ("ClassifiedPosition", "Position") if column in validation_df.columns),
                        None,
                    )
                    if finish_column:
                        validation_df["ActualFinish"] = validation_df[finish_column]
                validation_grid_size = expected_grid_size
                valid, errors = self.validator.validate_training_dataset(
                    validation_df, validation_grid_size
                )
                if valid:
                    completed_historical += 1
                else:
                    invalid_historical.append((r, "; ".join(errors)))
            else:
                future_status = self._historical_round_is_future(year, r)
                if future_status is True:
                    future_historical.append(r)
                elif future_status is None:
                    invalid_historical.append((r, "calendar availability could not be verified"))
                else:
                    invalid_historical.append((r, "race-result dataset is missing or unusable"))

        if weekend_only:
            details.append(("OK", "Weekend-Only Mode: Historical season rounds bypassed. Predictions use active weekend session telemetry."))
        elif round_num <= 1 or len(train_rounds) == 0:
            details.append(("MISSING", f"Round 1 Season Opener: No prior {year} rounds exist to train predictive models. Minimum 1 completed round is required."))
            is_ready = False
        elif completed_historical == 0:
            details.append(("MISSING", f"No completed season rounds found in data/raw/season/{year}/ for Round {round_num}. Minimum 1 completed round is required."))
            is_ready = False
        else:
            if completed_historical >= 3:
                details.append(("OK", f"Historical Training Rounds: {completed_historical}/{len(train_rounds)} completed rounds available ({completed_historical*expected_grid_size} driver-race observations). Meets minimum threshold (3 rounds)."))
            else:
                details.append(("WARN", f"Limited historical training data: only {completed_historical}/{len(train_rounds)} completed round(s) available (minimum 3 recommended for walk-forward validation). Early season models run in EXPERIMENTAL mode."))

            if future_historical:
                details.append(("INFO", f"Intermediate Calendar Rounds not yet completed: {', '.join(map(str, future_historical))} (omitted from training)."))

            if invalid_historical:
                invalid_rounds = ", ".join(str(r) for r, _ in invalid_historical)
                if completed_historical >= 3:
                    details.append(("WARN", f"Some past calendar rounds missing/unusable: {invalid_rounds}. Training proceeds with {completed_historical} valid rounds."))
                else:
                    details.append(("MISSING", f"Historical Training Rounds unusable: {invalid_rounds}. Valid race-result datasets are required."))
                    is_ready = False

        # 2. Stage-specific weekend session readiness
        sessions = self.loader.load_weekend_sessions(track_key, year=year, stage=stage, round_num=round_num)

        if stage == "pre_fp1":
            details.append(("OK", "Weekend Stage 'pre_fp1': Zero weekend telemetry required (pure pre-event rolling form)."))
        elif stage == "after_fp1":
            fp1 = sessions.get("fp1")
            if fp1 is not None and not fp1.empty:
                details.append(("OK", f"FP1 Practice telemetry available ({len(fp1)} drivers recorded)."))
            else:
                details.append(("MISSING", f"FP1 Practice telemetry NOT found for {track_key.title()} {year}."))
                is_ready = False
        elif stage == "after_fp2":
            for s in ("fp1", "fp2"):
                sess_df = sessions.get(s)
                if sess_df is not None and not sess_df.empty:
                    details.append(("OK", f"{s.upper()} Practice telemetry available ({len(sess_df)} drivers recorded)."))
                else:
                    details.append(("MISSING", f"{s.upper()} Practice telemetry NOT found for {track_key.title()} {year}."))
                    is_ready = False
        elif stage == "after_fp3":
            for s in ("fp1", "fp2", "fp3"):
                sess_df = sessions.get(s)
                if sess_df is not None and not sess_df.empty:
                    details.append(("OK", f"{s.upper()} Practice telemetry available ({len(sess_df)} drivers recorded)."))
                else:
                    details.append(("MISSING", f"{s.upper()} Practice telemetry NOT found for {track_key.title()} {year}."))
                    is_ready = False
        elif stage == "after_sprint_qualifying":
            fp1 = sessions.get("fp1")
            if fp1 is not None and not fp1.empty:
                details.append(("OK", f"FP1 Practice telemetry available ({len(fp1)} drivers recorded)."))
            else:
                details.append(("MISSING", f"FP1 Practice telemetry NOT found for {track_key.title()} {year}."))
                is_ready = False
            sq = sessions.get("sprint_qualifying")
            if sq is None:
                sq = self.loader.load_target_sprint_qualifying(track_key, year, round_num=round_num)
            if sq is not None and not sq.empty:
                details.append(("OK", f"Sprint Qualifying session available ({len(sq)} drivers recorded)."))
            else:
                details.append(("MISSING", f"Sprint Qualifying NOT found for {track_key.title()} {year}."))
                is_ready = False
        elif stage == "after_sprint_race":
            for s in ("fp1", "sprint_qualifying", "sprint_race"):
                sess_df = sessions.get(s)
                if s == "sprint_race" and sess_df is None:
                    sess_df = self.loader.load_target_sprint_race(track_key, year, round_num=round_num)
                if sess_df is not None and not sess_df.empty:
                    details.append(("OK", f"{s.replace('_', ' ').title()} available ({len(sess_df)} drivers recorded)."))
                else:
                    details.append(("MISSING", f"{s.replace('_', ' ').title()} NOT found for {track_key.title()} {year}."))
                    is_ready = False
        elif stage in ["after_qualifying", "before_race", "post_race"]:
            fp1_df = sessions.get("fp1")
            if fp1_df is not None and not fp1_df.empty:
                details.append(("OK", f"Weekend practice telemetry available ({len(fp1_df)} drivers)."))
            else:
                details.append(("INFO", "Weekend practice telemetry absent (optional: pipeline uses historical team pace fallback)."))

        # 3. Target qualifying and starting grid verification (for after_qualifying, before_race, and post_race)
        if stage in ["after_qualifying", "before_race", "post_race"]:
            target_q = self.loader.load_target_qualifying(track_key, year, round_num=round_num)
            grid_df, grid_meta = self.loader.load_starting_grid(
                track_id=track_key,
                year=year,
                round_num=round_num,
                stage=stage,
                quali_df=target_q,
                expected_grid_size=expected_grid_size,
            )
            prov = grid_meta.get("provenance", "")

            if target_q is not None and not target_q.empty:
                if "Position" in target_q.columns and target_q["Position"].notna().sum() > 0:
                    details.append(("OK", f"Qualifying Results available ({len(target_q)} drivers recorded)."))

                    # Starting grid verification
                    if prov in ["official_manifest", "fia_official"]:
                        doc_ref = grid_meta.get("document_reference", "FIA Document")
                        details.append(("OK", f"Official FIA Starting Grid verified ({doc_ref})."))
                    elif prov == "f1_website":
                        details.append(("OK", "Official F1 Website Published Starting Grid verified."))
                    elif prov == "openf1_api":
                        doc_ref = grid_meta.get("document_reference", "OpenF1 API")
                        details.append(("INFO", f"OpenF1 Published Starting Grid available ({doc_ref})."))
                    elif prov in ["algorithmic_fallback", "algorithmic_provisional"]:
                        details.append(("INFO", "No official manifest found; Algorithmic Provisional Grid (FIA Art 42.3) available."))
                    elif prov in ["historical_race_results", "race_results_derived"]:
                        doc_ref = grid_meta.get("document_reference", "Historical Race Results Grid")
                        details.append(("OK", f"Historical Starting Grid verified ({len(grid_df)} drivers; {doc_ref})."))
                    else:
                        details.append(("WARN", "Starting grid unverified (provisional resolution only)."))
                else:
                    details.append(("INVALID", "Official Qualifying file exists but contains invalid/missing position data."))
                    is_ready = False
            elif grid_df is not None and not grid_df.empty and prov in [
                "historical_race_results", "race_results_derived", "f1_website", "official_manifest", "fia_official"
            ]:
                if prov == "f1_website":
                    details.append(("OK", "Official F1 Website Published Starting Grid verified."))
                elif prov in ["official_manifest", "fia_official"]:
                    doc_ref = grid_meta.get("document_reference", "FIA Document")
                    details.append(("OK", f"Official FIA Starting Grid verified ({doc_ref})."))
                else:
                    doc_ref = grid_meta.get("document_reference", "Historical Race Results Grid")
                    details.append(("OK", f"Historical Starting Grid verified ({len(grid_df)} drivers; {doc_ref})."))
                details.append(("INFO", f"Separate qualifying session was not recorded for season {year}; starting grid will be used directly."))
            else:
                if year < 2003:
                    details.append(("MISSING", f"Starting Grid NOT found for {track_key.title()} {year}."))
                else:
                    details.append(("MISSING", f"Official Qualifying Results NOT found for {track_key.title()} {year}."))
                is_ready = False

        # 4. Target race (strictly required for post_race)
        if stage == "post_race":
            target_r = self.loader.load_target_race(track_key, year)
            if target_r is not None and not target_r.empty:
                pos_col = "Position" if "Position" in target_r.columns else "ActualFinish"
                if pos_col in target_r.columns and target_r[pos_col].notna().sum() > 0:
                    details.append(("OK", f"Official Race Results available ({len(target_r)} drivers for post-race evaluation)."))
                else:
                    details.append(("INVALID", "Official Race file exists but contains invalid/missing position data."))
                    is_ready = False
            else:
                details.append(("MISSING", f"Official Race Results NOT found for {track_key.title()} {year}."))
                is_ready = False

        if not is_ready:
            classification = "BLOCKED"
            can_wf = False
        elif completed_historical < 3:
            classification = "EXPERIMENTAL"
            can_wf = False
            details.append((
                "EXPERIMENTAL",
                f"Readiness Status: EXPERIMENTAL — {completed_historical} completed prior round(s) ({completed_historical*expected_grid_size} observations). "
                "Minimum 3 completed rounds required for out-of-sample walk-forward cross-validation. "
                "Prediction will execute using in-sample training baseline without walk-forward verification."
            ))
        else:
            classification = "VALIDATED"
            can_wf = True
            details.append((
                "VALIDATED",
                f"Readiness Status: VALIDATED — {completed_historical} completed prior rounds ({completed_historical*expected_grid_size} observations). "
                "Chronological walk-forward cross-validation verified."
            ))

        return ReadinessAuditResult(
            is_ready=is_ready,
            details=details,
            classification=classification,
            completed_rounds=completed_historical,
            total_training_rounds=len(train_rounds),
            driver_observations=completed_historical * expected_grid_size,
            can_walk_forward=can_wf,
        )

    def _display_prediction_results(self, results: Dict[str, Any], top_n: int = 10) -> None:
        """Formats and displays prediction tables to terminal."""
        import pandas as pd

        from apexgrid.features.grid_features import format_grid_provenance_display

        df = results["predictions"]
        track_name = results["track_name"]
        year = results["year"]
        stage = results["stage"]

        if results.get("is_provisional_quali") and stage in ["after_qualifying", "post_race"]:
            print_warning("Actual qualifying results were not found. Provisional model used.")

        print_header(f"GRAND PRIX RACE TOP {min(top_n, len(df))} PREDICTION: {track_name.upper()} {year} [{stage.upper()}]")
        mae_val = results.get('selected_mae')
        mae_str = f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else str(mae_val)
        grid_meta = results.get("grid_meta", {})
        grid_source = format_grid_provenance_display(grid_meta)
        print(f" Model Selected  : {results.get('selected_model', 'N/A')}")
        print(f" Selection Method: {results.get('selection_method', 'N/A')} (MAE: {mae_str})")
        print(f" Starting Grid   : {Colors.BOLD}{grid_source}{Colors.RESET}\n")

        # Podium showcase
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
        win_series = pd.to_numeric(sub_df["WinProbability"], errors="coerce").dropna() if "WinProbability" in sub_df.columns else pd.Series(dtype=float)
        win_scale_max = max(40.0, float(win_series.max())) if not win_series.empty else 100.0
        for _, r in sub_df.iterrows():
            raw_pos = r.get("PredictedPosition")
            pos = int(raw_pos) if pd.notna(raw_pos) else str(r.get("StartingGridStatus", "-"))
            drv = r["Abbreviation"]
            team_value = r.get("TeamName")
            team = "" if pd.isna(team_value) else str(team_value)[:20]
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
            exp = f"{r['ExpectedFinish']:.2f}" if pd.notna(r.get("ExpectedFinish")) else "-"
            cls_val = r.get("ExpFinishClassified")
            cls_fin = f"{float(cls_val):.2f}" if pd.notna(cls_val) else "-"
            win_val = r['WinProbability']
            pod_val = r['Top3Probability']
            pts_val = r['PointsProbability']
            if pd.notna(win_val):
                win = (
                    render_probability_bar(
                        win_val,
                        scale_max=win_scale_max,
                        team_name=team_value if pd.notna(team_value) else None,
                        podium_pct=pod_val if pd.notna(pod_val) else None,
                    )
                    if (HAS_RICH and use_color)
                    else f"{float(win_val):.1f}%"
                )
            else:
                win = "N/A"
            pod = f"{float(pod_val):.1f}%" if pd.notna(pod_val) else "N/A"
            pts = f"{float(pts_val):.1f}%" if pd.notna(pts_val) else "N/A"
            p_low, p_high = r.get("P10"), r.get("P90")
            if pd.isna(p_low) or pd.isna(p_high):
                p_low, p_high = r.get("P5"), r.get("P95")
            rng = f"P{int(p_low)}-P{int(p_high)}" if (pd.notna(p_low) and pd.notna(p_high)) else "-"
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
                raw_stops = pd.to_numeric(r.get("OptimalStops"), errors="coerce")
                stops = str(int(raw_stops)) if pd.notna(raw_stops) else "-"
                raw_delta = pd.to_numeric(r.get("StrategyDeltaSec"), errors="coerce")
                delta_sec = f"{float(raw_delta):.1f}s" if pd.notna(raw_delta) else "-"
                strat_rows.append([r["Abbreviation"], rec_strat, stops, delta_sec])
            print_table(strat_headers, strat_rows, align_right=[False, False, True, True])

        if results.get("post_race_metrics"):
            m = results["post_race_metrics"]
            wf_mae = results.get("selected_mae")
            wf_suffix = f" (Walk-Forward MAE: {wf_mae:.4f})" if isinstance(wf_mae, (int, float)) and results.get("is_out_of_sample") else ""
            print_header("POST-RACE OUT-OF-SAMPLE EVALUATION SCORECARD")
            fmt_opt = lambda v: f"{float(v):.4f}" if pd.notna(v) else "N/A"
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
        import pandas as pd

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
            has_comp = comp_csv_path.is_file() or (isinstance(comp_df_mem, pd.DataFrame) and not comp_df_mem.empty)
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
            choice = prompt_choice("Select option", valid_choices, default="0")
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
                    q_df = pd.read_csv(quali_csv_path)
                    self._display_qualifying_results(
                        q_df,
                        track_name=results.get("track_name", track_key),
                        year=year,
                        stage=stage,
                        meta=results.get("qualifying_meta"),
                    )
                    prompt_str("Press [Enter] to return to options", allow_empty=True)
                elif action == "comp":
                    c_df = pd.read_csv(comp_csv_path) if comp_csv_path.is_file() else comp_df_mem
                    self._show_model_comparison(
                        c_df,
                        track_name=results.get("track_name", track_key),
                        year=year,
                        stage=stage,
                    )
                    prompt_str("Press [Enter] to return to options", allow_empty=True)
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
        import pandas as pd

        if comp_df is None or comp_df.empty:
            print_warning("Walk-forward model comparison data is unavailable.")
            return

        print_header(f"WALK-FORWARD MODEL COMPARISON: {str(track_name).upper()} {year} [{str(stage).upper()}]")

        def _fmt_num(val: Any) -> str:
            num = pd.to_numeric(val, errors="coerce")
            return f"{float(num):.4f}" if pd.notna(num) and np.isfinite(num) else "N/A"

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
        import pandas as pd

        df_pred = results.get("predictions")
        if df_pred is None or len(df_pred) == 0:
            print_warning("Prediction data is unavailable.")
            return

        actual_df = results.get("actual_race_df")
        if actual_df is None or (isinstance(actual_df, pd.DataFrame) and actual_df.empty):
            actual_df = self.loader.load_target_race(
                results["track_key"],
                results["year"],
                historical_tracks=self.tracks_cfg,
            )

        if actual_df is None or actual_df.empty:
            print_warning("Actual race results are not available for this Grand Prix yet.")
            return

        act_lookup: Dict[str, pd.Series] = {}
        for _, arow in actual_df.iterrows():
            abbr = str(arow.get("Abbreviation", "")).strip().upper()
            if abbr:
                act_lookup[abbr] = arow

        grid_df = results.get("starting_grid_df")
        if grid_df is None or (isinstance(grid_df, pd.DataFrame) and grid_df.empty):
            try:
                grid_df, _ = self.loader.load_starting_grid(
                    results["track_key"],
                    results["year"],
                    stage="after_qualifying",
                )
            except Exception:
                grid_df = None

        grid_lookup: Dict[str, pd.Series] = {}
        if grid_df is not None and not grid_df.empty:
            for _, grow in grid_df.iterrows():
                abbr = str(grow.get("Abbreviation", "")).strip().upper()
                if abbr:
                    grid_lookup[abbr] = grow

        pos_col = "Position" if "Position" in actual_df.columns else "ActualFinish"

        def _parse_pos(val: Any) -> Optional[int]:
            num = pd.to_numeric(val, errors="coerce")
            if pd.notna(num) and np.isfinite(num) and num > 0:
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
            team = str(r.get("TeamName", ""))[:20]
            pred_pos = _parse_pos(r.get("PredictedPosition"))
            pred_finish_str = f"P{pred_pos}" if pred_pos is not None else "-"

            arow = act_lookup.get(abbr)
            act_grid_num = None
            act_finish_num = None
            act_grid_str = "-"
            act_finish_str = "-"
            if arow is not None:
                raw_ag = arow.get("GridPosition")
                act_grid_num = _parse_pos(raw_ag)
                if act_grid_num is not None:
                    act_grid_str = f"P{act_grid_num}"
                elif pd.notna(raw_ag) and str(raw_ag).strip() in {"0", "0.0"}:
                    act_grid_str = "PIT"

                raw_af = arow.get(pos_col)
                act_finish_num = _parse_pos(raw_af)
                if act_finish_num is not None:
                    act_finish_str = f"P{act_finish_num}"
                elif pd.notna(raw_af) and str(raw_af).strip():
                    raw_af_s = str(raw_af).strip()
                    act_finish_str = "DNF" if raw_af_s.upper() in {"R", "RET", "DNF"} else raw_af_s
                elif pd.notna(arow.get("Status")) and str(arow.get("Status")).strip():
                    act_finish_str = "DNF"

            if act_grid_str == "-":
                grow = grid_lookup.get(abbr)
                if grow is not None:
                    raw_g_pit = grow.get("is_pit_lane_start", 0)
                    if pd.notna(raw_g_pit) and int(round(float(raw_g_pit))) == 1:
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

        prompt_str("Press [Enter] to return to options", allow_empty=True)

    def _view_markdown_file(self, path: Path) -> None:
        if not path.exists():
            print_warning(f"File not found: {path}")
            return
        content = path.read_text(encoding="utf-8", errors="replace")
        console = get_console()
        if HAS_RICH and console and _supports_color():
            from rich.markdown import Markdown
            from rich.panel import Panel
            console.print(Panel(Markdown(content), title=f"[bold #00B4D8]{path.name}[/]", border_style="#00B4D8"))
            prompt_str("\nPress [Enter] to continue", allow_empty=True)
        else:
            print_header(f"File Preview: {path.name}")
            paginate_text(content)

    # =========================================================================
    # OPTION 2: LOAD / COLLECT DATA
    # =========================================================================
    def _render_collect_data_menu(self) -> None:
        clear_screen()
        print_banner(season=get_active_season())
        print_header("Load & Collect Session Data")
        print("  1. Inspect existing dataset inventory")
        print("  2. Collect data for an ENTIRE season (Interactive: Full Weekend, Quali+Race, Practice)")
        print("  3. Collect data for specific season rounds (Interactive: Full Weekend, Quali+Race, Practice)")
        print("  4. Collect data for a specific circuit (Interactive: Full Weekend, Quali+Race, Practice)")
        print("  5. Collect historical circuit data (configured tracks & year ranges)")
        print("  6. Audit data integrity & validate schemas")
        print("  7. Browse session availability by year")
        print("  0. Back to Main Menu\n")

    def menu_collect_data(self) -> None:
        while True:
            self._render_collect_data_menu()
            c = prompt_choice(
                "Select option",
                ["1", "2", "3", "4", "5", "6", "7", "0"],
                default="1",
                on_resize=lambda _size: self._render_collect_data_menu(),
            )
            if c == "0":
                break
            elif c == "1":
                self._inspect_data_inventory()
            elif c == "2":
                self._run_full_season_collector()
            elif c == "3":
                self._run_season_collector()
            elif c == "4":
                self._run_track_collector()
            elif c == "5":
                self._run_historical_circuit_collector()
            elif c == "6":
                self._audit_data_integrity()
            elif c == "7":
                self._browse_session_availability_by_year()

    def _prompt_session_collection_mode(self) -> str:
        """Prompts user to select which sessions to collect."""
        print(f"\n{Colors.BOLD}Select Sessions to Collect:{Colors.RESET}")
        print("  1. Full Weekend (FP1, FP2, FP3, Qualifying, Race / Sprint)")
        print("  2. Race Prediction Sessions Only (Qualifying + Race / Sprint — faster)")
        print("  3. Practice Sessions Only (FP1, FP2, FP3)")
        c = prompt_choice("Select session mode", ["1", "2", "3"], default="1")
        if c == "1":
            return "full"
        elif c == "2":
            return "prediction_only"
        elif c == "3":
            return "practice_only"
        return "full"

    def _inspect_data_inventory(self) -> None:
        import pandas as pd

        clear_screen()
        print_header("Dataset Inventory")
        active_year = get_active_season()
        raw_season = self.loader.raw_data_dir / "season" / str(active_year)
        raw_tracks = self.loader.raw_data_dir / "tracks"

        print(f"{Colors.BOLD}Season {active_year} Files:{Colors.RESET}")
        if raw_season.exists():
            s_files = sorted(raw_season.glob("*.csv"))
            print(f"  Total CSV files: {len(s_files)}")
            for f in s_files[:15]:
                try:
                    df = pd.read_csv(f)
                    print(f"    - {f.name:<38} ({len(df)} rows, {len(df.columns)} cols)")
                except Exception:
                    print(f"    - {f.name}")
            if len(s_files) > 15:
                print(f"    ... and {len(s_files)-15} more files.")
        else:
            print("  (Season directory not yet created)")

        print(f"\n{Colors.BOLD}Track-Specific Directories:{Colors.RESET}")
        if raw_tracks.exists():
            t_dirs = [d for d in raw_tracks.iterdir() if d.is_dir()]
            for d in sorted(t_dirs):
                c_files = list(d.rglob("*.csv"))
                print(f"    - {d.name:<18} ({len(c_files)} CSV files)")
        print()
        prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_full_season_collector(self) -> None:
        print_header("Collect Entire Season (FastF1)")
        default = get_active_season()
        year = prompt_int("Enter Season Year", min_val=1950, max_val=default, default=default)
        if year is None:
            return
        session_mode = self._prompt_session_collection_mode()
        force = prompt_confirm("Force redownload of existing session files?", default=False)
        mode_label = "Full Weekend (Practice, Quali & Race)" if session_mode == "full" else (
            "Race Prediction (Quali & Race)" if session_mode == "prediction_only" else "Practice Sessions Only"
        )
        print_info(f"Initiating full season collection for {year} [{mode_label}]...")
        try:
            from apexgrid.data.collect_season import collect_season_data
            collect_season_data(year=year, rounds=None, force=force, session_mode=session_mode)
            print_success(f"Full season data collection for {year} completed.")
        except Exception as e:
            print_error(f"Full season collection failed: {e}")
        prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_track_collector(self) -> None:
        print_header("Collect Circuit Weekend Sessions (FastF1)")
        t_key = prompt_str("Enter circuit key (e.g. austin, sepang, baku)", default="austin")
        if t_key not in self.tracks_cfg:
            print_error(f"Track '{t_key}' not in configuration.")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        default = get_active_season()
        year = prompt_int("Enter Year", min_val=1950, max_val=default, default=default)
        if year is None:
            return
        session_mode = self._prompt_session_collection_mode()
        force = prompt_confirm("Force refresh cache?", default=False)
        mode_label = "Full Weekend (Practice, Quali & Race)" if session_mode == "full" else (
            "Race Prediction (Quali & Race)" if session_mode == "prediction_only" else "Practice Sessions Only"
        )

        print_info(f"Running collection for {t_key.title()} {year} [{mode_label}]...")
        try:
            from apexgrid.data.collect_season import collect_grand_prix
            collect_grand_prix(t_key, year=year, force=force, session_mode=session_mode)
            print_success(f"Track collection completed for {t_key.title()}.")
        except Exception as e:
            print_error(f"Collection failed: {e}")
        prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_season_collector(self) -> None:
        print_header("Collect Season Rounds (FastF1)")
        default = get_active_season()
        year = prompt_int("Enter Year", min_val=1950, max_val=default, default=default)
        if year is None:
            return
        rounds_str = prompt_str("Enter round numbers separated by space (or 'all' for entire season)", default="all")
        if rounds_str.strip().lower() in ("all", "*", ""):
            r_list = None
        else:
            try:
                r_list = [int(x) for x in rounds_str.split()]
            except ValueError:
                print_error("Invalid round numbers.")
                prompt_str("Press [Enter] to return", allow_empty=True)
                return

        session_mode = self._prompt_session_collection_mode()
        force = prompt_confirm("Force redownload?", default=False)
        target_desc = f"rounds {r_list}" if r_list else f"entire season {year}"
        mode_label = "Full Weekend (Practice, Quali & Race)" if session_mode == "full" else (
            "Race Prediction (Quali & Race)" if session_mode == "prediction_only" else "Practice Sessions Only"
        )
        print_info(f"Collecting {target_desc} for season {year} [{mode_label}]...")
        try:
            from apexgrid.data.collect_season import collect_season_data
            collect_season_data(year=year, rounds=r_list, force=force, session_mode=session_mode)
            print_success("Season data collection completed.")
        except Exception as e:
            print_error(f"Season collection failed: {e}")
        prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_historical_circuit_collector(self) -> None:
        from apexgrid.data.collect_track import collect_historical_track_data, format_year_range

        clear_screen()
        print_banner(season=get_active_season())
        print_header("HISTORICAL CIRCUIT DATA COLLECTION")

        # Read circuits dynamically from config
        circuits = []
        for k, info in self.tracks_cfg.items():
            d_name = info.get("display_name", k.title())
            hist_years = info.get("historical_years", [])
            hist_avail = info.get("historical_data_available", False)
            circuits.append((k, d_name, hist_years, hist_avail))

        # Sort alphabetically by display name for clear presentation
        circuits.sort(key=lambda x: x[1])

        print(f"{Colors.BOLD}Configured Circuits & Historical Coverage:{Colors.RESET}\n")
        circuit_map = {}
        for idx, (k, d_name, h_years, h_avail) in enumerate(circuits, start=1):
            year_range_str = format_year_range(h_years)
            if not h_avail and h_years:
                coverage_str = f"{year_range_str} (unavailable / disabled)"
            elif not h_years:
                coverage_str = "None configured"
            else:
                coverage_str = year_range_str
            print(f"  {idx:>2}. {d_name:<28} — configured years: {coverage_str}")
            circuit_map[str(idx)] = (k, d_name)

        print("\n  0. Return to menu\n")

        selection_str = prompt_str(
            "Select circuit numbers separated by space (e.g. '1 3 5', or 'all')",
            default="0"
        )
        if selection_str.strip() == "0":
            return

        # Parse selections
        selected_circuits = []
        if selection_str.strip().lower() == "all":
            selected_circuits = [(k, d_name) for (k, d_name, _, _) in circuits]
        else:
            tokens = selection_str.replace(",", " ").split()
            invalid_tokens = []
            seen = set()
            for t in tokens:
                if t in circuit_map:
                    k, d_name = circuit_map[t]
                    if k not in seen:
                        seen.add(k)
                        selected_circuits.append((k, d_name))
                elif t.lower() in self.tracks_cfg:
                    k = t.lower()
                    d_name = self.tracks_cfg[k].get("display_name", k.title())
                    if k not in seen:
                        seen.add(k)
                        selected_circuits.append((k, d_name))
                else:
                    invalid_tokens.append(t)

            if invalid_tokens:
                print_warning(f"Ignored unrecognized selection(s): {', '.join(invalid_tokens)}")

        if not selected_circuits:
            print_error("No valid circuits selected.")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"\n{Colors.BOLD}Selected Circuits ({len(selected_circuits)}):{Colors.RESET}")
        for k, d_name in selected_circuits:
            print(f"  - {d_name} ({k})")

        force = prompt_confirm("\nForce re-download existing files?", default=False)
        print_info(f"\nStarting historical collection for {len(selected_circuits)} circuit(s)...")

        all_results = []
        for k, d_name in selected_circuits:
            print(f"\n{format_menu_divider(f'Processing {d_name} ({k})', 'bold #00B4D8')}")
            try:
                res = collect_historical_track_data(
                    track_id=k,
                    force=force,
                    tracks_config=self.tracks_cfg
                )
                all_results.append(res)
            except Exception as e:
                print_error(f"Failed processing {d_name}: {e}")
                all_results.append({
                    "track": k,
                    "circuit_name": d_name,
                    "successes": [],
                    "skips": [],
                    "failures": [str(e)],
                })

        # Summary report
        print("\n" + "=" * 76)
        print(Colors.BOLD + Colors.CYAN + " HISTORICAL DATA COLLECTION SUMMARY REPORT" + Colors.RESET)
        print("=" * 76)

        total_succ = 0
        total_skip = 0
        total_fail = 0

        for r in all_results:
            c_name = r["circuit_name"]
            c_key = r["track"]
            s_list = r["successes"]
            k_list = r["skips"]
            f_list = r["failures"]
            total_succ += len(s_list)
            total_skip += len(k_list)
            total_fail += len(f_list)

            status_color = Colors.GREEN if not f_list else Colors.YELLOW
            print(f"\n{status_color}{Colors.BOLD}Circuit: {c_name} ({c_key}){Colors.RESET}")
            if s_list:
                print(f"  {Colors.GREEN}Successes ({len(s_list)}):{Colors.RESET}")
                for s in s_list:
                    print(f"    + {s}")
            if k_list:
                print(f"  {Colors.DIM}Skips ({len(k_list)}):{Colors.RESET}")
                for sk in k_list:
                    print(f"    - {sk}")
            if f_list:
                print(f"  {Colors.RED}Failures ({len(f_list)}):{Colors.RESET}")
                for fl in f_list:
                    print(f"    ! {fl}")

        print("\n" + "=" * 76)
        print(
            f"Overall: {total_succ} sessions saved, {total_skip} skipped, {total_fail} failed "
            f"across {len(all_results)} circuit(s)."
        )
        print("=" * 76 + "\n")
        prompt_str("Press [Enter] to continue", allow_empty=True)

    def _audit_data_integrity(self) -> None:
        from apexgrid.data.calendar_service import CalendarUnavailableError
        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        print_header("Dataset Integrity & Anti-Leakage Audit")
        active_year = get_active_season()
        def_k, def_r = self._get_default_circuit_for_season(active_year)
        def_k = def_k or ""
        t_key = prompt_str("Enter circuit key to audit against", default=def_k)
        try:
            event = self.calendar_service.get_event_by_circuit(active_year, t_key)
        except CalendarUnavailableError as exc:
            print_error(f"Unable to resolve the {active_year} calendar: {exc}")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if event is None:
            print_error(f"Circuit '{t_key}' is not in the {active_year} season schedule.")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return
        t_key = event.circuit_key or resolve_circuit_key(t_key) or t_key.lower().strip()
        track_info = self.tracks_cfg.get(t_key, {})
        pipeline = self._get_pipeline()
        r_num = event.round_number
        if r_num <= 1:
            print_warning(f"Data integrity audit requires at least 1 prior completed round (target is Round {r_num}).")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return
        train_rounds = list(range(1, r_num))

        races_df, qualis_df = pipeline.data_loader.load_season_rounds(active_year, train_rounds)
        sessions_by_round = pipeline.data_loader.load_all_practice_sessions(active_year, train_rounds)
        weekend_sessions = pipeline.data_loader.load_weekend_sessions(
            t_key, active_year, stage="after_qualifying", round_num=r_num
        )
        target_q = pipeline.data_loader.load_target_qualifying(t_key, active_year, round_num=r_num)

        if target_q is None:
            print_warning(f"Qualifying data for {t_key.title()} not found. Generating provisional...")
            meta = pipeline.predict_qualifying(t_key, active_year, stage="after_fp3", round_num=r_num)
            target_q = meta["predictions"][["Abbreviation", "TeamName", "PredictedPosition"]].copy()
            target_q.rename(columns={"PredictedPosition": "Position"}, inplace=True)

        train_feats = pipeline.feature_engineer.build_training_dataset(
            races_df=races_df,
            qualis_df=qualis_df,
            practice_sessions_by_round=sessions_by_round,
            train_rounds=train_rounds
        )
        target_feats = pipeline.feature_engineer.build_target_dataset(
            target_round=r_num,
            track_name=event.event_name or track_info.get("display_name", t_key.title()),
            quali_df=target_q,
            practice_sessions=weekend_sessions,
            season_races_df=races_df,
            season_qualis_df=qualis_df,
            penalties={},
            track_key=t_key,
        )

        audit = pipeline.data_validator.audit_leakage(train_feats, target_feats, target_round=r_num)
        print("\nAudit Results:")
        print(f"  Clean of Leakage: {audit['is_clean']}")
        print(f"  Training Samples: {audit['training_samples']}")
        print(f"  Target Drivers  : {audit['target_drivers']}")
        if audit["violations"]:
            for v in audit["violations"]:
                print_error(v)
        else:
            print_success("Zero future-race or post-race leakage detected.")
        prompt_str("\nPress [Enter] to continue", allow_empty=True)

    def _browse_session_availability_by_year(self) -> None:
        """
        Dataset Availability Explorer (Option 7):
        Step 1: Enter Year (1950-Present).
        Step 2: Display Circuit List with championship round numbers.
        Step 3: Display Session Availability for selected circuit in chronological order.
        """
        while True:
            active_year = get_active_season()
            clear_screen()
            print_banner(season=active_year)
            print_header("Dataset Availability Explorer")
            print(f"Enter Year (1950-{active_year}):\n")
            print("  (Enter 0 or press [Enter] to return to menu)\n")

            year_raw = prompt_str(f"Enter Year (1950-{active_year})", default=None, allow_empty=True)
            if not year_raw or year_raw.strip() == "0" or year_raw.strip().lower() in ("back", "exit", "b", "q"):
                break

            try:
                year = int(year_raw.strip())
            except ValueError:
                print_warning(f"Invalid year '{year_raw}'. Please enter a 4-digit championship year between 1950 and {active_year}.")
                prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            if year < 1950 or year > active_year:
                print_warning(f"Year {year} is out of championship calendar range (1950-{active_year}).")
                prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            events = self._get_calendar_events_for_year(year)
            if not events:
                print_warning(f"No championship rounds found or calendar unavailable for season {year}.")
                prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            nav = self._display_circuit_list_and_select(year, events)
            if nav == "main_menu":
                break

    def _display_circuit_list_and_select(self, year: int, events: List[Any]) -> str:
        """
        Step 2: Displays the circuit list for the selected year and prompts for round selection.
        Preserves official round numbering and circuit/event names.
        Returns 'main_menu' to return to collection menu, or 'back' to return to Step 1.
        """
        events_by_round = {ev.round_number: ev for ev in events}
        sorted_rounds = sorted(events_by_round.keys())

        while True:
            clear_screen()
            print_banner(season=year)
            print_header(f"{year} Circuit List")

            rows = []
            for r in sorted_rounds:
                ev = events_by_round[r]
                name = ev.event_name or ev.circuit_name or f"Round {r}"
                rows.append([f"{r}.", name])

            print_table([" #", "Circuit"], rows)
            print("0. Back\n")

            round_input = prompt_str("Enter Round Number to inspect", default=None, allow_empty=True)
            if not round_input or round_input.strip() == "0" or round_input.strip().lower() in ("back", "b"):
                return "back"

            try:
                selected_round = int(round_input.strip())
            except ValueError:
                print_warning(f"Invalid input '{round_input}'. Please enter a valid round number from the list above.")
                prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            if selected_round not in events_by_round:
                print_warning(f"Round {selected_round} is not on the {year} championship calendar.")
                prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            ev = events_by_round[selected_round]
            nav = self._display_round_session_availability(ev, year)
            if nav == "main_menu":
                return "main_menu"
            # "back" and "another_circuit" both return to the circuit list for this year.

    def _display_round_session_availability(self, ev: Any, year: int) -> str:
        """
        Step 3: Displays session availability for the selected event in chronological order.
        Displays summary counts: Available, Missing, Future.
        Returns 'back' to the circuit list, 'another_circuit' to select another event,
        or 'main_menu' to return to the menu.
        """
        import pandas as pd

        clear_screen()
        print_banner(season=year)
        ev_title = (ev.event_name or ev.circuit_name or f"Round {ev.round_number}").upper()
        print_header(f"{ev_title} – {year}")

        # Resolve chronological sessions
        if hasattr(ev, "sessions") and ev.sessions:
            session_items = list(ev.sessions.items())
        else:
            is_sprint = getattr(ev, "is_sprint", False)
            if is_sprint:
                session_items = [
                    ("Practice 1", getattr(ev, "event_date", None)),
                    ("Sprint Qualifying", getattr(ev, "event_date", None)),
                    ("Sprint", getattr(ev, "event_date", None)),
                    ("Qualifying", getattr(ev, "event_date", None)),
                    ("Race", getattr(ev, "event_date", None)),
                ]
            else:
                session_items = [
                    ("Practice 1", getattr(ev, "event_date", None)),
                    ("Practice 2", getattr(ev, "event_date", None)),
                    ("Practice 3", getattr(ev, "event_date", None)),
                    ("Qualifying", getattr(ev, "event_date", None)),
                    ("Race", getattr(ev, "event_date", None)),
                ]
        canonical_order = {
            "practice 1": 0, "fp1": 0,
            "practice 2": 1, "fp2": 1,
            "practice 3": 2, "fp3": 2,
            "sprint qualifying": 1, "sprint shootout": 1, "sq": 1,
            "sprint": 2, "sprint race": 2, "sr": 2,
            "qualifying": 3, "q": 3, "quali": 3,
            "race": 4, "r": 4,
        }

        def session_sort_key(item: Tuple[str, Any]) -> Tuple[int, datetime, int, str]:
            name, raw_date = item
            order_idx = canonical_order.get(name.lower().strip(), 99)
            if raw_date is not None and str(raw_date).strip() not in ("", "None", "nan", "NaT"):
                try:
                    timestamp = pd.to_datetime(raw_date)
                    if pd.notna(timestamp):
                        if timestamp.tzinfo is None:
                            timestamp = timestamp.tz_localize(timezone.utc)
                        else:
                            timestamp = timestamp.tz_convert(timezone.utc)
                        return (0, timestamp.to_pydatetime(), order_idx, name.lower())
                except (TypeError, ValueError):
                    pass
            return (1, datetime.max.replace(tzinfo=timezone.utc), order_idx, name.lower())

        session_items.sort(key=session_sort_key)
        avail_count = 0
        missing_count = 0
        future_count = 0
        unknown_count = 0
        table_rows = []

        for s_name, s_date in session_items:
            status = self._check_session_dataset_availability(
                year=year,
                round_num=ev.round_number,
                circuit_key=getattr(ev, "circuit_key", None),
                event_name=getattr(ev, "event_name", ""),
                circuit_name=getattr(ev, "circuit_name", ""),
                session_name=s_name,
                session_date_raw=s_date,
                event_date_raw=getattr(ev, "event_date", None),
            )
            if status == "YES":
                avail_count += 1
            elif status == "FUTURE":
                future_count += 1
            elif status == "UNKNOWN":
                unknown_count += 1
            else:
                missing_count += 1

            table_rows.append([s_name, status])

        total_sessions = len(table_rows)
        print_table(["Session", "Dataset Available"], table_rows)

        print(f"Available: {avail_count} / {total_sessions}")
        print(f"Missing:   {missing_count} / {total_sessions}")
        print(f"Future:    {future_count} / {total_sessions}\n")
        if unknown_count:
            print(f"Unknown:   {unknown_count} / {total_sessions}\n")

        print("  1. Select Another Circuit")
        print("  0. Back to Circuit List\n")

        choice = prompt_choice("Select option", ["1", "0"], default="1")
        if choice == "0":
            return "back"
        return "another_circuit"

    def _check_session_dataset_availability(
        self,
        year: int,
        round_num: int,
        circuit_key: Optional[str],
        event_name: str,
        circuit_name: str,
        session_name: str,
        session_date_raw: Any,
        event_date_raw: Any,
    ) -> str:
        """
        Determines availability status ('YES', 'NO', 'FUTURE') for a session.
        - YES: An exported ApexGrid dataset file exists on disk and is a valid non-empty CSV.
        - FUTURE: Session is scheduled for a future date/time relative to now, and no valid dataset exists.
        - NO: Session is in the past, but dataset is missing, 0 bytes, or empty/corrupt.
        FastF1 cache presence alone NEVER produces YES.
        """
        import pandas as pd

        from apexgrid.data.calendar_service import CalendarUnavailableError
        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        s_clean = session_name.lower().strip()
        if s_clean in ("practice 1", "fp1", "practice"):
            slug = "fp1"
            slug_aliases = ["fp1", "practice_1", "practice 1"]
        elif s_clean in ("practice 2", "fp2"):
            slug = "fp2"
            slug_aliases = ["fp2", "practice_2", "practice 2"]
        elif s_clean in ("practice 3", "fp3"):
            slug = "fp3"
            slug_aliases = ["fp3", "practice_3", "practice 3"]
        elif s_clean in ("sprint qualifying", "sprint shootout", "sq", "sprint quali"):
            slug = "sprint_qualifying"
            slug_aliases = ["sprint_qualifying", "sprint_shootout", "sprint_quali", "sq"]
        elif s_clean in ("sprint", "sprint race", "sr"):
            slug = "sprint_race"
            slug_aliases = ["sprint_race", "sprint", "sr"]
        elif s_clean in ("qualifying", "q", "quali"):
            slug = "qualifying"
            slug_aliases = ["qualifying", "quali", "q"]
        elif s_clean in ("race", "r"):
            slug = "race"
            slug_aliases = ["race", "r"]
        else:
            slug = re.sub(r"[^a-z0-9]+", "_", s_clean).strip("_")
            slug_aliases = [slug]

        candidate_paths: List[Path] = []

        # 1. Season directory candidate files
        for base_dir in [
            self.loader.raw_data_dir / "season" / str(year),
            self.loader.processed_data_dir / "season" / str(year),
        ]:
            for alias in slug_aliases:
                candidate_paths.append(base_dir / f"{year}_round_{round_num}_{alias}.csv")
                candidate_paths.append(base_dir / f"{year}_r{round_num}_{alias}.csv")
                candidate_paths.append(base_dir / f"round_{round_num}_{alias}.csv")

        # 2. Track directory candidate files
        c_keys = []
        if circuit_key:
            c_keys.append(circuit_key)
        resolved_ev = resolve_circuit_key(event_name) if event_name else None
        if resolved_ev and resolved_ev not in c_keys:
            c_keys.append(resolved_ev)
        resolved_circ = resolve_circuit_key(circuit_name) if circuit_name else None
        if resolved_circ and resolved_circ not in c_keys:
            c_keys.append(resolved_circ)

        try:
            scheduled_event = self.calendar_service.get_event_by_round(year, round_num)
        except CalendarUnavailableError as exc:
            logger.warning("Calendar unavailable while resolving Round %s in %s: %s", round_num, year, exc)
            scheduled_event = None
        if scheduled_event and scheduled_event.circuit_key and scheduled_event.circuit_key not in c_keys:
            c_keys.append(scheduled_event.circuit_key)

        for c_k in c_keys:
            for base_dir in [
                self.loader.raw_data_dir / "tracks" / c_k / str(year),
                self.loader.raw_data_dir / "tracks" / c_k,
                self.loader.processed_data_dir / "tracks" / c_k / str(year),
                self.loader.processed_data_dir / "tracks" / c_k,
            ]:
                for alias in slug_aliases:
                    candidate_paths.append(base_dir / f"{alias}.csv")
                    candidate_paths.append(base_dir / f"{year}_{alias}.csv")
                    candidate_paths.append(base_dir / f"{year}_{c_k}_{alias}.csv")
                    candidate_paths.append(base_dir / f"{c_k}_{alias}.csv")
                    candidate_paths.append(base_dir / f"{year}_round_{round_num}_{alias}.csv")

        # Check candidate files
        from apexgrid.data.session_validation import validate_session_csv
        for p in candidate_paths:
            if p.exists() and p.is_file():
                valid, _ = validate_session_csv(p, slug)
                if valid:
                    return "YES"

        # No valid dataset on disk -> determine if session is scheduled in the future
        now_utc = datetime.now(timezone.utc)
        parsed_dt = None
        date_to_eval = session_date_raw if session_date_raw is not None else event_date_raw

        if date_to_eval is not None and str(date_to_eval).strip() not in ("", "None", "nan", "NaT"):
            try:
                ts = pd.to_datetime(date_to_eval)
                if pd.notna(ts):
                    if ts.tzinfo is not None:
                        parsed_dt = ts.tz_convert(timezone.utc)
                    else:
                        parsed_dt = ts.tz_localize(timezone.utc)
            except Exception:
                parsed_dt = None

        if parsed_dt is None:
            return "UNKNOWN"

        if parsed_dt > now_utc:
            return "FUTURE"

        return "NO"

    def _get_calendar_events_for_year(self, year: int) -> List[Any]:
        """
        Retrieves normalized CalendarEvent objects for the given year.
        Uses CalendarService; it never synthesizes a season schedule from venue profiles.
        """
        from apexgrid.data.calendar_service import CalendarUnavailableError

        try:
            return self.calendar_service.get_season_schedule(year)
        except CalendarUnavailableError as exc:
            print_warning(
                f"Calendar for {year} is unavailable offline and no cached schedule exists. "
                f"Connect to the schedule provider and retry. Details: {exc}"
            )
            return []

    def _view_calendar_missing_sessions(self) -> None:
        """Backward-compatibility alias for _browse_session_availability_by_year."""
        self._browse_session_availability_by_year()

    def _run_data_collection_wizard(
        self,
        track_key: str,
        year: int,
        round_num: int,
        stage: Optional[str] = None,
        is_sprint: Optional[bool] = None,
    ) -> None:
        print_info(f"Attempting automated data collection for {track_key.title()} (Round {round_num})...")
        try:
            from apexgrid.data.collect_season import collect_grand_prix, collect_season_data
            if round_num > 1:
                season_dir = self.loader.raw_data_dir / "season" / str(year)
                has_prior = any((season_dir / f"{year}_round_{r}_race.csv").exists() for r in range(1, round_num))
                if not has_prior:
                    prior_round = round_num - 1
                    print_info(f"No prior completed rounds found for {year}. Also collecting Round {prior_round} for baseline training...")
                    collect_season_data(year=year, rounds=[prior_round])

            collect_grand_prix(track_id=track_key, year=year, stage=stage)
            print_success("Automated collection routine finished.")
        except Exception as e:
            print_error(f"Automated collection encountered an error: {e}")

    # =========================================================================
    # OPTION 4: VIEW PREVIOUS PREDICTIONS & REPORTS
    # =========================================================================
    def menu_view_outputs(self) -> None:
        while True:
            clear_screen()
            print_banner(season=get_active_season())
            print_header("Inspect Saved Predictions & Reports")
            out_root = self.data_manager.outputs_dir
            if not out_root.exists():
                print_warning("No outputs/ directory detected.")
                prompt_str("Press [Enter] to return", allow_empty=True)
                return

            track_dirs = sorted([d.name for d in out_root.iterdir() if d.is_dir()])
            if not track_dirs:
                print_info("No track-specific output folders found in outputs/.")
                prompt_str("Press [Enter] to return", allow_empty=True)
                return

            def _render_outputs_menu(
                track_dirs: List[str] = track_dirs,
                out_root: Path = out_root,
            ) -> None:
                clear_screen()
                print_banner(season=get_active_season())
                print_header("Inspect Saved Predictions & Reports")
                for i, td in enumerate(track_dirs, start=1):
                    cnt = len(list((out_root / td).glob("*.*")))
                    print(f"  {i}. {td.upper():<16} ({cnt} generated artifacts)")
                print("\n  0. Back to Main Menu\n")

            _render_outputs_menu()

            c = prompt_choice(
                "Select circuit folder",
                [str(i) for i in range(1, len(track_dirs) + 1)] + ["0"],
                default="1",
                on_resize=lambda _sz: _render_outputs_menu(),
            )
            if c == "0":
                break

            selected_track = track_dirs[int(c) - 1]
            self._browse_track_outputs(out_root / selected_track)

    def _browse_track_outputs(self, track_dir: Path) -> None:
        while True:
            clear_screen()
            print_header(f"Artifacts: {track_dir.name.upper()}", str(track_dir))
            files = sorted(track_dir.glob("*.*"), key=lambda p: (-p.stat().st_mtime, p.name))
            if not files:
                print("  (Empty directory)\n")
                prompt_str("Press [Enter] to return", allow_empty=True)
                return

            def _render_track_files(files: List[Path] = files) -> None:
                clear_screen()
                print_header(f"Artifacts: {track_dir.name.upper()}", str(track_dir))
                for i, f in enumerate(files, start=1):
                    sz = f"{f.stat().st_size / 1024:.1f} KB"
                    print(f"  {i:>2}. {f.name:<45} [{sz}]")
                print("\n   0. Back\n")

            _render_track_files()

            c = prompt_choice(
                "Select file to view",
                [str(i) for i in range(1, len(files) + 1)] + ["0"],
                default="1",
                on_resize=lambda _sz: _render_track_files(),
            )
            if c == "0":
                break

            target_file = files[int(c) - 1]
            if target_file.suffix == ".csv":
                self._view_csv_file(target_file)
            elif target_file.suffix == ".md":
                self._view_markdown_file(target_file)
            else:
                print_info(f"File: {target_file}")
                prompt_str("Press [Enter] to return", allow_empty=True)

    def _view_csv_file(self, path: Path) -> None:
        import pandas as pd

        try:
            df = pd.read_csv(path)
            print_header(f"Table Preview: {path.name}", f"{len(df)} rows, {len(df.columns)} columns")
            # Show top columns for readability
            cols = [c for c in ["PredictedPosition", "Position", "Abbreviation", "TeamName", "ActualStartingGrid", "ExpectedFinish", "WinProbability", "Top3Probability", "PointsProbability", "ActualFinish"] if c in df.columns]
            if not cols:
                cols = list(df.columns[:7])
            sub = df[cols]
            rows = sub.values.tolist()
            print_table(cols, rows)
        except Exception as e:
            print_error(f"Could not load CSV: {e}")
        prompt_str("Press [Enter] to return", allow_empty=True)

    # =========================================================================
    # OPTION 3: EVALUATE A PREDICTION
    # =========================================================================
    def menu_evaluate_prediction(self) -> None:
        clear_screen()
        print_banner(season=get_active_season())
        print_header("Out-of-Sample Race Prediction Evaluation")
        print("Select a previously generated prediction CSV to evaluate against official race results.\n")

        out_root = self.root_dir / "outputs"
        pred_files = sorted(out_root.rglob("*_predictions.csv"))
        if not pred_files:
            print_warning("No saved prediction CSV files found in outputs/.")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        for idx, pf in enumerate(pred_files, start=1):
            rel = pf.relative_to(out_root)
            print(f"  {idx:>2}. {str(rel)}")
        print("\n   0. Cancel / Back\n")

        c = prompt_choice("Select prediction file to evaluate", [str(i) for i in range(1, len(pred_files) + 1)] + ["0"], default="1")
        if c == "0":
            return

        target_csv = pred_files[int(c) - 1]
        self._evaluate_saved_prediction_file(target_csv)

    def _evaluate_saved_prediction_file(self, pred_csv_path: Path) -> None:
        import pandas as pd

        from apexgrid.data.calendar_service import CalendarUnavailableError

        print_info(f"Loading forecast from {pred_csv_path.name}...")
        try:
            pred_df = pd.read_csv(pred_csv_path)
        except Exception as e:
            print_error(f"Failed to read CSV: {e}")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        track_folder = pred_csv_path.parent.name
        if track_folder not in self.tracks_cfg:
            prefix = pred_csv_path.stem.split("_")[0].lower()
            if prefix in self.tracks_cfg:
                track_folder = prefix

        from apexgrid.utils.season_utils import get_active_season
        year_match = re.search(r"(?:^|_)(19\d{2}|20\d{2})(?:_|$)", pred_csv_path.stem)
        year = int(year_match.group(1)) if year_match else get_active_season()

        # Locate actual results via DataLoader
        actual_df = self.loader.load_target_race(track_folder, year=year)
        if actual_df is None or actual_df.empty:
            print_warning(f"Official race results not found for {track_folder.title()} {year}.")
            if prompt_confirm("Attempt to collect official race results via FastF1?", default=True):
                try:
                    event = self.calendar_service.get_event_by_circuit(year, track_folder)
                except CalendarUnavailableError as exc:
                    print_error(f"Calendar unavailable for {year}; cannot resolve the event: {exc}")
                    event = None
                if event is not None:
                    from apexgrid.data.collect_season import collect_season_data
                    collect_season_data(year=year, rounds=[event.round_number])
                    actual_df = self.loader.load_target_race(track_folder, year=year)
                else:
                    print_error(f"Could not resolve {track_folder} to a round in the {year} calendar.")

        if actual_df is None or actual_df.empty:
            print_error(f"Cannot evaluate: official race results unavailable for {track_folder.title()}.")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        # Check driver validity and handle duplicate or missing drivers
        pred_duplicates = pred_df[pred_df["Abbreviation"].duplicated()]
        if not pred_duplicates.empty:
            dups = list(pred_duplicates["Abbreviation"].unique())
            print_warning(f"Detected duplicate drivers in forecast CSV: {dups}. Deduplicating to keep first entry.")
            pred_df = pred_df.drop_duplicates(subset=["Abbreviation"], keep="first").reset_index(drop=True)

        actual_duplicates = actual_df[actual_df["Abbreviation"].duplicated()]
        if not actual_duplicates.empty:
            dups = list(actual_duplicates["Abbreviation"].unique())
            print_warning(f"Detected duplicate drivers in actual race results: {dups}. Deduplicating to keep first entry.")
            actual_df = actual_df.drop_duplicates(subset=["Abbreviation"], keep="first").reset_index(drop=True)

        pred_drivers = set(pred_df["Abbreviation"])
        act_drivers = set(actual_df["Abbreviation"])
        missing_in_act = pred_drivers - act_drivers
        missing_in_pred = act_drivers - pred_drivers
        if missing_in_act:
            print_warning(f"Drivers present in forecast but missing from actual race: {sorted(missing_in_act)}")
        if missing_in_pred:
            print_warning(f"Drivers present in actual race but missing from forecast: {sorted(missing_in_pred)}")

        from apexgrid.pipeline.post_race_evaluator import PostRaceEvaluator

        metrics = PostRaceEvaluator().evaluate(pred_df, actual_df)

        print("\n" + "=" * 76)
        print(Colors.BOLD + Colors.CYAN + f" OUT-OF-SAMPLE EVALUATION: {track_folder.upper()} {year}" + Colors.RESET)
        print(f" Source Forecast : {pred_csv_path.name}")
        print(f" Actual Results  : {len(actual_df)} drivers verified (Evaluated: {metrics['evaluated_drivers']} matched)")
        print("=" * 76)
        fmt_opt = lambda v: f"{float(v):.4f}" if pd.notna(v) else "N/A"
        print(f"  Mean Absolute Error (Expected Finish) : {Colors.BOLD}{fmt_opt(metrics.get('mae_expected'))}{Colors.RESET} (Walk-Forward Benchmark: 3.5343)")
        print(f"  Mean Absolute Error (Predicted Pos)   : {fmt_opt(metrics.get('mae_predicted'))}")
        print(f"  Spearman Rank Correlation             : {Colors.BOLD}{fmt_opt(metrics.get('spearman_rank_corr'))}{Colors.RESET}")
        print(f"  Top 10 Points Scorers Overlap         : {metrics['top10_overlap']} / 10 ({metrics['top10_overlap']*10:.1f}%)")
        print(f"  Top 3 Exact Podium Overlap            : {metrics['top3_overlap']} / 3 ({metrics['top3_overlap']/3*100:.1f}%)")
        print(f"  Multi-Driver Podium Brier Score       : {fmt_opt(metrics.get('podium_brier_score'))}")
        print("=" * 76)

        # Merge comparison
        pos_col = "Position" if "Position" in actual_df.columns else "ActualFinish"
        actual_df["ActualFinish"] = pd.to_numeric(actual_df[pos_col], errors="coerce")
        merged = pd.merge(pred_df, actual_df[["Abbreviation", "ActualFinish"]], on="Abbreviation").sort_values("ActualFinish")

        headers = ["ActualPos", "Driver", "Grid", "PredictedPos", "ExpFinish", "Delta"]
        rows = []
        for _, r in merged.iterrows():
            raw_act = r.get("ActualFinish")
            act = int(raw_act) if pd.notna(raw_act) else None
            act_disp = str(act) if act is not None else "DNF"
            drv = r["Abbreviation"]
            grid_raw = r.get("ActualStartingGrid")
            raw_pit = r.get("is_pit_lane_start", 0)
            is_pit = pd.notna(raw_pit) and int(round(float(raw_pit))) == 1
            if is_pit:
                grid = "PL"
            elif pd.notna(grid_raw):
                grid = str(int(round(float(grid_raw))))
            else:
                grid = "-"
            raw_pred = r.get("PredictedPosition")
            pred = int(raw_pred) if pd.notna(raw_pred) else None
            pred_disp = str(pred) if pred is not None else "-"
            exp = f"{r['ExpectedFinish']:.2f}" if pd.notna(r.get("ExpectedFinish")) else "-"
            if act is not None and pred is not None:
                delta = pred - act
                delta_str = f"+{delta}" if delta > 0 else f"{delta}"
            else:
                delta_str = "N/A"
            rows.append([act_disp, drv, grid, pred_disp, exp, delta_str])

        print_table(headers, rows, align_right=[True, False, True, True, True, True])
        prompt_str("Press [Enter] to continue", allow_empty=True)

    # =========================================================================
    # OPTION 6: SYSTEM HEALTH & DIAGNOSTICS
    # =========================================================================
    def menu_system_health(self) -> None:
        clear_screen()
        print_banner(season=get_active_season())
        print_header("System Health & Data Readiness")

        # 1. Environment
        print(f"{Colors.BOLD}Environment & Core Dependencies:{Colors.RESET}")
        print_success(f"Python Runtime: {sys.version.split()[0]} ({sys.platform})")
        for pkg in ["pandas", "numpy", "scipy", "sklearn", "xgboost", "fastf1", "pytest"]:
            try:
                mod = __import__(pkg)
                ver = getattr(mod, "__version__", "installed")
                print_success(f"Library {pkg:<12}: {ver}")
            except ImportError:
                print_error(f"Library {pkg:<12}: NOT INSTALLED")

        # 2. Configuration
        print(f"\n{Colors.BOLD}Configuration Files:{Colors.RESET}")
        for c_file in ["tracks.json", "model_config.json", "settings.json"]:
            p = resolve_config_file(c_file, self.root_dir)
            if p.exists():
                print_success(f"Config '{c_file}' present ({p.stat().st_size} bytes).")
            else:
                print_error(f"Config '{c_file}' missing.")

        # 3. Pipelines
        print(f"\n{Colors.BOLD}Pipeline Modules:{Colors.RESET}")
        try:
            self._get_pipeline()
            print_success("RacePredictionPipeline initialized without errors.")
        except Exception as e:
            print_error(f"RacePredictionPipeline import failure: {e}")

        # 4. Storage & Directories
        print(f"\n{Colors.BOLD}Data & Storage Directories:{Colors.RESET}")
        cache_dir = get_cache_dir(self.root_dir)
        cache_status = self.data_manager.get_cache_status()
        storage_dirs = [
            (str(self.data_manager.raw_data_dir / "season"), self.data_manager.raw_data_dir / "season"),
            (str(self.data_manager.raw_data_dir / "tracks"), self.data_manager.raw_data_dir / "tracks"),
            (str(cache_dir), cache_dir),
            (str(self.data_manager.outputs_dir), self.data_manager.outputs_dir),
        ]
        for d_name, d_path in storage_dirs:
            if d_path.exists():
                print_success(f"Directory '{d_name}' accessible.")
            else:
                print_warning(f"Directory '{d_name}' not yet created.")
        fastf1_state = "enabled in this process" if cache_status["fastf1_active"] else "not enabled in this process"
        print_info(f"FastF1 cache: {fastf1_state} ({cache_status['namespaces']['fastf1']['file_count']} files).")
        for namespace in ("calendar", "grids"):
            details = cache_status["namespaces"][namespace]
            state = "populated" if details["file_count"] else "empty"
            print_info(f"{namespace.title()} disk cache: {state} ({details['file_count']} files).")

        prompt_str("\nPress [Enter] to return to Main Menu", allow_empty=True)

    # =========================================================================
    # OPTION 7: CONFIGURATION & SUPPORTED CIRCUITS
    # =========================================================================
    def menu_configuration(self) -> None:
        from apexgrid.data.calendar_service import CalendarUnavailableError

        clear_screen()
        print_banner(season=get_active_season())
        print_header(f"System Configuration & {get_active_season()} Circuit Registry")

        print(f"{Colors.BOLD}Model Hyperparameters & Configuration:{Colors.RESET}")
        m_sel = self.model_cfg.get("model_selection", {})
        blend = self.model_cfg.get("blending", {})
        mc = self.model_cfg.get("monte_carlo", {})
        print(f"  Random Seed           : {self.model_cfg.get('random_seed', 42)}")
        if m_sel.get("mode", "multi_model") in {"multi_model", "ensemble"}:
            pe = m_sel.get("promoted_ensemble", {})
            print(f"  Ensemble Architecture : {pe.get('rf_weight', 0.40)*100:.0f}% RF / {pe.get('xgb_weight', 0.30)*100:.0f}% XGB / {pe.get('ridge_weight', 0.30)*100:.0f}% Ridge")
        else:
            print(f"  Ensemble Architecture : {m_sel.get('fixed_rf_weight', 0.6)*100:.0f}% Random Forest / {m_sel.get('fixed_xgb_weight', 0.4)*100:.0f}% XGBoost")
        print(f"  Blending Ratio        : {blend.get('ml_weight', 0.65)*100:.0f}% ML Prediction / {blend.get('grid_weight', 0.35)*100:.0f}% Starting Grid")
        print(f"  Monte Carlo Sims      : {mc.get('default_simulations', 10000):,} draws per driver")
        print(f"  EWMA Form Half-Life   : alpha = {self.model_cfg.get('ewma_alpha', 0.3)}")
        print(f"  Expected Grid Size    : {self.model_cfg.get('expected_grid_size', 22)} drivers")

        print(f"\n{Colors.BOLD}Five Major ML Capabilities (Modularly Supported):{Colors.RESET}")
        cfg_w = get_terminal_width()
        desc_pace = " (FP1/FP2/FP3 stint extraction, fuel burn adj)" if cfg_w >= 80 else ""
        desc_tire = " (Compound slopes, teammate pooling, thermal scale)" if cfg_w >= 80 else ""
        desc_strat = " (1/2-stop optimization & FIA 2-dry-compound rule)" if cfg_w >= 80 else ""
        desc_sc = " (SC/VSC field compression & cheap pit stops)" if cfg_w >= 80 else ""
        desc_wet = " (Session telemetry, rain variance & wet driver skill)" if cfg_w >= 80 else ""
        print(f"  • Race Pace Intelligence       : {Colors.GREEN}Available{Colors.RESET}{desc_pace}")
        print(f"  • Tire Degradation Modelling   : {Colors.GREEN}Available{Colors.RESET}{desc_tire}")
        print(f"  • Pit Stop Strategy Simulator  : {Colors.GREEN}Available{Colors.RESET}{desc_strat}")
        print(f"  • Race Control Incident Model  : {Colors.GREEN}Available{Colors.RESET}{desc_sc}")
        print(f"  • Weather-Aware Predictions    : {Colors.GREEN}Available{Colors.RESET}{desc_wet}")

        active_year = get_active_season()
        try:
            calendar_events = self.calendar_service.get_season_schedule(active_year)
        except CalendarUnavailableError as exc:
            print_warning(f"Calendar unavailable for {active_year}; no cached schedule is available: {exc}")
            calendar_events = []

        print(f"\n{Colors.BOLD}{active_year} Championship Calendar:{Colors.RESET}")
        rows = []
        for event in calendar_events:
            k = event.circuit_key or "-"
            info = self.tracks_cfg.get(k, {})
            r = event.round_number
            name = event.event_name or event.circuit_name or k.title()
            c_type = info.get("circuit_type", "unknown")
            km = f"{info.get('track_length_km', 0.0):.3f} km"
            sprint = "Yes" if event.is_sprint else "No"
            rows.append([r, name, c_type, km, sprint, k])

        print_table(["Round", "Grand Prix", "Type", "Length", "Sprint", "Key"], rows)
        tracks_cfg_path = resolve_config_file("tracks.json", self.root_dir)
        model_cfg_path = resolve_config_file("model_config.json", self.root_dir)
        print(f"{Colors.DIM}Note: Configuration is read-only. Settings live in {tracks_cfg_path} and {model_cfg_path}.{Colors.RESET}\n")
        prompt_str("Press [Enter] to return to Main Menu", allow_empty=True)

    # =========================================================================
    # OPTION 8: DATA MANAGEMENT & DELETION
    # =========================================================================
    def _render_data_management_menu(self) -> None:
        clear_screen()
        print_banner(season=get_active_season(), status_text="Data Management")
        console = get_console()
        if HAS_RICH and console and _supports_color():
            from rich.box import ROUNDED
            from rich.panel import Panel
            from rich.text import Text
            warn_text = Text()
            warn_text.append("HIGH-VISIBILITY DATA MANAGEMENT & DELETION\n", style="bold #FFB800")
            warn_text.append("Safely manage and selectively delete project-generated data.\n", style="white")
            warn_text.append("Source code, configurations, tests, docs, and audit logs are permanently protected.\n", style="dim")
            warn_text.append("Fetch-only note: Historical Analytics queries provider endpoints dynamically in-memory;\nzero historical data is written to disk. Deletion affects local FastF1 cache & session CSVs only.", style="italic cyan")
            console.print(Panel(warn_text, box=ROUNDED, border_style="#FFB800", padding=(0, 2)))
            console.print()
        else:
            print(f"{Colors.BOLD}DATA MANAGEMENT & DELETION{Colors.RESET}")
            print(f"{Colors.DIM}Safely manage and selectively delete project-generated data.{Colors.RESET}")
            print(f"{Colors.DIM}Source code, configurations, tests, docs, and audit logs are permanently protected.{Colors.RESET}")
            print(f"{Colors.CYAN}Fetch-only note: Historical Analytics (Option 5) queries endpoints dynamically in-memory and stores zero data on disk.{Colors.RESET}\n")

        print("  1. Delete Cached Data (FastF1 lap-time/telemetry cache, starting grids, calendar)")
        print("  2. Delete Collected Datasets (Categorized: practice, qualifying, race, grids)")
        print("  3. Delete Prediction Outputs (Generated reports, Monte Carlo CSVs, charts)")
        print("  4. Delete Grand Prix Data (Isolate by season and circuit / round)")
        print("  5. Delete All Project-Generated Data (Comprehensive cleanup with safety guards)")
        print("  6. Delete Historical Circuit Data (Previous years' track quali & race CSVs)")
        print("  7. View Deletion Audit Log (Review past deletion operations)")
        print("\n  0. Back to Main Menu\n")

    def menu_data_management(self) -> None:
        """Interactive controller for safe data management and selective deletion."""
        while True:
            self._render_data_management_menu()
            choice = prompt_choice(
                "Select an operation",
                ["1", "2", "3", "4", "5", "6", "7", "0"],
                default="0",
                on_resize=lambda _size: self._render_data_management_menu(),
            )

            if choice == "0":
                break
            elif choice == "1":
                self._handle_delete_cached_data()
            elif choice == "2":
                self._handle_delete_collected_datasets()
            elif choice == "3":
                self._handle_delete_prediction_outputs()
            elif choice == "4":
                self._handle_delete_grand_prix_data()
            elif choice == "5":
                self._handle_delete_all_generated_data()
            elif choice == "6":
                self._handle_delete_historical_circuit_data()
            elif choice == "7":
                self._view_deletion_audit_log()

    def _render_deletion_preview(self, plan: Dict[str, Any]) -> None:
        """Renders formatted preview table and summary of files targeted for deletion."""
        print_header(f"Deletion Plan Preview: {plan.get('operation', 'Operation')}")
        file_count = plan.get("file_count", 0)
        storage_str = plan.get("storage_formatted", "0 B")
        categories = plan.get("categories", {})

        print(f"{Colors.BOLD}Summary of Targeted Artifacts:{Colors.RESET}")
        print(f"  * Total files to delete  : {Colors.CYAN}{file_count}{Colors.RESET}")
        print(f"  * Estimated space reclaim: {Colors.CYAN}{storage_str}{Colors.RESET}")
        if categories:
            print(f"\n{Colors.BOLD}Breakdown by Category:{Colors.RESET}")
            for cat, count in categories.items():
                print(f"  - {cat:<26}: {count} files")

        if plan.get("excluded_count", 0) > 0:
            print(f"\n{Colors.DIM}Protected / Excluded files: {plan.get('excluded_count')} items safely preserved.{Colors.RESET}")

        target_paths = plan.get("target_paths", [])
        if target_paths:
            print(f"\n{Colors.BOLD}Target Files (showing up to 15):{Colors.RESET}")
            for p in target_paths[:15]:
                print(f"  {Colors.DIM}* {p}{Colors.RESET}")
            if len(target_paths) > 15:
                print(f"  {Colors.DIM}... and {len(target_paths) - 15} more files.{Colors.RESET}")
        else:
            print(f"\n{Colors.YELLOW}No eligible files found for this operation.{Colors.RESET}")

        print(f"\n{Colors.GREEN}[PROTECTION GUARANTEE]{Colors.RESET} Source code, configs, tests, docs, .git, and audit logs are protected.")
        if not plan.get("historical_included", False):
            print(f"{Colors.GREEN}[HISTORICAL SAFETY]{Colors.RESET} Historical training data (seasons prior to {get_active_season()}) is preserved.\n")

    def _render_deletion_summary(self, result: Dict[str, Any]) -> None:
        """Renders deletion result summary."""
        status = result.get("status", "UNKNOWN")
        if status == "COMPLETED":
            print_success("Operation completed successfully!")
            print(f"  * Files deleted    : {result.get('files_deleted_count', 0)}")
            print(f"  * Storage reclaimed: {result.get('storage_reclaimed_formatted', '0 B')}")
        elif status == "PARTIAL_FAILURE":
            print_warning("Operation completed with partial failures.")
            print(f"  * Files deleted    : {result.get('files_deleted_count', 0)}")
            print(f"  * Failed files     : {result.get('failed_count', 0)}")
            print(f"  * Storage reclaimed: {result.get('storage_reclaimed_formatted', '0 B')}")
            for err in result.get("failed_deletions", [])[:5]:
                print_error(f"  Failed: {err.get('path')} - {err.get('error')}")
        elif status == "CANCELLED":
            print_warning("Operation cancelled by user. No files were deleted.")
        elif status == "REJECTED":
            print_error(f"Operation rejected: {result.get('message')}")
        else:
            print_error(f"Deletion failed: {result.get('message', 'Unknown error')}")

        print(f"\n{Colors.DIM}Persistent audit record appended to: logs/deletion_audit.jsonl{Colors.RESET}\n")
        prompt_str("Press [Enter] to continue", allow_empty=True)

    def _handle_delete_cached_data(self) -> None:
        """Handles deletion of cached telemetry, session data, and temporary files."""
        clear_screen()
        print_banner(season=get_active_season(), status_text="Cache Management")
        print(f"{Colors.BOLD}Delete Cached Data{Colors.RESET}\n")
        print("  1. Delete FastF1 lap-time & telemetry cache only (keeps grids & calendar)")
        print("  2. Delete season-specific grids & calendar caches (excludes FastF1 lap times)")
        print("  3. Delete grids & calendar caches only (all seasons; keeps FastF1 lap times)")
        print("  4. Delete all caches across all seasons (FastF1 + grids + calendar)")
        print("\n  0. Cancel / Back\n")

        scope = prompt_choice("Select scope", ["1", "2", "3", "4", "0"], default="1")
        if scope == "0":
            return

        year_filter = None
        namespaces = None
        scope_label = "All Seasons"
        if scope == "1":
            namespaces = {"fastf1"}
            scope_label = "FastF1 Lap/Telemetry Only"
        elif scope == "2":
            default = get_active_season()
            year_filter = prompt_int("Enter season year to clean cache for", min_val=2015, max_val=default, default=default)
            if year_filter is None:
                return
            print_info("Year-scoped cleanup targets calendar/grid caches; the shared FastF1 cache is all-or-nothing.")
            namespaces = {"grids", "calendar"}
            scope_label = str(year_filter)
        elif scope == "3":
            namespaces = {"grids", "calendar"}
            scope_label = "Grids & Calendar"

        cache_files = self.data_manager.discover_cache_data(year=year_filter, namespaces=namespaces)
        op_label = f"Delete Cached Data ({scope_label})"
        plan = self.data_manager.build_deletion_preview(cache_files, operation_name=op_label, operation_type="cache")

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if prompt_confirm("Are you sure you want to delete these cached files?", default=False):
            result = self.data_manager.execute_deletion_plan(plan, confirmed=True)
            if namespaces is None or "calendar" in namespaces:
                self.calendar_service.clear_cache()
            self._render_deletion_summary(result)
        else:
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_collected_datasets(self) -> None:
        """Handles deletion of collected session CSVs with category filtering and historical safety."""
        clear_screen()
        print_banner(season=get_active_season(), status_text="Dataset Management")
        print(f"{Colors.BOLD}Delete Collected Datasets{Colors.RESET}\n")
        print("  1. All Collected Datasets")
        print("  2. Practice Sessions Only (FP1, FP2, FP3)")
        print("  3. Qualifying Sessions Only (Qualifying, Sprint Shootout)")
        print("  4. Race Sessions Only (Grand Prix, Sprint Race)")
        print("  5. Starting Grids Only (Cached OpenF1 Grids)")
        print("\n  0. Cancel / Back\n")

        cat_choice = prompt_choice("Select dataset category", ["1", "2", "3", "4", "5", "0"], default="1")
        if cat_choice == "0":
            return

        categories_map = {
            "1": ["practice", "qualifying", "race", "grids"],
            "2": ["practice"],
            "3": ["qualifying"],
            "4": ["race"],
            "5": ["grids"],
        }
        selected_cats = categories_map.get(cat_choice, ["practice", "qualifying", "race", "grids"])
        cat_names_map = {
            "1": "All Categories",
            "2": "Practice Sessions",
            "3": "Qualifying Sessions",
            "4": "Race Sessions",
            "5": "Starting Grids",
        }

        active_year = get_active_season()
        # Year filter
        while True:
            year_str = prompt_str(f"Enter championship year to target [default: {active_year}, or 'all']: ", default=str(active_year)).strip()
            if year_str.lower() in ("all", "*", ""):
                year_filter = None
                break
            try:
                year_filter = int(year_str)
                break
            except ValueError:
                print_error(f"Invalid year '{year_str}'. Enter a 4-digit year or 'all'.")

        # Historical protection opt-in
        print(f"\n{Colors.DIM}Notice: Historical training datasets (prior to {active_year}) are protected by default.{Colors.RESET}")
        include_historical = prompt_confirm("Include historical training data in deletion?", default=False)

        cat_dict = self.data_manager.discover_collected_datasets(
            categories=selected_cats,
            include_historical=include_historical,
            year=year_filter,
        )
        flat_files = [f for flist in cat_dict.values() for f in flist]
        op_label = f"Delete Collected Datasets ({cat_names_map.get(cat_choice, 'Selected')})"
        plan = self.data_manager.build_deletion_preview(
            flat_files,
            operation_name=op_label,
            include_historical=include_historical,
            operation_type="collected"
        )

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        confirmation_phrase = None
        if include_historical:
            print(f"{Colors.YELLOW}[SECURITY REQUIREMENT]{Colors.RESET} You have opted to include historical training data.")
            typed = prompt_str("Type 'DELETE HISTORICAL DATA' to proceed (or press Enter to cancel): ", allow_empty=True)
            confirmation_phrase = typed.strip()
            confirmed = (confirmation_phrase == "DELETE HISTORICAL DATA")
        else:
            confirmed = prompt_confirm("Are you sure you want to delete these datasets?", default=False)

        result = self.data_manager.execute_deletion_plan(
            plan,
            confirmed=confirmed,
            confirmation_phrase=confirmation_phrase
        )
        self._render_deletion_summary(result)

    def _handle_delete_prediction_outputs(self) -> None:
        """Handles deletion of generated prediction outputs and simulation artifacts."""
        clear_screen()
        print_banner(season=get_active_season(), status_text="Prediction Management")
        print(f"{Colors.BOLD}Delete Prediction Outputs{Colors.RESET}\n")
        print("  1. Delete all circuit prediction outputs")
        print("  2. Delete prediction outputs for a specific circuit")
        print("\n  0. Cancel / Back\n")

        scope = prompt_choice("Select scope", ["1", "2", "0"], default="1")
        if scope == "0":
            return

        target_track = None
        if scope == "2":
            # List available track folders in outputs
            out_root = self.root_dir / "outputs"
            available = [d.name for d in out_root.iterdir() if d.is_dir()] if out_root.exists() else []
            if not available:
                print_info("No track output directories found in outputs/.")
                prompt_str("Press [Enter] to return", allow_empty=True)
                return

            print(f"\n{Colors.BOLD}Available Output Circuits:{Colors.RESET}")
            for idx, tr in enumerate(sorted(available), 1):
                name = self.tracks_cfg.get(tr, {}).get("display_name", tr.title())
                print(f"  {idx:>2}. {name} ({tr})")
            print("\n   0. Cancel\n")

            track_c = prompt_choice("Select circuit", [str(i) for i in range(1, len(available) + 1)] + ["0"], default="1")
            if track_c == "0":
                return
            target_track = sorted(available)[int(track_c) - 1]

        out_files = self.data_manager.discover_prediction_outputs(track_key=target_track)
        op_label = f"Delete Prediction Outputs ({target_track.title() if target_track else 'All Circuits'})"
        plan = self.data_manager.build_deletion_preview(out_files, operation_name=op_label, operation_type="outputs")

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if prompt_confirm("Are you sure you want to delete these prediction outputs?", default=False):
            result = self.data_manager.execute_deletion_plan(plan, confirmed=True)
            self._render_deletion_summary(result)
        else:
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_grand_prix_data(self) -> None:
        """Handles targeted deletion of all data associated with a single Grand Prix event."""
        clear_screen()
        print_banner(season=get_active_season(), status_text="Grand Prix Cleanup")
        print(f"{Colors.BOLD}Delete Grand Prix Event Data{Colors.RESET}")
        print(f"{Colors.DIM}Isolates and removes cache, raw sessions, and outputs for a single Grand Prix.{Colors.RESET}\n")

        default = get_active_season()
        year = prompt_int("Enter championship season year", min_val=2015, max_val=default, default=default)
        if year is None:
            return

        # List events from the authoritative season schedule.
        calendar_events = self._get_calendar_events_for_year(year)
        circuits = [
            (event.circuit_key, event.event_name or event.circuit_name, event.round_number)
            for event in calendar_events
            if event.circuit_key
        ]
        if not circuits:
            print_warning(f"No usable calendar events are available for {year}.")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"\n{Colors.BOLD}Scheduled Circuits for {year}:{Colors.RESET}")
        for idx, (k, name, r) in enumerate(circuits, 1):
            r_str = f"Round {r}" if r is not None else "No round"
            print(f"  {idx:>2}. {name:<32} ({r_str}, key: {k})")
        print("\n   0. Cancel\n")

        c = prompt_choice("Select Grand Prix", [str(i) for i in range(1, len(circuits) + 1)] + ["0"], default="1")
        if c == "0":
            return

        sel_k, sel_name, sel_r = circuits[int(c) - 1]

        active_year = get_active_season()
        include_historical = False
        if year < active_year:
            print(f"\n{Colors.YELLOW}[HISTORICAL NOTICE]{Colors.RESET} Year {year} is prior to current season ({active_year}).")
            include_historical = prompt_confirm(f"Include historical event data for {sel_name} {year}?", default=False)
            if not include_historical:
                print_info("Operation cancelled. Historical data was not opted-in.")
                prompt_str("Press [Enter] to return", allow_empty=True)
                return

        gp_dict = self.data_manager.discover_grand_prix_data(
            track=sel_k,
            year=year,
            round_num=sel_r,
            include_historical=include_historical,
        )
        flat_files = [f for flist in gp_dict.values() for f in flist]
        op_label = f"Delete Grand Prix Data ({sel_name} {year})"
        plan = self.data_manager.build_deletion_preview(
            flat_files,
            operation_name=op_label,
            include_historical=include_historical,
            extra_metadata={"track": sel_k, "year": year, "round": sel_r},
            operation_type="grand_prix"
        )

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if prompt_confirm(f"Delete all {sel_name} {year} generated data?", default=False):
            result = self.data_manager.execute_deletion_plan(plan, confirmed=True)
            self._render_deletion_summary(result)
        else:
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_all_generated_data(self) -> None:
        """Handles comprehensive deletion of all project-generated data with typed phrase confirmation."""
        clear_screen()
        print_banner(season=get_active_season(), status_text="DANGER ZONE")
        print(f"{Colors.RED}{Colors.BOLD}WARNING: DELETE ALL PROJECT-GENERATED DATA{Colors.RESET}")
        print(f"{Colors.DIM}This operation identifies all generated caches, collected datasets, and prediction outputs.{Colors.RESET}")
        print(f"{Colors.DIM}Source code, configurations, tests, docs, .git, and audit logs are PERMANENTLY PROTECTED.{Colors.RESET}\n")

        include_historical = prompt_confirm(
            f"Include historical training datasets (prior to {get_active_season()})?",
            default=False
        )

        all_dict = self.data_manager.discover_all_project_generated_data(include_historical=include_historical)
        flat_files = [f for flist in all_dict.values() for f in flist]
        plan = self.data_manager.build_deletion_preview(
            flat_files,
            operation_name="Delete all project-generated data",
            include_historical=include_historical,
            operation_type="all_generated_data"
        )

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"\n{Colors.RED}{Colors.BOLD}MANDATORY CONFIRMATION:{Colors.RESET}")
        print("To proceed with this irreversible operation, you must type exactly:")
        print(f"  {Colors.BOLD}DELETE ALL GENERATED DATA{Colors.RESET}\n")

        phrase = prompt_str("Confirmation phrase (or press Enter to cancel): ", allow_empty=True).strip()
        if phrase == "DELETE ALL GENERATED DATA":
            result = self.data_manager.execute_deletion_plan(
                plan,
                confirmed=True,
                confirmation_phrase=phrase
            )
            self.calendar_service.clear_cache()
            self._render_deletion_summary(result)
        else:
            print_warning("Confirmation phrase did not match. Operation cancelled.")
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_historical_circuit_data(self) -> None:
        """Handles deletion of previous-years' track qualifying and race CSVs under tracks/<track>/history/."""
        clear_screen()
        print_banner(season=get_active_season(), status_text="Historical Circuit Data Management")
        print(f"{Colors.BOLD}Delete Historical Circuit Data (Previous Years Quali & Race){Colors.RESET}\n")

        all_hist = self.data_manager.discover_historical_circuit_data()
        total_found = sum(len(v) for v in all_hist.values())
        if total_found == 0:
            print_info("No historical circuit qualifying/race datasets found on disk under data/raw/tracks/.")
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        tracks_root = self.data_manager.raw_data_dir / "tracks"
        available_tracks: List[Tuple[str, str, int]] = []
        if tracks_root.exists():
            for t_dir in sorted(p for p in tracks_root.iterdir() if p.is_dir()):
                t_files = self.data_manager.discover_historical_circuit_data(track_key=t_dir.name)
                count = sum(len(v) for v in t_files.values())
                if count > 0:
                    disp = self.tracks_cfg.get(t_dir.name, {}).get("display_name", t_dir.name.replace("_", " ").title())
                    available_tracks.append((t_dir.name, disp, count))

        print("  0. All Circuits with Historical Data")
        for idx, (t_key, disp, count) in enumerate(available_tracks, start=1):
            print(f"  {idx}. {disp:<30} ({t_key}: {count} files)")
        print("\n  c. Cancel / Back\n")

        valid_choices = ["0", "c"] + [str(i) for i in range(1, len(available_tracks) + 1)]
        t_choice = prompt_choice("Select circuit", valid_choices, default="c").lower()
        if t_choice == "c":
            return

        if t_choice == "0":
            sel_track_key = None
            sel_track_label = "All Circuits"
        else:
            sel_track_key, sel_track_label, _ = available_tracks[int(t_choice) - 1]

        print(f"\n{Colors.BOLD}Select Historical Session Category:{Colors.RESET}")
        print("  1. All Historical Circuit Data (Qualifying + Race + Practice)")
        print("  2. Qualifying Only")
        print("  3. Race Only")
        print("  0. Cancel / Back\n")

        cat_choice = prompt_choice("Select category", ["1", "2", "3", "0"], default="1")
        if cat_choice == "0":
            return

        cats_map = {
            "1": ["qualifying", "race", "practice"],
            "2": ["qualifying"],
            "3": ["race"],
        }
        selected_cats = cats_map[cat_choice]
        cat_dict = self.data_manager.discover_historical_circuit_data(
            track_key=sel_track_key,
            categories=selected_cats,
        )
        flat_files = [f for flist in cat_dict.values() for f in flist]
        op_label = f"Delete Historical Circuit Data ({sel_track_label})"
        plan = self.data_manager.build_deletion_preview(
            flat_files,
            operation_name=op_label,
            include_historical=True,
            operation_type="historical_circuit",
        )

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"{Colors.YELLOW}[SECURITY REQUIREMENT]{Colors.RESET} Historical circuit datasets are protected training data.")
        typed = prompt_str("Type 'DELETE HISTORICAL DATA' to proceed (or press Enter to cancel): ", allow_empty=True)
        confirmation_phrase = typed.strip()
        confirmed = (confirmation_phrase == "DELETE HISTORICAL DATA")

        result = self.data_manager.execute_deletion_plan(
            plan,
            confirmed=confirmed,
            confirmation_phrase=confirmation_phrase,
        )
        self._render_deletion_summary(result)

    def _view_deletion_audit_log(self) -> None:
        """Displays persistent deletion audit records from logs/deletion_audit.jsonl."""
        from apexgrid.data.data_manager import DataManager

        clear_screen()
        print_banner(season=get_active_season(), status_text="Audit Trail")
        print(f"{Colors.BOLD}Deletion Audit Trail{Colors.RESET}")
        print(f"{Colors.DIM}Immutable record of data management operations (logs/deletion_audit.jsonl){Colors.RESET}\n")

        records = self.data_manager.audit_logger.get_audit_history(limit=25)
        if not records:
            print_info("No deletion operations logged yet.")
            prompt_str("\nPress [Enter] to return to Data Management Menu", allow_empty=True)
            return

        rows = []
        for r in reversed(records):
            ts = r.get("timestamp", "-")[:19].replace("T", " ")
            op = r.get("operation_type", "-")
            status = r.get("status", "-")
            color_status = Colors.GREEN if status == "COMPLETED" else (Colors.YELLOW if status == "CANCELLED" else Colors.RED)
            del_count = str(r.get("files_deleted_count", len(r.get("files_deleted", []))))
            bytes_val = r.get("storage_reclaimed_bytes", 0)
            reclaimed = DataManager.format_size(bytes_val)
            hist = "Yes" if r.get("historical_data_included") else "No"
            rows.append([ts, op[:32], f"{color_status}{status}{Colors.RESET}", del_count, reclaimed, hist])

        print_table(["Timestamp (UTC)", "Operation", "Status", "Deleted", "Reclaimed", "Historical"], rows)
        prompt_str("\nPress [Enter] to return to Data Management Menu", allow_empty=True)

    # =========================================================================
    # OPTION 5: HISTORICAL STATISTICS & ANALYTICS (1950–Present)
    # =========================================================================
    def menu_historical_stats(self) -> None:
        """Interactive controller for historical analytics and statistics (1950–Present)."""
        from apexgrid.cli.historical_menu import HistoricalStatsMenu
        hist_menu = HistoricalStatsMenu()
        hist_menu.run()

    # =========================================================================
    # OPTION 9: CHECK FOR UPDATES / SELF-UPDATE
    # =========================================================================
    def menu_check_updates(self) -> None:
        """Check PyPI for newer ApexGrid releases and optionally upgrade."""
        from apexgrid.utils.update_check import check_for_update, perform_self_update

        clear_screen()
        print_header("Check for Updates / Upgrade ApexGrid")
        print_info("Checking PyPI for the latest ApexGrid release...")
        res = check_for_update(force=True)
        self._update_check_result = res
        self._update_checked = True

        print_info(f"Installed version: v{res.current_version}")
        if res.error:
            print_warning(f"Could not reach PyPI: {res.error}")
            prompt_str("\nPress [Enter] to return to Main Menu", allow_empty=True)
            return

        print_info(f"Latest on PyPI:    v{res.latest_version or 'unknown'}")
        if not res.update_available:
            print_success("You are already running the latest version of ApexGrid.")
            prompt_str("\nPress [Enter] to return to Main Menu", allow_empty=True)
            return

        print_warning(f"A newer version is available: v{res.current_version} -> v{res.latest_version}")
        if not prompt_confirm("Upgrade ApexGrid now?", default=True):
            print_info("Upgrade cancelled.")
            prompt_str("\nPress [Enter] to return to Main Menu", allow_empty=True)
            return

        print_info("Running upgrade via pip...")
        outcome = perform_self_update(target_version=res.latest_version)
        if outcome.success:
            print_success(outcome.message)
        else:
            print_warning(outcome.message)
            if outcome.manual_command:
                print_info(f"Run manually: {outcome.manual_command}")

        prompt_str("\nPress [Enter] to return to Main Menu", allow_empty=True)
