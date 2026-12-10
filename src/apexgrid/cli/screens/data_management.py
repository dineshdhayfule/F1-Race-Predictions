"""Data management and selective deletion screens for InteractiveMenu."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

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
    print_success,
    print_table,
    print_warning,
)
from apexgrid.utils.season_utils import get_active_season


class DataManagementMixin:
    """Mixin providing data management and deletion workflows for InteractiveMenu."""

    if TYPE_CHECKING:
        root_dir: Path
        data_manager: Any
        calendar_service: Any
        tracks_cfg: Dict[str, Any]

        def _get_calendar_events_for_year(self, year: int) -> List[Any]: ...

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
            warn_text.append(
                "Fetch-only note: Historical Analytics queries provider endpoints dynamically in-memory;\n"
                "zero historical data is written to disk. Deletion affects local FastF1 cache & session CSVs only.",
                style="italic cyan",
            )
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
        import apexgrid.cli.menu as menu_mod

        while True:
            self._render_data_management_menu()
            choice = menu_mod.prompt_choice(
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
        import apexgrid.cli.menu as menu_mod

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
        menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def _handle_delete_cached_data(self) -> None:
        """Handles deletion of cached telemetry, session data, and temporary files."""
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season(), status_text="Cache Management")
        print(f"{Colors.BOLD}Delete Cached Data{Colors.RESET}\n")
        print("  1. Delete FastF1 lap-time & telemetry cache only (keeps grids & calendar)")
        print("  2. Delete season-specific grids & calendar caches (excludes FastF1 lap times)")
        print("  3. Delete grids & calendar caches only (all seasons; keeps FastF1 lap times)")
        print("  4. Delete all caches across all seasons (FastF1 + grids + calendar)")
        print("\n  0. Cancel / Back\n")

        scope = menu_mod.prompt_choice("Select scope", ["1", "2", "3", "4", "0"], default="1")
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
            year_filter = menu_mod.prompt_int("Enter season year to clean cache for", min_val=2015, max_val=default, default=default)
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
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if menu_mod.prompt_confirm("Are you sure you want to delete these cached files?", default=False):
            result = self.data_manager.execute_deletion_plan(plan, confirmed=True)
            if namespaces is None or "calendar" in namespaces:
                self.calendar_service.clear_cache()
            self._render_deletion_summary(result)
        else:
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_collected_datasets(self) -> None:
        """Handles deletion of collected session CSVs with category filtering and historical safety."""
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season(), status_text="Dataset Management")
        print(f"{Colors.BOLD}Delete Collected Datasets{Colors.RESET}\n")
        print("  1. All Collected Datasets")
        print("  2. Practice Sessions Only (FP1, FP2, FP3)")
        print("  3. Qualifying Sessions Only (Qualifying, Sprint Shootout)")
        print("  4. Race Sessions Only (Grand Prix, Sprint Race)")
        print("  5. Starting Grids Only (Cached OpenF1 Grids)")
        print("\n  0. Cancel / Back\n")

        cat_choice = menu_mod.prompt_choice("Select dataset category", ["1", "2", "3", "4", "5", "0"], default="1")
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
        while True:
            year_str = menu_mod.prompt_str(
                f"Enter championship year to target [default: {active_year}, or 'all']: ",
                default=str(active_year),
            ).strip()
            if year_str.lower() in ("all", "*", ""):
                year_filter = None
                break
            try:
                year_filter = int(year_str)
                break
            except ValueError:
                print_error(f"Invalid year '{year_str}'. Enter a 4-digit year or 'all'.")

        print(f"\n{Colors.DIM}Notice: Historical training datasets (prior to {active_year}) are protected by default.{Colors.RESET}")
        include_historical = menu_mod.prompt_confirm("Include historical training data in deletion?", default=False)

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
            operation_type="collected",
        )

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        confirmation_phrase = None
        if include_historical:
            print(f"{Colors.YELLOW}[SECURITY REQUIREMENT]{Colors.RESET} You have opted to include historical training data.")
            typed = menu_mod.prompt_str("Type 'DELETE HISTORICAL DATA' to proceed (or press Enter to cancel): ", allow_empty=True)
            confirmation_phrase = typed.strip()
            confirmed = confirmation_phrase == "DELETE HISTORICAL DATA"
        else:
            confirmed = menu_mod.prompt_confirm("Are you sure you want to delete these datasets?", default=False)

        result = self.data_manager.execute_deletion_plan(
            plan,
            confirmed=confirmed,
            confirmation_phrase=confirmation_phrase,
        )
        self._render_deletion_summary(result)

    def _handle_delete_prediction_outputs(self) -> None:
        """Handles deletion of generated prediction outputs and simulation artifacts."""
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season(), status_text="Prediction Management")
        print(f"{Colors.BOLD}Delete Prediction Outputs{Colors.RESET}\n")
        print("  1. Delete all circuit prediction outputs")
        print("  2. Delete prediction outputs for a specific circuit")
        print("\n  0. Cancel / Back\n")

        scope = menu_mod.prompt_choice("Select scope", ["1", "2", "0"], default="1")
        if scope == "0":
            return

        target_track = None
        if scope == "2":
            out_root = self.root_dir / "outputs"
            available = [d.name for d in out_root.iterdir() if d.is_dir()] if out_root.exists() else []
            if not available:
                print_info("No track output directories found in outputs/.")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

            print(f"\n{Colors.BOLD}Available Output Circuits:{Colors.RESET}")
            for idx, tr in enumerate(sorted(available), 1):
                name = self.tracks_cfg.get(tr, {}).get("display_name", tr.title())
                print(f"  {idx:>2}. {name} ({tr})")
            print("\n   0. Cancel\n")

            track_c = menu_mod.prompt_choice("Select circuit", [str(i) for i in range(1, len(available) + 1)] + ["0"], default="1")
            if track_c == "0":
                return
            target_track = sorted(available)[int(track_c) - 1]

        out_files = self.data_manager.discover_prediction_outputs(track_key=target_track)
        op_label = f"Delete Prediction Outputs ({target_track.title() if target_track else 'All Circuits'})"
        plan = self.data_manager.build_deletion_preview(out_files, operation_name=op_label, operation_type="outputs")

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if menu_mod.prompt_confirm("Are you sure you want to delete these prediction outputs?", default=False):
            result = self.data_manager.execute_deletion_plan(plan, confirmed=True)
            self._render_deletion_summary(result)
        else:
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_grand_prix_data(self) -> None:
        """Handles targeted deletion of all data associated with a single Grand Prix event."""
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season(), status_text="Grand Prix Cleanup")
        print(f"{Colors.BOLD}Delete Grand Prix Event Data{Colors.RESET}")
        print(f"{Colors.DIM}Isolates and removes cache, raw sessions, and outputs for a single Grand Prix.{Colors.RESET}\n")

        default = get_active_season()
        year = menu_mod.prompt_int("Enter championship season year", min_val=2015, max_val=default, default=default)
        if year is None:
            return

        calendar_events = self._get_calendar_events_for_year(year)
        circuits = [
            (event.circuit_key, event.event_name or event.circuit_name, event.round_number)
            for event in calendar_events
            if event.circuit_key
        ]
        if not circuits:
            print_warning(f"No usable calendar events are available for {year}.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"\n{Colors.BOLD}Scheduled Circuits for {year}:{Colors.RESET}")
        for idx, (k, name, r) in enumerate(circuits, 1):
            r_str = f"Round {r}" if r is not None else "No round"
            print(f"  {idx:>2}. {name:<32} ({r_str}, key: {k})")
        print("\n   0. Cancel\n")

        c = menu_mod.prompt_choice("Select Grand Prix", [str(i) for i in range(1, len(circuits) + 1)] + ["0"], default="1")
        if c == "0":
            return

        sel_k, sel_name, sel_r = circuits[int(c) - 1]

        active_year = get_active_season()
        include_historical = False
        if year < active_year:
            print(f"\n{Colors.YELLOW}[HISTORICAL NOTICE]{Colors.RESET} Year {year} is prior to current season ({active_year}).")
            include_historical = menu_mod.prompt_confirm(f"Include historical event data for {sel_name} {year}?", default=False)
            if not include_historical:
                print_info("Operation cancelled. Historical data was not opted-in.")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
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
            operation_type="grand_prix",
        )

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if menu_mod.prompt_confirm(f"Delete all {sel_name} {year} generated data?", default=False):
            result = self.data_manager.execute_deletion_plan(plan, confirmed=True)
            self._render_deletion_summary(result)
        else:
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_all_generated_data(self) -> None:
        """Handles comprehensive deletion of all project-generated data with typed phrase confirmation."""
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season(), status_text="DANGER ZONE")
        print(f"{Colors.RED}{Colors.BOLD}WARNING: DELETE ALL PROJECT-GENERATED DATA{Colors.RESET}")
        print(f"{Colors.DIM}This operation identifies all generated caches, collected datasets, and prediction outputs.{Colors.RESET}")
        print(f"{Colors.DIM}Source code, configurations, tests, docs, .git, and audit logs are PERMANENTLY PROTECTED.{Colors.RESET}\n")

        include_historical = menu_mod.prompt_confirm(
            f"Include historical training datasets (prior to {get_active_season()})?",
            default=False,
        )

        all_dict = self.data_manager.discover_all_project_generated_data(include_historical=include_historical)
        flat_files = [f for flist in all_dict.values() for f in flist]
        plan = self.data_manager.build_deletion_preview(
            flat_files,
            operation_name="Delete all project-generated data",
            include_historical=include_historical,
            operation_type="all_generated_data",
        )

        self._render_deletion_preview(plan)
        if plan.get("file_count", 0) == 0:
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"\n{Colors.RED}{Colors.BOLD}MANDATORY CONFIRMATION:{Colors.RESET}")
        print("To proceed with this irreversible operation, you must type exactly:")
        print(f"  {Colors.BOLD}DELETE ALL GENERATED DATA{Colors.RESET}\n")

        phrase = menu_mod.prompt_str("Confirmation phrase (or press Enter to cancel): ", allow_empty=True).strip()
        if phrase == "DELETE ALL GENERATED DATA":
            result = self.data_manager.execute_deletion_plan(
                plan,
                confirmed=True,
                confirmation_phrase=phrase,
            )
            self.calendar_service.clear_cache()
            self._render_deletion_summary(result)
        else:
            print_warning("Confirmation phrase did not match. Operation cancelled.")
            result = self.data_manager.execute_deletion_plan(plan, confirmed=False)
            self._render_deletion_summary(result)

    def _handle_delete_historical_circuit_data(self) -> None:
        """Handles deletion of previous-years' track qualifying and race CSVs under tracks/<track>/history/."""
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season(), status_text="Historical Circuit Data Management")
        print(f"{Colors.BOLD}Delete Historical Circuit Data (Previous Years Quali & Race){Colors.RESET}\n")

        all_hist = self.data_manager.discover_historical_circuit_data()
        total_found = sum(len(v) for v in all_hist.values())
        if total_found == 0:
            print_info("No historical circuit qualifying/race datasets found on disk under data/raw/tracks/.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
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
        t_choice = menu_mod.prompt_choice("Select circuit", valid_choices, default="c").lower()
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

        cat_choice = menu_mod.prompt_choice("Select category", ["1", "2", "3", "0"], default="1")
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
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"{Colors.YELLOW}[SECURITY REQUIREMENT]{Colors.RESET} Historical circuit datasets are protected training data.")
        typed = menu_mod.prompt_str("Type 'DELETE HISTORICAL DATA' to proceed (or press Enter to cancel): ", allow_empty=True)
        confirmation_phrase = typed.strip()
        confirmed = confirmation_phrase == "DELETE HISTORICAL DATA"

        result = self.data_manager.execute_deletion_plan(
            plan,
            confirmed=confirmed,
            confirmation_phrase=confirmation_phrase,
        )
        self._render_deletion_summary(result)

    def _view_deletion_audit_log(self) -> None:
        """Displays persistent deletion audit records from logs/deletion_audit.jsonl."""
        import apexgrid.cli.menu as menu_mod
        from apexgrid.data.data_manager import DataManager

        clear_screen()
        print_banner(season=get_active_season(), status_text="Audit Trail")
        print(f"{Colors.BOLD}Deletion Audit Trail{Colors.RESET}")
        print(f"{Colors.DIM}Immutable record of data management operations (logs/deletion_audit.jsonl){Colors.RESET}\n")

        records = self.data_manager.audit_logger.get_audit_history(limit=25)
        if not records:
            print_info("No deletion operations logged yet.")
            menu_mod.prompt_str("\nPress [Enter] to return to Data Management Menu", allow_empty=True)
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
        menu_mod.prompt_str("\nPress [Enter] to return to Data Management Menu", allow_empty=True)
