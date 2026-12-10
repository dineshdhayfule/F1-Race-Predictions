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
import os
import sys
import threading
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
    get_available_stages_for_event,
)
from apexgrid.cli.screens import (
    DataCollectionMixin,
    DataManagementMixin,
    EvaluationOutputsMixin,
    RacePredictionMixin,
)
from apexgrid.cli.terminal_ui import (
    HAS_RICH,
    _supports_color,
    clear_screen,
    format_menu_divider,
    get_console,
    print_banner,
    print_error,
    print_header,
    print_info,
    print_success,
    print_warning,
    prompt_choice,
    prompt_confirm,
    prompt_int,  # noqa: F401 (re-exported for screen mixins & monkeypatching)
    prompt_str,
)
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import get_runtime_root, resolve_config_file
from apexgrid.utils.season_utils import get_active_season

ROOT = get_runtime_root()
logger = get_logger("menu")


class InteractiveMenu(
    RacePredictionMixin,
    DataCollectionMixin,
    DataManagementMixin,
    EvaluationOutputsMixin,
):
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
        self._update_check_result: Any = None
        self._update_checked = False
        self._update_thread_started = False
        self._prewarm_started = False

    def _start_background_prewarm(self) -> None:
        """Pre-warm heavy imports in a background daemon thread during menu idle time."""
        if self._prewarm_started or os.environ.get("PYTEST_CURRENT_TEST"):
            return
        self._prewarm_started = True

        def _prewarm() -> None:
            for mod_name in (
                "pandas",
                "sklearn.ensemble",
                "xgboost",
                "apexgrid.data.data_loader",
                "apexgrid.pipeline.race_prediction_pipeline",
            ):
                try:
                    __import__(mod_name)
                except Exception:
                    pass

        threading.Thread(target=_prewarm, name="apexgrid-prewarm", daemon=True).start()

    def _get_update_notice(self):
        if not self._update_checked:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                from apexgrid.utils.update_check import check_for_update

                self._update_check_result = check_for_update()
                self._update_checked = True
            elif not self._update_thread_started:
                self._update_thread_started = True

                def _fetch_update() -> None:
                    try:
                        from apexgrid.utils.update_check import check_for_update

                        self._update_check_result = check_for_update()
                    except Exception:
                        pass
                    finally:
                        self._update_checked = True

                threading.Thread(target=_fetch_update, name="apexgrid-update-check", daemon=True).start()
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

            self.pipeline = RacePredictionPipeline(root_dir=self.root_dir, data_loader=self.loader)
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
        self._start_background_prewarm()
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
    # Race prediction wizard & result screens live in RacePredictionMixin
    # (apexgrid.cli.screens.race_prediction).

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
        """Delegate prediction readiness audit to the headless ReadinessAuditService."""
        from apexgrid.services.readiness_audit import ReadinessAuditService

        service = ReadinessAuditService(
            data_loader=self.loader,
            data_validator=self.validator,
            future_round_checker=self._historical_round_is_future,
        )
        dto = service.audit(
            track_key=track_key,
            year=year,
            round_num=round_num,
            stage=stage,
            is_sprint=is_sprint,
            weekend_only=weekend_only,
        )
        details = [(item.status, item.message) for item in dto.items]
        return ReadinessAuditResult(
            is_ready=dto.is_ready,
            details=details,
            classification=dto.classification,
            completed_rounds=dto.completed_historical_rounds,
            total_training_rounds=dto.total_training_rounds,
            driver_observations=dto.driver_observations,
            can_walk_forward=dto.can_walk_forward,
        )

    # Prediction result displays & post-prediction actions live in RacePredictionMixin
    # (apexgrid.cli.screens.race_prediction).

    # Markdown preview, output browsing, evaluation, system health & config
    # live in EvaluationOutputsMixin (apexgrid.cli.screens.evaluation_outputs).

    # =========================================================================
    # OPTION 2: LOAD / COLLECT DATA
    # =========================================================================
    # Data collection, inventory, integrity audit & availability browsing live in
    # DataCollectionMixin (apexgrid.cli.screens.data_collection).

    # =========================================================================
    # OPTION 4: VIEW PREVIOUS PREDICTIONS & REPORTS
    # Output browsing, evaluation, system health & config methods live in
    # EvaluationOutputsMixin (apexgrid.cli.screens.evaluation_outputs).

    # =========================================================================
    # OPTION 8: DATA MANAGEMENT & DELETION
    # =========================================================================
    # Data management & deletion methods live in DataManagementMixin
    # (apexgrid.cli.screens.data_management).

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
