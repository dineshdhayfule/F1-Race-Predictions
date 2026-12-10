"""Data collection, integrity audit, and session availability screens."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from apexgrid.cli.terminal_ui import (
    Colors,
    clear_screen,
    format_menu_divider,
    print_banner,
    print_error,
    print_header,
    print_info,
    print_success,
    print_table,
    print_warning,
)
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.season_utils import get_active_season

logger = get_logger("menu")


class DataCollectionMixin:
    """Mixin providing data collection, inventory, and availability browsing."""

    if TYPE_CHECKING:
        loader: Any
        tracks_cfg: Dict[str, Any]
        calendar_service: Any

        def _get_default_circuit_for_season(self, year: int) -> Any: ...
        def _get_pipeline(self) -> Any: ...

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
        import apexgrid.cli.menu as menu_mod

        while True:
            self._render_collect_data_menu()
            c = menu_mod.prompt_choice(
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
        import apexgrid.cli.menu as menu_mod

        print(f"\n{Colors.BOLD}Select Sessions to Collect:{Colors.RESET}")
        print("  1. Full Weekend (FP1, FP2, FP3, Qualifying, Race / Sprint)")
        print("  2. Race Prediction Sessions Only (Qualifying + Race / Sprint — faster)")
        print("  3. Practice Sessions Only (FP1, FP2, FP3)")
        c = menu_mod.prompt_choice("Select session mode", ["1", "2", "3"], default="1")
        if c == "1":
            return "full"
        elif c == "2":
            return "prediction_only"
        elif c == "3":
            return "practice_only"
        return "full"

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        """Format a byte count into a human-readable KB/MB string."""
        if num_bytes >= 1024 * 1024:
            return f"{num_bytes / (1024 * 1024):.2f} MB"
        return f"{max(1, num_bytes // 1024)} KB" if num_bytes > 0 else "0 KB"

    @staticmethod
    def _summarize_season_dir(season_dir: Path) -> dict[str, Any]:
        """Summarize rounds, session types, CSV count, and size for a season folder."""
        csv_files = sorted(season_dir.glob("*.csv"))
        rounds: set[int] = set()
        sessions: set[str] = set()
        total_bytes = 0
        for f in csv_files:
            try:
                total_bytes += f.stat().st_size
            except OSError:
                pass
            m = re.search(r"_round_(\d+)_(.+)\.csv$", f.name)
            if m:
                rounds.add(int(m.group(1)))
                sess = m.group(2).lower()
                if sess in {"fp1", "fp2", "fp3"}:
                    sessions.add("FP")
                elif "sprint" in sess:
                    sessions.add("Sprint")
                elif "quali" in sess:
                    sessions.add("Quali")
                elif sess == "race":
                    sessions.add("Race")
        return {
            "year": int(season_dir.name),
            "path": season_dir,
            "files": csv_files,
            "rounds": sorted(rounds),
            "sessions": sorted(sessions),
            "bytes": total_bytes,
        }

    def _show_season_rounds_detail(self, summary: dict[str, Any]) -> None:
        """Render a per-round session breakdown for a single collected season."""
        import apexgrid.cli.menu as menu_mod

        by_round: dict[int, list[str]] = {}
        other_files: list[str] = []
        for f in summary["files"]:
            m = re.search(r"_round_(\d+)_(.+)\.csv$", f.name)
            if m:
                by_round.setdefault(int(m.group(1)), []).append(m.group(2).upper())
            else:
                other_files.append(f.name)

        print_header(f"Season {summary['year']} — Round Breakdown")
        if by_round:
            rows = [
                [f"R{rnd:02d}", ", ".join(sorted(sess_list)), str(len(sess_list))]
                for rnd, sess_list in sorted(by_round.items())
            ]
            print_table(["Round", "Sessions", "CSV Files"], rows, align_right=[False, False, True])
        if other_files:
            print_info(f"Other CSV files: {len(other_files)}")
        menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)

    def _inspect_data_inventory(self) -> None:
        import shutil

        import apexgrid.cli.menu as menu_mod

        raw_season_root = self.loader.raw_data_dir / "season"
        raw_tracks = self.loader.raw_data_dir / "tracks"

        while True:
            clear_screen()
            print_banner(season=get_active_season(), status_text="Dataset Inventory")
            print_header("Dataset Inventory")

            season_dirs = (
                sorted(
                    [d for d in raw_season_root.iterdir() if d.is_dir() and d.name.isdigit()],
                    key=lambda d: int(d.name),
                    reverse=True,
                )
                if raw_season_root.exists()
                else []
            )
            summaries = {s["year"]: s for s in (self._summarize_season_dir(d) for d in season_dirs)}

            print(f"{Colors.BOLD}Collected Seasons:{Colors.RESET}")
            if summaries:
                rows = [
                    [
                        str(s["year"]),
                        str(len(s["rounds"])),
                        str(len(s["files"])),
                        ", ".join(s["sessions"]) or "-",
                        self._format_bytes(s["bytes"]),
                    ]
                    for s in summaries.values()
                ]
                print_table(
                    ["Season", "Rounds", "CSV Files", "Sessions", "Size"],
                    rows,
                    align_right=[True, True, True, False, True],
                )
            else:
                print("  (No collected season directories found)\n")

            if raw_tracks.exists():
                non_empty_tracks = []
                for d in sorted(p for p in raw_tracks.iterdir() if p.is_dir()):
                    c_files = list(d.rglob("*.csv"))
                    if c_files:
                        non_empty_tracks.append((d.name, len(c_files)))
                if non_empty_tracks:
                    print(f"{Colors.BOLD}Track-Specific Directories:{Colors.RESET}")
                    for t_name, count in non_empty_tracks:
                        print(f"    - {t_name:<18} ({count} CSV files)")
                    print()

            if not summaries:
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

            action = menu_mod.prompt_str(
                "Action — [V] View season rounds, [D] Delete a season, or [Enter] Back",
                default="",
                allow_empty=True,
            ).strip().lower()

            if action in {"", "0", "b", "back"}:
                return
            if action == "v":
                yr = menu_mod.prompt_int(
                    "Enter season year to inspect",
                    min_val=1950,
                    max_val=max(summaries),
                    default=next(iter(summaries)),
                )
                if yr in summaries:
                    self._show_season_rounds_detail(summaries[yr])
                else:
                    print_warning(f"No collected data found for season {yr}.")
                    menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
            elif action == "d":
                yr = menu_mod.prompt_int(
                    "Enter season year to delete",
                    min_val=1950,
                    max_val=max(summaries),
                    default=next(iter(summaries)),
                )
                target = summaries.get(yr)
                if target is None:
                    print_warning(f"No collected data found for season {yr}.")
                    menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
                    continue
                n_files = len(target["files"])
                size_str = self._format_bytes(target["bytes"])
                if menu_mod.prompt_confirm(
                    f"Delete all {n_files} CSV files ({size_str}) for season {yr} ({target['path']})?",
                    default=False,
                ):
                    shutil.rmtree(target["path"], ignore_errors=False)
                    print_success(f"Deleted season {yr} ({n_files} CSV files removed).")
                else:
                    print_info("Deletion cancelled.")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
            else:
                print_warning("Invalid option. Enter V, D, or press Enter to go back.")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_full_season_collector(self) -> None:
        import apexgrid.cli.menu as menu_mod

        print_header("Collect Entire Season (FastF1)")
        default = get_active_season()
        year = menu_mod.prompt_int("Enter Season Year", min_val=1950, max_val=default, default=default)
        if year is None:
            return
        session_mode = self._prompt_session_collection_mode()
        force = menu_mod.prompt_confirm("Force redownload of existing session files?", default=False)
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
        menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_track_collector(self) -> None:
        import apexgrid.cli.menu as menu_mod

        print_header("Collect Circuit Weekend Sessions (FastF1)")
        t_key = menu_mod.prompt_str("Enter circuit key (e.g. austin, sepang, baku)", default="austin")
        if t_key not in self.tracks_cfg:
            print_error(f"Track '{t_key}' not in configuration.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        default = get_active_season()
        year = menu_mod.prompt_int("Enter Year", min_val=1950, max_val=default, default=default)
        if year is None:
            return
        session_mode = self._prompt_session_collection_mode()
        force = menu_mod.prompt_confirm("Force refresh cache?", default=False)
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
        menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_season_collector(self) -> None:
        import apexgrid.cli.menu as menu_mod

        print_header("Collect Season Rounds (FastF1)")
        default = get_active_season()
        year = menu_mod.prompt_int("Enter Year", min_val=1950, max_val=default, default=default)
        if year is None:
            return
        rounds_str = menu_mod.prompt_str("Enter round numbers separated by space (or 'all' for entire season)", default="all")
        if rounds_str.strip().lower() in ("all", "*", ""):
            r_list = None
        else:
            try:
                r_list = [int(x) for x in rounds_str.split()]
            except ValueError:
                print_error("Invalid round numbers.")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

        session_mode = self._prompt_session_collection_mode()
        force = menu_mod.prompt_confirm("Force redownload?", default=False)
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
        menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def _run_historical_circuit_collector(self) -> None:
        import apexgrid.cli.menu as menu_mod
        from apexgrid.data.collect_track import collect_historical_track_data, format_year_range

        clear_screen()
        print_banner(season=get_active_season())
        print_header("HISTORICAL CIRCUIT DATA COLLECTION")

        circuits = []
        for k, info in self.tracks_cfg.items():
            d_name = info.get("display_name", k.title())
            hist_years = info.get("historical_years", [])
            hist_avail = info.get("historical_data_available", False)
            circuits.append((k, d_name, hist_years, hist_avail))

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

        selection_str = menu_mod.prompt_str(
            "Select circuit numbers separated by space (e.g. '1 3 5', or 'all')",
            default="0",
        )
        if selection_str.strip() == "0":
            return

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
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        print(f"\n{Colors.BOLD}Selected Circuits ({len(selected_circuits)}):{Colors.RESET}")
        for k, d_name in selected_circuits:
            print(f"  - {d_name} ({k})")

        force = menu_mod.prompt_confirm("\nForce re-download existing files?", default=False)
        print_info(f"\nStarting historical collection for {len(selected_circuits)} circuit(s)...")

        all_results = []
        for k, d_name in selected_circuits:
            print(f"\n{format_menu_divider(f'Processing {d_name} ({k})', 'bold #00B4D8')}")
            try:
                res = collect_historical_track_data(
                    track_id=k,
                    force=force,
                    tracks_config=self.tracks_cfg,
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
        menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def _audit_data_integrity(self) -> None:
        import apexgrid.cli.menu as menu_mod
        from apexgrid.data.calendar_service import CalendarUnavailableError
        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        print_header("Dataset Integrity & Anti-Leakage Audit")
        active_year = get_active_season()
        def_k, _ = self._get_default_circuit_for_season(active_year)
        def_k = def_k or ""
        t_key = menu_mod.prompt_str("Enter circuit key to audit against", default=def_k)
        try:
            event = self.calendar_service.get_event_by_circuit(active_year, t_key)
        except CalendarUnavailableError as exc:
            print_error(f"Unable to resolve the {active_year} calendar: {exc}")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if event is None:
            print_error(f"Circuit '{t_key}' is not in the {active_year} season schedule.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return
        t_key = event.circuit_key or resolve_circuit_key(t_key) or t_key.lower().strip()
        track_info = self.tracks_cfg.get(t_key, {})
        pipeline = self._get_pipeline()
        r_num = event.round_number
        if r_num <= 1:
            print_warning(f"Data integrity audit requires at least 1 prior completed round (target is Round {r_num}).")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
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
            train_rounds=train_rounds,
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
        menu_mod.prompt_str("\nPress [Enter] to continue", allow_empty=True)

    def _browse_session_availability_by_year(self) -> None:
        """
        Dataset Availability Explorer (Option 7):
        Step 1: Enter Year (1950-Present).
        Step 2: Display Circuit List with championship round numbers.
        Step 3: Display Session Availability for selected circuit in chronological order.
        """
        import apexgrid.cli.menu as menu_mod

        while True:
            active_year = get_active_season()
            clear_screen()
            print_banner(season=active_year)
            print_header("Dataset Availability Explorer")
            print(f"Enter Year (1950-{active_year}):\n")
            print("  (Enter 0 or press [Enter] to return to menu)\n")

            year_raw = menu_mod.prompt_str(f"Enter Year (1950-{active_year})", default=None, allow_empty=True)
            if not year_raw or year_raw.strip() == "0" or year_raw.strip().lower() in ("back", "exit", "b", "q"):
                break

            try:
                year = int(year_raw.strip())
            except ValueError:
                print_warning(f"Invalid year '{year_raw}'. Please enter a 4-digit championship year between 1950 and {active_year}.")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            if year < 1950 or year > active_year:
                print_warning(f"Year {year} is out of championship calendar range (1950-{active_year}).")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            events = self._get_calendar_events_for_year(year)
            if not events:
                print_warning(f"No championship rounds found or calendar unavailable for season {year}.")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            nav = self._display_circuit_list_and_select(year, events)
            if nav == "main_menu":
                break

    def _display_circuit_list_and_select(self, year: int, events: List[Any]) -> str:
        """
        Step 2: Displays the circuit list for the selected year and prompts for round selection.
        """
        import apexgrid.cli.menu as menu_mod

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

            round_input = menu_mod.prompt_str("Enter Round Number to inspect", default=None, allow_empty=True)
            if not round_input or round_input.strip() == "0" or round_input.strip().lower() in ("back", "b"):
                return "back"

            try:
                selected_round = int(round_input.strip())
            except ValueError:
                print_warning(f"Invalid input '{round_input}'. Please enter a valid round number from the list above.")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            if selected_round not in events_by_round:
                print_warning(f"Round {selected_round} is not on the {year} championship calendar.")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
                continue

            ev = events_by_round[selected_round]
            nav = self._display_round_session_availability(ev, year)
            if nav == "main_menu":
                return "main_menu"

    def _display_round_session_availability(self, ev: Any, year: int) -> str:
        """
        Step 3: Displays session availability for the selected event in chronological order.
        """
        import pandas as pd

        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=year)
        ev_title = (ev.event_name or ev.circuit_name or f"Round {ev.round_number}").upper()
        print_header(f"{ev_title} – {year}")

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

        choice = menu_mod.prompt_choice("Select option", ["1", "0"], default="1")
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
        """Determines availability status ('YES', 'NO', 'FUTURE', 'UNKNOWN') for a session."""
        import pandas as pd

        from apexgrid.data.calendar_service import CalendarUnavailableError
        from apexgrid.data.session_validation import validate_session_csv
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
        for base_dir in [
            self.loader.raw_data_dir / "season" / str(year),
            self.loader.processed_data_dir / "season" / str(year),
        ]:
            for alias in slug_aliases:
                candidate_paths.append(base_dir / f"{year}_round_{round_num}_{alias}.csv")
                candidate_paths.append(base_dir / f"{year}_r{round_num}_{alias}.csv")
                candidate_paths.append(base_dir / f"round_{round_num}_{alias}.csv")

        c_keys = []
        if circuit_key:
            c_keys.append(circuit_key)
        resolved_ev = resolve_circuit_key(event_name) if event_name else None
        if resolved_ev and resolved_ev not in c_keys:
            c_keys.append(resolved_ev)
        resolved_circ = resolve_circuit_key(circuit_name) if circuit_name else None
        if resolved_circ and resolved_circ not in c_keys:
            c_keys.append(resolved_circ)

        if not c_keys:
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

        for p in candidate_paths:
            if p.exists() and p.is_file():
                valid, _ = validate_session_csv(p, slug)
                if valid:
                    return "YES"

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
        """Retrieves normalized CalendarEvent objects for the given year."""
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
