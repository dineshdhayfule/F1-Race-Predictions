"""Output inspection, post-race evaluation, system health, and configuration screens."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

from apexgrid.cli.terminal_ui import (
    HAS_RICH,
    Colors,
    _supports_color,
    clear_screen,
    get_console,
    get_terminal_width,
    paginate_text,
    print_banner,
    print_error,
    print_header,
    print_info,
    print_table,
    print_warning,
)
from apexgrid.utils.paths import get_cache_dir, resolve_config_file
from apexgrid.utils.season_utils import get_active_season


class EvaluationOutputsMixin:
    """Mixin providing saved-output browsing, evaluation, health, and config screens."""

    if TYPE_CHECKING:
        root_dir: Path
        tracks_cfg: Dict[str, Any]
        model_cfg: Dict[str, Any]
        data_manager: Any
        loader: Any
        calendar_service: Any

        def _get_pipeline(self) -> Any: ...

    def _view_markdown_file(self, path: Path) -> None:
        import apexgrid.cli.menu as menu_mod

        if not path.exists():
            print_warning(f"File not found: {path}")
            return
        content = path.read_text(encoding="utf-8", errors="replace")
        console = get_console()
        if HAS_RICH and console and _supports_color():
            from rich.markdown import Markdown
            from rich.panel import Panel

            console.print(Panel(Markdown(content), title=f"[bold #00B4D8]{path.name}[/]", border_style="#00B4D8"))
            menu_mod.prompt_str("\nPress [Enter] to continue", allow_empty=True)
        else:
            print_header(f"File Preview: {path.name}")
            paginate_text(content)

    def _resolve_round_map(self, year: int) -> dict[str, int]:
        """Map canonical track keys to championship round numbers for a season."""
        round_map: dict[str, int] = {}
        cal_svc = getattr(self, "calendar_service", None)
        if cal_svc is None:
            return round_map
        try:
            events = cal_svc.get_season_schedule(year)
        except Exception:
            return round_map

        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        for ev in events or []:
            rnd = getattr(ev, "round_number", None)
            if rnd is None:
                continue
            for cand in (getattr(ev, "circuit_key", None), getattr(ev, "event_name", None), getattr(ev, "location", None)):
                if cand:
                    key = resolve_circuit_key(str(cand))
                    if key:
                        round_map.setdefault(key, int(rnd))
                        break
        return round_map

    @staticmethod
    def _extract_file_years(files: List[Path]) -> List[int]:
        """Extract sorted unique 4-digit season years from artifact filenames."""
        years: set[int] = set()
        for f in files:
            for m in re.findall(r"(?:^|_)(19\d{2}|20\d{2})(?:_|$)", f.stem):
                years.add(int(m))
        return sorted(years)

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        """Format a byte count into a human-readable KB/MB string."""
        if num_bytes >= 1024 * 1024:
            return f"{num_bytes / (1024 * 1024):.2f} MB"
        return f"{max(1, num_bytes // 1024)} KB" if num_bytes > 0 else "0 KB"

    def _collect_outputs_by_season(self, out_root: Path) -> dict[int, dict[str, list[Path]]]:
        """Group saved output files under outputs/<track>/ by season year and track."""
        by_season: dict[int, dict[str, list[Path]]] = {}
        if not out_root.exists():
            return by_season
        for track_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
            for f in track_dir.glob("*.*"):
                years = self._extract_file_years([f])
                yr = years[-1] if years else 0
                by_season.setdefault(yr, {}).setdefault(track_dir.name, []).append(f)
        return by_season

    def _browse_season_circuits(self, out_root: Path, year: int, tracks_map: dict[str, list[Path]]) -> None:
        """Show round-sorted circuits that have saved artifacts for a given season."""
        from datetime import datetime

        import apexgrid.cli.menu as menu_mod

        round_map = self._resolve_round_map(year) if year > 0 else {}
        track_names = sorted(tracks_map.keys(), key=lambda td: (round_map.get(td, 999), td))

        def _render_season_circuits() -> None:
            clear_screen()
            label = f"Season {year}" if year > 0 else "Unscoped"
            print_banner(season=get_active_season())
            print_header(f"Saved Predictions & Reports — {label}")
            rows = []
            for i, td in enumerate(track_names, start=1):
                files = tracks_map[td]
                rnd = round_map.get(td)
                rnd_str = f"R{rnd:02d}" if rnd is not None else "-"
                latest = max((f.stat().st_mtime for f in files), default=0.0)
                updated = datetime.fromtimestamp(latest).strftime("%Y-%m-%d %H:%M") if latest else "-"
                rows.append([str(i), rnd_str, td.replace("_", " ").title(), str(len(files)), updated])
            print_table(
                ["#", "Round", "Circuit", "Artifacts", "Last Updated"],
                rows,
                align_right=[True, False, False, True, False],
            )
            print("  0. Back to Seasons\n")

        while True:
            _render_season_circuits()
            c = menu_mod.prompt_choice(
                "Select circuit folder",
                [str(i) for i in range(1, len(track_names) + 1)] + ["0"],
                default="1",
                on_resize=lambda _sz: _render_season_circuits(),
            )
            if c == "0":
                return
            selected_track = track_names[int(c) - 1]
            self._browse_track_outputs(out_root / selected_track, year_filter=year)

    def menu_view_outputs(self) -> None:
        from datetime import datetime

        import apexgrid.cli.menu as menu_mod

        while True:
            active_year = get_active_season()
            out_root = self.data_manager.outputs_dir
            by_season = self._collect_outputs_by_season(out_root)

            clear_screen()
            print_banner(season=active_year)
            print_header("Inspect Saved Predictions & Reports")

            if not by_season:
                print_info("No saved prediction artifacts found in outputs/.")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

            sorted_years = sorted(by_season.keys(), reverse=True)
            rows = []
            for yr in sorted_years:
                tracks_map = by_season[yr]
                all_files = [f for flist in tracks_map.values() for f in flist]
                total_bytes = sum(f.stat().st_size for f in all_files if f.exists())
                latest = max((f.stat().st_mtime for f in all_files), default=0.0)
                updated = datetime.fromtimestamp(latest).strftime("%Y-%m-%d %H:%M") if latest else "-"
                rows.append([
                    str(yr) if yr > 0 else "-",
                    str(len(tracks_map)),
                    str(len(all_files)),
                    self._format_bytes(total_bytes),
                    updated,
                ])

            print(f"{Colors.BOLD}Saved Output Seasons:{Colors.RESET}")
            print_table(
                ["Season", "Circuits", "Artifacts", "Size", "Last Updated"],
                rows,
                align_right=[True, True, True, True, False],
            )

            action = menu_mod.prompt_str(
                "Action — [V] View season circuits, or [Enter] Back",
                default="",
                allow_empty=True,
            ).strip().lower()

            if action in {"", "0", "b", "back"}:
                return
            valid_years = [y for y in sorted_years if y > 0]
            default_yr = valid_years[0] if valid_years else sorted_years[0]
            if action == "v":
                yr_opt = (
                    menu_mod.prompt_int(
                        "Enter season year to view",
                        min_val=1950,
                        max_val=max(valid_years),
                        default=default_yr,
                    )
                    if valid_years
                    else 0
                )
                if yr_opt is not None and yr_opt in by_season:
                    self._browse_season_circuits(out_root, yr_opt, by_season[yr_opt])
                else:
                    print_warning(f"No saved outputs found for season {yr_opt}.")
                    menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)
            else:
                print_warning("Invalid option. Enter V or press Enter to go back.")
                menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def _browse_track_outputs(self, track_dir: Path, year_filter: int | None = None) -> None:
        import apexgrid.cli.menu as menu_mod

        while True:
            raw_files = list(track_dir.glob("*.*"))
            if year_filter is not None and year_filter > 0:
                raw_files = [f for f in raw_files if year_filter in self._extract_file_years([f])]
            if not raw_files:
                clear_screen()
                print_header(f"Artifacts: {track_dir.name.upper()}", str(track_dir))
                print("  (Empty directory)\n")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

            def _file_sort_key(p: Path) -> tuple[int, float, str]:
                years = self._extract_file_years([p])
                yr = years[-1] if years else 0
                return (-yr, -p.stat().st_mtime, p.name)

            files = sorted(raw_files, key=_file_sort_key)

            def _render_track_files(files: List[Path] = files) -> None:
                clear_screen()
                title = (
                    f"Artifacts: {track_dir.name.upper()} ({year_filter})"
                    if year_filter and year_filter > 0
                    else f"Artifacts: {track_dir.name.upper()}"
                )
                print_header(title, str(track_dir))
                rows = []
                for i, f in enumerate(files, start=1):
                    years = self._extract_file_years([f])
                    yr_str = str(years[-1]) if years else "-"
                    sz = f"{f.stat().st_size / 1024:.1f} KB"
                    rows.append([str(i), yr_str, f.name, sz])
                print_table(["#", "Season", "File", "Size"], rows, align_right=[True, True, False, True])
                print("   0. Back\n")

            _render_track_files()

            c = menu_mod.prompt_choice(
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
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)

    def _view_csv_file(self, path: Path) -> None:
        import pandas as pd

        import apexgrid.cli.menu as menu_mod

        try:
            df = pd.read_csv(path)
            print_header(f"Table Preview: {path.name}", f"{len(df)} rows, {len(df.columns)} columns")
            cols = [
                c
                for c in [
                    "PredictedPosition",
                    "Position",
                    "Abbreviation",
                    "TeamName",
                    "ActualStartingGrid",
                    "ExpectedFinish",
                    "WinProbability",
                    "Top3Probability",
                    "PointsProbability",
                    "ActualFinish",
                ]
                if c in df.columns
            ]
            if not cols:
                cols = list(df.columns[:7])
            sub = df[cols]
            rows = sub.values.tolist()
            print_table(cols, rows)
        except Exception as e:
            print_error(f"Could not load CSV: {e}")
        menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)

    @staticmethod
    def _parse_prediction_filename(pf: Path) -> tuple[str, str, str]:
        """Extract (track, year, stage) display labels from a prediction CSV filename."""
        stem = pf.stem
        year_m = re.search(r"(?:^|_)(19\d{2}|20\d{2})(?:_|$)", stem)
        year = year_m.group(1) if year_m else "-"
        track = pf.parent.name.replace("_", " ").title()
        stage = "-"
        if year_m:
            after_year = stem[year_m.end():].removesuffix("_predictions").strip("_")
            if after_year:
                stage = after_year.upper()
        return track, year, stage

    def menu_evaluate_prediction(self) -> None:
        from datetime import datetime

        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season())
        print_header("Out-of-Sample Race Prediction Evaluation")
        print("Select a previously generated race prediction CSV to evaluate against official race results.\n")

        out_root = self.root_dir / "outputs"
        pred_files = sorted(
            (
                p
                for p in out_root.rglob("*_predictions.csv")
                if not p.name.endswith("_qualifying_predictions.csv")
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not pred_files:
            print_warning("No saved race prediction CSV files found in outputs/.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        rows = []
        for idx, pf in enumerate(pred_files, start=1):
            track, year, stage = self._parse_prediction_filename(pf)
            mtime = datetime.fromtimestamp(pf.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            rows.append([str(idx), track, year, stage, mtime])
        print_table(
            ["#", "Track", "Year", "Stage", "Saved"],
            rows,
            align_right=[True, False, True, False, False],
        )
        print("   0. Cancel / Back\n")

        c = menu_mod.prompt_choice("Select prediction file to evaluate", [str(i) for i in range(1, len(pred_files) + 1)] + ["0"], default="1")
        if c == "0":
            return

        target_csv = pred_files[int(c) - 1]
        self._evaluate_saved_prediction_file(target_csv)

    def _evaluate_saved_prediction_file(self, pred_csv_path: Path) -> None:
        import pandas as pd

        import apexgrid.cli.menu as menu_mod
        from apexgrid.data.calendar_service import CalendarUnavailableError

        print_info(f"Loading forecast from {pred_csv_path.name}...")
        try:
            pred_df = pd.read_csv(pred_csv_path)
        except Exception as e:
            print_error(f"Failed to read CSV: {e}")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        track_folder = pred_csv_path.parent.name
        if track_folder not in self.tracks_cfg:
            prefix = pred_csv_path.stem.split("_")[0].lower()
            if prefix in self.tracks_cfg:
                track_folder = prefix

        year_match = re.search(r"(?:^|_)(19\d{2}|20\d{2})(?:_|$)", pred_csv_path.stem)
        year = int(year_match.group(1)) if year_match else get_active_season()

        resolved_round = None
        try:
            event = self.calendar_service.get_event_by_circuit(year, track_folder)
            resolved_round = getattr(event, "round_number", None) if event is not None else None
        except CalendarUnavailableError:
            event = None

        actual_df = self.loader.load_target_race(track_folder, year=year, round_num=resolved_round)
        if actual_df is None or actual_df.empty:
            print_warning(f"Official race results not found for {track_folder.title()} {year}.")
            if menu_mod.prompt_confirm("Attempt to collect official race results via FastF1?", default=True):
                if event is None:
                    try:
                        event = self.calendar_service.get_event_by_circuit(year, track_folder)
                    except CalendarUnavailableError as exc:
                        print_error(f"Calendar unavailable for {year}; cannot resolve the event: {exc}")
                        event = None
                if event is not None:
                    from apexgrid.data.collect_season import collect_season_data

                    collect_season_data(year=year, rounds=[event.round_number])
                    actual_df = self.loader.load_target_race(track_folder, year=year, round_num=event.round_number)
                else:
                    print_error(f"Could not resolve {track_folder} to a round in the {year} calendar.")

        if actual_df is None or actual_df.empty:
            print_error(f"Cannot evaluate: official race results unavailable for {track_folder.title()}.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        if "Abbreviation" not in pred_df.columns and "Driver" in pred_df.columns:
            pred_df = pred_df.rename(columns={"Driver": "Abbreviation"})
        if "Abbreviation" not in actual_df.columns and "Driver" in actual_df.columns:
            actual_df = actual_df.rename(columns={"Driver": "Abbreviation"})
        if "Abbreviation" not in pred_df.columns or "Abbreviation" not in actual_df.columns:
            print_error("Cannot evaluate: 'Abbreviation' column is missing from forecast or actual race results.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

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
        menu_mod.prompt_str("Press [Enter] to continue", allow_empty=True)

    def menu_system_health(self) -> None:
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season())
        print_header("System Health & Data Readiness")

        print(f"{Colors.BOLD}Environment & Core Dependencies:{Colors.RESET}")
        menu_mod.print_success(f"Python Runtime: {sys.version.split()[0]} ({sys.platform})")
        for pkg in ["pandas", "numpy", "scipy", "sklearn", "xgboost", "fastf1", "pytest"]:
            try:
                mod = __import__(pkg)
                ver = getattr(mod, "__version__", "installed")
                menu_mod.print_success(f"Library {pkg:<12}: {ver}")
            except ImportError:
                print_error(f"Library {pkg:<12}: NOT INSTALLED")

        print(f"\n{Colors.BOLD}Configuration Files:{Colors.RESET}")
        for c_file in ["tracks.json", "model_config.json", "settings.json"]:
            p = resolve_config_file(c_file, self.root_dir)
            if p.exists():
                menu_mod.print_success(f"Config '{c_file}' present ({p.stat().st_size} bytes).")
            else:
                print_error(f"Config '{c_file}' missing.")

        print(f"\n{Colors.BOLD}Pipeline Modules:{Colors.RESET}")
        try:
            self._get_pipeline()
            menu_mod.print_success("RacePredictionPipeline initialized without errors.")
        except Exception as e:
            print_error(f"RacePredictionPipeline import failure: {e}")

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
                menu_mod.print_success(f"Directory '{d_name}' accessible.")
            else:
                print_warning(f"Directory '{d_name}' not yet created.")
        fastf1_state = "enabled in this process" if cache_status["fastf1_active"] else "not enabled in this process"
        print_info(f"FastF1 cache: {fastf1_state} ({cache_status['namespaces']['fastf1']['file_count']} files).")
        for namespace in ("calendar", "grids"):
            details = cache_status["namespaces"][namespace]
            state = "populated" if details["file_count"] else "empty"
            print_info(f"{namespace.title()} disk cache: {state} ({details['file_count']} files).")

        menu_mod.prompt_str("\nPress [Enter] to return to Main Menu", allow_empty=True)

    def menu_configuration(self) -> None:
        import apexgrid.cli.menu as menu_mod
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
        menu_mod.prompt_str("Press [Enter] to return to Main Menu", allow_empty=True)
