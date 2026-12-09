"""Output inspection, post-race evaluation, system health, and configuration screens."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List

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

    def menu_view_outputs(self) -> None:
        import apexgrid.cli.menu as menu_mod

        while True:
            clear_screen()
            print_banner(season=get_active_season())
            print_header("Inspect Saved Predictions & Reports")
            out_root = self.data_manager.outputs_dir
            if not out_root.exists():
                print_warning("No outputs/ directory detected.")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

            track_dirs = sorted([d.name for d in out_root.iterdir() if d.is_dir()])
            if not track_dirs:
                print_info("No track-specific output folders found in outputs/.")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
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

            c = menu_mod.prompt_choice(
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
        import apexgrid.cli.menu as menu_mod

        while True:
            clear_screen()
            print_header(f"Artifacts: {track_dir.name.upper()}", str(track_dir))
            files = sorted(track_dir.glob("*.*"), key=lambda p: (-p.stat().st_mtime, p.name))
            if not files:
                print("  (Empty directory)\n")
                menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
                return

            def _render_track_files(files: List[Path] = files) -> None:
                clear_screen()
                print_header(f"Artifacts: {track_dir.name.upper()}", str(track_dir))
                for i, f in enumerate(files, start=1):
                    sz = f"{f.stat().st_size / 1024:.1f} KB"
                    print(f"  {i:>2}. {f.name:<45} [{sz}]")
                print("\n   0. Back\n")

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

    def menu_evaluate_prediction(self) -> None:
        import apexgrid.cli.menu as menu_mod

        clear_screen()
        print_banner(season=get_active_season())
        print_header("Out-of-Sample Race Prediction Evaluation")
        print("Select a previously generated prediction CSV to evaluate against official race results.\n")

        out_root = self.root_dir / "outputs"
        pred_files = sorted(out_root.rglob("*_predictions.csv"))
        if not pred_files:
            print_warning("No saved prediction CSV files found in outputs/.")
            menu_mod.prompt_str("Press [Enter] to return", allow_empty=True)
            return

        for idx, pf in enumerate(pred_files, start=1):
            rel = pf.relative_to(out_root)
            print(f"  {idx:>2}. {str(rel)}")
        print("\n   0. Cancel / Back\n")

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

        actual_df = self.loader.load_target_race(track_folder, year=year)
        if actual_df is None or actual_df.empty:
            print_warning(f"Official race results not found for {track_folder.title()} {year}.")
            if menu_mod.prompt_confirm("Attempt to collect official race results via FastF1?", default=True):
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
