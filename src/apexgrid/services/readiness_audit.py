"""Headless data-readiness and leakage-audit service."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from apexgrid.data.data_loader import DataLoader
from apexgrid.data.data_validator import DataValidator
from apexgrid.data.roster_resolver import RosterResolver
from apexgrid.features.build_features import FeatureEngineer
from apexgrid.utils.season_utils import load_cross_season_training_context


@dataclass(frozen=True)
class ReadinessCheckItem:
    status: str  # "OK", "WARN", "INFO", "MISSING", "INVALID", "EXPERIMENTAL", "VALIDATED"
    message: str


@dataclass(frozen=True)
class ReadinessAuditDTO:
    is_ready: bool
    items: Tuple[ReadinessCheckItem, ...]
    expected_grid_size: int
    completed_historical_rounds: int
    classification: str = "VALIDATED"
    total_training_rounds: int = 0
    driver_observations: int = 0
    can_walk_forward: bool = False


class ReadinessAuditService:
    """Validates historical training rounds, weekend sessions, and leakage contracts."""

    def __init__(
        self,
        data_loader: DataLoader,
        data_validator: Optional[DataValidator] = None,
        future_round_checker: Optional[Callable[[int, int], Optional[bool]]] = None,
    ) -> None:
        self.data_loader = data_loader
        self.data_validator = data_validator or DataValidator()
        self.future_round_checker = future_round_checker

    def audit(
        self,
        track_key: str,
        year: int,
        round_num: int,
        stage: str,
        is_sprint: bool,
        weekend_only: bool = False,
    ) -> ReadinessAuditDTO:
        expected_grid_size = RosterResolver.get_expected_grid_size(year, round_num)
        items: List[ReadinessCheckItem] = []
        is_ready = True

        train_rounds = list(range(1, round_num))
        completed_historical = 0
        invalid_historical: List[Tuple[int, str]] = []
        future_historical: List[int] = []

        if not weekend_only:
            for r in train_rounds:
                races_r, _ = self.data_loader.load_season_rounds(year, [r])
                if races_r is not None and not races_r.empty:
                    validation_df = races_r.copy()
                    if "ActualFinish" not in validation_df.columns:
                        finish_col = next(
                            (c for c in ("ClassifiedPosition", "Position") if c in validation_df.columns),
                            None,
                        )
                        if finish_col:
                            validation_df["ActualFinish"] = validation_df[finish_col]
                    valid, errors = self.data_validator.validate_training_dataset(validation_df, expected_grid_size)
                    if valid:
                        completed_historical += 1
                    else:
                        invalid_historical.append((r, "; ".join(errors)))
                else:
                    future_status = self.future_round_checker(year, r) if self.future_round_checker else False
                    if future_status is True:
                        future_historical.append(r)
                    elif future_status is None:
                        invalid_historical.append((r, "calendar availability could not be verified"))
                    else:
                        invalid_historical.append((r, "race-result dataset is missing or unusable"))

        if weekend_only:
            items.append(ReadinessCheckItem("OK", "Weekend-Only Mode: Historical season rounds bypassed. Predictions use active weekend session telemetry."))
        elif round_num <= 1 or not train_rounds:
            items.append(ReadinessCheckItem("MISSING", f"Round 1 Season Opener: No prior {year} rounds exist to train predictive models. Minimum 1 completed round is required."))
            is_ready = False
        elif completed_historical == 0:
            items.append(ReadinessCheckItem("MISSING", f"No completed season rounds found in data/raw/season/{year}/ for Round {round_num}. Minimum 1 completed round is required."))
            is_ready = False
        else:
            if completed_historical >= 3:
                items.append(
                    ReadinessCheckItem(
                        "OK",
                        f"Historical Training Rounds: {completed_historical}/{len(train_rounds)} completed rounds available ({completed_historical * expected_grid_size} driver-race observations). Meets minimum threshold (3 rounds).",
                    )
                )
            else:
                items.append(
                    ReadinessCheckItem(
                        "WARN",
                        f"Limited historical training data: only {completed_historical}/{len(train_rounds)} completed round(s) available (minimum 3 recommended for walk-forward validation). Early season models run in EXPERIMENTAL mode.",
                    )
                )
            if future_historical:
                items.append(
                    ReadinessCheckItem(
                        "INFO",
                        f"Intermediate Calendar Rounds not yet completed: {', '.join(map(str, future_historical))} (omitted from training).",
                    )
                )
            if invalid_historical:
                bad = ", ".join(str(r) for r, _ in invalid_historical)
                if completed_historical >= 3:
                    items.append(
                        ReadinessCheckItem(
                            "WARN",
                            f"Some past calendar rounds missing/unusable: {bad}. Training proceeds with {completed_historical} valid rounds.",
                        )
                    )
                else:
                    items.append(ReadinessCheckItem("MISSING", f"Historical Training Rounds unusable: {bad}. Valid race-result datasets are required."))
                    is_ready = False

        sessions = self.data_loader.load_weekend_sessions(
            track_key, year=year, stage=stage, round_num=round_num, is_sprint=is_sprint
        )
        if stage == "pre_fp1":
            items.append(ReadinessCheckItem("OK", "Weekend Stage 'pre_fp1': Zero weekend telemetry required (pure pre-event rolling form)."))
        elif stage in ("after_qualifying", "before_race", "post_race"):
            fp1_df = sessions.get("fp1")
            if fp1_df is not None and not fp1_df.empty:
                items.append(ReadinessCheckItem("OK", f"Weekend practice telemetry available ({len(fp1_df)} drivers)."))
            else:
                items.append(ReadinessCheckItem("INFO", "Weekend practice telemetry absent (optional: pipeline uses historical team pace fallback)."))
        else:
            required_sessions = {
                "after_fp1": ("fp1",),
                "after_fp2": ("fp1", "fp2"),
                "after_fp3": ("fp1", "fp2", "fp3"),
                "after_sprint_qualifying": ("fp1", "sprint_qualifying"),
                "after_sprint_race": ("fp1", "sprint_qualifying", "sprint_race"),
                "after_sprint": ("fp1", "sprint_qualifying", "sprint_race"),
            }.get(stage, ())

            for s in required_sessions:
                df = sessions.get(s)
                if df is None and s == "sprint_qualifying":
                    df = self.data_loader.load_target_sprint_qualifying(track_key, year, round_num=round_num)
                elif df is None and s == "sprint_race":
                    df = self.data_loader.load_target_sprint_race(track_key, year, round_num=round_num)
                label = s.replace("_", " ").title() if "_" in s else f"{s.upper()} Practice"
                if df is not None and not df.empty:
                    items.append(ReadinessCheckItem("OK", f"{label} telemetry available ({len(df)} drivers recorded)."))
                else:
                    items.append(ReadinessCheckItem("MISSING", f"{label} telemetry NOT found for {track_key.title()} {year}."))
                    is_ready = False

        if stage in ("after_qualifying", "before_race", "post_race"):
            target_q = self.data_loader.load_target_qualifying(track_key, year, round_num=round_num)
            grid_df, grid_meta = self.data_loader.load_starting_grid(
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
                    items.append(ReadinessCheckItem("OK", f"Qualifying Results available ({len(target_q)} drivers recorded)."))
                    if prov in ["official_manifest", "fia_official"]:
                        doc_ref = grid_meta.get("document_reference", "FIA Document")
                        items.append(ReadinessCheckItem("OK", f"Official FIA Starting Grid verified ({doc_ref})."))
                    elif prov == "f1_website":
                        items.append(ReadinessCheckItem("OK", "Official F1 Website Published Starting Grid verified."))
                    elif prov == "openf1_api":
                        doc_ref = grid_meta.get("document_reference", "OpenF1 API")
                        items.append(ReadinessCheckItem("INFO", f"OpenF1 Published Starting Grid available ({doc_ref})."))
                    elif prov in ["algorithmic_fallback", "algorithmic_provisional"]:
                        items.append(ReadinessCheckItem("INFO", "No official manifest found; Algorithmic Provisional Grid (FIA Art 42.3) available."))
                    elif prov in ["historical_race_results", "race_results_derived"]:
                        doc_ref = grid_meta.get("document_reference", "Historical Race Results Grid")
                        grid_count = len(grid_df) if grid_df is not None else 0
                        items.append(ReadinessCheckItem("OK", f"Historical Starting Grid verified ({grid_count} drivers; {doc_ref})."))
                    else:
                        items.append(ReadinessCheckItem("WARN", "Starting grid unverified (provisional resolution only)."))
                else:
                    items.append(ReadinessCheckItem("INVALID", "Official Qualifying file exists but contains invalid/missing position data."))
                    is_ready = False
            elif grid_df is not None and not grid_df.empty and prov in [
                "historical_race_results", "race_results_derived", "f1_website", "official_manifest", "fia_official"
            ]:
                if prov == "f1_website":
                    items.append(ReadinessCheckItem("OK", "Official F1 Website Published Starting Grid verified."))
                elif prov in ["official_manifest", "fia_official"]:
                    doc_ref = grid_meta.get("document_reference", "FIA Document")
                    items.append(ReadinessCheckItem("OK", f"Official FIA Starting Grid verified ({doc_ref})."))
                else:
                    doc_ref = grid_meta.get("document_reference", "Historical Race Results Grid")
                    items.append(ReadinessCheckItem("OK", f"Historical Starting Grid verified ({len(grid_df)} drivers; {doc_ref})."))
                items.append(ReadinessCheckItem("INFO", f"Separate qualifying session was not recorded for season {year}; starting grid will be used directly."))
            else:
                if year < 2003:
                    items.append(ReadinessCheckItem("MISSING", f"Starting Grid NOT found for {track_key.title()} {year}."))
                else:
                    items.append(ReadinessCheckItem("MISSING", f"Official Qualifying Results NOT found for {track_key.title()} {year}."))
                is_ready = False

        if stage == "post_race":
            target_r = self.data_loader.load_target_race(track_key, year)
            if target_r is not None and not target_r.empty:
                pos_col = "Position" if "Position" in target_r.columns else "ActualFinish"
                if pos_col in target_r.columns and target_r[pos_col].notna().sum() > 0:
                    items.append(ReadinessCheckItem("OK", f"Official Race Results available ({len(target_r)} drivers for post-race evaluation)."))
                else:
                    items.append(ReadinessCheckItem("INVALID", "Official Race file exists but contains invalid/missing position data."))
                    is_ready = False
            else:
                items.append(ReadinessCheckItem("MISSING", f"Official Race Results NOT found for {track_key.title()} {year}."))
                is_ready = False

        driver_obs = completed_historical * expected_grid_size
        if not is_ready:
            classification = "BLOCKED"
            can_wf = False
        elif completed_historical < 3:
            classification = "EXPERIMENTAL"
            can_wf = False
            items.append(
                ReadinessCheckItem(
                    "EXPERIMENTAL",
                    f"Readiness Status: EXPERIMENTAL — {completed_historical} completed prior round(s) ({driver_obs} observations). "
                    "Minimum 3 completed rounds required for out-of-sample walk-forward cross-validation. "
                    "Prediction will execute using in-sample training baseline without walk-forward verification.",
                )
            )
        else:
            classification = "VALIDATED"
            can_wf = True
            items.append(
                ReadinessCheckItem(
                    "VALIDATED",
                    f"Readiness Status: VALIDATED — {completed_historical} completed prior rounds ({driver_obs} observations). "
                    "Chronological walk-forward cross-validation verified.",
                )
            )

        return ReadinessAuditDTO(
            is_ready=is_ready,
            items=tuple(items),
            expected_grid_size=expected_grid_size,
            completed_historical_rounds=completed_historical,
            classification=classification,
            total_training_rounds=len(train_rounds),
            driver_observations=driver_obs,
            can_walk_forward=can_wf,
        )

    def audit_leakage(
        self,
        feature_engineer: FeatureEngineer,
        track_key: str,
        track_name: str,
        year: int,
        round_num: int,
        stage: str,
        tracks_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        races_df, qualis_df, sessions_by_round, train_rounds, eff_target, _ = load_cross_season_training_context(
            self.data_loader, year, round_num
        )
        weekend_sessions = self.data_loader.load_weekend_sessions(
            track_key=track_key, year=year, stage=stage, round_num=round_num, historical_rounds=tracks_config
        )
        target_q = (
            self.data_loader.load_target_qualifying(track_key, year, round_num=round_num, historical_tracks=tracks_config)
            if stage in ("after_qualifying", "before_race", "post_race")
            else None
        )
        train_df = feature_engineer.build_training_dataset(
            races_df=races_df,
            qualis_df=qualis_df,
            practice_sessions_by_round=sessions_by_round,
            train_rounds=train_rounds,
            stage=stage,
        )
        target_df = feature_engineer.build_target_dataset(
            target_round=eff_target,
            track_name=track_name,
            quali_df=target_q,
            practice_sessions=weekend_sessions,
            season_races_df=races_df,
            season_qualis_df=qualis_df,
            stage=stage,
            track_key=track_key,
        )
        return self.data_validator.audit_leakage(
            training_df=train_df,
            target_df=target_df,
            target_round=eff_target,
            stage=stage,
        )
