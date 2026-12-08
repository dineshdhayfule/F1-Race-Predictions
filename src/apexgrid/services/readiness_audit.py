"""Headless data-readiness and leakage-audit service."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from apexgrid.data.data_loader import DataLoader
from apexgrid.data.data_validator import DataValidator
from apexgrid.data.roster_resolver import RosterResolver
from apexgrid.features.build_features import FeatureEngineer
from apexgrid.utils.season_utils import load_cross_season_training_context


@dataclass(frozen=True)
class ReadinessCheckItem:
    status: str  # "OK", "WARN", "INFO", "MISSING"
    message: str


@dataclass(frozen=True)
class ReadinessAuditDTO:
    is_ready: bool
    items: Tuple[ReadinessCheckItem, ...]
    expected_grid_size: int
    completed_historical_rounds: int


class ReadinessAuditService:
    """Validates historical training rounds, weekend sessions, and leakage contracts."""

    def __init__(
        self,
        data_loader: DataLoader,
        data_validator: Optional[DataValidator] = None,
    ) -> None:
        self.data_loader = data_loader
        self.data_validator = data_validator or DataValidator()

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
                    invalid_historical.append((r, "race-result dataset is missing or unusable"))

        if weekend_only:
            items.append(ReadinessCheckItem("OK", "Weekend-Only Mode: Historical season rounds bypassed."))
        elif round_num <= 1 or not train_rounds:
            items.append(ReadinessCheckItem("MISSING", f"Round 1 Season Opener: No prior {year} rounds exist."))
            is_ready = False
        elif completed_historical == 0:
            items.append(ReadinessCheckItem("MISSING", f"No completed season rounds found for {year} Round {round_num}."))
            is_ready = False
        else:
            if completed_historical >= 3:
                items.append(
                    ReadinessCheckItem(
                        "OK",
                        f"Historical Training Rounds: {completed_historical}/{len(train_rounds)} completed.",
                    )
                )
            else:
                items.append(
                    ReadinessCheckItem(
                        "WARN",
                        f"Limited historical training data: {completed_historical}/{len(train_rounds)} round(s).",
                    )
                )
            if invalid_historical and completed_historical < 3:
                bad = ", ".join(str(r) for r, _ in invalid_historical)
                items.append(ReadinessCheckItem("MISSING", f"Historical rounds unusable: {bad}."))
                is_ready = False

        sessions = self.data_loader.load_weekend_sessions(
            track_key, year=year, stage=stage, round_num=round_num, is_sprint=is_sprint
        )
        required_sessions = {
            "pre_fp1": (),
            "after_fp1": ("fp1",),
            "after_fp2": ("fp1", "fp2"),
            "after_fp3": ("fp1", "fp2", "fp3"),
            "after_sprint_qualifying": ("fp1", "sprint_qualifying"),
            "after_sprint_race": ("fp1", "sprint_qualifying", "sprint_race"),
            "after_sprint": ("fp1", "sprint_qualifying", "sprint_race"),
        }.get(stage, ())

        for s in required_sessions:
            df = sessions.get(s)
            if df is not None and not df.empty:
                items.append(ReadinessCheckItem("OK", f"{s.upper()} telemetry available ({len(df)} rows)."))
            else:
                items.append(ReadinessCheckItem("MISSING", f"{s.upper()} telemetry NOT found for {track_key} {year}."))
                is_ready = False

        if stage in ("after_qualifying", "before_race", "post_race"):
            target_q = self.data_loader.load_target_qualifying(track_key, year, round_num=round_num)
            grid_df, _ = self.data_loader.load_starting_grid(
                track_id=track_key,
                year=year,
                round_num=round_num,
                stage=stage,
                quali_df=target_q,
                expected_grid_size=expected_grid_size,
            )
            if grid_df is not None and not grid_df.empty:
                items.append(ReadinessCheckItem("OK", f"Starting grid verified ({len(grid_df)} drivers)."))
            else:
                items.append(ReadinessCheckItem("MISSING", f"Starting grid unavailable for {track_key} {year}."))
                is_ready = False

        return ReadinessAuditDTO(
            is_ready=is_ready,
            items=tuple(items),
            expected_grid_size=expected_grid_size,
            completed_historical_rounds=completed_historical,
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
