"""
Automated data and feature validator with strict zero-leakage enforcement.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class DataValidator:
    """
    Validates integrity of raw and processed datasets before training or prediction.
    """

    FORBIDDEN_PRE_RACE_COLUMNS = [
        "ActualFinish", "Position", "Points", "Status", "Laps", "Time", "ClassifiedPosition"
    ]
    FORBIDDEN_PRE_RACE_PATTERNS = (
        re.compile(r"^fastest[_-]?lap"),
        re.compile(r"^pit[_-]?stop[_-]?count$"),
        re.compile(r"^total[_-]?laps[_-]?completed$"),
        re.compile(r"^status[_-]?id$"),
    )

    @classmethod
    def _post_race_columns(cls, columns: Any) -> List[str]:
        forbidden = set(cls.FORBIDDEN_PRE_RACE_COLUMNS)
        matches = [col for col in columns if col in forbidden]
        for col in columns:
            normalized = re.sub(r"[^a-z0-9_-]", "", str(col).lower())
            if any(pattern.search(normalized) for pattern in cls.FORBIDDEN_PRE_RACE_PATTERNS):
                matches.append(col)
        return sorted(set(matches))

    @staticmethod
    def validate_leakage(target_df: pd.DataFrame, stage: str = "after_qualifying") -> Tuple[bool, List[str]]:
        """
        Ensures target features contains ZERO post-race information.
        """
        errors = []
        if target_df is None:
            return False, ["Target dataset is None."]
        if stage != "post_race":
            for col in DataValidator._post_race_columns(target_df.columns):
                errors.append(f"LEAKAGE ERROR: Post-race column '{col}' detected in pre-race target dataset.")

        return len(errors) == 0, errors

    @staticmethod
    def audit_leakage(
        training_df: pd.DataFrame,
        target_df: pd.DataFrame,
        target_round: int,
        stage: str = "after_qualifying"
    ) -> Dict[str, Any]:
        """
        Comprehensive audit checking both training and target datasets for future or post-race leakage.
        """
        violations = []
        if target_df is None:
            return {
                "is_clean": False,
                "violations": ["Target dataset is None."],
                "training_samples": len(training_df) if training_df is not None else 0,
                "target_drivers": 0,
            }

        from apexgrid.features.build_features import (
            STAGE_UNAVAILABLE_FEATURES,
            SUPPORTED_FEATURE_STAGES,
        )

        stage_clean = str(stage or "after_qualifying").lower().strip()
        if stage_clean == "after_sprint":
            stage_clean = "after_sprint_race"
        if stage_clean not in SUPPORTED_FEATURE_STAGES:
            raise ValueError(f"Unsupported prediction stage '{stage}'.")

        # 1. Target dataset cannot contain post-race outcome columns
        if stage_clean != "post_race":
            for col in DataValidator._post_race_columns(target_df.columns):
                violations.append(f"LEAKAGE: Column '{col}' present in target dataset.")
            unavailable = set(STAGE_UNAVAILABLE_FEATURES.get(stage_clean, ()))
            unmasked = [
                col for col in unavailable
                if col in target_df.columns and target_df[col].notna().any()
            ]
            if unmasked:
                violations.append(
                    f"LEAKAGE: Stage-unavailable features contain values at '{stage_clean}': "
                    f"{sorted(unmasked)}."
                )
            if training_df is not None and not training_df.empty:
                train_unmasked = [
                    col for col in unavailable
                    if col in training_df.columns and training_df[col].notna().any()
                ]
                if train_unmasked:
                    violations.append(
                        f"LEAKAGE: Stage-unavailable features contain values in training_df at '{stage_clean}': "
                        f"{sorted(train_unmasked)}."
                    )

        # 2. Training dataset cannot contain target round or future rounds
        if training_df is not None and not training_df.empty:
            if "Round" in training_df.columns:
                round_s = pd.to_numeric(training_df["Round"], errors="coerce")
                training_rounds = round_s.dropna().astype(int).unique()
                target_r_int = int(target_round)
                if target_r_int in training_rounds:
                    violations.append(f"LEAKAGE: Target Round {target_r_int} found in training dataset.")
                future_rounds = [int(r) for r in training_rounds if r > target_r_int]
                if future_rounds:
                    violations.append(f"LEAKAGE: Future rounds {future_rounds} found in training dataset.")

            # 3. Rolling history cannot exceed prior rounds
            if "Round" in training_df.columns and "races_completed" in training_df.columns:
                round_s = pd.to_numeric(training_df["Round"], errors="coerce")
                races_s = pd.to_numeric(training_df["races_completed"], errors="coerce")
                invalid = training_df[races_s > round_s - 1]
                if not invalid.empty:
                    violations.append(
                        f"LEAKAGE: {len(invalid)} rows have races_completed exceeding prior completed rounds."
                    )

        return {
            "is_clean": len(violations) == 0,
            "violations": violations,
            "training_samples": len(training_df) if training_df is not None else 0,
            "target_drivers": len(target_df),
        }


    @staticmethod
    def validate_training_dataset(df: pd.DataFrame, expected_grid_size: int = 22) -> Tuple[bool, List[str]]:
        """
        Validates historical training dataset integrity.
        """
        errors = []
        if df is None or df.empty:
            return False, ["Training dataset is completely empty."]

        required = ["Round", "Abbreviation", "ActualFinish", "GridPosition"]
        for col in required:
            if col not in df.columns:
                errors.append(f"Missing essential column '{col}' in training dataset.")

        if "Round" in df.columns and "races_completed" in df.columns:
            round_s = pd.to_numeric(df["Round"], errors="coerce")
            races_s = pd.to_numeric(df["races_completed"], errors="coerce")
            invalid_form = df[races_s > round_s - 1]
            if not invalid_form.empty:
                errors.append(f"LEAKAGE ERROR: {len(invalid_form)} rows have races_completed exceeding prior completed rounds.")

        # Check grid position bounds (allow 0 for FastF1 pit-lane starts; support up to 24-car historical grids)
        if "GridPosition" in df.columns:
            grid_s = pd.to_numeric(df["GridPosition"], errors="coerce").dropna()
            max_allowed = max(int(expected_grid_size), 24)
            if (grid_s < 0).any() or (grid_s > max_allowed).any():
                errors.append(f"GridPosition out of expected range 0..{max_allowed}.")

        if "ActualFinish" in df.columns:
            fin_s = pd.to_numeric(df["ActualFinish"], errors="coerce")
            if not np.isfinite(fin_s).any():
                errors.append("Training dataset contains no finite numeric ActualFinish values.")

        if "Round" in df.columns:
            rnd_s = pd.to_numeric(df["Round"], errors="coerce")
            if rnd_s.isna().any() or not np.isfinite(rnd_s).all():
                errors.append("Training dataset contains missing or non-finite Round values.")

        return len(errors) == 0, errors

    @staticmethod
    def validate_target_grid(df: Optional[pd.DataFrame], expected_grid_size: int = 22) -> Tuple[bool, List[str]]:
        """
        Validates that the target grid has <= expected_grid_size unique drivers, valid physical/pit-lane
        starting positions, and contiguous simulation_start_rank (when present).
        """
        errors = []
        if df is None:
            return False, ["Target grid DataFrame is None."]
        if df.empty or len(df) > expected_grid_size:
            errors.append(f"Driver count is {len(df)}, expected 1..{expected_grid_size}.")

        if "Abbreviation" in df.columns and df["Abbreviation"].nunique() != len(df):
            errors.append(f"Duplicate drivers found: {df['Abbreviation'].nunique()} unique out of {len(df)}.")

        if "simulation_start_rank" in df.columns and df["simulation_start_rank"].notna().any():
            sim_num = pd.to_numeric(df["simulation_start_rank"], errors="coerce")
            if sim_num.isna().any() or not np.isfinite(sim_num).all():
                errors.append("simulation_start_rank contains missing or non-finite values.")
            else:
                sim_vals = sorted(sim_num.astype(int).tolist())
                if sim_vals != list(range(1, len(df) + 1)):
                    errors.append(f"simulation_start_rank is not a contiguous permutation of 1..{len(df)}.")
        elif "GridPosition" in df.columns:
            is_pit = (
                pd.to_numeric(df["is_pit_lane_start"], errors="coerce").fillna(0).astype(int) == 1
                if "is_pit_lane_start" in df.columns
                else pd.Series(False, index=df.index)
            )
            grid_col = "ActualStartingGrid" if "ActualStartingGrid" in df.columns else "GridPosition"
            phys_grid = pd.to_numeric(df.loc[~is_pit, grid_col], errors="coerce")
            if phys_grid.isna().any() or not np.isfinite(phys_grid).all():
                errors.append("Physical starter GridPosition contains missing or non-finite values.")
            else:
                grid_vals = sorted(phys_grid.astype(int).tolist())
                expected_vals = list(range(1, len(phys_grid) + 1))
                if grid_vals != expected_vals:
                    errors.append(f"Starting grid is not a unique permutation of 1..{len(phys_grid)}.")

        return len(errors) == 0, errors
