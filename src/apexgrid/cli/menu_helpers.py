"""
Shared CLI Menu Formatting, Stage Filtering, Model Prompt & Readiness Helpers
=============================================================================
Extracted from apexgrid.cli.menu to keep UI presentation and selection
helpers modular while preserving backward-compatible re-exports.
"""

import math
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import pandas as pd


def _is_notna(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    if type(val).__name__ in {"NAType", "NaTType"}:
        return False
    return True


def get_available_stages_for_event(year: int, is_sprint: bool = False) -> List[Tuple[str, str, str]]:
    """
    Returns ordered (option_num, stage_key, description) tuples valid for the event's era and format.
    Excludes FP1-FP3 and Sprint stages for pre-2018 historical seasons.
    """
    if year < 2018:
        return [
            ("1", "before_race", "Pre-Race (Official Starting Grid / Historical Classification)"),
            ("2", "pre_fp1", "Pre-Weekend (Rolling Historical Form Only)"),
            ("3", "after_qualifying", "After Qualifying / Official Grid (if recorded for season)"),
            ("4", "post_race", "Post-Race Evaluation (Verified actual finish)"),
        ]
    if year >= 2021 and is_sprint:
        return [
            ("1", "pre_fp1", "Before weekend start (Zero telemetry, rolling form only)"),
            ("2", "after_fp1", "After Free Practice 1 telemetry observed"),
            ("3", "after_sprint_qualifying", "After Sprint Shootout results observed"),
            ("4", "after_sprint_race", "After Sprint Race classification observed"),
            ("5", "after_qualifying", "After Grand Prix Qualifying (Actual Starting Grid)"),
            ("6", "before_race", "Sunday Pre-Race (Final Starting Grid with penalties)"),
            ("7", "post_race", "Post-Race Evaluation (Verified actual finish)"),
        ]
    return [
        ("1", "pre_fp1", "Before weekend start (Zero telemetry, rolling form only)"),
        ("2", "after_fp1", "After Free Practice 1 telemetry observed"),
        ("3", "after_fp2", "After Free Practice 2 telemetry observed"),
        ("4", "after_fp3", "After Free Practice 3 telemetry observed"),
        ("5", "after_qualifying", "After Grand Prix Qualifying (Actual Starting Grid)"),
        ("6", "before_race", "Sunday Pre-Race (Final Starting Grid with penalties)"),
        ("7", "post_race", "Post-Race Evaluation (Verified actual finish)"),
    ]


def format_grid_display(
    grid_raw: Any = None,
    prov_raw: Any = None,
    raw_pit: Any = 0,
) -> str:
    """
    Formats the grid position display string with strict priority:
    1) Valid pit lane start -> 'PL'
    2) Valid official ActualStartingGrid -> 'P<number>'
    3) Valid provisional_grid_position -> '~P<number>'
    4) Neither -> '-'
    """
    try:
        pit_val = float(raw_pit)
        is_pit = _is_notna(raw_pit) and math.isfinite(pit_val) and int(round(pit_val)) == 1
    except (ValueError, TypeError, OverflowError):
        is_pit = False
    if is_pit:
        return "PL"
    if _is_notna(grid_raw):
        try:
            val = float(grid_raw)
            if math.isfinite(val):
                return f"P{int(round(val))}"
        except (ValueError, TypeError, OverflowError):
            pass
        s = str(grid_raw).strip()
        return s if s.startswith("P") else f"P{s}"
    if _is_notna(prov_raw):
        try:
            val = float(prov_raw)
            if math.isfinite(val):
                return f"~P{int(round(val))}"
        except (ValueError, TypeError, OverflowError):
            pass
        s = str(prov_raw).strip()
        return s if s.startswith("~P") else f"~P{s}"
    return "-"


def compute_grid_position_delta(
    grid_raw: Any = None,
    prov_raw: Any = None,
    raw_pit: Any = 0,
    pred_pos: Any = None,
) -> Optional[int]:
    """
    Computes position gain/loss relative to starting grid: grid_numeric - pred_pos.
    Positive means gained positions (e.g., ~P6 -> Pos 3 => +3).
    Returns None for pit-lane starts or when either grid or predicted position is unavailable.
    """
    try:
        pit_val = float(raw_pit)
        is_pit = _is_notna(raw_pit) and math.isfinite(pit_val) and int(round(pit_val)) == 1
    except (ValueError, TypeError, OverflowError):
        is_pit = False
    if is_pit or not _is_notna(pred_pos):
        return None
    try:
        pred_val = float(pred_pos)
        if not math.isfinite(pred_val):
            return None
        pos_num = int(round(pred_val))
    except (ValueError, TypeError, OverflowError):
        return None

    grid_num: Optional[int] = None
    for candidate in (grid_raw, prov_raw):
        if _is_notna(candidate):
            try:
                val = float(candidate)
                if _is_notna(val) and float("-inf") < val < float("inf"):
                    grid_num = int(round(val))
                    break
            except (ValueError, TypeError):
                continue

    if grid_num is None or grid_num <= 0:
        return None
    return grid_num - pos_num


def select_probability_podium(df: "pd.DataFrame") -> List[Dict[str, Any]]:
    """
    Selects top 3 drivers for podium display based strictly on:
    1. Win probability descending (WinProbability)
    2. Podium probability descending (Top3Probability)
    3. Expected finish ascending (ExpectedFinish) as tie-breaker

    Preserves the caller's DataFrame without mutation or reordering.
    Safely handles missing probability columns, NaNs, empty inputs, or < 3 drivers.
    """
    if df is None or len(df) == 0:
        return []

    working_df = df.copy()

    win_col = "WinProbability" if "WinProbability" in working_df.columns else None
    pod_col = "Top3Probability" if "Top3Probability" in working_df.columns else None
    exp_col = "ExpectedFinish" if "ExpectedFinish" in working_df.columns else None

    sort_cols = []
    ascending_flags = []

    if win_col:
        working_df["_sort_win"] = working_df[win_col].fillna(0.0)
        sort_cols.append("_sort_win")
        ascending_flags.append(False)

    if pod_col:
        working_df["_sort_pod"] = working_df[pod_col].fillna(0.0)
        sort_cols.append("_sort_pod")
        ascending_flags.append(False)

    if exp_col:
        working_df["_sort_exp"] = working_df[exp_col].fillna(999.0)
        sort_cols.append("_sort_exp")
        ascending_flags.append(True)

    if "Abbreviation" in working_df.columns:
        sort_cols.append("Abbreviation")
        ascending_flags.append(True)

    if sort_cols:
        sorted_df = working_df.sort_values(by=sort_cols, ascending=ascending_flags, kind="mergesort")
    else:
        sorted_df = working_df

    top3 = sorted_df.head(3)
    results = []
    for _, row in top3.iterrows():
        r_dict = row.to_dict()
        r_dict.pop("_sort_win", None)
        r_dict.pop("_sort_pod", None)
        r_dict.pop("_sort_exp", None)
        results.append(r_dict)

    return results


def prompt_custom_weights_only() -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Prompt for custom RF and XGBoost weights with validation and confirmation."""
    while True:
        try:
            rf_input = input("Enter Random Forest weight (%): ").strip()
            xgb_input = input("Enter XGBoost weight (%): ").strip()
        except (KeyboardInterrupt, EOFError):
            return None, None, None

        try:
            rf_w = float(rf_input)
            xgb_w = float(xgb_input)
        except ValueError:
            print("Error: Both values must be numeric. Please try again.\n")
            continue

        if not (0.0 <= rf_w <= 100.0 and 0.0 <= xgb_w <= 100.0):
            print("Error: Each weight must be between 0 and 100. Please try again.\n")
            continue

        if abs((rf_w + xgb_w) - 100.0) > 1e-4:
            print(f"Error: Weight sum must equal exactly 100 (got {rf_w} + {xgb_w} = {rf_w + xgb_w}%). Please try again.\n")
            continue

        rf_disp = int(rf_w) if rf_w.is_integer() else rf_w
        xgb_disp = int(xgb_w) if xgb_w.is_integer() else xgb_w
        print()
        print(f"Random Forest : {rf_disp}%")
        print(f"XGBoost       : {xgb_disp}%")
        print()
        try:
            confirm = input("Confirm configuration? (Y/N): ").strip().upper()
        except (KeyboardInterrupt, EOFError):
            return None, None, None

        if confirm in ("Y", "YES", ""):
            return ("hybrid", rf_w, xgb_w)
        elif confirm in ("N", "NO"):
            return None, None, None
        else:
            print("Invalid response. Please enter Y or N.\n")
            continue


def prompt_model_selection() -> Tuple[str, Optional[float], Optional[float]]:
    """
    Interactive prompt for model selection when bare --model is supplied.
    """
    while True:
        print("\n========== MODEL SELECTION ==========\n")
        print("1. Random Forest (100%)")
        print("2. XGBoost (100%)")
        print("3. Hybrid Ensemble (Custom Weights)")
        print("4. Ridge Regression (100%)")
        print("5. Validated Multi-Model Ensemble (40% RF / 30% XGB / 30% Ridge)\n")
        try:
            choice = input("Select model: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nModel selection cancelled.")
            sys.exit(0)

        if choice == "1":
            return ("rf", None, None)
        elif choice == "2":
            return ("xgb", None, None)
        elif choice == "3":
            model, rf_w, xgb_w = prompt_custom_weights_only()
            if model is None:
                continue
            return (model, rf_w, xgb_w)
        elif choice == "4":
            return ("ridge", None, None)
        elif choice == "5":
            return ("ensemble", None, None)
        else:
            print("Invalid choice. Please select 1, 2, 3, 4, or 5.\n")


class ReadinessAuditResult(tuple):
    """
    Two-element tuple (is_ready, details) for backward-compatible tuple unpacking,
    enriched with explicit readiness classification ('BLOCKED', 'EXPERIMENTAL', 'VALIDATED')
    and audit metadata.
    """
    is_ready: bool
    details: List[tuple]
    classification: str
    completed_rounds: int
    total_training_rounds: int
    driver_observations: int
    can_walk_forward: bool

    def __new__(
        cls,
        is_ready: bool,
        details: List[tuple],
        classification: str = "VALIDATED",
        completed_rounds: int = 0,
        total_training_rounds: int = 0,
        driver_observations: int = 0,
        can_walk_forward: bool = False,
        **kwargs,
    ):
        inst = super().__new__(cls, (is_ready, details))
        inst.is_ready = is_ready
        inst.details = details
        inst.classification = classification
        inst.completed_rounds = completed_rounds
        inst.total_training_rounds = total_training_rounds
        inst.driver_observations = driver_observations
        inst.can_walk_forward = can_walk_forward
        for k, v in kwargs.items():
            setattr(inst, k, v)
        return inst
