"""Headless post-race and walk-forward evaluation service."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from apexgrid.data.data_loader import DataLoader
from apexgrid.pipeline.post_race_evaluator import PostRaceEvaluator


@dataclass(frozen=True)
class PostRaceEvaluationDTO:
    track_key: str
    year: int
    source_file: str
    metrics: Dict[str, Any]
    comparison_df: pd.DataFrame
    warnings: Tuple[str, ...] = ()


class EvaluationService:
    """Evaluates saved race predictions and walk-forward folds without CLI/UI coupling."""

    def __init__(
        self,
        data_loader: DataLoader,
        evaluator: Optional[PostRaceEvaluator] = None,
    ) -> None:
        self.data_loader = data_loader
        self.evaluator = evaluator or PostRaceEvaluator()

    def evaluate_saved_predictions(
        self,
        pred_csv_path: Path,
        track_key: str,
        year: int,
        actual_df: Optional[pd.DataFrame] = None,
    ) -> PostRaceEvaluationDTO:
        pred_df = pd.read_csv(pred_csv_path)
        warnings: List[str] = []

        if actual_df is None:
            actual_df = self.data_loader.load_target_race(track_key, year=year)
        if actual_df is None or actual_df.empty:
            raise FileNotFoundError(f"Official race results unavailable for {track_key} {year}.")

        if "Abbreviation" not in pred_df.columns and "Driver" in pred_df.columns:
            pred_df = pred_df.rename(columns={"Driver": "Abbreviation"})
        if "Abbreviation" not in actual_df.columns and "Driver" in actual_df.columns:
            actual_df = actual_df.rename(columns={"Driver": "Abbreviation"})
        if "Abbreviation" not in pred_df.columns:
            raise ValueError(f"Forecast CSV '{pred_csv_path.name}' is missing required 'Abbreviation' column.")
        if "Abbreviation" not in actual_df.columns:
            raise ValueError(f"Actual race results for {track_key} {year} are missing required 'Abbreviation' column.")

        if pred_df["Abbreviation"].duplicated().any():
            dups = list(pred_df.loc[pred_df["Abbreviation"].duplicated(), "Abbreviation"].unique())
            warnings.append(f"Deduplicated forecast drivers: {dups}")
            pred_df = pred_df.drop_duplicates(subset=["Abbreviation"], keep="first").reset_index(drop=True)

        if actual_df["Abbreviation"].duplicated().any():
            dups = list(actual_df.loc[actual_df["Abbreviation"].duplicated(), "Abbreviation"].unique())
            warnings.append(f"Deduplicated actual drivers: {dups}")
            actual_df = actual_df.drop_duplicates(subset=["Abbreviation"], keep="first").reset_index(drop=True)

        metrics = self.evaluator.evaluate(pred_df, actual_df)
        pos_col = "Position" if "Position" in actual_df.columns else "ActualFinish"
        act_copy = actual_df.copy()
        act_copy["ActualFinish"] = pd.to_numeric(act_copy[pos_col], errors="coerce")
        merged = pd.merge(pred_df, act_copy[["Abbreviation", "ActualFinish"]], on="Abbreviation").sort_values(
            "ActualFinish"
        )

        return PostRaceEvaluationDTO(
            track_key=track_key,
            year=year,
            source_file=pred_csv_path.name,
            metrics=metrics,
            comparison_df=merged.reset_index(drop=True),
            warnings=tuple(warnings),
        )
