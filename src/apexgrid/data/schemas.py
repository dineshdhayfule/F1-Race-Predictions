"""Lightweight runtime DataFrame boundary schemas and validation helpers."""

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd


class SchemaValidationError(ValueError):
    """Raised when a DataFrame violates a required runtime boundary schema."""


@dataclass(frozen=True)
class DataFrameSchema:
    """Declarative boundary contract for ingested or exported DataFrames."""

    name: str
    required_columns: Tuple[str, ...] = ()
    any_identifier_columns: Tuple[str, ...] = ()
    numeric_columns: Tuple[str, ...] = ()
    require_non_empty: bool = True

    def validate(self, df: Optional[pd.DataFrame], *, coerce_numeric: bool = True) -> pd.DataFrame:
        if df is None:
            raise SchemaValidationError(f"[{self.name}] DataFrame is None.")
        if self.require_non_empty and df.empty:
            raise SchemaValidationError(f"[{self.name}] DataFrame is empty.")

        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise SchemaValidationError(f"[{self.name}] Missing required columns: {missing}.")

        if self.any_identifier_columns and not any(c in df.columns for c in self.any_identifier_columns):
            raise SchemaValidationError(
                f"[{self.name}] Missing identifier column; expected one of {list(self.any_identifier_columns)}."
            )

        out = df.copy() if coerce_numeric else df
        if coerce_numeric:
            for col in self.numeric_columns:
                if col in out.columns:
                    out[col] = pd.to_numeric(out[col], errors="coerce")
                    if col == "Round" and (out[col].isna().any() or not np.isfinite(out[col]).all()):
                        raise SchemaValidationError(f"[{self.name}] Column 'Round' contains non-numeric or NaN values.")
        return out


INGEST_RACE_SCHEMA = DataFrameSchema(
    name="ingest_race",
    required_columns=("Round", "Position"),
    any_identifier_columns=("Abbreviation", "Driver"),
    numeric_columns=("Round", "Position", "GridPosition", "Points"),
    require_non_empty=True,
)

INGEST_QUALI_SCHEMA = DataFrameSchema(
    name="ingest_quali",
    required_columns=("Round", "Position"),
    any_identifier_columns=("Abbreviation", "Driver"),
    numeric_columns=("Round", "Position"),
    require_non_empty=True,
)

PREDICTION_OUTPUT_SCHEMA = DataFrameSchema(
    name="prediction_output",
    required_columns=(
        "Abbreviation",
        "TeamName",
        "ExpectedFinish",
        "PredictedPosition",
        "WinProbability",
        "Top3Probability",
        "PointsProbability",
        "DNFProbability",
    ),
    numeric_columns=(
        "ExpectedFinish",
        "PredictedPosition",
        "WinProbability",
        "Top3Probability",
        "PointsProbability",
        "DNFProbability",
    ),
    require_non_empty=True,
)


def validate_required_columns(df: Optional[pd.DataFrame], required: Iterable[str], context: str) -> None:
    if df is None:
        raise SchemaValidationError(f"[{context}] DataFrame is None.")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaValidationError(f"[{context}] Missing required columns: {missing}.")
