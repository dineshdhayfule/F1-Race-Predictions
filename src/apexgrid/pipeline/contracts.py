"""Immutable execution contracts for stateless pipeline and engine runs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class CapabilitiesSpec:
    """Immutable feature and simulation capability toggles for a single run."""

    race_pace_intelligence: bool = True
    tire_degradation_modeling: bool = False
    pit_strategy_simulator: bool = False
    race_control_model: bool = True
    weather_aware_prediction: bool = False

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> "CapabilitiesSpec":
        m = raw or {}
        return cls(
            race_pace_intelligence=bool(m.get("race_pace_intelligence", True)),
            tire_degradation_modeling=bool(m.get("tire_degradation_modeling", False)),
            pit_strategy_simulator=bool(m.get("pit_strategy_simulator", False)),
            race_control_model=bool(m.get("race_control_model", True)),
            weather_aware_prediction=bool(m.get("weather_aware_prediction", False)),
        )


@dataclass(frozen=True)
class RunExecutionSpec:
    """Immutable per-request execution specification."""

    track_key: str
    year: int
    stage: str
    model_choice: str
    custom_weights: Optional[Tuple[float, float]]
    weekend_only: bool
    expected_grid_size: int
    effective_features: Tuple[str, ...]
    capabilities: CapabilitiesSpec
    random_seed: int
    output_dir: Path
    root_dir: Path
    n_simulations: Optional[int] = None
