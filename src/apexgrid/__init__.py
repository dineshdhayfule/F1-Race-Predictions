"""F1 Race Prediction Root Package."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline

__version__ = "1.5.0"

__all__ = ["RacePredictionPipeline", "__version__"]


def __getattr__(name: str) -> Any:
    if name == "RacePredictionPipeline":
        from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline

        globals()["RacePredictionPipeline"] = RacePredictionPipeline
        return RacePredictionPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
