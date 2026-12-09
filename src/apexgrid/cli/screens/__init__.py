"""Modular interactive CLI screen mixins for ApexGrid."""

from apexgrid.cli.screens.data_collection import DataCollectionMixin
from apexgrid.cli.screens.data_management import DataManagementMixin
from apexgrid.cli.screens.evaluation_outputs import EvaluationOutputsMixin
from apexgrid.cli.screens.race_prediction import RacePredictionMixin

__all__ = [
    "DataCollectionMixin",
    "DataManagementMixin",
    "EvaluationOutputsMixin",
    "RacePredictionMixin",
]
