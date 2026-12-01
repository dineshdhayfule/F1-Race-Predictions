import numpy as np

from apexgrid.utils.timing import seconds_to_laptime


def test_seconds_to_laptime_rounding_carries_into_next_minute():
    assert seconds_to_laptime(119.9996) == "2:00.000"
    assert seconds_to_laptime(59.9996) == "1:00.000"


def test_seconds_to_laptime_returns_default_for_invalid_values():
    assert seconds_to_laptime(None) == "No Time"
    assert seconds_to_laptime(np.nan) == "No Time"
    assert seconds_to_laptime(float("inf")) == "No Time"
