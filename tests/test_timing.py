import numpy as np

from apexgrid.utils.timing import seconds_to_laptime, timedelta_to_seconds


def test_timedelta_to_seconds_rejects_malformed_and_unrealistic_laps():
    assert timedelta_to_seconds("1:30.000") == 90.0
    assert np.isnan(timedelta_to_seconds(90000))
    assert np.isnan(timedelta_to_seconds("999:00.000"))
    assert np.isnan(timedelta_to_seconds("not-a-lap"))


def test_seconds_to_laptime_rounding_carries_into_next_minute():
    assert seconds_to_laptime(119.9996) == "2:00.000"
    assert seconds_to_laptime(59.9996) == "1:00.000"


def test_seconds_to_laptime_returns_default_for_invalid_values():
    assert seconds_to_laptime(None) == "No Time"
    assert seconds_to_laptime(np.nan) == "No Time"
    assert seconds_to_laptime(float("inf")) == "No Time"
