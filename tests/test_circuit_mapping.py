"""Unit tests for canonical and Ergast circuit ID resolution."""

import pytest

from apexgrid.utils.circuit_mapping import resolve_ergast_circuit_id


@pytest.mark.parametrize(
    ("raw_name", "expected_id"),
    [
        ("qatar", "losail"),
        ("lusail", "losail"),
        ("  Qatar ", "losail"),
        ("austin", "americas"),
        ("cota", "americas"),
        ("abu dhabi", "yas_marina"),
        ("abu_dhabi", "yas_marina"),
        ("nurburgring", "nurburgring"),
        ("hockenheimring", "hockenheimring"),
        ("brands_hatch", "brands_hatch"),
    ],
)
def test_resolve_ergast_circuit_id_mappings(raw_name, expected_id):
    assert resolve_ergast_circuit_id(raw_name) == expected_id
