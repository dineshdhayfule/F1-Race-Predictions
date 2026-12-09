"""Per-source starting-grid retrieval adapters and shared HTTP utilities."""

from typing import Any

MAX_HTTP_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB cap for external grid fetches


def read_bounded_response(resp: Any, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> bytes:
    """Read an HTTP response up to ``max_bytes``, raising ValueError if exceeded."""
    data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"HTTP response exceeded {max_bytes} byte limit.")
    return data


from apexgrid.data.grid_sources.f1_website_adapter import F1WebsiteGridMixin
from apexgrid.data.grid_sources.historical_race_adapter import HistoricalRaceGridMixin
from apexgrid.data.grid_sources.openf1_adapter import OpenF1GridMixin

__all__ = [
    "F1WebsiteGridMixin",
    "HistoricalRaceGridMixin",
    "MAX_HTTP_RESPONSE_BYTES",
    "OpenF1GridMixin",
    "read_bounded_response",
]
