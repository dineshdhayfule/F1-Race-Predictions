"""
ApexGrid — Historical F1 Fetch-Only API Client
===============================================
Zero-persistence, fetch-only HTTP client for Jolpica-F1 and Ergast API endpoints.
Enforces:
- Descriptive User-Agent header containing app name and version.
- Process-scoped in-memory cache to avoid redundant network requests.
- Strict rate limiting (max 4 req/sec, max 500 req/hour).
- Exponential backoff and Retry-After handling for HTTP 429.
- Ergast MRData automatic pagination (total, limit, offset).
- ZERO disk writes: all responses live strictly in process memory.
"""

import http.client
import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode, urlparse

from apexgrid.historical.in_memory_cache import InMemoryTTLCache
from apexgrid.historical.rate_limiter import RateLimiter
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("historical_api_client")

_SHARED_CACHE = InMemoryTTLCache()
_SHARED_RATE_LIMITER = RateLimiter()

DEFAULT_USER_AGENT = "ApexGrid-F1/1.0 (Motorsport Intelligence Platform; fetch-only)"
DEFAULT_BASE_URL = "https://api.jolpi.ca/ergast/f1"


class HistoricalAPIError(Exception):
    """Base exception for historical API retrieval errors."""
    pass


class RateLimitExceededError(HistoricalAPIError):
    """Raised when rate limits are exhausted and maximum retries fail."""
    pass


class HistoricalAPIClient:
    """
    Fetch-only HTTP client for retrieving historical F1 data in RAM.
    Does not write or persist any response to disk.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        cache: Optional[InMemoryTTLCache] = None,
        rate_limiter: Optional[RateLimiter] = None,
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
    ):
        parsed = urlparse(base_url)
        if parsed.scheme not in ("https", "http") or not parsed.netloc:
            raise ValueError(f"Invalid base_url: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.cache = cache if cache is not None else _SHARED_CACHE
        self.rate_limiter = rate_limiter if rate_limiter is not None else _SHARED_RATE_LIMITER
        self.timeout = float(timeout_seconds)
        self.max_retries = int(max_retries)

    @staticmethod
    def clear_shared_cache() -> None:
        """Clear historical API responses shared by default client instances."""
        _SHARED_CACHE.clear()

    def _build_url(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> str:
        """Constructs full URL with normalized query parameters."""
        endpoint = endpoint.strip("/")
        if not endpoint or ".." in endpoint.split("/") or not re.fullmatch(r"[A-Za-z0-9_./-]+", endpoint):
            raise ValueError(f"Invalid API endpoint: {endpoint!r}")
        if not endpoint.endswith(".json"):
            endpoint = f"{endpoint}.json"

        full_url = f"{self.base_url}/{endpoint}"
        if params:
            query_str = urlencode(
                {key: value for key, value in sorted(params.items()) if value is not None}
            )
            if query_str:
                full_url = f"{full_url}?{query_str}"
        return full_url

    def get_json(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[float] = None,
        bypass_cache: bool = False,
    ) -> Dict[str, Any]:
        """
        Fetches JSON from the API or returns from in-memory cache.
        Strictly in-memory: no files are created or read from disk.
        """
        url = self._build_url(endpoint, params)

        # 1. Check in-memory cache
        if not bypass_cache:
            cached_data = self.cache.get(url)
            if cached_data is not None:
                logger.debug(f"Memory cache HIT: {url}")
                return cached_data

        # 2. Fetch with rate limiting & retries
        data = self._fetch_with_retries(url)

        # 3. Store in memory cache
        if data is not None:
            self.cache.set(url, data, ttl_seconds=ttl_seconds)

        return data

    def _fetch_with_retries(self, url: str) -> Dict[str, Any]:
        """Dispatches HTTP GET with backoff and retry handling."""
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }

        attempt = 0
        backoff = 1.0

        while attempt < self.max_retries:
            attempt += 1
            # Respect Jolpica rate limiter
            self.rate_limiter.wait_for_slot()

            parsed_url = urlparse(url)
            if parsed_url.scheme not in ("https", "http"):
                raise HistoricalAPIError(f"Blocked non-HTTP(S) URL scheme: {parsed_url.scheme!r}")

            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    max_bytes = 20 * 1024 * 1024
                    raw_bytes = response.read(max_bytes + 1)
                    if len(raw_bytes) > max_bytes:
                        raise HistoricalAPIError(f"Response from {url} exceeded {max_bytes} byte limit.")
                    data = json.loads(raw_bytes.decode("utf-8"))
                    if not isinstance(data, dict):
                        raise HistoricalAPIError(f"Expected a JSON object from {url}, received {type(data).__name__}.")
                    return data

            except urllib.error.HTTPError as e:
                if e.code == 429:
                    retry_after = e.headers.get("Retry-After")
                    try:
                        raw_delay = float(self.rate_limiter.handle_rate_limit_response(retry_after))
                    except (TypeError, ValueError, OverflowError) as delay_error:
                        raise RateLimitExceededError(
                            f"Invalid Retry-After delay for {url}: {retry_after!r}."
                        ) from delay_error
                    max_retry_delay = 30.0
                    if not math.isfinite(raw_delay) or raw_delay > max_retry_delay or attempt >= self.max_retries:
                        raise RateLimitExceededError(
                            f"HTTP 429 rate limit exceeded for {url} (retry_after={raw_delay!r}s, attempt={attempt}/{self.max_retries})."
                        ) from e
                    delay = max(0.0, min(raw_delay, max_retry_delay))
                    logger.warning(f"HTTP 429 Rate limited for {url}. Waiting {delay:.1f}s before retry {attempt}/{self.max_retries}...")
                    time.sleep(delay)
                    continue
                elif e.code in (500, 502, 503, 504):
                    logger.warning(f"HTTP {e.code} for {url}. Retrying ({attempt}/{self.max_retries}) in {backoff:.1f}s...")
                    time.sleep(backoff)
                    backoff *= 2.0
                    continue
                elif e.code == 404:
                    # Endpoint not found or season not run
                    logger.debug(f"HTTP 404 Not Found: {url}")
                    return {"MRData": {"total": "0"}}
                else:
                    raise HistoricalAPIError(f"HTTP {e.code} error requesting {url}: {e.reason}") from e

            except urllib.error.URLError as e:
                logger.warning(f"Network error connecting to {url}: {e.reason}. Retry {attempt}/{self.max_retries}...")
                time.sleep(backoff)
                backoff *= 2.0
                continue
            except (json.JSONDecodeError, TimeoutError, OSError, http.client.HTTPException, UnicodeDecodeError) as e:
                logger.warning(f"JSON decode/timeout error for {url}: {e}. Retry {attempt}/{self.max_retries}...")
                time.sleep(backoff)
                backoff *= 2.0
                continue

        raise HistoricalAPIError(f"Failed to fetch {url} after {self.max_retries} retries.")

    def get_all_pages(
        self,
        endpoint: str,
        table_key: str,
        items_key: str,
        params: Optional[Dict[str, Any]] = None,
        page_size: int = 100,
        ttl_seconds: Optional[float] = None,
        bypass_cache: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Handles Ergast pagination transparently using MRData total, limit, and offset.
        All accumulated items reside strictly in process memory.

        Args:
            endpoint: Base endpoint (e.g., '1950/results', 'circuits')
            table_key: Outer table key inside MRData (e.g. 'RaceTable', 'CircuitTable')
            items_key: Inner list key (e.g. 'Races', 'Circuits')
            params: Optional query params
            page_size: Limit per page (default 100, Jolpica recommended max)
            ttl_seconds: Optional TTL cache duration
            bypass_cache: Whether to bypass memory cache and force network fetch
        """
        if isinstance(page_size, bool):
            raise ValueError("page_size must be a positive integer.")
        try:
            page_size_numeric = float(page_size)
            page_size = int(page_size_numeric)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("page_size must be a positive integer.") from exc
        if page_size <= 0 or not math.isfinite(page_size_numeric) or page_size != page_size_numeric:
            raise ValueError("page_size must be a positive integer.")

        all_items: List[Dict[str, Any]] = []
        offset = 0
        pages_fetched = 0
        max_pages = 500
        req_params = dict(params or {})
        req_params["limit"] = page_size

        while True:
            pages_fetched += 1
            if pages_fetched > max_pages:
                raise HistoricalAPIError(f"Pagination exceeded max_pages ({max_pages}) for {endpoint}.")
            req_params["offset"] = offset
            response = self.get_json(
                endpoint,
                params=req_params,
                ttl_seconds=ttl_seconds,
                bypass_cache=bypass_cache,
            )

            mrdata = response.get("MRData") if isinstance(response, dict) else None
            if not isinstance(mrdata, dict):
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: missing MRData object."
                )
            raw_total = mrdata.get("total")
            if raw_total is None or isinstance(raw_total, bool):
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: invalid total {raw_total!r}."
                )
            try:
                total = int(raw_total)
                total_numeric = float(raw_total)
            except (ValueError, TypeError, OverflowError) as exc:
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: invalid total {raw_total!r}."
                ) from exc
            if not math.isfinite(total_numeric) or total != total_numeric:
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: invalid total {raw_total!r}."
                )
            if total < 0:
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: negative total {total}."
                )

            table = mrdata.get(table_key)
            table = table if isinstance(table, dict) else {}
            items = table.get(items_key)
            if total == 0 and items is None:
                return all_items
            if not isinstance(items, list):
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: "
                    f"{table_key}.{items_key} must be a list."
                )
            if total == 0:
                if not items:
                    return all_items
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: total is zero but records were returned."
                )
            raw_limit = mrdata.get("limit")
            if raw_limit is None or isinstance(raw_limit, bool):
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: invalid limit {raw_limit!r}."
                )
            try:
                limit_applied = int(raw_limit)
                limit_numeric = float(raw_limit)
            except (ValueError, TypeError, OverflowError) as exc:
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: invalid limit {raw_limit!r}."
                ) from exc
            if (
                not math.isfinite(limit_numeric)
                or limit_applied != limit_numeric
                or limit_applied <= 0
            ):
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: limit must be positive."
                )
            if limit_applied > page_size:
                raise HistoricalAPIError(
                    f"Malformed pagination response for {endpoint}: "
                    f"reported limit {limit_applied} exceeds requested page_size {page_size}."
                )
            if not items:
                if offset < total:
                    raise HistoricalAPIError(
                        f"Incomplete pagination response for {endpoint}: "
                        f"no records at offset {offset} of {total}."
                    )
                break

            all_items.extend(items)

            # In Ergast/Jolpica, offset advances by the page limit (the number of indexed records per page),
            # NOT by the outer container count (len(items)), because MRData.total counts nested leaf items
            # (e.g. Results, QualifyingResults) when querying race endpoints.
            offset += limit_applied

            if total > 0 and offset >= total:
                break

        return all_items
