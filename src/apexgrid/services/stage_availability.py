"""Headless stage-availability service returning structured DTOs without UI markup."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class StageStatusDTO:
    num: int
    key: str
    desc: str
    status: str
    session_slug: Optional[str]
    selectable: bool
    block_reason: Optional[str]
    scheduled_utc: Optional[str] = None


_STAGE_TO_SESSION_SLUG = {
    "pre_fp1": None,
    "after_fp1": "fp1",
    "after_fp2": "fp2",
    "after_fp3": "fp3",
    "after_sprint_qualifying": "sprint_qualifying",
    "after_sprint_race": "sprint_race",
    "after_qualifying": "qualifying",
    "before_race": "qualifying",
    "post_race": "race",
}


class StageAvailabilityService:
    """Evaluates stage availability against local caches, UTC schedule, and online state."""

    def __init__(
        self,
        availability_checker: Optional[Callable[..., str]] = None,
        timestamp_lookup: Optional[Callable[[Any, str], Any]] = None,
    ) -> None:
        self._availability_checker = availability_checker
        self._timestamp_lookup = timestamp_lookup

    @staticmethod
    def _default_stages_for_event(year: int, is_sprint: bool) -> List[Tuple[int, str, str]]:
        if is_sprint:
            return [
                (1, "pre_fp1", "Pre-Weekend (Historical Form & Track Profile Only)"),
                (2, "after_fp1", "After FP1 (Practice 1 Telemetry)"),
                (3, "after_sprint_qualifying", "After Sprint Qualifying (FP1 + Sprint Quali)"),
                (4, "after_sprint_race", "After Sprint Race (FP1 + SQ + Sprint Race)"),
                (5, "after_qualifying", "After Qualifying (Full Weekend + Official Grid)"),
                (6, "before_race", "Pre-Race / Sunday Morning (Final Checks)"),
                (7, "post_race", "Post-Race (Full Out-of-Sample Evaluation)"),
            ]
        return [
            (1, "pre_fp1", "Pre-Weekend (Historical Form & Track Profile Only)"),
            (2, "after_fp1", "After FP1 (Practice 1 Telemetry)"),
            (3, "after_fp2", "After FP2 (FP1 + FP2 Long Runs)"),
            (4, "after_fp3", "After FP3 (Full Practice Telemetry)"),
            (5, "after_qualifying", "After Qualifying (Full Practice + Official Grid)"),
            (6, "before_race", "Pre-Race / Sunday Morning (Final Checks)"),
            (7, "post_race", "Post-Race (Full Out-of-Sample Evaluation)"),
        ]

    @staticmethod
    def _default_lookup_session_timestamp(event: Any, session_slug: str) -> Any:
        if event is None:
            return None
        sessions = getattr(event, "sessions", None)
        if isinstance(sessions, dict):
            val = sessions.get(session_slug)
            if val is not None:
                return val
        return getattr(event, "event_date", None)

    def get_stages(
        self,
        selected_event: Any,
        year: int,
        round_num: int,
        track_key: str,
        is_sprint: bool,
        is_online: bool,
        base_stages: Optional[List[Tuple[int, str, str]]] = None,
    ) -> List[StageStatusDTO]:
        stages = base_stages if base_stages is not None else self._default_stages_for_event(year, is_sprint)
        event_name = getattr(selected_event, "event_name", "") if selected_event is not None else ""
        circuit_name = getattr(selected_event, "circuit_name", "") if selected_event is not None else ""
        event_date_raw = getattr(selected_event, "event_date", None) if selected_event is not None else None
        now_utc = datetime.now(timezone.utc)

        results: List[StageStatusDTO] = []
        for num, stage_key, desc in stages:
            session_slug = _STAGE_TO_SESSION_SLUG.get(stage_key)
            if session_slug is None:
                results.append(
                    StageStatusDTO(
                        num=num,
                        key=stage_key,
                        desc=desc,
                        status="READY",
                        session_slug=None,
                        selectable=True,
                        block_reason=None,
                    )
                )
                continue

            session_date_raw = (
                self._timestamp_lookup(selected_event, session_slug)
                if self._timestamp_lookup is not None
                else self._default_lookup_session_timestamp(selected_event, session_slug)
            )
            avail = (
                self._availability_checker(
                    year=year,
                    round_num=round_num,
                    circuit_key=track_key,
                    event_name=event_name,
                    circuit_name=circuit_name,
                    session_name=session_slug,
                    session_date_raw=session_date_raw,
                    event_date_raw=event_date_raw,
                )
                if self._availability_checker is not None
                else "UNVERIFIED"
            )

            parsed_dt = None
            date_eval = session_date_raw if session_date_raw is not None else event_date_raw
            if date_eval is not None and str(date_eval).strip() not in ("", "None", "nan", "NaT"):
                try:
                    ts = pd.to_datetime(date_eval)
                    if pd.notna(ts):
                        parsed_dt = ts.tz_convert(timezone.utc) if ts.tzinfo is not None else ts.tz_localize(timezone.utc)
                except (ValueError, TypeError):
                    parsed_dt = None

            status = avail
            selectable = True
            block_reason = None
            scheduled_utc = parsed_dt.strftime("%Y-%m-%d %H:%M UTC") if parsed_dt is not None else None

            if avail == "YES":
                selectable = True
            elif parsed_dt is not None and 0 <= (now_utc - parsed_dt).total_seconds() <= 5400:
                status = "RECENT_DELAY"
                selectable = True
            elif avail == "FUTURE":
                start_str = scheduled_utc or "TBD"
                selectable = False
                block_reason = f"Session has not started yet (Scheduled: {start_str}). Telemetry cannot be observed."
            elif avail == "NO":
                if is_online:
                    selectable = True
                else:
                    selectable = False
                    block_reason = "Session is finished, but local dataset is missing and system is offline."

            results.append(
                StageStatusDTO(
                    num=num,
                    key=stage_key,
                    desc=desc,
                    status=status,
                    session_slug=session_slug,
                    selectable=selectable,
                    block_reason=block_reason,
                    scheduled_utc=scheduled_utc,
                )
            )

        return results
