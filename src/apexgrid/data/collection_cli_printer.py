"""CLI progress and summary printers for FastF1 season/GP data collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def format_collection_mode(session_mode: str) -> str:
    if session_mode == "full":
        return "Full Weekend (Practice, Quali & Race)"
    if session_mode == "prediction_only":
        return "Race Prediction (Quali & Race)"
    return "Practice Sessions Only"


def print_season_header(year: int, session_mode: str) -> None:
    print("\n" + "=" * 80)
    print(f"FASTF1 FULL SEASON DATA COLLECTION: {year}")
    print("=" * 80)
    print(f"Collection Mode: {format_collection_mode(session_mode)}")
    print("=" * 80 + "\n")


def print_round_progress(round_num: int, event_name: str, circuit_loc: str, fmt_label: str, r_summary: Dict[str, Any]) -> None:
    loc_str = f" ({circuit_loc})" if circuit_loc else ""
    print(f"Round {round_num:2d}: {event_name}{loc_str} {fmt_label}")
    for s in r_summary["successes"]:
        print(f"  -> {s}")
    for s in r_summary["skips"]:
        print(f"  -> [SKIPPED] {s}")
    for u in r_summary["unavailable"]:
        print(f"  -> [UNAVAILABLE] {u}")
    for f in r_summary["failures"]:
        print(f"  -> [FAILED] {f}")
    print()


def print_season_summary(
    year: int,
    rounds_count: int,
    standard_count: int,
    sprint_count: int,
    total_successes: List[str],
    total_skips: List[str],
    total_unavailable: List[str],
    total_failures: List[str],
    out_dir: Path,
) -> None:
    print("=" * 80)
    print(f"SEASON {year} DATA COLLECTION SUMMARY")
    print("=" * 80)
    print(f"Total Rounds Discovered  : {rounds_count}")
    print(f"Standard Grand Prix      : {standard_count}")
    print(f"Sprint Grand Prix        : {sprint_count}")
    print(f"Sessions Collected (New) : {len(total_successes)}")
    print(f"Sessions Skipped (Exist) : {len(total_skips)}")
    print(f"Sessions Unavailable    : {len(total_unavailable)}")
    print(f"Sessions Failed          : {len(total_failures)}")
    print(f"Storage Directory        : {out_dir}")
    print("=" * 80 + "\n")


def print_gp_header(event_name: str, track_id: str, year: int, round_num: int, circuit_loc: str, is_sprint: bool, session_mode: str) -> None:
    print("\n" + "=" * 80)
    print(f"INDIVIDUAL GRAND PRIX DATA COLLECTION: {event_name.upper()} ({track_id.upper()}) {year}")
    print("=" * 80)
    print(f"Championship Round: Round {round_num}")
    print(f"Circuit Location  : {circuit_loc}")
    print(f"Weekend Format    : {'SPRINT WEEKEND' if is_sprint else 'STANDARD GRAND PRIX'}")
    print(f"Collection Scope  : {format_collection_mode(session_mode)}")
    print("=" * 80 + "\n")


def print_gp_summary(track_id: str, year: int, r_summary: Dict[str, Any], t_dir: Path, s_dir: Path) -> None:
    for s in r_summary["successes"]:
        print(f"  [OK] {s}")
    for s in r_summary["skips"]:
        print(f"  [SKIP] {s}")
    for u in r_summary["unavailable"]:
        print(f"  [INFO] {u}")
    for f in r_summary["failures"]:
        print(f"  [FAIL] {f}")
    print("\n" + "=" * 80)
    print(f"COLLECTION SUMMARY: {track_id.upper()} {year}")
    print("=" * 80)
    print(f"Sessions Collected (New) : {len(r_summary['successes'])}")
    print(f"Sessions Skipped (Exist) : {len(r_summary['skips'])}")
    print(f"Sessions Unavailable    : {len(r_summary['unavailable'])}")
    print(f"Sessions Failed          : {len(r_summary['failures'])}")
    print(f"Track Data Directory     : {t_dir}")
    print(f"Season Data Directory    : {s_dir}")
    print("=" * 80 + "\n")
