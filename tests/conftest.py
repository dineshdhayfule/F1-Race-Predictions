"""Centralized pytest fixtures, offline network guards, and deterministic F1 datasets."""

import copy
import json
import socket
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "src" / "apexgrid" / "config"

_CONFIG_CACHE: Dict[str, Dict[str, Any]] = {}


def _load_json_config(filename: str) -> Dict[str, Any]:
    if filename not in _CONFIG_CACHE:
        _CONFIG_CACHE[filename] = json.loads(
            (CONFIG_DIR / filename).read_text(encoding="utf-8")
        )
    return copy.deepcopy(_CONFIG_CACHE[filename])


@pytest.fixture(autouse=True)
def _block_live_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid any live network calls during test execution."""

    def _forbid(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Live network calls are forbidden in tests")

    monkeypatch.setenv("APEXGRID_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("APEXGRID_RF_N_JOBS", "1")
    monkeypatch.setattr(socket, "create_connection", _forbid)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    monkeypatch.setattr("apexgrid.utils.network.is_internet_available", lambda timeout=0.5: False)

    try:
        import requests.sessions

        monkeypatch.setattr(requests.sessions.Session, "request", _forbid)
    except ImportError:
        pass

    try:
        import fastf1

        monkeypatch.setattr(fastf1, "get_session", _forbid)
        monkeypatch.setattr(fastf1, "get_event_schedule", _forbid)
    except ImportError:
        pass


@pytest.fixture(autouse=True)
def _isolate_global_registries() -> Any:
    """Snapshot and restore global driver/team registries around every test."""
    from apexgrid.utils import driver_mapping, team_mapping

    with driver_mapping._CATALOG_LOCK:
        snap_catalog = copy.deepcopy(driver_mapping.DRIVER_CATALOG)
        snap_exact = dict(driver_mapping.EXACT_NAME_TO_CODE)
        snap_surname = dict(driver_mapping.SURNAME_TO_CODE)
        snap_name = dict(driver_mapping.NAME_TO_CODE)
    with team_mapping._TEAM_LOCK:
        snap_teams = dict(team_mapping.TEAM_ALIASES)

    try:
        yield
    finally:
        with driver_mapping._CATALOG_LOCK:
            driver_mapping.DRIVER_CATALOG.clear()
            driver_mapping.DRIVER_CATALOG.update(snap_catalog)
            driver_mapping.EXACT_NAME_TO_CODE.clear()
            driver_mapping.EXACT_NAME_TO_CODE.update(snap_exact)
            driver_mapping.SURNAME_TO_CODE.clear()
            driver_mapping.SURNAME_TO_CODE.update(snap_surname)
            driver_mapping.NAME_TO_CODE.clear()
            driver_mapping.NAME_TO_CODE.update(snap_name)
        with team_mapping._TEAM_LOCK:
            team_mapping.TEAM_ALIASES.clear()
            team_mapping.TEAM_ALIASES.update(snap_teams)


@pytest.fixture
def isolated_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an isolated temporary workspace root with config and cache directories."""
    for rel in (
        "data/raw/season",
        "data/processed/season",
        "data/cache/fastf1",
        "data/cache/grids",
        "data/cache/calendar",
        "outputs",
        "logs",
        "config",
    ):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)

    for cfg_file in CONFIG_DIR.glob("*.json"):
        (tmp_path / "config" / cfg_file.name).write_bytes(cfg_file.read_bytes())

    monkeypatch.setattr("apexgrid.utils.paths.get_runtime_root", lambda: tmp_path)
    monkeypatch.setattr("apexgrid.utils.paths._FASTF1_CACHE_PATH", None)
    return tmp_path


@pytest.fixture
def model_config() -> Dict[str, Any]:
    """Fresh deep copy of src/apexgrid/config/model_config.json."""
    return _load_json_config("model_config.json")


@pytest.fixture
def strategy_config() -> Dict[str, Any]:
    """Fresh deep copy of src/apexgrid/config/strategy_config.json."""
    return _load_json_config("strategy_config.json")


@pytest.fixture
def tracks_config() -> Dict[str, Any]:
    """Fresh deep copy of src/apexgrid/config/tracks.json."""
    return _load_json_config("tracks.json")


@pytest.fixture
def fast_mc_config(model_config: Dict[str, Any]) -> Dict[str, Any]:
    """Model config tuned for fast deterministic inner-loop Monte Carlo tests."""
    cfg = copy.deepcopy(model_config)
    cfg.setdefault("monte_carlo", {})["default_simulations"] = 200
    return cfg


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic NumPy generator for reproducible tests."""
    return np.random.default_rng(42)


_DRIVERS_20 = [
    ("VER", "Red Bull Racing"),
    ("PER", "Red Bull Racing"),
    ("NOR", "McLaren"),
    ("PIA", "McLaren"),
    ("LEC", "Ferrari"),
    ("SAI", "Ferrari"),
    ("HAM", "Mercedes"),
    ("RUS", "Mercedes"),
    ("ALO", "Aston Martin"),
    ("STR", "Aston Martin"),
    ("TSU", "RB"),
    ("LAW", "RB"),
    ("HUL", "Haas F1 Team"),
    ("MAG", "Haas F1 Team"),
    ("ALB", "Williams"),
    ("COL", "Williams"),
    ("OCO", "Alpine"),
    ("GAS", "Alpine"),
    ("BOT", "Kick Sauber"),
    ("ZHO", "Kick Sauber"),
]


@pytest.fixture
def synthetic_grid_20() -> pd.DataFrame:
    """Deterministic 20-driver, 10-constructor starting grid."""
    n = len(_DRIVERS_20)
    return pd.DataFrame(
        {
            "Abbreviation": [d for d, _ in _DRIVERS_20],
            "TeamName": [t for _, t in _DRIVERS_20],
            "GridPosition": list(range(1, n + 1)),
            "ActualStartingGrid": list(range(1, n + 1)),
            "QualifyingPosition": list(range(1, n + 1)),
            "simulation_start_rank": list(range(1, n + 1)),
            "StartingGridStatus": ["CLASSIFIED"] * n,
            "is_pit_lane_start": [0] * n,
        }
    )


@pytest.fixture
def synthetic_weekend_target_20(synthetic_grid_20: pd.DataFrame) -> pd.DataFrame:
    """Deterministic 20-driver weekend target DataFrame with practice, sprint, and tyre columns."""
    df = synthetic_grid_20.copy()
    n = len(df)
    df["provisional_grid_position"] = list(range(1, n + 1))
    df["long_run_pace_gap_pct"] = [round(i * 0.14, 3) for i in range(n)]
    df["practice_gap_pct"] = [round(i * 0.13, 3) for i in range(n)]
    df["best_practice_lap"] = [80.0 + i * 0.15 for i in range(n)]
    df["estimated_tyre_deg_rate"] = [0.045 + (i % 5) * 0.012 for i in range(n)]
    df["fp_tyre_deg_slope"] = [0.035 + (i % 4) * 0.010 for i in range(n)]
    df["sprint_finish_pos"] = list(range(1, n + 1))
    df["sprint_pos_delta"] = [0 if i % 2 == 0 else (1 if i % 4 == 1 else -1) for i in range(n)]
    return df


@pytest.fixture
def synthetic_season_data() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, Dict[str, pd.DataFrame]]]:
    """Deterministic 5-round, 20-driver synthetic season with a sprint round, DNF, and driver swap."""
    race_rows = []
    quali_rows = []
    sessions: Dict[int, Dict[str, pd.DataFrame]] = {}
    points_table = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 10
    tracks = ["bahrain", "china", "suzuka", "monza", "baku"]

    for rnd in range(1, 6):
        roster = list(_DRIVERS_20)
        # Mid-season driver swap at Round 4: COL -> BEA at Williams
        if rnd >= 4:
            roster = [(("BEA", t) if d == "COL" else (d, t)) for d, t in roster]

        for pos, (drv, team) in enumerate(roster, start=1):
            is_retired = (rnd == 3 and pos == 18)
            finish = np.nan if is_retired else float(pos)
            status = "Engine" if is_retired else "Finished"
            race_rows.append(
                {
                    "Round": rnd,
                    "Race": f"{tracks[rnd - 1].title()} Grand Prix",
                    "Track": tracks[rnd - 1],
                    "Abbreviation": drv,
                    "TeamName": team,
                    "GridPosition": pos,
                    "Position": finish,
                    "ActualFinish": finish,
                    "Status": status,
                    "Points": 0 if is_retired else points_table[pos - 1],
                }
            )
            quali_rows.append(
                {
                    "Round": rnd,
                    "Abbreviation": drv,
                    "TeamName": team,
                    "Position": pos,
                    "Q1": f"1:2{pos // 10}.{pos % 10}00",
                }
            )

        fp1_df = pd.DataFrame(
            [
                {
                    "Abbreviation": drv,
                    "TeamName": team,
                    "LapNumber": lap,
                    "LapTimeSeconds": 82.0 + pos * 0.15 + lap * 0.04,
                    "Compound": "MEDIUM",
                    "Stint": 1,
                    "Deleted": False,
                }
                for pos, (drv, team) in enumerate(roster, start=1)
                for lap in range(1, 6)
            ]
        )

        if rnd == 2:
            # Sprint weekend: no FP2 or FP3
            sprint_q = pd.DataFrame(
                [{"Abbreviation": d, "TeamName": t, "Position": p} for p, (d, t) in enumerate(roster, start=1)]
            )
            sprint_r = pd.DataFrame(
                [
                    {"Abbreviation": d, "TeamName": t, "GridPosition": p, "Position": p, "Status": "Finished"}
                    for p, (d, t) in enumerate(roster, start=1)
                ]
            )
            sessions[rnd] = {"fp1": fp1_df, "sprint_qualifying": sprint_q, "sprint_race": sprint_r}
        else:
            fp2_df = fp1_df.assign(LapTimeSeconds=lambda d: d["LapTimeSeconds"] - 0.3)
            fp3_df = fp1_df.assign(LapTimeSeconds=lambda d: d["LapTimeSeconds"] - 0.5)
            sessions[rnd] = {"fp1": fp1_df, "fp2": fp2_df, "fp3": fp3_df}

    return pd.DataFrame(race_rows), pd.DataFrame(quali_rows), sessions
