"""Phase 4 tests: structured JSON logging, storage protocols, config-driven climate, and RF n_jobs."""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from apexgrid.features.weather_features import WeatherModel
from apexgrid.models.train import ModelTrainer
from apexgrid.services.storage import LocalArtifactStore, LocalInMemoryCacheBackend
from apexgrid.utils.logging_utils import JsonLogFormatter, bind_log_context


def test_json_log_formatter_and_context_binding():
    formatter = JsonLogFormatter()
    record = logging.LogRecord("apexgrid.api", logging.INFO, __file__, 10, "prediction completed", (), None)

    with bind_log_context(request_id="req-123", job_id="job-456", stage="after_qualifying"):
        payload = json.loads(formatter.format(record))
        assert payload["level"] == "INFO"
        assert payload["logger"] == "apexgrid.api"
        assert payload["msg"] == "prediction completed"
        assert payload["request_id"] == "req-123"
        assert payload["job_id"] == "job-456"
        assert payload["stage"] == "after_qualifying"

    payload_after = json.loads(formatter.format(record))
    assert "request_id" not in payload_after
    assert "job_id" not in payload_after


def test_local_cache_backend_and_artifact_store(tmp_path):
    cache = LocalInMemoryCacheBackend(max_entries=2)
    cache.set("k1", {"v": 1}, ttl_seconds=60.0)
    cache.set("k2", {"v": 2}, ttl_seconds=60.0)
    assert cache.get("k1") == {"v": 1}
    cache.set("k3", {"v": 3}, ttl_seconds=60.0)
    assert cache.get("k2") is None  # LRU evicted
    cache.set("expired", "x", ttl_seconds=0.0)
    assert cache.get("expired") is None

    store = LocalArtifactStore(tmp_path / "artifacts")
    dest = store.put_bytes("2026/round_1/pred.csv", b"Abbreviation,ExpectedFinish\nVER,1.2\n")
    assert store.exists("2026/round_1/pred.csv")
    assert store.get_bytes("2026/round_1/pred.csv") == b"Abbreviation,ExpectedFinish\nVER,1.2\n"
    assert dest.endswith("pred.csv")
    with pytest.raises(ValueError):
        store.get_bytes("../../etc/passwd")


def test_weather_model_reads_climate_defaults_from_config(tmp_path):
    cfg_path = tmp_path / "strategy_config.json"
    cfg_path.write_text(
        json.dumps({
            "wet_weather": {
                "climate_defaults": {
                    "custom_2027_track": {
                        "air_temp": 33.5,
                        "track_temp": 49.0,
                        "humidity": 42.0,
                        "wind_speed": 2.1,
                        "rain_prob": 0.03,
                    },
                    "default": {
                        "air_temp": 21.0,
                        "track_temp": 30.0,
                        "humidity": 55.0,
                        "wind_speed": 3.0,
                        "rain_prob": 0.12,
                    },
                }
            }
        }),
        encoding="utf-8",
    )
    wm = WeatherModel(config_path=cfg_path)
    custom = wm.get_circuit_climate_default("custom_2027_track")
    assert custom["air_temp"] == pytest.approx(33.5)
    assert custom["rain_prob"] == pytest.approx(0.03)
    fallback = wm.get_circuit_climate_default("unlisted_track")
    assert fallback["air_temp"] == pytest.approx(21.0)


def test_rf_n_jobs_env_override(model_config, monkeypatch):
    monkeypatch.setenv("APEXGRID_RF_N_JOBS", "1")
    df = pd.DataFrame({f: np.linspace(0.0, 1.0, 12) for f in model_config["features"]})
    df["Round"] = [1] * 6 + [2] * 6
    df["ActualFinish"] = np.arange(1.0, 13.0)
    df["PaceEligible"] = 1
    _, rf, _, _ = ModelTrainer(model_config).fit(df)
    assert rf.n_jobs == 1
