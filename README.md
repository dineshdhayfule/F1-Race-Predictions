<div align="center">

# ApexGrid — Formula 1 Race Prediction Engine

**Python CLI & ML engine for Formula 1 race and qualifying predictions using FastF1 telemetry, OpenF1 data, a calibrated ML ensemble, and Monte Carlo simulation.**

[![PyPI Version](https://img.shields.io/pypi/v/apexgrid.svg?color=blue)](https://pypi.org/project/apexgrid/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-139%20total-brightgreen.svg)](tests/)

</div>

---

ApexGrid is an open-source Formula 1 race predictor and Python CLI that forecasts finishing positions, win probabilities, and podium chances across all 24 F1 championship rounds. It ingests practice and qualifying telemetry via FastF1 and OpenF1, builds 32 configured race-pace and degradation features (stage-gated from 13 at `pre_fp1` up to 32 at `after_qualifying`), blends a 3-way ML ensemble (Random Forest, XGBoost, Ridge), and runs vectorized Monte Carlo race simulations (`10,000` default draws / `25,000` precision mode) under strict stage-gated temporal cutoffs.

```
FastF1 / OpenF1 ─► Features (32, gated) ─► Ensemble (RF+XGB+Ridge)
                                                  │
 Predictions (Win%, Podium%, EF) ◄─ Monte Carlo (10k–25k: DNF, SC)
```

---

## Contents

- [Capabilities](#capabilities)
- [Installation](#installation)
- [CLI Reference](#cli-reference)
- [Interactive Menu](#interactive-menu)
- [Methodology](#methodology)
- [Configuration](#configuration)
- [Testing](#testing)
- [License](#license)

---

## Capabilities

- **3-Way ML Ensemble:** Random Forest + XGBoost + Ridge Regression, calibrated via chronological walk-forward validation (`40% RF / 30% XGB / 30% Ridge` default; `25% RF / 25% XGB / 50% Ridge` at `after_qualifying` and `before_race`). Supports 2-way hybrid (`60/40` RF/XGB) and custom weight splits.
- **Circuit-Aware Grid Blending:** Adjusts grid vs. ML weights by circuit topology: street (`50/50`), permanent (`35/65`), temporary (`45/55`).
- **Stage-Gated Anti-Leakage:** Seven temporal cutoffs (`pre_fp1` through `after_qualifying`) block future-session qualifying or race data from leaking into earlier forecasts.
- **Vectorized Monte Carlo (`10,000` default / `25,000` precision):** Residual-calibrated pace variance, empirical DNF hazard draws, venue-specific Safety Car disruption priors, and opt-in wet-weather / pit-strategy sub-models (`capabilities` in `model_config.json`).
- **Walk-Forward Validation:** Expanding-window chronological validation (`{1…r−1} → r`) with out-of-fold MAE, Spearman, Brier Score, and Ranked Probability Score (RPS). Shuffled k-fold is disabled.
- **Historical Analytics (1950–2026):** 11 CLI modules covering driver stats, teammate H2H, qualifying, race craft, circuits, standings, sessions, dominance, records, reliability, and eras.
- **Stateless & Service-Ready Core:** Immutable `RunExecutionSpec` / `CapabilitiesSpec` contracts, headless `services/` (`StageAvailabilityService`, `ReadinessAuditService`, `EvaluationService`), pluggable `CacheBackend` (including persistent `DiskCacheBackend` for walk-forward OOF results and built training features) / `ArtifactStore` storage, thread-safe `DriverRegistry` / `TeamRegistry`, bounded worker parallelism (`APEXGRID_RF_N_JOBS`), and structured JSON logging (`JsonLogFormatter`).

---

## Installation

### End Users (PyPI)

Install the package:

```bash
pip install apexgrid
```

Upgrade to the latest release:

```bash
pip install --upgrade --no-cache-dir apexgrid
```

Launch ApexGrid:

```bash
apexgrid
```

Bundled configurations load from the package; caches and outputs are stored in `~/.apexgrid/`.

### Developers (Editable)

```bash
git clone https://github.com/dineshdhayfule/F1-Race-Predictions.git
cd F1-Race-Predictions
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Both `apexgrid` and `python main.py` work inside the cloned repository.

---

## CLI Reference

### Predict

```bash
apexgrid predict --track monza --year 2026 --stage pre_fp1 --model ensemble
apexgrid predict --track silverstone --year 2026 --stage after_qualifying
apexgrid predict --track monaco --year 2026 --stage after_fp3 --model ensemble --enhanced
apexgrid predict --track baku --year 2026 --stage after_qualifying --model hybrid --rf-weight 70 --xgb-weight 30
apexgrid circuits
```

### Validate & Evaluate

```bash
apexgrid evaluate --track sepang --year 2026
apexgrid validate --track baku --year 2026 --stage after_qualifying
```

### History

```bash
apexgrid history
```

Subcommands: `driver` · `h2h` · `qualifying` · `race` · `circuit` · `standings` · `session` · `dominance` · `records` · `reliability` · `eras`

### Data & Cache

```bash
apexgrid collect --year 2026
apexgrid clean --cache --preview
apexgrid clean --cache --force
```

Disposable caches live under the configured `paths.cache_dir` (default: `data/cache`).
Calendar schedules, starting-grid retrievals, FastF1 HTTP responses, built training
feature datasets, and walk-forward OOF cross-validation results use separate
`calendar/`, `grids/`, `fastf1/`, `features/`, `tracks_auto/`, and `walk_forward/` namespaces (bypass
the caches with `APEXGRID_NO_FEATURE_CACHE=1` and `APEXGRID_NO_WF_CACHE=1`). Collected
session CSVs remain durable datasets under `data/raw`; cleaning the cache does not delete
those datasets or official starting-grid manifests.

### Updates

```bash
apexgrid update --check   # check PyPI for a newer release
apexgrid update           # upgrade PyPI installation in-place
```

The interactive menu also performs a 24-hour cached PyPI check on startup (opt out with `APEXGRID_NO_UPDATE_CHECK=1`).

---

## Interactive Menu

Run `apexgrid` (or `python main.py`) with no arguments to open the 9-option terminal menu:

| # | Workflow | Scope |
|---|----------|-------|
| 1 | **Predict a Race** | Circuit, stage, model, and simulation |
| 2 | **Load / Collect Data** | FastF1 practice, qualifying, and race ingestion |
| 3 | **Evaluate a Prediction** | Score forecasts against official classifications |
| 4 | **View Previous Predictions** | Inspect saved CSV tables and Markdown reports |
| 5 | **Historical Statistics** | 11 analytics modules (1950–2026) |
| 6 | **System Health** | Dependency, config, and dataset checks |
| 7 | **Configuration** | Circuit parameters and model settings |
| 8 | **Data Management** | Preview and prune caches, datasets, predictions, and historical circuit data |
| 9 | **Check for Updates** | Check PyPI for newer releases and upgrade ApexGrid |

---

## Methodology

<details>
<summary><b>Mathematical Formulation & Validation Rules</b></summary>

### Stage-Gated Grid Blending

Post-qualifying runs blend official FIA starting grids with ML pace scores by circuit type:

$$
\text{Score}_{\text{blended}} = w_{\text{ml}} \cdot \text{Score}_{\text{ML}} + w_{\text{grid}} \cdot \text{Grid}_{\text{actual}}
$$

| Circuit Type | $w_{\text{grid}}$ | $w_{\text{ml}}$ | Examples |
|---|---|---|---|
| Street | 0.50 | 0.50 | Monaco, Baku, Singapore |
| Permanent | 0.35 | 0.65 | Spa, Monza, Silverstone |
| Temporary | 0.45 | 0.55 | Melbourne, Montreal |

Pre-qualifying runs mask grid data to `NaN` and apply a `0.5x` `provisional_grid_discount` to circuit grid weights when using `provisional_grid_position` (re-normalizing $w_{\text{ml}} = 1.0 - w_{\text{grid}}$, or disabling blending $w_{\text{grid}} = 0$, $w_{\text{ml}} = 1$ when no grid is available); verified pre-2018 starting grids use a `0.75 / 0.25` override. For early-season rounds (`completed_season_rounds < 8`), $w_{\text{grid}}$ receives a linear boost of up to `+0.15` (capped at `0.65`) that decays to `0` by Round 9.

### Residual-Calibrated Pace Volatility

Monte Carlo pace variance is calibrated from walk-forward residuals via Median Absolute Deviation:

$$
\sigma = \max\!\left(1.5,\; 1.4826 \cdot \text{MAD}(\text{residuals})\right)
$$

Sparse grids ($n < 20$) scale $\sigma$ proportionally down to a `1.20` floor, and constructors with $\ge 8$ out-of-fold residuals use shrunk team volatility $\text{clip}(0.70 \cdot \sigma_{\text{team}} + 0.30 \cdot \sigma_{\text{global}},\, 1.20,\, 1.5 \cdot \sigma_{\text{global}})$. Simulation draws also apply grid-tier variance scaling (`grid_tier_variance_scale = 0.25`) and correlated constructor shocks ($\rho = 0.35$). When `weather_aware_prediction` is enabled in `model_config.json`, wet-weather draws scale volatility by `1.35×`, Safety Car probability by `1.40×`, and DNF hazard by `1.40×` (capped at `0.35` for scalar fallback). By default, `race_pace_intelligence` and `race_control_model` are active while `tire_degradation_modeling`, `pit_strategy_simulator`, and `weather_aware_prediction` are opt-in (`false`).

### Decoupled Modeling & Ranking

- **Two-Stage Separation:** Regressors train only on classified finishers; DNF hazards are sampled via binomial draws in Monte Carlo.
- **EWMA Form & Early-Season Shrinkage:** Driver and constructor form uses $\alpha = 0.30$ exponential decay; sparse early-season form (`< 3` classified finishes) shrinks toward constructor pace, DNF risk uses empirical Bayes shrinkage (`m = 4` toward `0.15`), and `driver_circuit_history_ewma` supplements current-season data with up to 3 prior seasons at the same circuit.
- **Cross-Season Calibration:** When fewer than `8` current-season rounds are completed, up to `10` tail rounds from `year - 1` are prepended with a `0.30×` prior-year sample-weight discount.
- **Dual-View Output:** Podium banner sorts by `Win%` ↓, `Top3%` ↓, `ExpectedFinish` ↑; full table sorts by DNF-adjusted `ExpectedFinish` (`+1000.0` penalty for non-finishers) alongside `ExpFinishClassified` (mean finish across non-DNF runs).
- **Walk-Forward Guard:** Any failed validation fold transitions status to `BLOCKED` and clears residual arrays.

</details>

---

## Configuration

| File | Purpose |
|------|---------|
| [`src/apexgrid/config/model_config.json`](src/apexgrid/config/model_config.json) | Ensemble weights, hyperparameters, feature sets, topology blending |
| [`src/apexgrid/config/tracks.json`](src/apexgrid/config/tracks.json) | Configured championship circuits, lengths, types, lap records |
| [`src/apexgrid/config/f1_circuits_catalog.json`](src/apexgrid/config/f1_circuits_catalog.json) | Full 78-circuit F1 World Championship venue catalog |
| [`src/apexgrid/config/strategy_config.json`](src/apexgrid/config/strategy_config.json) | Tire compounds, pit loss times, 30 circuit strategy priors |
| [`src/apexgrid/config/settings.json`](src/apexgrid/config/settings.json) | Raw/processed data paths, cache directory, and output directory |
| [`src/apexgrid/config/climate_defaults.json`](src/apexgrid/config/climate_defaults.json) | Externalized circuit climate defaults (temperature, rain probability, humidity) |

---

## Testing

**139 tests** across the test suite (`134` fast tests + `5` `@pytest.mark.slow` tests):

```bash
pytest -m "not slow" -q   # fast inner-loop suite
pytest -q                 # full suite
ruff check src tests      # lint check
pytest tests/test_walk_forward.py
pytest tests/test_feature_engineering.py
pytest tests/test_simulation.py
pytest tests/test_ml_models.py
```

---

## License

[MIT](LICENSE)
